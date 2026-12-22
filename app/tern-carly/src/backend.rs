//! Pluggable Carly backend speaking the same NDJSON frame contract as
//! [`crate::rpc::Process`]: Direct HTTP tool-calling, ACP + MCP bridge, or
//! legacy `omp --mode rpc`.

use std::{
	collections::VecDeque,
	fs,
	path::PathBuf,
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
	},
	time::Duration,
};

use parking_lot::Mutex;
use serde_json::{Value, json};
use stencil_ai::{
	AiConfig, ChatMessage, ResolvedBackend, ToolDef, ToolResult, TurnEvent,
	acp_runner::{AcpSession, PermissionPolicy},
	mcp_bridge,
};
use stencil_thread::{Builder, Qos, Wake};

use crate::rpc::{Launcher, Process, Taken};

/// Default timeout for one Carly turn.
const TURN_TIMEOUT: Duration = Duration::from_secs(300);

/// Active Carly execution backend.
pub enum CarlyProcess {
	/// Legacy `omp --mode rpc` subprocess (supports realtime voice/dictation).
	Omp(Process),
	/// Direct HTTP or ACP worker speaking the same frame protocol.
	Worker(WorkerHandle),
}

/// Opaque handle to a Direct HTTP or ACP worker thread.
pub struct WorkerHandle {
	in_tx:  flume::Sender<Value>,
	inbox:  Arc<Mutex<Inbox>>,
	cancel: Arc<AtomicBool>,
}

#[derive(Default)]
struct Inbox {
	frames: VecDeque<Value>,
	ended:  Option<String>,
}

/// Pending host tool call waiting on a response frame.
type PendingCall = Arc<Mutex<Option<(String, flume::Sender<ToolResult>)>>>;

impl CarlyProcess {
	/// Starts the appropriate backend for `ai` (falling back to `launcher`
	/// when [`ResolvedBackend::Legacy`] resolves).
	pub fn start(
		ai: AiConfig,
		launcher: Launcher,
		args: Vec<String>,
		cwd: PathBuf,
		system_prompt: String,
		state_dir: PathBuf,
		resume: bool,
		wake: Wake,
	) -> Self {
		let env = |k: &str| std::env::var(k).ok();
		let path = std::env::var_os("PATH").unwrap_or_default();
		let dirs = stencil_acp::Dirs::current();
		match ai.resolve(&env, &path, dirs.as_ref()) {
			backend @ (ResolvedBackend::OpenAiCompat { .. } | ResolvedBackend::Anthropic { .. }) => {
				Self::spawn_direct(backend, cwd, system_prompt, state_dir, resume, wake)
			},
			ResolvedBackend::Acp(agent) => {
				let Some(dirs) = dirs else {
					let inbox = Arc::new(Mutex::new(Inbox {
						frames: VecDeque::new(),
						ended:  Some(String::from("no state directory available for ACP agent")),
					}));
					let (in_tx, _) = flume::unbounded();
					wake.wake();
					return Self::Worker(WorkerHandle {
						in_tx,
						inbox,
						cancel: Arc::new(AtomicBool::new(true)),
					});
				};
				Self::spawn_acp(agent, dirs, path, ai.bridge_exe, cwd, system_prompt, state_dir, wake)
			},
			ResolvedBackend::Legacy => Self::Omp(Process::start(launcher, args, cwd, wake)),
		}
	}

	/// Sends one control/input frame to the backend.
	pub fn send(&self, frame: &Value) {
		match self {
			Self::Omp(p) => p.send(frame),
			Self::Worker(w) => {
				let _ = w.in_tx.send(frame.clone());
			},
		}
	}

	/// Drains frames emitted since the last call.
	pub fn take(&self) -> Taken {
		match self {
			Self::Omp(p) => p.take(),
			Self::Worker(w) => {
				let mut g = w.inbox.lock();
				Taken { frames: g.frames.drain(..).collect(), ended: g.ended.clone() }
			},
		}
	}

	/// Whether this backend supports realtime voice and dictation.
	#[must_use]
	pub const fn supports_voice(&self) -> bool {
		matches!(self, Self::Omp(_))
	}

	fn spawn_direct(
		backend: ResolvedBackend,
		cwd: PathBuf,
		system_prompt: String,
		state_dir: PathBuf,
		resume: bool,
		wake: Wake,
	) -> Self {
		let (in_tx, in_rx) = flume::unbounded::<Value>();
		let inbox = Arc::new(Mutex::new(Inbox::default()));
		let cancel = Arc::new(AtomicBool::new(false));
		let t_inbox = Arc::clone(&inbox);
		let t_cancel = Arc::clone(&cancel);
		let _ = Builder::new("carly-http", Qos::User).spawn(move || {
			let push = |frame: Value| {
				t_inbox.lock().frames.push_back(frame);
				wake.wake();
			};
			let history_path = state_dir.join("carly-history.json");
			let mut history: Vec<ChatMessage> = if resume {
				load_history(&history_path)
			} else {
				Vec::new()
			};
			let mut host_tools: Vec<ToolDef> = Vec::new();
			let mut msg_seq = 0u64;
			push(json!({ "type": "ready" }));

			while let Ok(frame) = in_rx.recv() {
				let kind = frame.get("type").and_then(Value::as_str).unwrap_or("");
				let id = frame.get("id").and_then(Value::as_str).unwrap_or("");
				match kind {
					"set_host_tools" => {
						if let Some(list) = frame.get("tools").and_then(Value::as_array) {
							host_tools = list.iter().map(to_tool_def).collect();
						}
						push(json!({
							"id": id,
							"type": "response",
							"command": "set_host_tools",
							"success": true,
						}));
					},
					"set_event_filter" => {},
					"get_messages" => {
						push(json!({
							"id": id,
							"type": "response",
							"command": "get_messages",
							"success": true,
							"data": { "messages": history_as_rpc(&history) },
						}));
					},
					"new_session" => {
						history.clear();
						let _ = fs::remove_file(&history_path);
						push(json!({
							"id": id,
							"type": "response",
							"command": "new_session",
							"success": true,
						}));
					},
					"live_start" | "dictation_start" => {
						push(json!({
							"id": id,
							"type": "response",
							"command": kind,
							"success": false,
							"error": "Realtime voice requires the omp backend",
						}));
					},
					"live_stop" | "dictation_stop" | "abort" => {},
					"prompt" => {
						let text = frame
							.get("message")
							.and_then(Value::as_str)
							.unwrap_or("")
							.to_owned();
						push(json!({
							"id": id,
							"type": "response",
							"command": "prompt",
							"success": true,
							"data": { "agentInvoked": true },
						}));
						t_cancel.store(false, Ordering::Relaxed);
						msg_seq += 1;
						let msg_id = format!("m{msg_seq}");
						history.push(ChatMessage::User(text));
						let mut tools = stencil_ai::tools::assistant_defs();
						tools.extend(host_tools.iter().cloned());
						let host_names: Vec<String> = host_tools.iter().map(|t| t.name.clone()).collect();
						push(json!({ "type": "agent_start" }));
						let res = stencil_ai::http::run_tool_loop(
							&backend,
							&system_prompt,
							&mut history,
							&tools,
							TURN_TIMEOUT,
							&t_cancel,
							&mut |ev| emit_carly_event(ev, &msg_id, &push),
							&mut |call_id, name, args| {
								if host_names.iter().any(|h| h == name) {
									push(json!({
										"type": "host_tool_call",
										"id": call_id,
										"toolCallId": call_id,
										"toolName": name,
										"arguments": args,
									}));
									return wait_host_result(&in_rx, call_id, &t_cancel);
								}
								stencil_ai::tools::run(&cwd, name, &args, true)
									.unwrap_or_else(|| ToolResult::err(format!("unknown tool: {name}")))
							},
						);
						save_history(&history_path, &history);
						push(json!({ "type": "agent_end", "isTerminal": true }));
						match res {
							Ok(_) => push(json!({ "id": id, "type": "prompt_result", "status": "ok" })),
							Err(stencil_ai::AiError::Cancelled) => {
								push(json!({ "id": id, "type": "prompt_result", "status": "aborted" }));
							},
							Err(e) => push(json!({
								"id": id,
								"type": "prompt_result",
								"status": "error",
								"error": { "message": e.to_string() },
							})),
						}
					},
					_ => {},
				}
			}
		});
		Self::Worker(WorkerHandle { in_tx, inbox, cancel })
	}

	fn spawn_acp(
		agent: stencil_acp::catalog::Agent,
		dirs: stencil_acp::Dirs,
		path: std::ffi::OsString,
		bridge_exe: Option<PathBuf>,
		cwd: PathBuf,
		system_prompt: String,
		_state_dir: PathBuf,
		wake: Wake,
	) -> Self {
		let (in_tx, in_rx) = flume::unbounded::<Value>();
		let inbox = Arc::new(Mutex::new(Inbox::default()));
		let cancel = Arc::new(AtomicBool::new(false));
		let t_inbox = Arc::clone(&inbox);
		let t_cancel = Arc::clone(&cancel);
		let t_wake = wake;
		let _ = Builder::new("carly-acp", Qos::User).spawn(move || {
			let push = Arc::new(move |frame: Value| {
				t_inbox.lock().frames.push_back(frame);
				t_wake.wake();
			});
			let mut host_tools: Vec<ToolDef> = Vec::new();
			let mut history: Vec<ChatMessage> = Vec::new();
			let mut session: Option<(AcpSession, mcp_bridge::Server)> = None;
			let pending: PendingCall = Arc::default();
			let (cmd_tx, cmd_rx) = flume::unbounded::<Value>();
			let router_pending = Arc::clone(&pending);
			let router_cancel = Arc::clone(&t_cancel);
			let _ = Builder::new("carly-acp-in", Qos::Utility).spawn(move || {
				while let Ok(frame) = in_rx.recv() {
					match frame.get("type").and_then(Value::as_str) {
						Some("host_tool_result") => {
							let target_id = frame.get("id").and_then(Value::as_str).unwrap_or("");
							let res = parse_tool_result(&frame);
							let mut guard = router_pending.lock();
							if let Some((expected, tx)) = guard.take() {
								if expected == target_id || target_id.is_empty() {
									let _ = tx.send(res);
								} else {
									*guard = Some((expected, tx));
								}
							}
						},
						Some("abort") => {
							router_cancel.store(true, Ordering::Relaxed);
							if let Some((_, tx)) = router_pending.lock().take() {
								let _ = tx.send(ToolResult::err("cancelled"));
							}
						},
						_ => {
							if cmd_tx.send(frame).is_err() {
								break;
							}
						},
					}
				}
			});
			let mut msg_seq = 0u64;
			let call_seq = Arc::new(std::sync::atomic::AtomicU64::new(1));
			push(json!({ "type": "ready" }));

			while let Ok(frame) = cmd_rx.recv() {
				let kind = frame.get("type").and_then(Value::as_str).unwrap_or("");
				let id = frame.get("id").and_then(Value::as_str).unwrap_or("");
				match kind {
					"set_host_tools" => {
						if let Some(list) = frame.get("tools").and_then(Value::as_array) {
							host_tools = list.iter().map(to_tool_def).collect();
						}
						session = None;
						push(json!({
							"id": id,
							"type": "response",
							"command": "set_host_tools",
							"success": true,
						}));
					},
					"get_messages" => {
						push(json!({
							"id": id,
							"type": "response",
							"command": "get_messages",
							"success": true,
							"data": { "messages": history_as_rpc(&history) },
						}));
					},
					"new_session" => {
						history.clear();
						if let Some((sess, _)) = &mut session {
							let _ = sess.new_session(TURN_TIMEOUT);
						}
						push(json!({
							"id": id,
							"type": "response",
							"command": "new_session",
							"success": true,
						}));
					},
					"live_start" | "dictation_start" => {
						push(json!({
							"id": id,
							"type": "response",
							"command": kind,
							"success": false,
							"error": "Realtime voice requires the omp backend",
						}));
					},
					"prompt" => {
						let text = frame
							.get("message")
							.and_then(Value::as_str)
							.unwrap_or("")
							.to_owned();
						push(json!({
							"id": id,
							"type": "response",
							"command": "prompt",
							"success": true,
							"data": { "agentInvoked": true },
						}));
						if session.is_none() {
							let h_push = Arc::clone(&push);
							let h_pending = Arc::clone(&pending);
							let h_cancel = Arc::clone(&t_cancel);
							let h_seq = Arc::clone(&call_seq);
							let bridge = match mcp_bridge::Server::start(
								host_tools.clone(),
								Arc::new(move |name, args| {
									let n = h_seq.fetch_add(1, Ordering::Relaxed);
									let call_id = format!("h-{n}-{name}");
									let (tx, rx) = flume::bounded(1);
									*h_pending.lock() = Some((call_id.clone(), tx));
									h_push(json!({
										"type": "host_tool_call",
										"id": call_id,
										"toolCallId": call_id,
										"toolName": name,
										"arguments": args,
									}));
									loop {
										if h_cancel.load(Ordering::Relaxed) {
											return ToolResult::err("cancelled");
										}
										match rx.recv_timeout(Duration::from_millis(100)) {
											Ok(res) => return res,
											Err(flume::RecvTimeoutError::Timeout) => {},
											Err(flume::RecvTimeoutError::Disconnected) => {
												return ToolResult::err("cancelled");
											},
										}
									}
								}),
							) {
								Ok(b) => b,
								Err(e) => {
									push(json!({
										"id": id,
										"type": "prompt_result",
										"status": "error",
										"error": { "message": e.to_string() },
									}));
									continue;
								},
							};
							match AcpSession::start(
								&agent,
								&dirs,
								&path,
								cwd.clone(),
								Some(&bridge),
								bridge_exe.as_deref(),
								PermissionPolicy::AllowAll,
								TURN_TIMEOUT,
							) {
								Ok(s) => session = Some((s, bridge)),
								Err(e) => {
									push(json!({
										"id": id,
										"type": "prompt_result",
										"status": "error",
										"error": { "message": e.to_string() },
									}));
									continue;
								},
							}
						}
						t_cancel.store(false, Ordering::Relaxed);
						msg_seq += 1;
						let msg_id = format!("m{msg_seq}");
						let prompt_text = if history.is_empty() && !system_prompt.trim().is_empty() {
							format!("{system_prompt}\n\n{text}")
						} else {
							text.clone()
						};
						history.push(ChatMessage::User(text));
						push(json!({ "type": "agent_start" }));
						let res = session.as_mut().expect("session started").0.prompt(
							&prompt_text,
							TURN_TIMEOUT,
							&t_cancel,
							&mut |ev| {
								emit_carly_event(ev, &msg_id, &|f| push(f));
							},
						);
						push(json!({ "type": "agent_end", "isTerminal": true }));
						match res {
							Ok(reply) => {
								history.push(ChatMessage::Assistant {
									text:       reply,
									tool_calls: Vec::new(),
								});
								push(json!({ "id": id, "type": "prompt_result", "status": "ok" }));
							},
							Err(stencil_ai::AiError::Cancelled) => {
								push(json!({ "id": id, "type": "prompt_result", "status": "aborted" }));
							},
							Err(e) => push(json!({
								"id": id,
								"type": "prompt_result",
								"status": "error",
								"error": { "message": e.to_string() },
							})),
						}
					},
					"abort" => t_cancel.store(true, Ordering::Relaxed),
					_ => {},
				}
			}
			if let Some((sess, _)) = session {
				sess.shutdown();
			}
		});
		Self::Worker(WorkerHandle { in_tx, inbox, cancel })
	}
}

impl Drop for CarlyProcess {
	fn drop(&mut self) {
		if let Self::Worker(w) = self {
			w.cancel.store(true, Ordering::Relaxed);
		}
	}
}

fn wait_host_result(
	in_rx: &flume::Receiver<Value>,
	call_id: &str,
	cancel: &AtomicBool,
) -> ToolResult {
	loop {
		if cancel.load(Ordering::Relaxed) {
			return ToolResult::err("cancelled");
		}
		match in_rx.recv_timeout(Duration::from_millis(100)) {
			Ok(frame) => match frame.get("type").and_then(Value::as_str) {
				Some("host_tool_result") => {
					let id = frame.get("id").and_then(Value::as_str).unwrap_or("");
					if id == call_id || id.is_empty() {
						return parse_tool_result(&frame);
					}
				},
				Some("abort") => {
					cancel.store(true, Ordering::Relaxed);
					return ToolResult::err("cancelled");
				},
				_ => {},
			},
			Err(flume::RecvTimeoutError::Timeout) => {},
			Err(flume::RecvTimeoutError::Disconnected) => return ToolResult::err("cancelled"),
		}
	}
}

fn parse_tool_result(frame: &Value) -> ToolResult {
	let is_error = frame
		.get("isError")
		.and_then(Value::as_bool)
		.unwrap_or(false);
	let text = frame
		.pointer("/result/content")
		.and_then(Value::as_array)
		.map_or_else(String::new, |items| {
			items
				.iter()
				.filter_map(|item| item.get("text").and_then(Value::as_str))
				.collect::<Vec<_>>()
				.join("\n")
		});
	ToolResult { content: text, is_error }
}

fn to_tool_def(raw: &Value) -> ToolDef {
	ToolDef {
		name:        raw
			.get("name")
			.and_then(Value::as_str)
			.unwrap_or_default()
			.to_owned(),
		description: raw
			.get("description")
			.and_then(Value::as_str)
			.unwrap_or_default()
			.to_owned(),
		parameters:  raw
			.get("parameters")
			.cloned()
			.unwrap_or_else(|| json!({ "type": "object" })),
	}
}

fn emit_carly_event(ev: TurnEvent, msg_id: &str, push: &dyn Fn(Value)) {
	match ev {
		TurnEvent::TextDelta(delta) => push(json!({
			"type": "message_update",
			"messageId": msg_id,
			"assistantMessageEvent": { "type": "text_delta", "delta": delta },
		})),
		TurnEvent::ThinkingDelta(delta) => push(json!({
			"type": "message_update",
			"messageId": msg_id,
			"assistantMessageEvent": { "type": "thinking_delta", "delta": delta },
		})),
		TurnEvent::ToolStart { id, name, args } => push(json!({
			"type": "tool_execution_start",
			"toolCallId": id,
			"toolName": name,
			"args": args,
		})),
		TurnEvent::ToolEnd { id, name, ok } => push(json!({
			"type": "tool_execution_end",
			"toolCallId": id,
			"toolName": name,
			"isError": !ok,
		})),
		TurnEvent::Model(_) | TurnEvent::Done | TurnEvent::Error(_) => {},
	}
}

fn history_as_rpc(history: &[ChatMessage]) -> Vec<Value> {
	history
		.iter()
		.filter_map(|m| match m {
			ChatMessage::User(text) => Some(json!({
				"role": "user",
				"content": [{ "type": "text", "text": text }],
			})),
			ChatMessage::Assistant { text, .. } if !text.is_empty() => Some(json!({
				"role": "assistant",
				"content": [{ "type": "text", "text": text }],
			})),
			_ => None,
		})
		.collect()
}

fn load_history(path: &std::path::Path) -> Vec<ChatMessage> {
	fs::read_to_string(path)
		.ok()
		.and_then(|raw| serde_json::from_str(&raw).ok())
		.unwrap_or_default()
}

fn save_history(path: &std::path::Path, history: &[ChatMessage]) {
	if let Some(parent) = path.parent() {
		let _ = fs::create_dir_all(parent);
	}
	if let Ok(raw) = serde_json::to_string(history) {
		let _ = fs::write(path, raw);
	}
}

#[cfg(test)]
mod tests {
	use std::{
		io::{Read as _, Write as _},
		net::TcpListener,
	};

	use super::*;

	#[test]
	fn direct_carly_handles_host_tools_history_and_new_session() {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
		let addr = listener.local_addr().expect("addr");
		let server = Builder::new("mock-carly", Qos::User)
			.spawn(move || {
				let replies = [
					json!({
						"model": "mock-carly",
						"choices": [{
							"message": {
								"role": "assistant",
								"content": null,
								"tool_calls": [{
									"id": "c1",
									"type": "function",
									"function": {
										"name": "ping_host",
										"arguments": "{}"
									}
								}]
							}
						}]
					}),
					json!({
						"model": "mock-carly",
						"choices": [{
							"message": {
								"role": "assistant",
								"content": "all done"
							}
						}]
					}),
				];
				for body in replies {
					let (mut stream, _) = listener.accept().expect("accept");
					let mut buf = [0u8; 8 * 1024];
					let _ = stream.read(&mut buf);
					let text = body.to_string();
					let resp = format!(
						"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \
						 {}\r\nConnection: close\r\n\r\n{text}",
						text.len()
					);
					let _ = stream.write_all(resp.as_bytes());
				}
			})
			.expect("spawn");

		let tmp = tempfile::tempdir().expect("tmp");
		let (wtx, wrx) = flume::unbounded();
		let ai = AiConfig {
			provider: stencil_ai::Provider::OpenAiCompat,
			base_url: format!("http://{addr}/v1"),
			model: String::from("mock-carly"),
			..AiConfig::default()
		};
		let proc = CarlyProcess::start(
			ai,
			Arc::new(|| Err(String::from("omp must not run"))),
			Vec::new(),
			tmp.path().to_path_buf(),
			String::from("system"),
			tmp.path().to_path_buf(),
			false,
			Wake::Channel(wtx),
		);
		assert!(!proc.supports_voice());
		proc.send(&json!({
			"type": "set_host_tools",
			"id": "t1",
			"tools": [{ "name": "ping_host", "description": "ping", "parameters": {"type": "object"} }]
		}));
		proc.send(&json!({ "type": "prompt", "id": "p1", "message": "hello" }));

		let mut saw_call = false;
		let mut saw_ok = false;
		for _ in 0..50 {
			let _ = wrx.recv_timeout(Duration::from_millis(200));
			for frame in proc.take().frames {
				match frame.get("type").and_then(Value::as_str) {
					Some("host_tool_call") => {
						saw_call = true;
						assert_eq!(frame.get("toolName").and_then(Value::as_str), Some("ping_host"));
						assert!(frame.get("arguments").is_some());
						let cid = frame.get("id").and_then(Value::as_str).unwrap();
						proc.send(&json!({
							"type": "host_tool_result",
							"id": cid,
							"result": { "content": [{ "type": "text", "text": "pong" }] },
							"isError": false,
						}));
					},
					Some("prompt_result")
						if frame.get("status").and_then(Value::as_str) == Some("ok") =>
					{
						saw_ok = true;
					},
					_ => {},
				}
			}
			if saw_ok {
				break;
			}
		}
		assert!(saw_call && saw_ok);

		proc.send(&json!({ "type": "get_messages", "id": "m1" }));
		let deadline = std::time::Instant::now() + Duration::from_secs(2);
		let msgs = loop {
			if let Some(found) = proc
				.take()
				.frames
				.into_iter()
				.find(|f| f.get("command").and_then(Value::as_str) == Some("get_messages"))
			{
				break found;
			}
			assert!(std::time::Instant::now() < deadline, "get_messages reply");
			let _ = wrx.recv_timeout(Duration::from_millis(50));
		};
		assert_eq!(
			msgs
				.pointer("/data/messages")
				.and_then(Value::as_array)
				.map(Vec::len),
			Some(2)
		);

		proc.send(&json!({ "type": "new_session", "id": "n1" }));
		let deadline = std::time::Instant::now() + Duration::from_secs(2);
		loop {
			if proc
				.take()
				.frames
				.into_iter()
				.any(|f| f.get("command").and_then(Value::as_str) == Some("new_session"))
			{
				break;
			}
			assert!(std::time::Instant::now() < deadline, "new_session reply");
			let _ = wrx.recv_timeout(Duration::from_millis(50));
		}
		assert!(!tmp.path().join("carly-history.json").exists());
		server.join().expect("server");
	}
}
