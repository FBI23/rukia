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
	host_rpc::{PendingHostCalls, spawn_input_router, to_tool_def},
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
	in_tx:       flume::Sender<Value>,
	inbox:       Arc<Mutex<Inbox>>,
	turn_cancel: Arc<AtomicBool>,
	shutdown:    Arc<AtomicBool>,
}

#[derive(Default)]
struct Inbox {
	frames: VecDeque<Value>,
	ended:  Option<String>,
}

impl CarlyProcess {
	/// Starts the appropriate backend for `ai` (falling back to `launcher`
	/// only when [`ResolvedBackend::Legacy`] resolves).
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
			Ok(
				backend @ (ResolvedBackend::OpenAiCompat { .. } | ResolvedBackend::Anthropic { .. }),
			) => Self::spawn_direct(backend, cwd, system_prompt, state_dir, resume, wake),
			Ok(ResolvedBackend::Acp(agent)) => {
				let Some(dirs) = dirs else {
					return Self::failed(
						String::from("no state directory available for ACP agent"),
						wake,
					);
				};
				Self::spawn_acp(
					agent,
					dirs,
					path,
					ai.bridge_exe,
					cwd,
					system_prompt,
					state_dir,
					resume,
					wake,
				)
			},
			Ok(ResolvedBackend::Legacy) => Self::Omp(Process::start(launcher, args, cwd, wake)),
			Err(err) => Self::failed(err.to_string(), wake),
		}
	}

	fn failed(reason: String, wake: Wake) -> Self {
		let inbox = Arc::new(Mutex::new(Inbox { frames: VecDeque::new(), ended: Some(reason) }));
		let (in_tx, _) = flume::unbounded();
		wake.wake();
		Self::Worker(WorkerHandle {
			in_tx,
			inbox,
			turn_cancel: Arc::new(AtomicBool::new(true)),
			shutdown: Arc::new(AtomicBool::new(true)),
		})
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
		let turn_cancel = Arc::new(AtomicBool::new(false));
		let shutdown = Arc::new(AtomicBool::new(false));
		let pending = PendingHostCalls::default();
		let cmd_rx = spawn_input_router(
			"carly-http-in",
			in_rx,
			pending.clone(),
			Arc::clone(&turn_cancel),
			Arc::clone(&shutdown),
		);
		let t_inbox = Arc::clone(&inbox);
		let t_cancel = Arc::clone(&turn_cancel);
		let t_shutdown = Arc::clone(&shutdown);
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

			while let Ok(frame) = cmd_rx.recv() {
				if t_shutdown.load(Ordering::Relaxed) {
					break;
				}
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
						if t_shutdown.load(Ordering::Relaxed) {
							break;
						}
						t_cancel.store(false, Ordering::Relaxed);
						if t_shutdown.load(Ordering::Relaxed) {
							t_cancel.store(true, Ordering::Relaxed);
							break;
						}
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
									let rx = pending.register(call_id.to_owned());
									push(json!({
										"type": "host_tool_call",
										"id": call_id,
										"toolCallId": call_id,
										"toolName": name,
										"arguments": args,
									}));
									return pending.wait(
										call_id,
										&rx,
										&t_cancel,
										&t_shutdown,
										Duration::from_millis(50),
									);
								}
								stencil_ai::tools::run(&cwd, name, &args, true, TURN_TIMEOUT, &t_cancel)
									.unwrap_or_else(|| ToolResult::err(format!("unknown tool: {name}")))
							},
						);
						stencil_ai::http::trim_history(&mut history, stencil_ai::http::MAX_HISTORY_CHARS);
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
		Self::Worker(WorkerHandle { in_tx, inbox, turn_cancel, shutdown })
	}

	fn spawn_acp(
		agent: stencil_acp::catalog::Agent,
		dirs: stencil_acp::Dirs,
		path: std::ffi::OsString,
		bridge_exe: Option<PathBuf>,
		cwd: PathBuf,
		system_prompt: String,
		state_dir: PathBuf,
		resume: bool,
		wake: Wake,
	) -> Self {
		let (in_tx, in_rx) = flume::unbounded::<Value>();
		let inbox = Arc::new(Mutex::new(Inbox::default()));
		let turn_cancel = Arc::new(AtomicBool::new(false));
		let shutdown = Arc::new(AtomicBool::new(false));
		let pending = PendingHostCalls::default();
		let cmd_rx = spawn_input_router(
			"carly-acp-in",
			in_rx,
			pending.clone(),
			Arc::clone(&turn_cancel),
			Arc::clone(&shutdown),
		);
		let t_inbox = Arc::clone(&inbox);
		let t_cancel = Arc::clone(&turn_cancel);
		let t_shutdown = Arc::clone(&shutdown);
		let t_wake = wake;
		let _ = Builder::new("carly-acp", Qos::User).spawn(move || {
			let push = Arc::new(move |frame: Value| {
				t_inbox.lock().frames.push_back(frame);
				t_wake.wake();
			});
			let history_path = state_dir.join("carly-acp-history.json");
			let session_path = state_dir.join("carly-acp-session.txt");
			let mut host_tools: Vec<ToolDef> = Vec::new();
			let mut history: Vec<ChatMessage> = if resume {
				load_history(&history_path)
			} else {
				Vec::new()
			};
			let mut saved_session = if resume {
				fs::read_to_string(&session_path)
					.ok()
					.map(|s| s.trim().to_owned())
					.filter(|s| !s.is_empty())
			} else {
				None
			};
			let mut session: Option<(AcpSession, mcp_bridge::Server, bool)> = None;
			let mut msg_seq = 0u64;
			let call_seq = Arc::new(std::sync::atomic::AtomicU64::new(1));
			push(json!({ "type": "ready" }));

			while let Ok(frame) = cmd_rx.recv() {
				if t_shutdown.load(Ordering::Relaxed) {
					break;
				}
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
						saved_session = None;
						let _ = fs::remove_file(&history_path);
						let _ = fs::remove_file(&session_path);
						if let Some((sess, ..)) = &mut session {
							let _ = sess.new_session(TURN_TIMEOUT);
							save_session_id(&session_path, sess.session_id());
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
						if t_shutdown.load(Ordering::Relaxed) {
							break;
						}
						t_cancel.store(false, Ordering::Relaxed);
						if t_shutdown.load(Ordering::Relaxed) {
							t_cancel.store(true, Ordering::Relaxed);
							break;
						}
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
							let h_pending = pending.clone();
							let h_cancel = Arc::clone(&t_cancel);
							let h_shutdown = Arc::clone(&t_shutdown);
							let h_seq = Arc::clone(&call_seq);
							let bridge = match mcp_bridge::Server::start(
								host_tools.clone(),
								Arc::new(move |name, args| {
									let n = h_seq.fetch_add(1, Ordering::Relaxed);
									let call_id = format!("h-{n}-{name}");
									let rx = h_pending.register(call_id.clone());
									h_push(json!({
										"type": "host_tool_call",
										"id": call_id,
										"toolCallId": call_id,
										"toolName": name,
										"arguments": args,
									}));
									h_pending.wait(
										&call_id,
										&rx,
										&h_cancel,
										&h_shutdown,
										Duration::from_millis(50),
									)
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
							match AcpSession::start_or_resume(
								&agent,
								&dirs,
								&path,
								cwd.clone(),
								Some(&bridge),
								bridge_exe.as_deref(),
								PermissionPolicy::AllowAll,
								saved_session.as_deref(),
								TURN_TIMEOUT,
							) {
								Ok(s) => {
									let resumed = saved_session.as_deref() == Some(s.session_id());
									saved_session = Some(s.session_id().to_owned());
									save_session_id(&session_path, s.session_id());
									session = Some((s, bridge, resumed));
								},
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
						msg_seq += 1;
						let msg_id = format!("m{msg_seq}");
						let resumed_flag = session.as_ref().is_some_and(|(_, _, r)| *r);
						let prompt_text = if msg_seq == 1 && !resumed_flag {
							let mut parts = Vec::new();
							if !system_prompt.trim().is_empty() {
								parts.push(system_prompt.clone());
							}
							if !history.is_empty() {
								parts.push(history_recap(&history));
							}
							parts.push(text.clone());
							parts.join("\n\n")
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
								stencil_ai::http::trim_history(
									&mut history,
									stencil_ai::http::MAX_HISTORY_CHARS,
								);
								save_history(&history_path, &history);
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
					"abort" => {},
					_ => {},
				}
			}
			if let Some((sess, ..)) = session {
				sess.shutdown();
			}
		});
		Self::Worker(WorkerHandle { in_tx, inbox, turn_cancel, shutdown })
	}
}

impl Drop for CarlyProcess {
	fn drop(&mut self) {
		if let Self::Worker(w) = self {
			w.shutdown.store(true, Ordering::Relaxed);
			w.turn_cancel.store(true, Ordering::Relaxed);
		}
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

fn history_recap(history: &[ChatMessage]) -> String {
	let mut lines = vec![String::from("Earlier in this conversation:")];
	for msg in history.iter().rev().take(20).rev() {
		match msg {
			ChatMessage::User(text) => lines.push(format!("User: {text}")),
			ChatMessage::Assistant { text, .. } if !text.is_empty() => {
				lines.push(format!("Assistant: {text}"));
			},
			_ => {},
		}
	}
	lines.join("\n")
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

fn save_session_id(path: &std::path::Path, session_id: &str) {
	if let Some(parent) = path.parent() {
		let _ = fs::create_dir_all(parent);
	}
	let _ = fs::write(path, session_id);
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
		let mut saw_mid_messages = false;
		let mut saw_ok = false;
		for _ in 0..80 {
			let _ = wrx.recv_timeout(Duration::from_millis(100));
			for frame in proc.take().frames {
				match frame.get("type").and_then(Value::as_str) {
					Some("host_tool_call") => {
						saw_call = true;
						assert_eq!(frame.get("toolName").and_then(Value::as_str), Some("ping_host"));
						assert!(frame.get("arguments").is_some());
						// Querying history during a pending host tool call must not
						// be dropped.
						proc.send(&json!({ "type": "get_messages", "id": "m-mid" }));
						let cid = frame.get("id").and_then(Value::as_str).unwrap();
						proc.send(&json!({
							"type": "host_tool_result",
							"id": cid,
							"result": { "content": [{ "type": "text", "text": "pong" }] },
							"isError": false,
						}));
					},
					Some("response") if frame.get("id").and_then(Value::as_str) == Some("m-mid") => {
						saw_mid_messages = true;
					},
					Some("prompt_result")
						if frame.get("status").and_then(Value::as_str) == Some("ok") =>
					{
						saw_ok = true;
					},
					_ => {},
				}
			}
			if saw_ok && saw_mid_messages {
				break;
			}
		}
		assert!(saw_call && saw_ok && saw_mid_messages);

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

	#[cfg(unix)]
	#[test]
	fn abort_cancels_running_http_bash_tool_turn() {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
		let addr = listener.local_addr().expect("addr");
		let server = Builder::new("mock-carly-abort", Qos::User)
			.spawn(move || {
				let (mut stream, _) = listener.accept().expect("accept");
				let mut buf = [0u8; 8 * 1024];
				let _ = stream.read(&mut buf);
				let body = json!({
					"model": "mock-carly",
					"choices": [{
						"message": {
							"role": "assistant",
							"tool_calls": [{
								"id": "b1",
								"type": "function",
								"function": { "name": "bash", "arguments": "{\"command\":\"sleep 10\"}" }
							}]
						}
					}]
				})
				.to_string();
				let resp = format!(
					"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \
					 {}\r\nConnection: close\r\n\r\n{body}",
					body.len()
				);
				let _ = stream.write_all(resp.as_bytes());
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
		proc.send(&json!({ "type": "prompt", "id": "p1", "message": "sleep" }));
		let mut sent_abort = false;
		let mut aborted = false;
		let start = std::time::Instant::now();
		while start.elapsed() < Duration::from_secs(3) {
			let _ = wrx.recv_timeout(Duration::from_millis(50));
			for frame in proc.take().frames {
				if frame.get("type").and_then(Value::as_str) == Some("tool_execution_start")
					&& !sent_abort
				{
					proc.send(&json!({ "type": "abort" }));
					sent_abort = true;
				} else if frame.get("type").and_then(Value::as_str) == Some("prompt_result")
					&& frame.get("status").and_then(Value::as_str) == Some("aborted")
				{
					aborted = true;
				}
			}
			if aborted {
				break;
			}
		}
		assert!(sent_abort && aborted, "expected prompt turn to abort promptly");
		server.join().expect("server");
	}
}
