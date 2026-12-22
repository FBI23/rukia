//! Pluggable backend for `tern ask`: Direct HTTP tool-calling, ACP agent
//! delegation over the loopback MCP bridge, or legacy `omp --mode rpc`.

use std::{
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
use stencil_thread::{Builder, Qos};

use crate::{
	docs, drive,
	omp::{Omp, Said},
};

/// Default request timeout for one `?` Ask turn.
const TIMEOUT: Duration = Duration::from_secs(120);

/// Pending host tool call waiting on a response frame.
type PendingCall = Arc<Mutex<Option<(String, flume::Sender<ToolResult>)>>>;

/// Active backend driving an Ask exchange.
pub(crate) enum Backend {
	/// Legacy `omp --mode rpc` subprocess.
	Omp(Omp),
	/// Direct HTTP or ACP worker speaking the same [`Said::Frame`] contract.
	Worker { said: flume::Receiver<Said>, input: flume::Sender<Value>, cancel: Arc<AtomicBool> },
}

impl Backend {
	/// Starts the best backend for `ai` (falling back to `omp` when
	/// [`ResolvedBackend::Legacy`] resolves).
	pub(crate) fn start(
		ai: AiConfig,
		system: String,
		cwd: PathBuf,
		omp_start: impl FnOnce() -> Result<Omp, String>,
		wake: impl Fn() + Send + Sync + 'static,
	) -> Result<Self, String> {
		let env = |k: &str| std::env::var(k).ok();
		let path = std::env::var_os("PATH").unwrap_or_default();
		let dirs = stencil_acp::Dirs::current();
		match ai.resolve(&env, &path, dirs.as_ref()) {
			backend @ (ResolvedBackend::OpenAiCompat { .. } | ResolvedBackend::Anthropic { .. }) => {
				Ok(Self::spawn_direct(backend, system, cwd, wake))
			},
			ResolvedBackend::Acp(agent) => {
				let Some(dirs) = dirs else {
					return Err(String::from("no state directory available for ACP agent"));
				};
				Ok(Self::spawn_acp(agent, dirs, path, ai.bridge_exe, system, cwd, wake))
			},
			ResolvedBackend::Legacy => omp_start().map(Self::Omp),
		}
	}

	/// Sends a control/input frame (`prompt`, `host_tool_result`).
	pub(crate) fn send(&mut self, frame: &Value) {
		match self {
			Self::Omp(omp) => omp.send(frame),
			Self::Worker { input, .. } => {
				let _ = input.send(frame.clone());
			},
		}
	}

	/// Receiver of [`Said`] events.
	pub(crate) const fn said(&self) -> &flume::Receiver<Said> {
		match self {
			Self::Omp(omp) => omp.said(),
			Self::Worker { said, .. } => said,
		}
	}

	fn spawn_direct(
		backend: ResolvedBackend,
		system: String,
		cwd: PathBuf,
		wake: impl Fn() + Send + Sync + 'static,
	) -> Self {
		let (said_tx, said_rx) = flume::unbounded();
		let (in_tx, in_rx) = flume::unbounded::<Value>();
		let cancel = Arc::new(AtomicBool::new(false));
		let thread_cancel = Arc::clone(&cancel);
		let _ = Builder::new("ask-http", Qos::User).spawn(move || {
			let emit = |frame: Value| {
				let _ = said_tx.send(Said::Frame(frame));
				wake();
			};
			let prompt = wait_prompt(&in_rx);
			let Some(prompt) = prompt else {
				return;
			};
			let mut tools = stencil_ai::tools::read_only_defs();
			tools.push(to_tool_def(&docs::definition()));
			tools.push(to_tool_def(&drive::definition()));
			let mut history = vec![ChatMessage::User(prompt)];
			let mut call_seq = 0u64;
			let res = stencil_ai::http::run_tool_loop(
				&backend,
				&system,
				&mut history,
				&tools,
				TIMEOUT,
				&thread_cancel,
				&mut |ev| emit_turn_event(ev, &emit),
				&mut |id, name, args| {
					if let Some(res) = stencil_ai::tools::run(&cwd, name, &args, false) {
						return res;
					}
					if name == docs::NAME {
						return match docs::answer(&args) {
							Ok(text) => ToolResult::ok(text),
							Err(e) => ToolResult::err(e),
						};
					}
					if name == drive::NAME {
						call_seq += 1;
						let call_id = if id.is_empty() {
							format!("drive-{call_seq}")
						} else {
							id.to_owned()
						};
						emit(json!({
							"type": "host_tool_call",
							"id": call_id,
							"toolName": drive::NAME,
							"arguments": args,
						}));
						return wait_tool_result(&in_rx, &call_id, &thread_cancel);
					}
					ToolResult::err(format!("unknown tool: {name}"))
				},
			);
			match res {
				Ok(text) => {
					emit(json!({
						"type": "prompt_result",
						"id": "ask",
						"status": "ok",
						"text": text,
					}));
				},
				Err(e) => {
					let _ = said_tx.send(Said::Ended(e.to_string()));
					wake();
				},
			}
		});
		Self::Worker { said: said_rx, input: in_tx, cancel }
	}

	fn spawn_acp(
		agent: stencil_acp::catalog::Agent,
		dirs: stencil_acp::Dirs,
		path: std::ffi::OsString,
		bridge_exe: Option<PathBuf>,
		system: String,
		cwd: PathBuf,
		wake: impl Fn() + Send + Sync + 'static,
	) -> Self {
		let (said_tx, said_rx) = flume::unbounded();
		let (in_tx, in_rx) = flume::unbounded::<Value>();
		let cancel = Arc::new(AtomicBool::new(false));
		let thread_cancel = Arc::clone(&cancel);
		let wake = Arc::new(wake);
		let _ = Builder::new("ask-acp", Qos::User).spawn(move || {
			let emit_tx = said_tx.clone();
			let emit_wake = Arc::clone(&wake);
			let emit = Arc::new(move |frame: Value| {
				let _ = emit_tx.send(Said::Frame(frame));
				emit_wake();
			});
			let Some(prompt) = wait_prompt(&in_rx) else {
				return;
			};
			let pending: PendingCall = Arc::default();
			let router_pending = Arc::clone(&pending);
			let router_rx = in_rx.clone();
			let router_cancel = Arc::clone(&thread_cancel);
			let _ = Builder::new("ask-acp-in", Qos::Utility).spawn(move || {
				while let Ok(frame) = router_rx.recv() {
					if router_cancel.load(Ordering::Relaxed) {
						break;
					}
					if frame.get("type").and_then(Value::as_str) == Some("host_tool_result") {
						let target_id = frame.get("id").and_then(Value::as_str).unwrap_or("");
						let res = parse_tool_result(&frame);
						if let Some((id, tx)) = router_pending.lock().take()
							&& (id == target_id || target_id.is_empty())
						{
							let _ = tx.send(res);
						}
					}
				}
			});
			let bridge_tools =
				vec![to_tool_def(&docs::definition()), to_tool_def(&drive::definition())];
			let handler_emit = Arc::clone(&emit);
			let handler_pending = Arc::clone(&pending);
			let handler_cancel = Arc::clone(&thread_cancel);
			let seq = Arc::new(std::sync::atomic::AtomicU64::new(1));
			let bridge = mcp_bridge::Server::start(
				bridge_tools,
				Arc::new(move |name, args| {
					if name == docs::NAME {
						return match docs::answer(&args) {
							Ok(text) => ToolResult::ok(text),
							Err(e) => ToolResult::err(e),
						};
					}
					if name == drive::NAME {
						let id = format!("drive-{}", seq.fetch_add(1, Ordering::Relaxed));
						let (tx, rx) = flume::bounded(1);
						*handler_pending.lock() = Some((id.clone(), tx));
						handler_emit(json!({
							"type": "host_tool_call",
							"id": id,
							"toolName": drive::NAME,
							"arguments": args,
						}));
						loop {
							if handler_cancel.load(Ordering::Relaxed) {
								return ToolResult::err("cancelled");
							}
							match rx.recv_timeout(Duration::from_millis(200)) {
								Ok(res) => return res,
								Err(flume::RecvTimeoutError::Timeout) => {},
								Err(flume::RecvTimeoutError::Disconnected) => {
									return ToolResult::err("cancelled");
								},
							}
						}
					}
					ToolResult::err(format!("unknown tool: {name}"))
				}),
			);
			let bridge = match bridge {
				Ok(b) => b,
				Err(e) => {
					let _ = said_tx.send(Said::Ended(e.to_string()));
					wake();
					return;
				},
			};
			let mut session = match AcpSession::start(
				&agent,
				&dirs,
				&path,
				cwd,
				Some(&bridge),
				bridge_exe.as_deref(),
				PermissionPolicy::BridgeOnly,
				TIMEOUT,
			) {
				Ok(s) => s,
				Err(e) => {
					let _ = said_tx.send(Said::Ended(e.to_string()));
					wake();
					return;
				},
			};
			let full_prompt = if system.trim().is_empty() {
				prompt
			} else {
				format!("{system}\n\nUser question:\n{prompt}")
			};
			let res = session.prompt(&full_prompt, TIMEOUT, &thread_cancel, &mut |ev| {
				emit_turn_event(ev, &|frame| emit(frame));
			});
			session.shutdown();
			match res {
				Ok(text) => emit(json!({
					"type": "prompt_result",
					"id": "ask",
					"status": "ok",
					"text": text,
				})),
				Err(e) => {
					let _ = said_tx.send(Said::Ended(e.to_string()));
					wake();
				},
			}
		});
		Self::Worker { said: said_rx, input: in_tx, cancel }
	}
}

impl Drop for Backend {
	fn drop(&mut self) {
		if let Self::Worker { cancel, .. } = self {
			cancel.store(true, Ordering::Relaxed);
		}
	}
}

fn wait_prompt(rx: &flume::Receiver<Value>) -> Option<String> {
	while let Ok(frame) = rx.recv() {
		if frame.get("type").and_then(Value::as_str) == Some("prompt") {
			return frame
				.get("message")
				.and_then(Value::as_str)
				.map(str::to_owned);
		}
	}
	None
}

fn wait_tool_result(rx: &flume::Receiver<Value>, call_id: &str, cancel: &AtomicBool) -> ToolResult {
	loop {
		if cancel.load(Ordering::Relaxed) {
			return ToolResult::err("cancelled");
		}
		match rx.recv_timeout(Duration::from_millis(200)) {
			Ok(frame) if frame.get("type").and_then(Value::as_str) == Some("host_tool_result") => {
				let id = frame.get("id").and_then(Value::as_str).unwrap_or("");
				if id == call_id || id.is_empty() {
					return parse_tool_result(&frame);
				}
			},
			Ok(_) => {},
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

fn emit_turn_event(ev: TurnEvent, emit: &dyn Fn(Value)) {
	match ev {
		TurnEvent::Model(model) => {
			emit(json!({
				"type": "message_start",
				"message": { "role": "assistant", "model": model },
			}));
		},
		TurnEvent::ThinkingDelta(delta) => {
			emit(json!({
				"type": "message_update",
				"assistantMessageEvent": { "type": "thinking_delta", "delta": delta },
			}));
		},
		TurnEvent::TextDelta(delta) => {
			emit(json!({
				"type": "message_update",
				"assistantMessageEvent": { "type": "text_delta", "delta": delta },
			}));
		},
		TurnEvent::ToolStart { id, name, args } => {
			emit(json!({
				"type": "tool_execution_start",
				"toolCallId": id,
				"toolName": name,
				"args": args,
			}));
		},
		TurnEvent::ToolEnd { id, name, ok } => {
			emit(json!({
				"type": "tool_execution_end",
				"toolCallId": id,
				"toolName": name,
				"isError": !ok,
			}));
		},
		TurnEvent::Done | TurnEvent::Error(_) => {},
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
	fn direct_backend_drives_propose_and_user_revision() {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
		let addr = listener.local_addr().expect("addr");
		let server = Builder::new("mock-ask", Qos::User)
			.spawn(move || {
				let replies = [
					json!({
						"model": "mock-ask",
						"choices": [{
							"message": {
								"role": "assistant",
								"content": null,
								"tool_calls": [{
									"id": "d1",
									"type": "function",
									"function": {
										"name": "drive",
										"arguments": "{\"action\":\"propose\",\"command\":\"ls\",\"text\":\"list files\"}"
									}
								}]
							}
						}]
					}),
					json!({
						"model": "mock-ask",
						"choices": [{
							"message": {
								"role": "assistant",
								"content": "proposed"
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

		let ai = AiConfig {
			provider: stencil_ai::Provider::OpenAiCompat,
			base_url: format!("http://{addr}/v1"),
			model: String::from("mock-ask"),
			..AiConfig::default()
		};
		let mut backend = Backend::start(
			ai,
			String::from("sys"),
			PathBuf::from("."),
			|| Err(String::from("omp must not be called")),
			|| {},
		)
		.expect("start direct");
		backend.send(&json!({ "type": "prompt", "id": "ask", "message": "list files" }));
		let mut saw_drive = false;
		let mut saw_done = false;
		while let Ok(said) = backend.said().recv_timeout(Duration::from_secs(5)) {
			if let Said::Frame(frame) = said {
				if frame.get("type").and_then(Value::as_str) == Some("host_tool_call") {
					saw_drive = true;
					assert_eq!(frame.get("toolName").and_then(Value::as_str), Some("drive"));
					assert_eq!(frame.pointer("/arguments/command").and_then(Value::as_str), Some("ls"));
					let id = frame.get("id").and_then(Value::as_str).unwrap();
					backend.send(&json!({
						"type": "host_tool_result",
						"id": id,
						"result": { "content": [{ "type": "text", "text": "accepted" }] },
						"isError": false,
					}));
				} else if frame.get("type").and_then(Value::as_str) == Some("prompt_result") {
					saw_done = true;
					break;
				}
			} else {
				break;
			}
		}
		assert!(saw_drive && saw_done);
		server.join().expect("server");
	}
}
