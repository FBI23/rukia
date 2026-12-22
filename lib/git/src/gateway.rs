//! Provider-agnostic implementation of [`crate::ai::Gateway`] backed by
//! `stencil-ai` (Direct HTTP OpenAI-compatible/Anthropic or ACP delegation),
//! with an optional caller-supplied fallback closure.

use std::{collections::HashSet, path::PathBuf, sync::Arc, time::Duration};

use parking_lot::Mutex;
use serde_json::{Value, json};
use stencil_ai::{AiConfig, ResolvedBackend};
use stencil_thread::{Builder, Qos, Wake};

use crate::ai::Gateway;

/// Returns the current [`AiConfig`] for a request.
pub type ConfigSource = Arc<dyn Fn() -> AiConfig + Send + Sync>;

/// Optional legacy fallback invoked only when [`AiConfig::resolve`] yields
/// [`ResolvedBackend::Legacy`].
pub type FallbackFn = Arc<dyn Fn(&str, &Value, Duration) -> Result<Value, String> + Send + Sync>;

/// Pending answers and cancellations shared across worker threads.
#[derive(Default)]
struct Answers {
	arrived:  Vec<(u64, Result<Value, String>)>,
	canceled: HashSet<u64>,
}

/// Asynchronous [`Gateway`] dispatching requests to Direct HTTP, ACP, or an
/// optional fallback backend.
pub struct AiGateway {
	config:   ConfigSource,
	fallback: Option<FallbackFn>,
	cwd:      PathBuf,
	answers:  Arc<Mutex<Answers>>,
	wake:     Wake,
}

impl AiGateway {
	/// Creates a gateway reading configuration from `config` on each request.
	pub fn new(
		config: ConfigSource,
		fallback: Option<FallbackFn>,
		cwd: PathBuf,
		wake: Wake,
	) -> Self {
		Self { config, fallback, cwd, answers: Arc::default(), wake }
	}
}

impl Gateway for AiGateway {
	fn post(&self, ticket: u64, path: &str, body: &Value, timeout: Duration) {
		let config = Arc::clone(&self.config);
		let fallback = self.fallback.clone();
		let cwd = self.cwd.clone();
		let answers = Arc::clone(&self.answers);
		let wake = self.wake.clone();
		let path = path.to_owned();
		let body = body.clone();
		let spawned = Builder::new("git-ai-post", Qos::User).spawn(move || {
			let cfg = (config)();
			let answer = dispatch_post(&cfg, fallback.as_deref(), &cwd, &path, &body, timeout);
			let mut guard = answers.lock();
			if !guard.canceled.remove(&ticket) {
				guard.arrived.push((ticket, answer));
			}
			drop(guard);
			wake.wake();
		});
		if let Err(err) = spawned {
			let mut guard = self.answers.lock();
			if !guard.canceled.remove(&ticket) {
				guard.arrived.push((ticket, Err(err.to_string())));
			}
			drop(guard);
			self.wake.wake();
		}
	}

	fn cancel(&self, ticket: u64) {
		let mut guard = self.answers.lock();
		let before = guard.arrived.len();
		guard.arrived.retain(|(t, _)| *t != ticket);
		if guard.arrived.len() == before {
			guard.canceled.insert(ticket);
		}
	}

	fn drain(&self) -> Vec<(u64, Result<Value, String>)> {
		std::mem::take(&mut self.answers.lock().arrived)
	}
}

/// Borrowed fallback closure passed to [`dispatch_post`].
pub type FallbackRef<'a> =
	dyn Fn(&str, &Value, Duration) -> Result<Value, String> + Send + Sync + 'a;

/// Runs one synchronous chat-completion post through `stencil-ai`, falling
/// back to `fallback` only when no HTTP or ACP backend resolves.
pub fn dispatch_post(
	cfg: &AiConfig,
	fallback: Option<&FallbackRef<'_>>,
	cwd: &std::path::Path,
	path: &str,
	body: &Value,
	timeout: Duration,
) -> Result<Value, String> {
	let env = |key: &str| std::env::var(key).ok();
	let path_env = std::env::var_os("PATH").unwrap_or_default();
	let dirs = stencil_acp::Dirs::current();
	match cfg.resolve(&env, &path_env, dirs.as_ref()) {
		Ok(backend @ (ResolvedBackend::OpenAiCompat { .. } | ResolvedBackend::Anthropic { .. })) => {
			stencil_ai::http::chat_complete(&backend, body, timeout).map_err(|e| e.to_string())
		},
		Ok(ResolvedBackend::Acp(agent)) => {
			let Some(dirs) = dirs else {
				return Err(String::from("no state directory available for ACP agent"));
			};
			let (system, user) = messages_to_prompt(body.get("messages"));
			let (name, text) = stencil_ai::acp_runner::complete_once(
				&agent, &dirs, &path_env, cwd, &system, &user, timeout,
			)
			.map_err(|e| e.to_string())?;
			Ok(json!({
				"model": name,
				"choices": [{
					"index": 0,
					"message": { "role": "assistant", "content": text },
					"finish_reason": "stop"
				}]
			}))
		},
		Ok(ResolvedBackend::Legacy) => match fallback {
			Some(run) => run(path, body, timeout),
			None => Err(stencil_ai::AiError::Unconfigured.to_string()),
		},
		Err(err) => Err(err.to_string()),
	}
}

fn messages_to_prompt(messages: Option<&Value>) -> (String, String) {
	let mut system = Vec::new();
	let mut user = Vec::new();
	if let Some(list) = messages.and_then(Value::as_array) {
		for msg in list {
			let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
			let content = msg
				.get("content")
				.and_then(Value::as_str)
				.unwrap_or_default();
			if content.is_empty() {
				continue;
			}
			if role == "system" {
				system.push(content.to_owned());
			} else {
				user.push(content.to_owned());
			}
		}
	}
	(system.join("\n\n"), user.join("\n\n"))
}

#[cfg(test)]
mod tests {
	use std::{
		io::{Read as _, Write as _},
		net::TcpListener,
	};

	use super::*;
	use crate::ai::{Ai, AiEvent, AiReply, AiTask};

	#[test]
	fn ai_gateway_composes_commit_message_over_http() {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind");
		let addr = listener.local_addr().expect("addr");
		let server = Builder::new("mock-git-ai", Qos::User)
			.spawn(move || {
				let (mut stream, _) = listener.accept().expect("accept");
				let mut buf = [0u8; 16 * 1024];
				let _ = stream.read(&mut buf);
				let body = json!({
					"model": "mock-model",
					"choices": [{
						"message": {
							"role": "assistant",
							"content": "# feat(ai): add HTTP gateway\n\n- Route completions over HTTP."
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

		let (tx, rx) = flume::unbounded();
		let url = format!("http://{addr}/v1");
		let gw = AiGateway::new(
			Arc::new(move || AiConfig {
				provider: stencil_ai::Provider::OpenAiCompat,
				base_url: url.clone(),
				model: String::from("mock-model"),
				..AiConfig::default()
			}),
			None,
			PathBuf::from("."),
			Wake::Channel(tx),
		);
		let task = AiTask::Compose { patch: String::from("diff --git a/x b/x\n+hello\n") };
		let ai = Ai::new("@commit,@smol");
		ai.post(&gw, 7, &ai.request(&task));
		rx.recv_timeout(Duration::from_secs(5)).expect("wake");
		let drained = gw.drain();
		assert_eq!(drained.len(), 1);
		assert_eq!(drained[0].0, 7);
		let event = Ai::reply(&task, drained[0].1.clone());
		assert!(matches!(
			event,
			AiEvent::Reply(AiReply::Message { summary, .. }) if summary.contains("add HTTP gateway")
		));
		server.join().expect("server");
	}
}
