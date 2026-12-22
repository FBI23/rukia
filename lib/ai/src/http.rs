//! Direct HTTP backends for OpenAI-compatible and Anthropic Messages APIs.

use std::{
	sync::atomic::{AtomicBool, Ordering},
	time::Duration,
};

use serde_json::{Value, json};
use ureq::tls::{RootCerts, TlsConfig, TlsProvider};

use crate::{
	AiError, ChatMessage, ToolCall, ToolDef, ToolResult, TurnEvent,
	config::{ResolvedBackend, normalize_model},
};

/// Maximum tool-calling iterations per user turn.
const MAX_ROUNDS: usize = 32;
/// Anthropic API version header value.
const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Default max output tokens for Anthropic requests.
const ANTHROPIC_MAX_TOKENS: u32 = 8192;
/// Approximate character budget for persisted multi-turn history sent to APIs.
pub const MAX_HISTORY_CHARS: usize = 240_000;

/// Trims oldest complete turn groups from `history` until the estimated size
/// fits within `max_chars`, keeping every assistant tool-call message paired
/// with its following tool results and preferring to start on a user turn.
pub fn trim_history(history: &mut Vec<ChatMessage>, max_chars: usize) {
	let msg_len = |msg: &ChatMessage| -> usize {
		match msg {
			ChatMessage::User(t) => t.len(),
			ChatMessage::Assistant { text, tool_calls } => {
				text.len()
					+ tool_calls
						.iter()
						.map(|c| c.name.len() + c.args.to_string().len() + 16)
						.sum::<usize>()
			},
			ChatMessage::Tool { content, name, .. } => content.len() + name.len() + 16,
		}
	};
	let mut total: usize = history.iter().map(msg_len).sum();
	while total > max_chars && history.len() > 1 {
		let mut drop_end = 1usize;
		if matches!(history[0], ChatMessage::Assistant { .. }) {
			while drop_end < history.len() && matches!(history[drop_end], ChatMessage::Tool { .. }) {
				drop_end += 1;
			}
		} else {
			// Prefer dropping up to the next User turn so the conversation stays
			// valid.
			while drop_end < history.len() && !matches!(history[drop_end], ChatMessage::User(_)) {
				drop_end += 1;
			}
		}
		if drop_end >= history.len() {
			break;
		}
		let removed: usize = history.drain(..drop_end).map(|m| msg_len(&m)).sum();
		total = total.saturating_sub(removed);
	}
	if let Some(first_user) = history
		.iter()
		.position(|m| matches!(m, ChatMessage::User(_)))
		&& first_user > 0
	{
		history.drain(..first_user);
	}
}

/// Builds a `ureq::Agent` using the managed resolver thread pool.
#[must_use]
pub fn agent(timeout: Duration) -> ureq::Agent {
	let tls = TlsConfig::builder()
		.provider(TlsProvider::Rustls)
		.root_certs(RootCerts::PlatformVerifier)
		.build();
	let config = ureq::Agent::config_builder()
		.tls_config(tls)
		.timeout_global(Some(timeout))
		.timeout_connect(Some(Duration::from_secs(5)))
		.http_status_as_error(false)
		.build();
	stencil_thread::ureq::agent(config)
}

/// Executes a single non-streaming chat completion request in `OpenAI`
/// `/v1/chat/completions` JSON format against an HTTP [`ResolvedBackend`].
///
/// Anthropic replies are converted back to `OpenAI` chat completion shape so
/// existing callers parsing `/choices/0/message/content` work uniformly.
pub fn chat_complete(
	backend: &ResolvedBackend,
	body: &Value,
	timeout: Duration,
) -> Result<Value, AiError> {
	match backend {
		ResolvedBackend::OpenAiCompat { url, model, api_key } => {
			let mut req_body = body.clone();
			let chosen = req_body
				.get("model")
				.and_then(Value::as_str)
				.map_or_else(|| model.clone(), |m| normalize_model(m, model));
			req_body["model"] = Value::String(chosen);
			req_body["stream"] = Value::Bool(false);
			let reply = post_json(url, api_key.as_deref(), None, &req_body, timeout)?;
			if reply
				.pointer("/choices/0/finish_reason")
				.and_then(Value::as_str)
				== Some("length")
			{
				return Err(AiError::Protocol(String::from("response truncated at token limit")));
			}
			Ok(reply)
		},
		ResolvedBackend::Anthropic { url, model, api_key } => {
			let requested = body.get("model").and_then(Value::as_str).unwrap_or("");
			let chosen = normalize_model(requested, model);
			let (system, messages) = split_openai_messages(body.get("messages"));
			let mut req_body = json!({
				"model": chosen,
				"max_tokens": ANTHROPIC_MAX_TOKENS,
				"messages": messages,
			});
			if !system.is_empty() {
				req_body["system"] = Value::String(system);
			}
			let reply = post_json(url, None, Some(api_key.as_str()), &req_body, timeout)?;
			if reply.get("stop_reason").and_then(Value::as_str) == Some("max_tokens") {
				return Err(AiError::Protocol(String::from("response truncated at token limit")));
			}
			let text =
				reply
					.get("content")
					.and_then(Value::as_array)
					.map_or_else(String::new, |blocks| {
						blocks
							.iter()
							.filter(|b| b.get("type").and_then(Value::as_str) == Some("text"))
							.filter_map(|b| b.get("text").and_then(Value::as_str))
							.collect::<Vec<_>>()
							.join("")
					});
			let answered_model = reply
				.get("model")
				.and_then(Value::as_str)
				.unwrap_or(&chosen);
			Ok(json!({
				"model": answered_model,
				"choices": [{
					"index": 0,
					"message": { "role": "assistant", "content": text },
					"finish_reason": "stop"
				}]
			}))
		},
		ResolvedBackend::Acp(_) | ResolvedBackend::Legacy => Err(AiError::Unconfigured),
	}
}

/// Runs a multi-round tool-calling turn over OpenAI-compatible or Anthropic
/// HTTP.
///
/// Updates `history` in place with assistant messages and tool results, emits
/// [`TurnEvent`]s through `on_event`, and returns the final assistant text.
pub fn run_tool_loop(
	backend: &ResolvedBackend,
	system: &str,
	history: &mut Vec<ChatMessage>,
	tools: &[ToolDef],
	timeout: Duration,
	cancel: &AtomicBool,
	on_event: &mut dyn FnMut(TurnEvent),
	on_tool: &mut dyn FnMut(&str, &str, Value) -> ToolResult,
) -> Result<String, AiError> {
	let mut final_text = String::new();
	for _ in 0..MAX_ROUNDS {
		if cancel.load(Ordering::Relaxed) {
			return Err(AiError::Cancelled);
		}
		trim_history(history, MAX_HISTORY_CHARS);
		let (answered_model, text, thinking, tool_calls) = match backend {
			ResolvedBackend::OpenAiCompat { url, model, api_key } => {
				let body = build_openai_tool_body(model, system, history, tools);
				let reply = post_json(url, api_key.as_deref(), None, &body, timeout)?;
				parse_openai_tool_reply(&reply, model)?
			},
			ResolvedBackend::Anthropic { url, model, api_key } => {
				let body = build_anthropic_tool_body(model, system, history, tools);
				let reply = post_json(url, None, Some(api_key.as_str()), &body, timeout)?;
				parse_anthropic_tool_reply(&reply, model)?
			},
			ResolvedBackend::Acp(_) | ResolvedBackend::Legacy => return Err(AiError::Unconfigured),
		};
		on_event(TurnEvent::Model(answered_model));
		if !thinking.is_empty() {
			on_event(TurnEvent::ThinkingDelta(thinking));
		}
		if !text.is_empty() {
			on_event(TurnEvent::TextDelta(text.clone()));
			final_text.clone_from(&text);
		}
		history.push(ChatMessage::Assistant { text, tool_calls: tool_calls.clone() });
		if tool_calls.is_empty() {
			on_event(TurnEvent::Done);
			return Ok(final_text);
		}
		let mut pending = tool_calls.into_iter();
		while let Some(call) = pending.next() {
			if cancel.load(Ordering::Relaxed) {
				// APIs reject assistant tool_calls without matching tool results.
				history.push(ChatMessage::Tool {
					id:       call.id,
					name:     call.name,
					content:  String::from("cancelled"),
					is_error: true,
				});
				for rest in pending {
					history.push(ChatMessage::Tool {
						id:       rest.id,
						name:     rest.name,
						content:  String::from("cancelled"),
						is_error: true,
					});
				}
				return Err(AiError::Cancelled);
			}
			on_event(TurnEvent::ToolStart {
				id:   call.id.clone(),
				name: call.name.clone(),
				args: call.args.clone(),
			});
			let result = on_tool(&call.id, &call.name, call.args);
			on_event(TurnEvent::ToolEnd {
				id:   call.id.clone(),
				name: call.name.clone(),
				ok:   !result.is_error,
			});
			history.push(ChatMessage::Tool {
				id:       call.id,
				name:     call.name,
				content:  result.content,
				is_error: result.is_error,
			});
		}
	}
	Err(AiError::Protocol(String::from("tool loop exceeded maximum rounds")))
}

fn post_json(
	url: &str,
	bearer: Option<&str>,
	anthropic_key: Option<&str>,
	body: &Value,
	timeout: Duration,
) -> Result<Value, AiError> {
	let client = agent(timeout);
	let mut req = client
		.post(url)
		.header("Content-Type", stencil_filetype::mime::APPLICATION_JSON);
	if let Some(key) = bearer {
		req = req.header("Authorization", &format!("Bearer {key}"));
	}
	if let Some(key) = anthropic_key {
		req = req
			.header("x-api-key", key)
			.header("anthropic-version", ANTHROPIC_VERSION);
	}
	let mut resp = req.send(body.to_string()).map_err(|e| {
		let msg = e.to_string();
		if msg.to_ascii_lowercase().contains("timeout") {
			AiError::Timeout
		} else {
			AiError::Transport(msg)
		}
	})?;
	let status = resp.status().as_u16();
	let text = resp
		.body_mut()
		.read_to_string()
		.map_err(|e| AiError::Transport(e.to_string()))?;
	if !(200..300).contains(&status) {
		return Err(AiError::HttpStatus { status, message: text });
	}
	serde_json::from_str(&text).map_err(|e| AiError::Protocol(format!("invalid JSON reply: {e}")))
}

fn split_openai_messages(messages: Option<&Value>) -> (String, Vec<Value>) {
	let mut system_parts = Vec::new();
	let mut out = Vec::new();
	if let Some(list) = messages.and_then(Value::as_array) {
		for msg in list {
			let role = msg.get("role").and_then(Value::as_str).unwrap_or("user");
			let content = msg
				.get("content")
				.and_then(Value::as_str)
				.unwrap_or_default();
			if role == "system" {
				if !content.is_empty() {
					system_parts.push(content.to_owned());
				}
			} else {
				let mapped_role = if role == "assistant" {
					"assistant"
				} else {
					"user"
				};
				out.push(json!({ "role": mapped_role, "content": content }));
			}
		}
	}
	(system_parts.join("\n\n"), out)
}

fn build_openai_tool_body(
	model: &str,
	system: &str,
	history: &[ChatMessage],
	tools: &[ToolDef],
) -> Value {
	let mut messages = Vec::with_capacity(history.len() + 1);
	if !system.trim().is_empty() {
		messages.push(json!({ "role": "system", "content": system }));
	}
	for msg in history {
		match msg {
			ChatMessage::User(text) => messages.push(json!({ "role": "user", "content": text })),
			ChatMessage::Assistant { text, tool_calls } if tool_calls.is_empty() => {
				messages.push(json!({ "role": "assistant", "content": text }));
			},
			ChatMessage::Assistant { text, tool_calls } => {
				let calls: Vec<Value> = tool_calls
					.iter()
					.map(|call| {
						json!({
							"id": call.id,
							"type": "function",
							"function": {
								"name": call.name,
								"arguments": call.args.to_string(),
							}
						})
					})
					.collect();
				let content = if text.is_empty() {
					Value::Null
				} else {
					Value::String(text.clone())
				};
				messages.push(json!({
					"role": "assistant",
					"content": content,
					"tool_calls": calls,
				}));
			},
			ChatMessage::Tool { id, content, .. } => {
				messages.push(json!({
					"role": "tool",
					"tool_call_id": id,
					"content": content,
				}));
			},
		}
	}
	let mut body = json!({
		"model": model,
		"stream": false,
		"messages": messages,
	});
	if !tools.is_empty() {
		let defs: Vec<Value> = tools
			.iter()
			.map(|tool| {
				json!({
					"type": "function",
					"function": {
						"name": tool.name,
						"description": tool.description,
						"parameters": tool.parameters,
					}
				})
			})
			.collect();
		body["tools"] = Value::Array(defs);
	}
	body
}

fn build_anthropic_tool_body(
	model: &str,
	system: &str,
	history: &[ChatMessage],
	tools: &[ToolDef],
) -> Value {
	let mut messages: Vec<Value> = Vec::new();
	let mut pending_results: Vec<Value> = Vec::new();
	let flush_results = |messages: &mut Vec<Value>, results: &mut Vec<Value>| {
		if !results.is_empty() {
			messages.push(json!({ "role": "user", "content": std::mem::take(results) }));
		}
	};
	for msg in history {
		match msg {
			ChatMessage::User(text) => {
				flush_results(&mut messages, &mut pending_results);
				messages.push(json!({ "role": "user", "content": text }));
			},
			ChatMessage::Assistant { text, tool_calls } => {
				flush_results(&mut messages, &mut pending_results);
				let mut blocks = Vec::new();
				if !text.is_empty() {
					blocks.push(json!({ "type": "text", "text": text }));
				}
				for call in tool_calls {
					blocks.push(json!({
						"type": "tool_use",
						"id": call.id,
						"name": call.name,
						"input": call.args,
					}));
				}
				messages.push(json!({ "role": "assistant", "content": blocks }));
			},
			ChatMessage::Tool { id, content, is_error, .. } => {
				pending_results.push(json!({
					"type": "tool_result",
					"tool_use_id": id,
					"content": content,
					"is_error": is_error,
				}));
			},
		}
	}
	flush_results(&mut messages, &mut pending_results);
	let mut body = json!({
		"model": model,
		"max_tokens": ANTHROPIC_MAX_TOKENS,
		"messages": messages,
	});
	if !system.trim().is_empty() {
		body["system"] = Value::String(system.to_owned());
	}
	if !tools.is_empty() {
		let defs: Vec<Value> = tools
			.iter()
			.map(|tool| {
				json!({
					"name": tool.name,
					"description": tool.description,
					"input_schema": tool.parameters,
				})
			})
			.collect();
		body["tools"] = Value::Array(defs);
	}
	body
}

fn parse_openai_tool_reply(
	reply: &Value,
	fallback_model: &str,
) -> Result<(String, String, String, Vec<ToolCall>), AiError> {
	let model = reply
		.get("model")
		.and_then(Value::as_str)
		.unwrap_or(fallback_model)
		.to_owned();
	if reply
		.pointer("/choices/0/finish_reason")
		.and_then(Value::as_str)
		== Some("length")
	{
		return Err(AiError::Protocol(String::from("response truncated at token limit")));
	}
	let message = reply
		.pointer("/choices/0/message")
		.ok_or_else(|| AiError::Protocol(String::from("missing choices[0].message")))?;
	let text = message
		.get("content")
		.and_then(Value::as_str)
		.unwrap_or_default()
		.to_owned();
	let thinking = message
		.get("reasoning_content")
		.and_then(Value::as_str)
		.unwrap_or_default()
		.to_owned();
	let mut tool_calls = Vec::new();
	if let Some(calls) = message.get("tool_calls").and_then(Value::as_array) {
		for (i, call) in calls.iter().enumerate() {
			let id = call
				.get("id")
				.and_then(Value::as_str)
				.map_or_else(|| format!("call_{i}"), str::to_owned);
			let name = call
				.pointer("/function/name")
				.and_then(Value::as_str)
				.unwrap_or_default()
				.to_owned();
			let args = match call.pointer("/function/arguments") {
				Some(Value::String(s)) if s.trim().is_empty() => json!({}),
				Some(Value::String(s)) => serde_json::from_str(s).map_err(|e| {
					AiError::Protocol(format!("invalid JSON arguments for tool `{name}`: {e}"))
				})?,
				Some(v) => v.clone(),
				None => json!({}),
			};
			if !name.is_empty() {
				tool_calls.push(ToolCall { id, name, args });
			}
		}
	}
	Ok((model, text, thinking, tool_calls))
}

fn parse_anthropic_tool_reply(
	reply: &Value,
	fallback_model: &str,
) -> Result<(String, String, String, Vec<ToolCall>), AiError> {
	let model = reply
		.get("model")
		.and_then(Value::as_str)
		.unwrap_or(fallback_model)
		.to_owned();
	if reply.get("stop_reason").and_then(Value::as_str) == Some("max_tokens") {
		return Err(AiError::Protocol(String::from("response truncated at token limit")));
	}
	let blocks = reply
		.get("content")
		.and_then(Value::as_array)
		.ok_or_else(|| AiError::Protocol(String::from("missing content array")))?;
	let mut texts = Vec::new();
	let mut thoughts = Vec::new();
	let mut tool_calls = Vec::new();
	for (i, block) in blocks.iter().enumerate() {
		match block.get("type").and_then(Value::as_str) {
			Some("text") => {
				if let Some(t) = block.get("text").and_then(Value::as_str) {
					texts.push(t);
				}
			},
			Some("thinking") => {
				if let Some(t) = block.get("thinking").and_then(Value::as_str) {
					thoughts.push(t);
				}
			},
			Some("tool_use") => {
				let id = block
					.get("id")
					.and_then(Value::as_str)
					.map_or_else(|| format!("toolu_{i}"), str::to_owned);
				let name = block
					.get("name")
					.and_then(Value::as_str)
					.unwrap_or_default()
					.to_owned();
				let args = block.get("input").cloned().unwrap_or_else(|| json!({}));
				if !name.is_empty() {
					tool_calls.push(ToolCall { id, name, args });
				}
			},
			_ => {},
		}
	}
	Ok((model, texts.join(""), thoughts.join(" "), tool_calls))
}

#[cfg(test)]
mod tests {
	use std::{
		io::{Read as _, Write as _},
		net::TcpListener,
	};

	use super::*;

	fn spawn_mock_http(responses: Vec<String>) -> (String, std::thread::JoinHandle<Vec<String>>) {
		let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
		let addr = listener.local_addr().expect("addr");
		let handle = stencil_thread::Builder::new("mock-http", stencil_thread::Qos::User)
			.spawn(move || {
				let mut seen = Vec::new();
				for reply in responses {
					let (mut stream, _) = listener.accept().expect("accept");
					let mut buf = vec![0u8; 64 * 1024];
					let mut got = 0;
					loop {
						let n = stream.read(&mut buf[got..]).expect("read");
						if n == 0 {
							break;
						}
						got += n;
						let s = String::from_utf8_lossy(&buf[..got]);
						if let Some((head, body)) = s.split_once("\r\n\r\n") {
							let content_len = head
								.lines()
								.find_map(|l| {
									let (k, v) = l.split_once(':')?;
									k.eq_ignore_ascii_case("content-length")
										.then(|| v.trim().parse::<usize>().ok())
										.flatten()
								})
								.unwrap_or(0);
							if body.len() >= content_len {
								seen.push(s.into_owned());
								break;
							}
						}
					}
					let resp = format!(
						"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \
						 {}\r\nConnection: close\r\n\r\n{reply}",
						reply.len()
					);
					let _ = stream.write_all(resp.as_bytes());
				}
				seen
			})
			.expect("spawn mock");
		(format!("http://{addr}"), handle)
	}

	#[test]
	fn openai_tool_loop_normalizes_model_and_executes_tools() {
		let first = json!({
			"model": "gpt-test",
			"choices": [{
				"message": {
					"role": "assistant",
					"content": null,
					"tool_calls": [{
						"id": "c1",
						"type": "function",
						"function": { "name": "ping", "arguments": "{\"x\":2}" }
					}]
				}
			}]
		})
		.to_string();
		let second = json!({
			"model": "gpt-test",
			"choices": [{
				"message": { "role": "assistant", "content": "pong:2" }
			}]
		})
		.to_string();
		let (base, server) = spawn_mock_http(vec![first, second]);
		let backend = ResolvedBackend::OpenAiCompat {
			url:     format!("{base}/v1/chat/completions"),
			model:   String::from("gpt-4o-mini"),
			api_key: Some(String::from("secret")),
		};
		let mut history = vec![ChatMessage::User(String::from("hi"))];
		let tools = [ToolDef {
			name:        String::from("ping"),
			description: String::from("ping"),
			parameters:  json!({"type": "object"}),
		}];
		let mut events = Vec::new();
		let cancel = AtomicBool::new(false);
		let out = run_tool_loop(
			&backend,
			"be brief",
			&mut history,
			&tools,
			Duration::from_secs(5),
			&cancel,
			&mut |ev| events.push(ev),
			&mut |_, name, args| {
				assert_eq!(name, "ping");
				ToolResult::ok(format!("ok:{}", args["x"]))
			},
		)
		.expect("tool loop");
		assert_eq!(out, "pong:2");
		assert!(
			events
				.iter()
				.any(|e| matches!(e, TurnEvent::ToolEnd { ok: true, .. }))
		);
		let seen = server.join().expect("server");
		assert_eq!(seen.len(), 2);
		assert!(seen[0].contains("Bearer secret"));
	}

	#[test]
	fn anthropic_chat_complete_converts_to_openai_shape() {
		let reply = json!({
			"model": "claude-test",
			"content": [{ "type": "text", "text": "hello world" }]
		})
		.to_string();
		let (base, server) = spawn_mock_http(vec![reply]);
		let backend = ResolvedBackend::Anthropic {
			url:     format!("{base}/v1/messages"),
			model:   String::from("claude-haiku-4-5"),
			api_key: String::from("sk-ant"),
		};
		let body = json!({
			"model": "@commit,@smol",
			"messages": [
				{ "role": "system", "content": "sys" },
				{ "role": "user", "content": "hi" }
			]
		});
		let out = chat_complete(&backend, &body, Duration::from_secs(5)).expect("complete");
		assert_eq!(
			out.pointer("/choices/0/message/content")
				.and_then(Value::as_str),
			Some("hello world")
		);
		assert_eq!(out.get("model").and_then(Value::as_str), Some("claude-test"));
		let seen = server.join().expect("server");
		assert!(seen[0].contains("x-api-key: sk-ant"));
		assert!(seen[0].contains("\"model\":\"claude-haiku-4-5\""));
	}

	#[test]
	fn cancel_between_parallel_tool_calls_fills_all_tool_results() {
		let reply = json!({
			"model": "gpt-test",
			"choices": [{
				"message": {
					"role": "assistant",
					"content": null,
					"tool_calls": [
						{ "id": "c1", "type": "function", "function": { "name": "t1", "arguments": "{}" } },
						{ "id": "c2", "type": "function", "function": { "name": "t2", "arguments": "{}" } }
					]
				}
			}]
		})
		.to_string();
		let (base, server) = spawn_mock_http(vec![reply]);
		let backend = ResolvedBackend::OpenAiCompat {
			url:     format!("{base}/v1/chat/completions"),
			model:   String::from("gpt-4o-mini"),
			api_key: None,
		};
		let mut history = vec![ChatMessage::User(String::from("go"))];
		let cancel = AtomicBool::new(false);
		let res = run_tool_loop(
			&backend,
			"",
			&mut history,
			&[],
			Duration::from_secs(5),
			&cancel,
			&mut |_| {},
			&mut |id, _, _| {
				if id == "c1" {
					cancel.store(true, Ordering::Relaxed);
				}
				ToolResult::ok("ok")
			},
		);
		assert!(matches!(res, Err(AiError::Cancelled)));
		let tool_ids: Vec<&str> = history
			.iter()
			.filter_map(|m| match m {
				ChatMessage::Tool { id, .. } => Some(id.as_str()),
				_ => None,
			})
			.collect();
		assert_eq!(tool_ids, vec!["c1", "c2"]);
		let _ = server.join();
	}

	#[test]
	fn rejects_truncation_invalid_tool_json_max_rounds_and_trims_turns() {
		let trunc = json!({
			"model": "m",
			"choices": [{ "finish_reason": "length", "message": { "role": "assistant", "content": "cut" } }]
		});
		assert!(matches!(parse_openai_tool_reply(&trunc, "m"), Err(AiError::Protocol(_))));

		let bad_json = json!({
			"model": "m",
			"choices": [{
				"message": {
					"role": "assistant",
					"tool_calls": [{ "id": "c1", "function": { "name": "f", "arguments": "{bad" } }]
				}
			}]
		});
		assert!(matches!(parse_openai_tool_reply(&bad_json, "m"), Err(AiError::Protocol(_))));

		let anth_trunc = json!({ "model": "m", "stop_reason": "max_tokens", "content": [] });
		assert!(matches!(parse_anthropic_tool_reply(&anth_trunc, "m"), Err(AiError::Protocol(_))));

		let mut history = vec![
			ChatMessage::User("x".repeat(100)),
			ChatMessage::Assistant {
				text:       "y".repeat(100),
				tool_calls: vec![ToolCall {
					id:   String::from("1"),
					name: String::from("t"),
					args: json!({}),
				}],
			},
			ChatMessage::Tool {
				id:       String::from("1"),
				name:     String::from("t"),
				content:  "z".repeat(100),
				is_error: false,
			},
			ChatMessage::User(String::from("latest")),
		];
		trim_history(&mut history, 40);
		assert_eq!(history.len(), 1);
		assert!(matches!(&history[0], ChatMessage::User(u) if u == "latest"));

		let loop_reply = json!({
			"model": "gpt-test",
			"choices": [{
				"message": {
					"role": "assistant",
					"tool_calls": [{ "id": "c", "function": { "name": "noop", "arguments": "{}" } }]
				}
			}]
		})
		.to_string();
		let (base, server) = spawn_mock_http(vec![loop_reply; MAX_ROUNDS]);
		let backend = ResolvedBackend::OpenAiCompat {
			url:     format!("{base}/v1/chat/completions"),
			model:   String::from("gpt-4o-mini"),
			api_key: None,
		};
		let mut h = vec![ChatMessage::User(String::from("loop"))];
		let cancel = AtomicBool::new(false);
		let res = run_tool_loop(
			&backend,
			"",
			&mut h,
			&[],
			Duration::from_secs(5),
			&cancel,
			&mut |_| {},
			&mut |_, _, _| ToolResult::ok("ok"),
		);
		assert!(matches!(res, Err(AiError::Protocol(msg)) if msg.contains("maximum rounds")));
		let _ = server.join();
	}
}
