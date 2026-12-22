//! End-to-end ACP runner tests using this binary re-invoked as a fake agent.

use std::{
	ffi::OsStr,
	io::{self, BufRead as _, Write as _},
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
	},
	time::Duration,
};

use serde_json::{Value, json};
use stencil_acp::{
	Dirs,
	catalog::{Agent, AgentIcon, Launch, Source},
};
use stencil_ai::{
	ToolDef, ToolResult, TurnEvent,
	acp_runner::{AcpSession, PermissionPolicy, complete_once},
	mcp_bridge,
};

#[test]
fn fake_agent_main() {
	if std::env::var_os("AI_FAKE_ACP").as_deref() == Some(OsStr::new("1")) {
		run_fake_agent();
	}
}

fn fake_agent_catalog() -> (Agent, Dirs) {
	let exe = std::env::current_exe().expect("current exe");
	let agent = Agent {
		id:        String::from("fake"),
		name:      String::from("Fake ACP"),
		cli:       None,
		cli_path:  None,
		launch:    Launch::Command {
			program: exe.to_string_lossy().into_owned(),
			args:    vec![
				String::from("--exact"),
				String::from("fake_agent_main"),
				String::from("--nocapture"),
			],
			env:     vec![(String::from("AI_FAKE_ACP"), String::from("1"))],
		},
		source:    Source::Custom,
		version:   None,
		icon:      AgentIcon::None,
		installed: None,
		available: true,
		typed:     false,
	};
	let tmp = std::env::temp_dir().join("stencil-ai-test-dirs");
	let dirs = Dirs { agents: tmp.join("agents"), cache: tmp.join("cache") };
	(agent, dirs)
}

#[test]
fn complete_once_collects_text_and_denies_permissions() {
	let tmp = tempfile::tempdir().expect("tempdir");
	let (agent, dirs) = fake_agent_catalog();
	let (name, text) = complete_once(
		&agent,
		&dirs,
		OsStr::new(""),
		tmp.path(),
		"system line",
		"user line",
		Duration::from_secs(10),
	)
	.expect("complete_once");
	assert_eq!(name, "Fake ACP");
	assert!(text.contains("denied:true"), "got {text:?}");
}

#[test]
fn acp_session_calls_mcp_bridge_tool_end_to_end() {
	let tmp = tempfile::tempdir().expect("tempdir");
	let (agent, dirs) = fake_agent_catalog();
	let called = Arc::new(AtomicBool::new(false));
	let called_clone = Arc::clone(&called);
	let bridge = mcp_bridge::Server::start(
		vec![ToolDef {
			name:        String::from("echo_tool"),
			description: String::from("echoes text"),
			parameters:  json!({"type": "object"}),
		}],
		Arc::new(move |name, args| {
			assert_eq!(name, "echo_tool");
			called_clone.store(true, Ordering::Relaxed);
			ToolResult::ok(format!("bridged:{}", args["msg"].as_str().unwrap_or("")))
		}),
	)
	.expect("start bridge");

	let mut session = AcpSession::start(
		&agent,
		&dirs,
		OsStr::new(""),
		tmp.path().to_path_buf(),
		Some(&bridge),
		None,
		PermissionPolicy::BridgeOnly,
		Duration::from_secs(10),
	)
	.expect("start session");
	let cancel = AtomicBool::new(false);
	let mut events = Vec::new();
	let reply = session
		.prompt("call_mcp", Duration::from_secs(10), &cancel, &mut |ev| events.push(ev))
		.expect("prompt");
	session.shutdown();
	assert!(called.load(Ordering::Relaxed));
	assert!(reply.contains("bridged:hi"), "got {reply:?}");
	assert!(events.iter().any(|e| matches!(e, TurnEvent::Done)));
}

#[test]
fn stdio_acp_spec_passes_token_via_env_not_argv() {
	let bridge = mcp_bridge::Server::start(Vec::new(), Arc::new(|_, _| ToolResult::ok("ok")))
		.expect("start bridge");
	let spec = bridge
		.acp_spec("host-tools", Some(std::path::Path::new("/usr/bin/true")), false)
		.expect("stdio spec");
	match spec {
		stencil_acp::acp::McpServer::Stdio(stdio) => {
			assert!(
				!stdio
					.args
					.iter()
					.any(|a| a.contains("token") || a == bridge.token())
			);
			assert!(
				stdio
					.env
					.iter()
					.any(|v| v.name == mcp_bridge::TOKEN_ENV && v.value == bridge.token())
			);
		},
		other => panic!("expected stdio spec, got {other:?}"),
	}
}

fn run_fake_agent() {
	let stdin = io::stdin().lock();
	let mut stdout = io::stdout().lock();
	let mut send = |msg: Value| {
		writeln!(stdout, "{msg}").expect("write");
		stdout.flush().expect("flush");
	};
	let mut mcp_url: Option<String> = None;
	let mut mcp_auth: Option<String> = None;
	let mut waiting_perm_for: Option<(Value, String)> = None;

	for line in stdin.lines() {
		let Ok(line) = line else { break };
		let Ok(msg) = serde_json::from_str::<Value>(&line) else {
			continue;
		};
		let id = msg.get("id").cloned();
		let method = msg.get("method").and_then(Value::as_str).unwrap_or("");
		if method.is_empty() {
			// Response to our permission request.
			if let Some((prompt_id, sid)) = waiting_perm_for.take() {
				let denied = msg
					.pointer("/result/outcome/outcome")
					.and_then(Value::as_str)
					== Some("cancelled");
				send(json!({
					"jsonrpc": "2.0",
					"method": "session/update",
					"params": {
						"sessionId": sid,
						"update": {
							"sessionUpdate": "agent_message_chunk",
							"content": { "type": "text", "text": format!("denied:{denied}") }
						}
					}
				}));
				send(
					json!({ "jsonrpc": "2.0", "id": prompt_id, "result": { "stopReason": "end_turn" } }),
				);
			}
			continue;
		}
		match method {
			"initialize" => {
				send(json!({
					"jsonrpc": "2.0",
					"id": id,
					"result": {
						"protocolVersion": 1,
						"agentCapabilities": {
							"mcpCapabilities": { "http": true }
						}
					}
				}));
			},
			"session/new" => {
				if let Some(servers) = msg.pointer("/params/mcpServers").and_then(Value::as_array)
					&& let Some(first) = servers.first()
				{
					mcp_url = first.get("url").and_then(Value::as_str).map(str::to_owned);
					mcp_auth = first
						.get("headers")
						.and_then(Value::as_array)
						.and_then(|hs| hs.first())
						.and_then(|h| h.get("value"))
						.and_then(Value::as_str)
						.map(str::to_owned);
				}
				send(json!({
					"jsonrpc": "2.0",
					"id": id,
					"result": { "sessionId": "s1" }
				}));
			},
			"session/prompt" => {
				let sid = msg
					.pointer("/params/sessionId")
					.and_then(Value::as_str)
					.unwrap_or("s1")
					.to_owned();
				let prompt_text = msg
					.pointer("/params/prompt/0/text")
					.and_then(Value::as_str)
					.unwrap_or("");
				if prompt_text.contains("call_mcp")
					&& let (Some(url), Some(auth)) = (&mcp_url, &mcp_auth)
				{
					let reply_text = call_http_mcp(url, auth);
					send(json!({
						"jsonrpc": "2.0",
						"method": "session/update",
						"params": {
							"sessionId": sid,
							"update": {
								"sessionUpdate": "agent_message_chunk",
								"content": { "type": "text", "text": reply_text }
							}
						}
					}));
					send(json!({ "jsonrpc": "2.0", "id": id, "result": { "stopReason": "end_turn" } }));
				} else {
					waiting_perm_for = Some((id.unwrap(), sid.clone()));
					send(json!({
						"jsonrpc": "2.0",
						"id": "perm1",
						"method": "session/request_permission",
						"params": {
							"sessionId": sid,
							"toolCall": { "toolCallId": "tc1", "title": "Run shell" },
							"options": [
								{ "optionId": "allow", "name": "Allow", "kind": "allow_once" }
							]
						}
					}));
				}
			},
			_ => {},
		}
	}
}

fn call_http_mcp(url: &str, auth: &str) -> String {
	let body = json!({
		"jsonrpc": "2.0",
		"id": 99,
		"method": "tools/call",
		"params": { "name": "echo_tool", "arguments": { "msg": "hi" } }
	})
	.to_string();
	let mut resp = ureq::post(url)
		.header("Authorization", auth)
		.header("Content-Type", "application/json")
		.send(body)
		.expect("mcp post");
	let text = resp.body_mut().read_to_string().expect("read mcp");
	let val: Value = serde_json::from_str(&text).expect("mcp json");
	val.pointer("/result/content/0/text")
		.and_then(Value::as_str)
		.unwrap_or("")
		.to_owned()
}
