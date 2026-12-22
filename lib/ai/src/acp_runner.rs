//! Single-shot and persistent multi-turn ACP agent runners.

use std::{
	ffi::OsStr,
	path::{Path, PathBuf},
	sync::atomic::{AtomicBool, Ordering},
	time::{Duration, Instant},
};

use serde_json::json;
use stencil_acp::{Client, Dirs, Event, HostTools, ProtocolVersion, acp, catalog::Agent, launch};
use stencil_thread::Wake;

use crate::{AiError, TurnEvent, mcp_bridge};

/// Permission handling policy for [`AcpSession`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PermissionPolicy {
	/// Deny every permission request (used for read-only / single-shot
	/// completions).
	DenyAll,
	/// Allow permission requests whose tool belongs to the host MCP bridge.
	BridgeOnly,
	/// Allow every permission request (used by interactive assistant sessions).
	AllowAll,
}

/// Runs a single prompt against `agent` and returns `(agent_name, text)`.
///
/// Denies all permission requests and refuses host file/terminal tools.
pub fn complete_once(
	agent: &Agent,
	dirs: &Dirs,
	path: &OsStr,
	cwd: &Path,
	system: &str,
	user: &str,
	timeout: Duration,
) -> Result<(String, String), AiError> {
	let spec = launch::spec(agent, dirs, path).map_err(|e| AiError::Acp(e.to_string()))?;
	let (woke, wakes) = flume::unbounded();
	let mut client = Client::spawn(spec.command(cwd), cwd.to_path_buf(), Wake::Channel(woke))
		.map_err(|e| AiError::Acp(e.to_string()))?;
	client.set_host_tools(HostTools::Refused);
	let deadline = Instant::now() + timeout;

	let init_id = client.request(
		acp::AGENT_METHOD_NAMES.initialize,
		&acp::InitializeRequest::new(ProtocolVersion::LATEST),
	);
	let _ = wait_answer(&mut client, &wakes, init_id, deadline, &mut |_| {})?;

	let new_id = client.request(
		acp::AGENT_METHOD_NAMES.session_new,
		&acp::NewSessionRequest::new(cwd.to_path_buf()),
	);
	let new_val = wait_answer(&mut client, &wakes, new_id, deadline, &mut |_| {})?;
	let session_id: acp::SessionId = serde_json::from_value::<acp::NewSessionResponse>(new_val)
		.map_err(|e| AiError::Acp(format!("invalid session/new reply: {e}")))?
		.session_id;

	let combined = if system.trim().is_empty() {
		user.to_owned()
	} else {
		format!("{system}\n\n{user}")
	};
	let prompt_id = client.request(
		acp::AGENT_METHOD_NAMES.session_prompt,
		&acp::PromptRequest::new(session_id, vec![combined.into()]),
	);
	let mut text = String::new();
	let _ = wait_answer(&mut client, &wakes, prompt_id, deadline, &mut |update| {
		if let acp::SessionUpdate::AgentMessageChunk(chunk) = update
			&& let acp::ContentBlock::Text(t) = chunk.content
		{
			text.push_str(&t.text);
		}
	})?;
	client.shutdown();
	Ok((agent.name.clone(), text))
}

fn wait_answer(
	client: &mut Client,
	wakes: &flume::Receiver<()>,
	target_id: u64,
	deadline: Instant,
	on_update: &mut dyn FnMut(acp::SessionUpdate),
) -> Result<serde_json::Value, AiError> {
	loop {
		for ev in client.poll() {
			match ev {
				Event::Answer { id, result } if id == target_id => {
					return result.map_err(|e| AiError::Acp(e.to_string()));
				},
				Event::Permission { id, .. } => {
					let resp =
						acp::RequestPermissionResponse::new(acp::RequestPermissionOutcome::Cancelled);
					client.respond(id, Ok(serde_json::to_value(resp).unwrap_or(json!({}))));
				},
				Event::Elicitation { id, .. } => {
					client.respond(
						id,
						Err(stencil_acp::RpcError {
							code:    stencil_acp::RpcError::METHOD_NOT_FOUND,
							message: String::from("unsupported"),
							data:    None,
						}),
					);
				},
				Event::Request { id, .. } => {
					client.respond(
						id,
						Err(stencil_acp::RpcError {
							code:    stencil_acp::RpcError::METHOD_NOT_FOUND,
							message: String::from("unsupported"),
							data:    None,
						}),
					);
				},
				Event::Update(note) => on_update(note.update),
				Event::Closed { stderr, .. } => {
					let detail = stderr
						.last()
						.cloned()
						.unwrap_or_else(|| String::from("agent exited"));
					return Err(AiError::Acp(detail));
				},
				_ => {},
			}
		}
		if Instant::now() >= deadline {
			return Err(AiError::Timeout);
		}
		let _ = wakes.recv_deadline(deadline.min(Instant::now() + Duration::from_millis(200)));
	}
}

/// Persistent multi-turn ACP session optionally attached to an MCP host-tool
/// bridge.
pub struct AcpSession {
	client:     Client,
	wakes:      flume::Receiver<()>,
	session_id: acp::SessionId,
	cwd:        PathBuf,
	agent_name: String,
	mcp:        Option<acp::McpServer>,
	policy:     PermissionPolicy,
}

impl AcpSession {
	/// Starts `agent`, initializes it, and creates an initial session.
	pub fn start(
		agent: &Agent,
		dirs: &Dirs,
		path: &OsStr,
		cwd: PathBuf,
		bridge: Option<&mcp_bridge::Server>,
		bridge_exe: Option<&Path>,
		policy: PermissionPolicy,
		timeout: Duration,
	) -> Result<Self, AiError> {
		let spec = launch::spec(agent, dirs, path).map_err(|e| AiError::Acp(e.to_string()))?;
		let (woke, wakes) = flume::unbounded();
		let mut client = Client::spawn(spec.command(&cwd), cwd.clone(), Wake::Channel(woke))
			.map_err(|e| AiError::Acp(e.to_string()))?;
		if matches!(policy, PermissionPolicy::DenyAll) {
			client.set_host_tools(HostTools::Refused);
		}
		let deadline = Instant::now() + timeout;
		let init_id = client.request(
			acp::AGENT_METHOD_NAMES.initialize,
			&acp::InitializeRequest::new(ProtocolVersion::LATEST),
		);
		let init_val = wait_answer(&mut client, &wakes, init_id, deadline, &mut |_| {})?;
		let supports_http = init_val
			.pointer("/agentCapabilities/mcpCapabilities/http")
			.and_then(serde_json::Value::as_bool)
			.unwrap_or(false);
		let mcp = bridge.and_then(|server| server.acp_spec("host-tools", bridge_exe, supports_http));
		let session_id = create_session(&mut client, &wakes, &cwd, mcp.as_ref(), deadline)?;
		Ok(Self { client, wakes, session_id, cwd, agent_name: agent.name.clone(), mcp, policy })
	}

	/// Creates a fresh ACP session on the same running agent process.
	pub fn new_session(&mut self, timeout: Duration) -> Result<(), AiError> {
		let deadline = Instant::now() + timeout;
		self.session_id =
			create_session(&mut self.client, &self.wakes, &self.cwd, self.mcp.as_ref(), deadline)?;
		Ok(())
	}

	/// Sends a prompt and streams [`TurnEvent`]s until the turn finishes.
	pub fn prompt(
		&mut self,
		text: &str,
		timeout: Duration,
		cancel: &AtomicBool,
		on_event: &mut dyn FnMut(TurnEvent),
	) -> Result<String, AiError> {
		on_event(TurnEvent::Model(self.agent_name.clone()));
		let deadline = Instant::now() + timeout;
		let prompt_id = self.client.request(
			acp::AGENT_METHOD_NAMES.session_prompt,
			&acp::PromptRequest::new(self.session_id.clone(), vec![text.to_owned().into()]),
		);
		let mut cancelled_sent = false;
		let mut full_text = String::new();
		loop {
			if cancel.load(Ordering::Relaxed) && !cancelled_sent {
				self.client.notify(
					acp::AGENT_METHOD_NAMES.session_cancel,
					&acp::CancelNotification::new(self.session_id.clone()),
				);
				cancelled_sent = true;
			}
			for ev in self.client.poll() {
				match ev {
					Event::Answer { id, result } if id == prompt_id => {
						return match result {
							Ok(_) => {
								if cancelled_sent {
									Err(AiError::Cancelled)
								} else {
									on_event(TurnEvent::Done);
									Ok(full_text)
								}
							},
							Err(e) => Err(AiError::Acp(e.to_string())),
						};
					},
					Event::Permission { id, request } => {
						let resp = decide_permission(self.policy, &request);
						self
							.client
							.respond(id, Ok(serde_json::to_value(resp).unwrap_or(json!({}))));
					},
					Event::Elicitation { id, .. } | Event::Request { id, .. } => {
						self.client.respond(
							id,
							Err(stencil_acp::RpcError {
								code:    stencil_acp::RpcError::METHOD_NOT_FOUND,
								message: String::from("unsupported"),
								data:    None,
							}),
						);
					},
					Event::Update(note) => match note.update {
						acp::SessionUpdate::AgentMessageChunk(chunk) => {
							if let acp::ContentBlock::Text(t) = chunk.content {
								full_text.push_str(&t.text);
								on_event(TurnEvent::TextDelta(t.text));
							}
						},
						acp::SessionUpdate::AgentThoughtChunk(chunk) => {
							if let acp::ContentBlock::Text(t) = chunk.content {
								on_event(TurnEvent::ThinkingDelta(t.text));
							}
						},
						acp::SessionUpdate::ToolCall(call) => {
							on_event(TurnEvent::ToolStart {
								id:   call.tool_call_id.0.to_string(),
								name: call.title,
								args: call.raw_input.unwrap_or(json!({})),
							});
						},
						acp::SessionUpdate::ToolCallUpdate(update) => {
							if let Some(status) = update.fields.status {
								let ok = matches!(status, acp::ToolCallStatus::Completed);
								if matches!(
									status,
									acp::ToolCallStatus::Completed | acp::ToolCallStatus::Failed
								) {
									on_event(TurnEvent::ToolEnd {
										id: update.tool_call_id.0.to_string(),
										name: update.fields.title.unwrap_or_default(),
										ok,
									});
								}
							}
						},
						_ => {},
					},
					Event::Closed { stderr, .. } => {
						let detail = stderr
							.last()
							.cloned()
							.unwrap_or_else(|| String::from("agent exited"));
						return Err(AiError::Acp(detail));
					},
					_ => {},
				}
			}
			if Instant::now() >= deadline {
				return Err(AiError::Timeout);
			}
			let _ = self
				.wakes
				.recv_deadline(deadline.min(Instant::now() + Duration::from_millis(100)));
		}
	}

	/// Cleanly shuts down the underlying ACP child process.
	pub fn shutdown(self) {
		self.client.shutdown();
	}
}

fn create_session(
	client: &mut Client,
	wakes: &flume::Receiver<()>,
	cwd: &Path,
	mcp: Option<&acp::McpServer>,
	deadline: Instant,
) -> Result<acp::SessionId, AiError> {
	let mut req = acp::NewSessionRequest::new(cwd.to_path_buf());
	if let Some(server) = mcp {
		req = req.mcp_servers(vec![server.clone()]);
	}
	let new_id = client.request(acp::AGENT_METHOD_NAMES.session_new, &req);
	let new_val = wait_answer(client, wakes, new_id, deadline, &mut |_| {})?;
	let resp: acp::NewSessionResponse = serde_json::from_value(new_val)
		.map_err(|e| AiError::Acp(format!("invalid session/new reply: {e}")))?;
	Ok(resp.session_id)
}

fn decide_permission(
	policy: PermissionPolicy,
	request: &acp::RequestPermissionRequest,
) -> acp::RequestPermissionResponse {
	let allow = match policy {
		PermissionPolicy::DenyAll => false,
		PermissionPolicy::AllowAll => true,
		PermissionPolicy::BridgeOnly => request
			.tool_call
			.fields
			.title
			.as_deref()
			.is_some_and(|t| t.contains("host-tools") || t.contains("drive") || t.contains("docs")),
	};
	if allow
		&& let Some(option) = request.options.iter().find(|o| {
			matches!(
				o.kind,
				acp::PermissionOptionKind::AllowOnce | acp::PermissionOptionKind::AllowAlways
			)
		}) {
		return acp::RequestPermissionResponse::new(acp::RequestPermissionOutcome::Selected(
			acp::SelectedPermissionOutcome::new(option.option_id.clone()),
		));
	}
	acp::RequestPermissionResponse::new(acp::RequestPermissionOutcome::Cancelled)
}
