//! Embedded loopback TCP MCP server (JSON-RPC 2.0) and stdio relay bridge.
//!
//! Supports two authenticated wire modes on one loopback port:
//! 1. Line-delimited bridge: client sends `AUTH <token>\n`, then NDJSON
//!    JSON-RPC lines.
//! 2. Streamable HTTP POST `/mcp` with `Authorization: Bearer <token>`.

use std::{
	io::{self, BufRead as _, BufReader, Write as _},
	net::TcpStream,
	path::Path,
	sync::Arc,
};

use serde_json::{Value, json};
use stencil_acp::acp;
use stencil_encoding::hex;
use stencil_os::io as async_io;
use stencil_thread::{Builder, Qos};
use tokio::{
	io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _, BufReader as TokioBufReader},
	net::{TcpListener, TcpStream as TokioTcpStream},
	sync::oneshot,
};

use crate::{ToolDef, ToolResult};

/// MCP protocol version advertised by the bridge.
const MCP_VERSION: &str = "2024-11-05";
/// Environment variable carrying the loopback MCP bridge token to the stdio
/// relay subprocess (kept off argv so other local users cannot read it).
pub const TOKEN_ENV: &str = "STENCIL_MCP_BRIDGE_TOKEN";

/// Callback executing a host tool call from an MCP client.
pub type ToolHandler = Arc<dyn Fn(&str, Value) -> ToolResult + Send + Sync>;

/// Running loopback MCP server; dropping it stops accepting connections.
pub struct Server {
	port:       u16,
	token:      String,
	tool_names: Vec<String>,
	shutdown:   Option<oneshot::Sender<()>>,
}

impl Server {
	/// Starts a loopback MCP server exposing `tools` backed by `handler`.
	pub fn start(tools: Vec<ToolDef>, handler: ToolHandler) -> io::Result<Self> {
		let mut raw_token = [0u8; 32];
		getrandom::fill(&mut raw_token).map_err(io::Error::other)?;
		let token = hex::encode(&raw_token);
		let std_listener = std::net::TcpListener::bind("127.0.0.1:0")?;
		std_listener.set_nonblocking(true)?;
		let port = std_listener.local_addr()?.port();
		let (shutdown_tx, shutdown_rx) = oneshot::channel::<()>();
		let tool_names = tools.iter().map(|t| t.name.clone()).collect();
		let tools: Arc<[ToolDef]> = tools.into();
		let server_token = token.clone();
		async_io(Qos::User).spawn(async move {
			let Ok(listener) = TcpListener::from_std(std_listener) else {
				return;
			};
			let mut shutdown_rx = shutdown_rx;
			loop {
				tokio::select! {
					_ = &mut shutdown_rx => break,
					accepted = listener.accept() => {
						let Ok((stream, _)) = accepted else { break };
						let tools = Arc::clone(&tools);
						let handler = Arc::clone(&handler);
						let token = server_token.clone();
						async_io(Qos::User).spawn(async move {
							if let Err(e) = serve_conn(stream, tools, handler, token).await {
								tracing::debug!(error = %e, "MCP bridge connection ended");
							}
						});
					}
				}
			}
		});
		Ok(Self { port, token, tool_names, shutdown: Some(shutdown_tx) })
	}

	/// Tool names exposed by this bridge server.
	#[must_use]
	pub fn tool_names(&self) -> &[String] {
		&self.tool_names
	}

	/// Loopback port the server listens on.
	#[must_use]
	pub const fn port(&self) -> u16 {
		self.port
	}

	/// Bearer / `AUTH` secret required on connections.
	#[must_use]
	pub fn token(&self) -> &str {
		&self.token
	}

	/// Builds an ACP `McpServer` descriptor pointing to this bridge.
	///
	/// Prefers universal stdio transport via `bridge_exe mcp-bridge --port P`
	/// with the auth secret in [`TOKEN_ENV`] when an executable is provided;
	/// otherwise uses HTTP when supported.
	#[must_use]
	pub fn acp_spec(
		&self,
		name: &str,
		bridge_exe: Option<&Path>,
		supports_http: bool,
	) -> Option<acp::McpServer> {
		if let Some(exe) = bridge_exe {
			return Some(acp::McpServer::Stdio(
				acp::McpServerStdio::new(name, exe)
					.args(vec![
						String::from("mcp-bridge"),
						String::from("--port"),
						self.port.to_string(),
					])
					.env(vec![acp::EnvVariable::new(TOKEN_ENV, self.token.clone())]),
			));
		}
		if supports_http {
			return Some(acp::McpServer::Http(
				acp::McpServerHttp::new(name, format!("http://127.0.0.1:{}/mcp", self.port)).headers(
					vec![acp::HttpHeader::new("Authorization", format!("Bearer {}", self.token))],
				),
			));
		}
		None
	}
}

impl Drop for Server {
	fn drop(&mut self) {
		if let Some(tx) = self.shutdown.take() {
			let _ = tx.send(());
		}
	}
}

/// Runs the stdio <-> loopback TCP relay invoked as `<exe> mcp-bridge --port P`
/// with the auth secret supplied via [`TOKEN_ENV`].
pub fn run_stdio_bridge(port: u16, token: &str) -> io::Result<()> {
	let mut stream = TcpStream::connect(("127.0.0.1", port))?;
	stream.set_nodelay(true)?;
	writeln!(stream, "AUTH {token}")?;
	stream.flush()?;
	let mut reader_stream = stream.try_clone()?;
	let writer_thread = Builder::new("mcp-bridge-out", Qos::User).spawn(move || {
		let mut stdout = io::stdout().lock();
		let reader = BufReader::new(&mut reader_stream);
		for line in reader.lines() {
			let Ok(line) = line else { break };
			if writeln!(stdout, "{line}").is_err() || stdout.flush().is_err() {
				break;
			}
		}
	})?;
	let stdin = io::stdin().lock();
	for line in stdin.lines() {
		let Ok(line) = line else { break };
		if line.trim().is_empty() {
			continue;
		}
		if writeln!(stream, "{line}").is_err() || stream.flush().is_err() {
			break;
		}
	}
	drop(stream);
	let _ = writer_thread.join();
	Ok(())
}

async fn serve_conn(
	stream: TokioTcpStream,
	tools: Arc<[ToolDef]>,
	handler: ToolHandler,
	token: String,
) -> io::Result<()> {
	let (read_half, mut write_half) = stream.into_split();
	let mut reader = TokioBufReader::new(read_half);
	let mut first_line = String::new();
	if reader.read_line(&mut first_line).await? == 0 {
		return Ok(());
	}
	let trimmed = first_line.trim_end();
	if let Some(provided) = trimmed.strip_prefix("AUTH ") {
		if provided != token {
			return Err(io::Error::new(io::ErrorKind::PermissionDenied, "invalid MCP bridge token"));
		}
		let mut line = String::new();
		loop {
			line.clear();
			if reader.read_line(&mut line).await? == 0 {
				break;
			}
			let raw = line.trim();
			if raw.is_empty() {
				continue;
			}
			let Ok(msg) = serde_json::from_str::<Value>(raw) else {
				continue;
			};
			if let Some(reply) = handle_rpc(&msg, &tools, &handler).await {
				let mut out = reply.to_string();
				out.push('\n');
				write_half.write_all(out.as_bytes()).await?;
				write_half.flush().await?;
			}
		}
		return Ok(());
	}
	if trimmed.starts_with("POST ") {
		let mut content_len = 0usize;
		let mut auth_ok = false;
		let mut header = String::new();
		loop {
			header.clear();
			if reader.read_line(&mut header).await? == 0 {
				return Ok(());
			}
			let h = header.trim_end();
			if h.is_empty() {
				break;
			}
			if let Some((k, v)) = h.split_once(':') {
				if k.eq_ignore_ascii_case("content-length") {
					content_len = v.trim().parse().unwrap_or(0);
				} else if k.eq_ignore_ascii_case("authorization")
					&& v.trim().strip_prefix("Bearer ") == Some(token.as_str())
				{
					auth_ok = true;
				}
			}
		}
		if !auth_ok {
			let resp = "HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
			write_half.write_all(resp.as_bytes()).await?;
			return Ok(());
		}
		let mut body = vec![0u8; content_len];
		reader.read_exact(&mut body).await?;
		let msg: Value = serde_json::from_slice(&body)
			.map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
		let reply = handle_rpc(&msg, &tools, &handler).await;
		let payload = reply.map_or_else(String::new, |r| r.to_string());
		let status = if payload.is_empty() {
			"202 Accepted"
		} else {
			"200 OK"
		};
		let resp = format!(
			"HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: \
			 {}\r\nConnection: close\r\n\r\n{payload}",
			payload.len()
		);
		write_half.write_all(resp.as_bytes()).await?;
		write_half.flush().await?;
		return Ok(());
	}
	Ok(())
}

async fn handle_rpc(msg: &Value, tools: &Arc<[ToolDef]>, handler: &ToolHandler) -> Option<Value> {
	let id = msg.get("id").cloned();
	let method = msg
		.get("method")
		.and_then(Value::as_str)
		.unwrap_or_default();
	let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
	match method {
		"initialize" => Some(json!({
			"jsonrpc": "2.0",
			"id": id?,
			"result": {
				"protocolVersion": MCP_VERSION,
				"capabilities": { "tools": {} },
				"serverInfo": { "name": "host-tools", "version": "1.0.0" }
			}
		})),
		"notifications/initialized" => None,
		"ping" => Some(json!({ "jsonrpc": "2.0", "id": id?, "result": {} })),
		"tools/list" => {
			let list: Vec<Value> = tools
				.iter()
				.map(|t| {
					json!({
						"name": t.name,
						"description": t.description,
						"inputSchema": t.parameters,
					})
				})
				.collect();
			Some(json!({
				"jsonrpc": "2.0",
				"id": id?,
				"result": { "tools": list }
			}))
		},
		"tools/call" => {
			let id = id?;
			let name = params
				.get("name")
				.and_then(Value::as_str)
				.unwrap_or_default()
				.to_owned();
			let args = params
				.get("arguments")
				.cloned()
				.unwrap_or_else(|| json!({}));
			let handler = Arc::clone(handler);
			let result = stencil_os::unblock(Qos::User, move || handler(&name, args))
				.await
				.unwrap_or_else(|e| ToolResult::err(e.to_string()));
			Some(json!({
				"jsonrpc": "2.0",
				"id": id,
				"result": {
					"content": [{ "type": "text", "text": result.content }],
					"isError": result.is_error,
				}
			}))
		},
		_ => id.map(|id| {
			json!({
				"jsonrpc": "2.0",
				"id": id,
				"error": { "code": -32601, "message": format!("unknown method: {method}") }
			})
		}),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn bridge_serves_initialize_list_and_call_and_rejects_bad_token() {
		let tools = vec![ToolDef {
			name:        String::from("echo"),
			description: String::from("echo text"),
			parameters:  json!({"type": "object"}),
		}];
		let server = Server::start(
			tools,
			Arc::new(|name, args| {
				assert_eq!(name, "echo");
				ToolResult::ok(format!("echo:{}", args["text"].as_str().unwrap_or("")))
			}),
		)
		.expect("start server");

		// Bad token closes cleanly without replying.
		let mut bad = TcpStream::connect(("127.0.0.1", server.port())).expect("connect bad");
		writeln!(bad, "AUTH wrong").expect("write bad");
		let mut bad_line = String::new();
		let read = BufReader::new(bad).read_line(&mut bad_line).unwrap_or(0);
		assert_eq!(read, 0);

		// Valid token serves MCP JSON-RPC.
		let mut conn = TcpStream::connect(("127.0.0.1", server.port())).expect("connect");
		writeln!(conn, "AUTH {}", server.token()).expect("auth");
		let mut reader = BufReader::new(conn.try_clone().expect("clone"));
		let mut send = |msg: Value| -> Value {
			writeln!(conn, "{msg}").expect("send");
			conn.flush().expect("flush");
			let mut line = String::new();
			reader.read_line(&mut line).expect("read");
			serde_json::from_str(&line).expect("json")
		};
		let init = send(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}));
		assert_eq!(
			init
				.pointer("/result/protocolVersion")
				.and_then(Value::as_str),
			Some(MCP_VERSION)
		);
		let list = send(json!({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}));
		assert_eq!(list.pointer("/result/tools/0/name").and_then(Value::as_str), Some("echo"));
		let call = send(json!({
			"jsonrpc": "2.0",
			"id": 3,
			"method": "tools/call",
			"params": { "name": "echo", "arguments": { "text": "hello" } }
		}));
		assert_eq!(
			call
				.pointer("/result/content/0/text")
				.and_then(Value::as_str),
			Some("echo:hello")
		);
	}
}
