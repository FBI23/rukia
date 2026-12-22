//! Provider-agnostic AI backend layer supporting Direct HTTP
//! (OpenAI-compatible and Anthropic) and ACP agent delegation with an embedded
//! loopback MCP bridge for host tools.

pub mod acp_runner;
pub mod config;
pub mod host_rpc;
pub mod http;
pub mod mcp_bridge;
pub mod tools;

use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use self::config::{AiConfig, Provider, ResolvedBackend};

/// Errors produced by AI backends.
#[derive(Debug, thiserror::Error)]
pub enum AiError {
	/// No usable provider is configured or available on this machine.
	#[error("no AI provider configured; set a base URL, API key, or install an ACP agent")]
	Unconfigured,
	/// An explicit provider or agent selection cannot be satisfied.
	#[error("{0}")]
	Config(String),
	/// An HTTP endpoint returned a non-2xx status.
	#[error("HTTP {status}: {message}")]
	HttpStatus {
		/// HTTP status code.
		status:  u16,
		/// Response body or error message.
		message: String,
	},
	/// Transport, DNS, TLS, or JSON decode failure.
	#[error("{0}")]
	Transport(String),
	/// ACP agent spawn or protocol failure.
	#[error("{0}")]
	Acp(String),
	/// Request exceeded its deadline.
	#[error("request timed out")]
	Timeout,
	/// Caller cancelled the turn.
	#[error("request cancelled")]
	Cancelled,
	/// Unexpected response structure or missing field.
	#[error("{0}")]
	Protocol(String),
}

/// A tool schema exposed to either HTTP tool-calling models or the MCP bridge.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolDef {
	/// Unique tool name.
	pub name:        String,
	/// Human-readable description for the model.
	pub description: String,
	/// JSON Schema (`{"type": "object", ...}`).
	pub parameters:  Value,
}

/// Result returned from executing a tool call.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolResult {
	/// Text output handed back to the model.
	pub content:  String,
	/// Whether execution failed.
	pub is_error: bool,
}

impl ToolResult {
	/// Successful text tool result.
	#[must_use]
	pub fn ok(content: impl Into<String>) -> Self {
		Self { content: content.into(), is_error: false }
	}

	/// Error text tool result.
	#[must_use]
	pub fn err(content: impl Into<String>) -> Self {
		Self { content: content.into(), is_error: true }
	}
}

/// Incremental event emitted while a turn runs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnEvent {
	/// Active model or agent label.
	Model(String),
	/// Streamed reasoning/thinking text chunk.
	ThinkingDelta(String),
	/// Streamed visible assistant text chunk.
	TextDelta(String),
	/// Tool call started.
	ToolStart {
		/// Provider call identifier.
		id:   String,
		/// Tool name.
		name: String,
		/// Raw JSON arguments.
		args: Value,
	},
	/// Tool call completed.
	ToolEnd {
		/// Provider call identifier.
		id:   String,
		/// Tool name.
		name: String,
		/// Whether it succeeded.
		ok:   bool,
	},
	/// Turn finished normally.
	Done,
	/// Turn failed.
	Error(String),
}

/// A single conversation message stored for multi-turn HTTP loops.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChatMessage {
	/// User prompt text.
	User(String),
	/// Assistant response with optional tool calls.
	Assistant {
		/// Visible text (may be empty when only calling tools).
		text:       String,
		/// Tool calls requested by the assistant.
		tool_calls: Vec<ToolCall>,
	},
	/// Tool result matching a prior assistant [`ToolCall`].
	Tool {
		/// Call id returned by the provider.
		id:       String,
		/// Tool name.
		name:     String,
		/// Tool output text.
		content:  String,
		/// Whether execution failed.
		is_error: bool,
	},
}

/// A structured tool invocation requested by a model.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
	/// Provider-assigned call identifier.
	pub id:   String,
	/// Tool name.
	pub name: String,
	/// Parsed JSON arguments.
	pub args: Value,
}
