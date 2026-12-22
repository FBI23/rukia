//! AI provider configuration and auto-resolution.

use std::{ffi::OsStr, path::PathBuf};

use serde::{Deserialize, Serialize};
use stencil_acp::{
	Dirs,
	catalog::{self, Agent, Custom, Inputs},
};

/// Default OpenAI API base URL.
pub const DEFAULT_OPENAI_BASE_URL: &str = "https://api.openai.com/v1";
/// Default OpenAI model for completions and assistant tasks.
pub const DEFAULT_OPENAI_MODEL: &str = "gpt-4o-mini";
/// Default Anthropic Messages API URL.
pub const DEFAULT_ANTHROPIC_URL: &str = "https://api.anthropic.com/v1/messages";
/// Default Anthropic model for assistant tasks.
pub const DEFAULT_ANTHROPIC_MODEL: &str = "claude-sonnet-4-5";
/// Default Anthropic model for fast tasks.
pub const DEFAULT_ANTHROPIC_FAST_MODEL: &str = "claude-haiku-4-5";

/// Configured AI backend selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Provider {
	/// Pick the best available backend automatically.
	#[default]
	Auto,
	/// OpenAI-compatible HTTP endpoint (OpenAI, Ollama, vLLM, LiteLLM, etc.).
	#[serde(alias = "openai", alias = "ollama")]
	OpenAiCompat,
	/// Anthropic Messages API.
	Anthropic,
	/// Delegate to an ACP agent process over stdio.
	Acp,
	/// Defer to a caller-supplied legacy subprocess backend when installed.
	Legacy,
}

impl Provider {
	/// Parses a settings string into a [`Provider`], defaulting to
	/// [`Provider::Auto`].
	#[must_use]
	pub fn parse(raw: &str) -> Self {
		match raw.trim().to_ascii_lowercase().as_str() {
			"" | "auto" => Self::Auto,
			"openai" | "openai-compat" | "openai_compat" | "ollama" | "custom" => Self::OpenAiCompat,
			"anthropic" | "claude-api" => Self::Anthropic,
			"acp" => Self::Acp,
			"legacy" => Self::Legacy,
			_ => Self::Auto,
		}
	}

	/// Canonical kebab-case name.
	#[must_use]
	pub const fn as_str(self) -> &'static str {
		match self {
			Self::Auto => "auto",
			Self::OpenAiCompat => "openai-compat",
			Self::Anthropic => "anthropic",
			Self::Acp => "acp",
			Self::Legacy => "legacy",
		}
	}
}

/// Complete runtime configuration for resolving an AI backend.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct AiConfig {
	/// Preferred provider mode.
	pub provider:    Provider,
	/// Explicit model id; empty or `@`-prefixed selectors pick provider
	/// defaults.
	pub model:       String,
	/// Explicit OpenAI-compatible or Ollama endpoint URL.
	pub base_url:    String,
	/// Explicit API key (usually resolved from environment before calling).
	pub api_key:     Option<String>,
	/// Name of an environment variable holding an API key.
	pub api_key_env: String,
	/// Preferred ACP agent id (empty = first available).
	pub acp_agent:   String,
	/// User-defined custom ACP agents.
	pub acp_custom:  Vec<Custom>,
	/// Executable used to spawn the stdio MCP bridge (`<exe> mcp-bridge ...`).
	pub bridge_exe:  Option<PathBuf>,
	/// Request timeout hint for HTTP/ACP calls (0 = default).
	pub fast:        bool,
}

/// Concrete backend chosen by [`AiConfig::resolve`].
#[derive(Clone, Debug)]
pub enum ResolvedBackend {
	/// OpenAI-compatible HTTP chat completions endpoint.
	OpenAiCompat {
		/// Full `/chat/completions` URL.
		url:     String,
		/// Resolved model name.
		model:   String,
		/// Optional bearer token.
		api_key: Option<String>,
	},
	/// Anthropic Messages API.
	Anthropic {
		/// Messages endpoint URL.
		url:     String,
		/// Resolved model name.
		model:   String,
		/// API key (`x-api-key`).
		api_key: String,
	},
	/// ACP agent process.
	Acp(Agent),
	/// Caller-supplied legacy backend fallback.
	Legacy,
}

impl AiConfig {
	/// Resolves the concrete backend using `env`, `path`, and optional ACP
	/// `dirs`.
	#[must_use]
	pub fn resolve(
		&self,
		env: &dyn Fn(&str) -> Option<String>,
		path: &OsStr,
		dirs: Option<&Dirs>,
	) -> ResolvedBackend {
		let non_empty = |v: Option<String>| v.filter(|s| !s.trim().is_empty());
		let explicit_key = self
			.api_key
			.clone()
			.filter(|s| !s.trim().is_empty())
			.or_else(|| {
				let var = self.api_key_env.trim();
				(!var.is_empty()).then(|| non_empty(env(var))).flatten()
			});
		let base_url = self.base_url.trim();
		let openai_key = explicit_key
			.clone()
			.or_else(|| non_empty(env("OPENAI_API_KEY")));
		let anthropic_key = explicit_key
			.clone()
			.or_else(|| non_empty(env("ANTHROPIC_API_KEY")));
		let openai_base =
			non_empty(env("OPENAI_BASE_URL")).unwrap_or_else(|| String::from(DEFAULT_OPENAI_BASE_URL));

		let resolve_openai = || {
			let raw_url = if !base_url.is_empty() {
				base_url
			} else {
				&openai_base
			};
			ResolvedBackend::OpenAiCompat {
				url:     normalize_openai_url(raw_url),
				model:   normalize_model(&self.model, DEFAULT_OPENAI_MODEL),
				api_key: openai_key.clone(),
			}
		};

		let resolve_anthropic = |key: String| {
			let default_model = if self.fast {
				DEFAULT_ANTHROPIC_FAST_MODEL
			} else {
				DEFAULT_ANTHROPIC_MODEL
			};
			ResolvedBackend::Anthropic {
				url:     String::from(DEFAULT_ANTHROPIC_URL),
				model:   normalize_model(&self.model, default_model),
				api_key: key,
			}
		};

		let detect_acp = || -> Option<Agent> {
			let dirs = dirs?;
			let cached = stencil_acp::registry::load(dirs);
			let agents = catalog::detect(&Inputs {
				path,
				dirs,
				registry: cached.as_ref().map(|(r, _)| r),
				custom: &self.acp_custom,
			});
			let wanted = self.acp_agent.trim();
			if !wanted.is_empty()
				&& let Some(found) = agents.iter().find(|a| a.id == wanted && a.available)
			{
				return Some(found.clone());
			}
			agents.into_iter().find(|a| a.available)
		};

		match self.provider {
			Provider::OpenAiCompat => resolve_openai(),
			Provider::Anthropic => match anthropic_key {
				Some(key) => resolve_anthropic(key),
				None => ResolvedBackend::Legacy,
			},
			Provider::Acp => detect_acp().map_or(ResolvedBackend::Legacy, ResolvedBackend::Acp),
			Provider::Legacy => ResolvedBackend::Legacy,
			Provider::Auto => {
				if !base_url.is_empty() {
					return resolve_openai();
				}
				if let Some(key) = non_empty(env("ANTHROPIC_API_KEY")) {
					return resolve_anthropic(key);
				}
				if non_empty(env("OPENAI_API_KEY")).is_some() {
					return resolve_openai();
				}
				if let Some(agent) = detect_acp() {
					return ResolvedBackend::Acp(agent);
				}
				ResolvedBackend::Legacy
			},
		}
	}
}

/// Converts a base URL (e.g. `https://api.openai.com/v1` or `http://localhost:11434`)
/// into a chat-completions endpoint URL.
#[must_use]
pub fn normalize_openai_url(raw: &str) -> String {
	let trimmed = raw.trim().trim_end_matches('/');
	if trimmed.ends_with("/chat/completions") {
		trimmed.to_owned()
	} else if trimmed.ends_with("/v1") {
		format!("{trimmed}/chat/completions")
	} else if trimmed.ends_with("/completions") {
		trimmed.replace("/completions", "/chat/completions")
	} else {
		format!("{trimmed}/v1/chat/completions")
	}
}

/// Translates blank or legacy `@`-prefixed role selectors (`@smol`,
/// `@commit,@smol`, `@default`) into `default_model`.
#[must_use]
pub fn normalize_model(raw: &str, default_model: &str) -> String {
	let trimmed = raw.trim();
	if trimmed.is_empty() || trimmed.starts_with('@') {
		default_model.to_owned()
	} else {
		trimmed.to_owned()
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn normalizes_urls_and_legacy_role_selectors() {
		assert_eq!(
			normalize_openai_url("https://api.openai.com/v1"),
			"https://api.openai.com/v1/chat/completions"
		);
		assert_eq!(
			normalize_openai_url("http://127.0.0.1:11434/"),
			"http://127.0.0.1:11434/v1/chat/completions"
		);
		assert_eq!(
			normalize_openai_url("http://localhost:8000/v1/chat/completions"),
			"http://localhost:8000/v1/chat/completions"
		);
		assert_eq!(normalize_model("@smol", "gpt-4o-mini"), "gpt-4o-mini");
		assert_eq!(normalize_model("@commit,@smol", "claude-haiku-4-5"), "claude-haiku-4-5");
		assert_eq!(normalize_model("", "claude-sonnet-4-5"), "claude-sonnet-4-5");
		assert_eq!(normalize_model("gpt-4.1", "gpt-4o-mini"), "gpt-4.1");
	}

	#[test]
	fn auto_resolution_prefers_explicit_url_then_keys_then_legacy() {
		let none = |_: &str| None;
		let cfg = AiConfig {
			base_url: String::from("http://127.0.0.1:11434"),
			model: String::from("qwen2.5-coder"),
			..AiConfig::default()
		};
		assert!(matches!(
			cfg.resolve(&none, OsStr::new(""), None),
			ResolvedBackend::OpenAiCompat { url, model, .. }
				if url == "http://127.0.0.1:11434/v1/chat/completions" && model == "qwen2.5-coder"
		));

		let with_anthropic = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| String::from("sk-ant"));
		let cfg = AiConfig { fast: true, ..AiConfig::default() };
		assert!(matches!(
			cfg.resolve(&with_anthropic, OsStr::new(""), None),
			ResolvedBackend::Anthropic { model, .. } if model == DEFAULT_ANTHROPIC_FAST_MODEL
		));

		let cfg = AiConfig::default();
		assert!(matches!(cfg.resolve(&none, OsStr::new(""), None), ResolvedBackend::Legacy));
	}
}
