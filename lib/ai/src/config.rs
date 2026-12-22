//! AI provider configuration and auto-resolution.

use std::{ffi::OsStr, path::PathBuf};

use serde::{Deserialize, Serialize};
use stencil_acp::{
	Dirs,
	catalog::{self, Agent, Custom, Inputs},
};

use crate::AiError;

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
	/// OpenAI-compatible HTTP endpoint (`OpenAI`, Ollama, vLLM, `LiteLLM`,
	/// etc.).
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
	///
	/// Explicit provider or agent selections return [`AiError::Config`] when
	/// they cannot be satisfied rather than silently falling back to another
	/// backend.
	pub fn resolve(
		&self,
		env: &dyn Fn(&str) -> Option<String>,
		path: &OsStr,
		dirs: Option<&Dirs>,
	) -> Result<ResolvedBackend, AiError> {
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
			let raw_url = if base_url.is_empty() {
				&openai_base
			} else {
				base_url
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

		let wanted = self.acp_agent.trim();
		let detect_acp = || -> Result<Option<Agent>, AiError> {
			let Some(dirs) = dirs else {
				return if wanted.is_empty() {
					Ok(None)
				} else {
					Err(AiError::Config(format!("ACP agent `{wanted}` is not installed or ready")))
				};
			};
			let cached = stencil_acp::registry::load(dirs);
			let agents = catalog::detect(&Inputs {
				path,
				dirs,
				registry: cached.as_ref().map(|(r, _)| r),
				custom: &self.acp_custom,
			});
			// Built-in npm adapters report `available` when the CLI and runner
			// exist even before the adapter package is installed; verify the
			// launch spec actually resolves.
			let ready = |a: &Agent| a.available && stencil_acp::launch::spec(a, dirs, path).is_ok();
			if !wanted.is_empty() {
				return agents
					.into_iter()
					.find(|a| a.id == wanted && ready(a))
					.map(Some)
					.ok_or_else(|| {
						AiError::Config(format!("ACP agent `{wanted}` is not installed or ready"))
					});
			}
			Ok(agents.into_iter().find(ready))
		};

		match self.provider {
			Provider::OpenAiCompat => Ok(resolve_openai()),
			Provider::Anthropic => anthropic_key.map(resolve_anthropic).ok_or_else(|| {
				AiError::Config(String::from(
					"Anthropic provider selected, but no API key was found (set ANTHROPIC_API_KEY or \
					 ai.api_key_env)",
				))
			}),
			Provider::Acp => detect_acp()?.map(ResolvedBackend::Acp).ok_or_else(|| {
				AiError::Config(String::from("ACP provider selected, but no ready ACP agent was found"))
			}),
			Provider::Legacy => Ok(ResolvedBackend::Legacy),
			Provider::Auto => {
				if !base_url.is_empty() {
					return Ok(resolve_openai());
				}
				if let Some(key) = explicit_key.clone() {
					let env_hint = self.api_key_env.to_ascii_uppercase();
					if env_hint.contains("ANTHROPIC") || key.starts_with("sk-ant-") {
						return Ok(resolve_anthropic(key));
					}
					return Ok(resolve_openai());
				}
				if let Some(key) = non_empty(env("ANTHROPIC_API_KEY")) {
					return Ok(resolve_anthropic(key));
				}
				if non_empty(env("OPENAI_API_KEY")).is_some() {
					return Ok(resolve_openai());
				}
				if let Some(agent) = detect_acp()? {
					return Ok(ResolvedBackend::Acp(agent));
				}
				Ok(ResolvedBackend::Legacy)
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
			Ok(ResolvedBackend::OpenAiCompat { url, model, .. })
				if url == "http://127.0.0.1:11434/v1/chat/completions" && model == "qwen2.5-coder"
		));

		let with_anthropic = |k: &str| (k == "ANTHROPIC_API_KEY").then(|| String::from("sk-ant"));
		let cfg = AiConfig { fast: true, ..AiConfig::default() };
		assert!(matches!(
			cfg.resolve(&with_anthropic, OsStr::new(""), None),
			Ok(ResolvedBackend::Anthropic { model, .. }) if model == DEFAULT_ANTHROPIC_FAST_MODEL
		));

		// Custom api_key_env is honored in Auto mode even without base_url.
		let with_custom_env = |k: &str| (k == "MY_LLM_KEY").then(|| String::from("sk-custom"));
		let cfg = AiConfig { api_key_env: String::from("MY_LLM_KEY"), ..AiConfig::default() };
		assert!(matches!(
			cfg.resolve(&with_custom_env, OsStr::new(""), None),
			Ok(ResolvedBackend::OpenAiCompat { api_key: Some(k), .. }) if k == "sk-custom"
		));

		let cfg = AiConfig::default();
		assert!(matches!(cfg.resolve(&none, OsStr::new(""), None), Ok(ResolvedBackend::Legacy)));
	}

	#[test]
	fn explicit_provider_and_missing_acp_agent_return_config_error() {
		let none = |_: &str| None;
		let anth = AiConfig { provider: Provider::Anthropic, ..AiConfig::default() };
		assert!(matches!(anth.resolve(&none, OsStr::new(""), None), Err(AiError::Config(_))));

		let acp = AiConfig { provider: Provider::Acp, ..AiConfig::default() };
		assert!(matches!(acp.resolve(&none, OsStr::new(""), None), Err(AiError::Config(_))));

		let missing = AiConfig { acp_agent: String::from("nonexistent"), ..AiConfig::default() };
		assert!(matches!(missing.resolve(&none, OsStr::new(""), None), Err(AiError::Config(_))));
	}

	#[cfg(unix)]
	#[test]
	fn auto_resolution_skips_uninstalled_npm_acp_adapters() {
		use std::os::unix::fs::PermissionsExt as _;

		let tmp = tempfile::tempdir().expect("tempdir");
		let bin = tmp.path().join("bin");
		std::fs::create_dir_all(&bin).expect("mkdir");
		for name in ["claude", "node", "custom-acp"] {
			let exe = bin.join(name);
			std::fs::write(&exe, "#!/bin/sh\nexit 0\n").expect("write");
			std::fs::set_permissions(&exe, std::fs::Permissions::from_mode(0o755)).expect("chmod");
		}
		let dirs = Dirs { agents: tmp.path().join("agents"), cache: tmp.path().join("cache") };
		let none = |_: &str| None;

		// Only claude + node exist (no installed npm adapter) -> Legacy.
		let cfg = AiConfig::default();
		assert!(matches!(
			cfg.resolve(&none, bin.as_os_str(), Some(&dirs)),
			Ok(ResolvedBackend::Legacy)
		));

		// With an executable custom command agent alongside -> skips claude,
		// picks custom.
		let cfg = AiConfig {
			acp_custom: vec![Custom {
				id:      String::from("my-acp"),
				name:    String::from("My ACP"),
				command: String::from("custom-acp"),
				args:    Vec::new(),
				env:     Vec::new(),
				cli:     None,
				typed:   false,
			}],
			..AiConfig::default()
		};
		assert!(matches!(
			cfg.resolve(&none, bin.as_os_str(), Some(&dirs)),
			Ok(ResolvedBackend::Acp(agent)) if agent.id == "my-acp"
		));
	}
}
