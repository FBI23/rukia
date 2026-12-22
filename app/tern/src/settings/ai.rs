//! Shared AI backend settings (`settings.json`'s `ai` section) used by Git
//! AI help, Prompt `?` Ask, Inline AI, and Carly.

use serde::{Deserialize, Serialize};
use stencil_settings::settings;

/// Provider-agnostic AI backend preferences.
#[settings]
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct AiSettings {
	/// Which backend to use: `"auto"`, `"acp"`, `"openai-compat"`,
	/// `"anthropic"`, `"ollama"`, or `"legacy"` (omp).
	pub provider:    String = String::from("auto"),
	/// Explicit model id; empty (or `@`-prefixed selector) picks the provider
	/// default.
	pub model:       String,
	/// Custom OpenAI-compatible or Ollama base URL (e.g.
	/// `http://localhost:11434`).
	pub base_url:    String,
	/// Optional environment variable name holding an API key.
	pub api_key_env: String,
	/// Preferred ACP agent id when using `"acp"` or `"auto"`; empty picks the
	/// first available ACP agent.
	pub acp_agent:   String,
}

#[cfg(desktop)]
impl AiSettings {
	/// Converts these settings into a [`stencil_ai::AiConfig`] using the
	/// user's configured custom ACP agents and current executable for the
	/// stdio MCP bridge.
	#[must_use]
	pub fn to_config(
		&self,
		custom: &[super::agents::CustomAgent],
		fast: bool,
	) -> stencil_ai::AiConfig {
		stencil_ai::AiConfig {
			provider: stencil_ai::Provider::parse(&self.provider),
			model: self.model.trim().to_owned(),
			base_url: self.base_url.trim().to_owned(),
			api_key: None,
			api_key_env: self.api_key_env.trim().to_owned(),
			acp_agent: self.acp_agent.trim().to_owned(),
			acp_custom: custom
				.iter()
				.map(stencil_acp::catalog::Custom::from)
				.collect(),
			bridge_exe: std::env::current_exe().ok(),
			fast,
		}
	}
}
