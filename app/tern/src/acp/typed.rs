//! `tern acp --typed=<cli> ARGS…`: a typed agent CLI opens Tern's chat when
//! the chat can do what its arguments ask, else runs as typed.
//!
//! The CLI runs as typed (passthrough) when Settings › Agents keeps its own
//! interface, when it is no built-in agent's, when the terminal can't carry
//! TSP ([`no_tsp`]), when its arguments ask for something only it does
//! ([`grammar`]: `claude -p`, `codex exec`, subcommands, unknown flags),
//! when the agent can't start here, and when the chat says so.
//!
//! The question Settings › Agents › ACP chats asks is answered here too: the
//! first agent CLI typed in a pane asks once, in an alert over the pane
//! ([`tern_acpchat::offer`]), and saves the answer, so it is asked once
//! per machine, not once per shell.

mod grammar;

use std::{ffi::OsString, process::ExitCode};

use stencil_acp::{
	Dirs,
	catalog::{BUILTINS, Launch},
};
use tern_acpchat::{Exit, Offer};

use crate::settings::Settings;

/// Runs typed `cli` with `args`: its chat, or the CLI itself.
pub(super) fn run(cli: &str, args: &[String]) -> ExitCode {
	let passthrough = || super::passthrough(cli, args);
	if no_tsp(|key| std::env::var_os(key)) {
		return passthrough();
	}
	let settings = Settings::load();
	let is_builtin = BUILTINS.iter().any(|builtin| builtin.id == cli);
	let is_custom_typed = settings.agents.custom.iter().any(|c| {
		c.typed
			&& (c
				.cli
				.as_deref()
				.map(str::trim)
				.filter(|s| !s.is_empty())
				.unwrap_or(&c.id)
				== cli
				|| c.id == cli)
	});
	if !is_builtin && !is_custom_typed {
		return passthrough();
	}
	// A shell started before the question was answered still wraps the CLIs
	// after it is answered: `Some(false)` is the answer, `None` asks below.
	if settings.agents.auto_acp == Some(false) || settings.agents.keep_tui.iter().any(|id| id == cli)
	{
		return passthrough();
	}
	let Some(chat) = (if is_builtin {
		grammar::chat(cli, args)
	} else {
		args.is_empty().then(crate::acp::Chat::default)
	}) else {
		return passthrough();
	};
	let Some(dirs) = Dirs::current() else {
		return passthrough();
	};
	let path = std::env::var_os("PATH").unwrap_or_default();
	let agents = super::detect(&settings, &dirs, &path);
	let Some(agent) = agents
		.iter()
		.find(|agent| agent.typed && (agent.id == cli || agent.cli.as_deref() == Some(cli)))
		.cloned()
	else {
		return passthrough();
	};
	if !agent.available {
		// An adapter's CLI is there; its runner isn't.
		if matches!(agent.launch, Launch::Npm { .. }) && agent.cli_path.is_some() {
			stencil_trace::errln!(
				"{}",
				stencil_i18n::tr!(
					"cli.acp_typed.tern_node_js_or_bun_is_needed",
					value_1 = stencil_i18n::Arg::display(&agent.name),
				)
			);
		}
		return passthrough();
	}
	// The first agent CLI typed asks once whether to open Tern's chat and
	// saves the answer. Dismissed, it runs nothing; a terminal that can't
	// show the alert runs the CLI without saving, so one that can asks later.
	if settings.agents.auto_acp.is_none() {
		match tern_acpchat::offer(&agent) {
			Offer::Chat => answer(true),
			Offer::Own => {
				answer(false);
				return passthrough();
			},
			Offer::Dismissed => return ExitCode::from(130),
			Offer::Unsupported => return passthrough(),
		}
	}
	match super::run_chat(agent, agents, chat, dirs, path, &settings.agents) {
		Exit::Quit(code) => super::exit_code(code),
		Exit::Switch(target) => super::switch(target),
		Exit::NoTsp | Exit::Passthrough => passthrough(),
	}
}

/// Saves the user's answer to whether typed agent CLIs open in Tern's chat
/// (`agents.auto_acp`), re-read so the file's other settings stand.
fn answer(opens_chats: bool) {
	let mut settings = Settings::load();
	settings.agents.auto_acp = Some(opens_chats);
	if let Err(error) = settings.save_now() {
		tracing::warn!(error = %error, "cannot save the ACP chat answer");
	}
}

/// Whether the terminal can't carry TSP, by the environment `var` reads:
/// `TERN_TSP=0`, or inside tmux, screen or zellij.
pub(super) fn no_tsp(var: impl Fn(&str) -> Option<OsString>) -> bool {
	var("TERN_TSP").is_some_and(|value| value == "0")
		|| ["TMUX", "STY", "ZELLIJ"]
			.iter()
			.any(|key| var(key).is_some_and(|value| !value.is_empty()))
}

#[cfg(test)]
mod tests {
	use std::collections::HashMap;

	use super::*;

	#[test]
	fn multiplexers_and_tern_tsp_0_keep_the_cli() {
		let env = |pairs: &[(&str, &str)]| {
			let vars: HashMap<String, OsString> = pairs
				.iter()
				.map(|&(key, value)| (key.to_owned(), value.into()))
				.collect();
			no_tsp(move |key| vars.get(key).cloned())
		};
		assert!(!env(&[]));
		assert!(!env(&[("TERN_TSP", "1"), ("TMUX", "")]));
		assert!(env(&[("TERN_TSP", "0")]));
		assert!(env(&[("TMUX", "/tmp/tmux-501/default,1,0")]));
		assert!(env(&[("ZELLIJ", "0")]));
	}
}
