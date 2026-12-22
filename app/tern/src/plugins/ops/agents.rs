//! Agent blocks as Carly's `inspect agents` and `cx.agents:list()` see them.
//!
//! Also the prompts Carly and plugins give them: an agent started with
//! its first prompt (`cx.agents:start`, Carly's `agents` tool), a prompt for
//! one running (`cx.agents:ask`), each delivered once the program is ready
//! for it.

use std::path::PathBuf;

use serde_json::{Value as Json, json};
use stencil_term::surface::{Document, Kind, Node, Surface, part};

use crate::{
	session::{Pane, Session, hosts},
	settings::AgentPlacement,
	view::{Tern, read::Caps},
};

/// A surface node's `role` prop (`omp.tool.edit`, …), empty without one.
pub fn role(node: &Node) -> &str {
	node
		.props()
		.get("role")
		.and_then(Json::as_str)
		.unwrap_or("")
}

/// Plain message content, excluding UI chrome, finished thoughts, omp's turn
/// extras (`omp.user.tool…`, `omp.user.time`) and tool output.
pub fn text(doc: &Document, node: &Node, out: &mut String) {
	let r = role(node);
	if (part::chat(node) == Some(part::Chat::Thought) && !part::live(node))
		|| r.starts_with("omp.user.tool")
		|| r == "omp.user.time"
		|| node.kind() == Kind::Tool
	{
		return;
	}
	if let Some(value) = node.props().get("text").and_then(Json::as_str) {
		out.push_str(value);
		out.push('\n');
	} else if let Some(spans) = node.props().get("spans").and_then(Json::as_array) {
		for span in spans {
			if let Some(value) = span.get("t").and_then(Json::as_str) {
				out.push_str(value);
			}
		}
		out.push('\n');
	}
	for child in doc.children(node) {
		text(doc, child, out);
	}
}

/// The plain text of `node`'s subtree, without UI chrome, finished thoughts
/// and tool output.
pub fn content(doc: &Document, node: &Node) -> String {
	let mut value = String::new();
	text(doc, node, &mut value);
	value.truncate(value.trim_end().len());
	value
}

/// The first shown node at or below `node` (depth first) that passes `test`.
pub fn find<'a>(
	doc: &'a Document,
	node: &'a Node,
	test: &impl Fn(&Node) -> bool,
) -> Option<&'a Node> {
	if node.props().get("hidden").and_then(Json::as_bool) == Some(true) {
		return None;
	}
	if test(node) {
		return Some(node);
	}
	doc.children(node).find_map(|child| find(doc, child, test))
}

/// The chat surface ([`Surface::chat`]) of agent `pane`, live or ended.
pub fn chat(pane: &Pane) -> Option<&Surface> {
	pane
		.term
		.as_ref()
		.or(pane.ended.as_ref())?
		.screen()
		.surfaces()
		.iter()
		.rev()
		.find(|surface| surface.chat())
}

/// Whether the agent's program is gone: its state's `exited`, without the
/// walk of the chat for open prompts.
pub const fn exited(pane: &Pane) -> bool {
	pane.exited.is_some() || pane.error.is_some() || pane.ended.is_some()
}

/// Where a new agent block opens, by name (`split`/`beside`, `tab`/
/// `new_tab`, `replace_if_alone`).
///
/// # Errors
///
/// Another name.
pub fn placement(how: &str) -> Result<AgentPlacement, String> {
	match how {
		"split" | "beside" => Ok(AgentPlacement::Split),
		"tab" | "new_tab" => Ok(AgentPlacement::NewTab),
		"replace_if_alone" => Ok(AgentPlacement::ReplaceIfAlone),
		_ => Err(
			stencil_i18n::tr!("cli.plugins_ops_agents.how_must_be_split_tab_or_replace").into_owned(),
		),
	}
}

/// Starts an agent block running `command` in `cwd` on the current host.
///
/// `command` is Settings' agent command when `None`; the block is placed as
/// `placement` says (Settings' when `None`), its first prompt `prompt`
/// delivered once it is ready; `carly` marks Carly's turn
/// ([`Pane::carly_turn`]). Its pane id.
///
/// # Errors
///
/// A blank command, directory or prompt.
pub fn start(
	app: &mut Tern,
	cwd: PathBuf,
	command: Option<String>,
	prompt: String,
	placement: Option<AgentPlacement>,
	carly: bool,
) -> Result<u64, String> {
	let command = command.unwrap_or_else(|| resolved_agent_command(app));
	launchable(&command, &cwd, &prompt)?;
	let id = app.session.new_agent(cwd, command, placement);
	queue(app, id, prompt, carly);
	Ok(id)
}

/// Dispatches an agent from Workplane `plane` and returns its pane id.
///
/// It runs Settings' agent command in the Workplane's directory, as a new
/// sheet at the free place nearest plane point `at`, and gets its first
/// prompt `prompt` once it is ready.
///
/// # Errors
///
/// A blank command or prompt, or `plane` is no Workplane in a tab.
pub fn dispatch(
	app: &mut Tern,
	plane: u64,
	at: stencil_math::Vec2,
	prompt: String,
) -> Result<u64, String> {
	let command = resolved_agent_command(app);
	let cwd = app
		.session
		.pane(plane)
		.map_or_default(|p| p.dir.path.clone());
	launchable(&command, &cwd, &prompt)?;
	let id = app
		.session
		.dispatch(plane, Some(at), cwd, Some(command))
		.ok_or_else(|| {
			stencil_i18n::tr!(
				"cli.plugins_ops_agents.block_is_no_workplane",
				id = stencil_i18n::Arg::display(&plane),
			)
		})?;
	queue(app, id, prompt, false);
	Ok(id)
}

/// Resolves the configured default agent command for plugin/assistant launches.
fn resolved_agent_command(app: &Tern) -> String {
	#[cfg(desktop)]
	{
		app.session
			.settings
			.resolve_agent_command(&app.session.agents)
			.unwrap_or_default()
	}
	#[cfg(not(desktop))]
	{
		app.session
			.settings
			.resolve_agent_command_plain()
			.unwrap_or_default()
	}
}

/// Whether an agent can start as `command` in `cwd` on `prompt`: none of
/// them blank.
fn launchable(command: &str, cwd: &std::path::Path, prompt: &str) -> Result<(), String> {
	if command.trim().is_empty() || cwd.is_empty() || prompt.trim().is_empty() {
		return Err(
			stencil_i18n::tr!("cli.plugins_ops_agents.agent_command_cwd_and_prompt_must_not")
				.into_owned(),
		);
	}
	Ok(())
}

/// Queues `prompt` as new agent block `id`'s first, delivered once its
/// program is ready ([`poll`]); `carly` marks Carly's turn.
fn queue(app: &mut Tern, id: u64, prompt: String, carly: bool) {
	let pane = app.session.pane_mut(id).expect("new agent");
	pane.agent.prompt = Some(prompt);
	pane.agent.pending = true;
	pane.agent.carly_turn = carly;
	app.session.wake_pane(id);
	poll(&mut app.session);
}

/// An atomic native submission or a PTY fallback once the program is ready.
enum Delivery {
	Native(Json),
	Pty,
}

/// Whether the program can accept this prompt, not merely edit its composer.
///
/// A chat ([`Surface::chat`]) and omp take it only through the TSP `send`
/// event, into a `sendable` editor of a composer that takes prompts: omp's,
/// or one of a surface that speaks omp's dialect ([`Surface::speaks_omp`]),
/// must hold the focus; another chat's first shown one takes it. Another
/// program's surface takes it in its first editable field (by `send` when it
/// has the feature, else typed); one without a surface is typed at its
/// prompt. A plugin block is never typed into.
fn ready(pane: &Pane, prompt: &str) -> Result<Option<Delivery>, String> {
	if pane.hibernated || pane.waking || pane.handing_over() {
		return Ok(None);
	}
	let Some(term) = pane.term.as_ref().filter(|_| pane.alive()) else {
		return Ok(None);
	};
	let surfaces = term.screen().surfaces();
	let omp = surfaces.app() == Some("omp")
		|| pane.agent.command.as_deref().is_some_and(|command| {
			crate::program::Program::of_line(command) == crate::program::Program::Omp
		});
	if let Some(surface) = surfaces.live() {
		if surface.state() != stencil_term::SurfaceState::Live {
			return Ok(None);
		}
		let chat = omp || surface.chat();
		let dialect = omp || surface.speaks_omp();
		if chat && !surfaces.features().send {
			return Err(String::from(if dialect {
				"native omp does not support prompt send; update omp to a version advertising the TSP \
				 send feature"
			} else {
				"this chat does not support prompt send: its program does not advertise the TSP send \
				 feature"
			}));
		}
		let doc = surface.doc();
		let target_ready = |node: &Node| {
			matches!(node.kind(), Kind::Editor | Kind::Input)
				&& node.props().get("readonly").and_then(Json::as_bool) != Some(true)
				&& node.props().get("disabled").and_then(Json::as_bool) != Some(true)
				&& (!surfaces.features().send
					|| node.props().get("sendable").and_then(Json::as_bool) == Some(true))
		};
		let target = if chat {
			find(doc, doc.root(), &|node| {
				target_ready(node)
					&& (!dialect || doc.focus() == Some(node.id()))
					&& part::in_prompt_composer(doc, node)
			})
		} else {
			find(doc, doc.root(), &target_ready)
		};
		return Ok(target.and_then(|node| {
			if surfaces.features().send {
				Some(Delivery::Native(json!({ "ev": "send", "sf": surface.id(),
					"id": node.id(), "text": prompt })))
			} else {
				pane.plugin.is_none().then_some(Delivery::Pty)
			}
		}));
	}
	Ok((!omp && pane.plugin.is_none() && pane.at_prompt()).then_some(Delivery::Pty))
}

/// Delivers window-owned prompts once, independently of their launching VM.
pub fn poll(session: &mut Session) -> bool {
	let mut changed = false;
	for pane in &mut session.panes {
		if exited(pane) {
			changed |= pane.agent.prompt.is_some()
				|| pane.agent.pending
				|| pane.agent.error.is_some()
				|| pane.agent.carly_turn;
			pane.agent.prompt = None;
			pane.agent.pending = false;
			pane.agent.error = None;
			pane.agent.carly_turn = false;
			continue;
		}
		let Some(prompt) = pane
			.agent
			.prompt
			.as_deref()
			.filter(|_| pane.agent.error.is_none())
		else {
			continue;
		};
		match ready(pane, prompt) {
			Ok(Some(delivery)) => {
				let prompt = pane.agent.prompt.take().expect("queued prompt");
				type_prompt(pane, &prompt, delivery);
				changed = true;
			},
			Err(error) => {
				pane.agent.error = Some(error);
				pane.agent.pending = false;
				pane.agent.carly_turn = false;
				changed = true;
			},
			Ok(None) => {},
		}
	}
	changed
}

enum Admission {
	Accepted,
	Queued,
	Busy,
	Exited,
	Gone,
}

impl Admission {
	/// The original submit/ask contract treats declined admission as an error.
	fn into_result(self) -> Result<(), String> {
		match self {
			Self::Accepted | Self::Queued => Ok(()),
			Self::Busy => Err(
				stencil_i18n::tr!("cli.plugins_ops_agents.agent_already_has_a_pending_prompt")
					.into_owned(),
			),
			Self::Exited => {
				Err(stencil_i18n::tr!("cli.plugins_ops_agents.agent_has_exited").into_owned())
			},
			Self::Gone => Err(stencil_i18n::tr!("cli.plugins_ops_agents.agent_gone").into_owned()),
		}
	}
}

/// The one admission path for an existing conversation.
fn admit(app: &mut Tern, id: Option<u64>, prompt: &str, carly: bool) -> Result<Admission, String> {
	if prompt.trim().is_empty() {
		return Err(
			stencil_i18n::tr!("cli.plugins_ops_agents.agent_prompt_must_not_be_blank").into_owned(),
		);
	}
	let Some(id) = id else {
		return Ok(Admission::Gone);
	};
	let Some(pane) = app.session.pane_mut(id) else {
		return Ok(Admission::Gone);
	};
	if exited(pane) {
		return Ok(Admission::Exited);
	}
	if let Some(error) = &pane.agent.error {
		if pane.agent.prompt.is_some() {
			return Err(error.clone());
		}
		// A failed wake resolved the old prompt. A new prompt is a new attempt.
		pane.agent.error = None;
	}
	if pane.agent.prompt.is_some() || pane.agent.pending {
		return Ok(Admission::Busy);
	}
	let admission = if let Some(delivery) = ready(pane, prompt)? {
		type_prompt(pane, prompt, delivery);
		Admission::Accepted
	} else {
		pane.agent.prompt = Some(prompt.to_owned());
		pane.agent.pending = true;
		app.session.wake_pane(id);
		Admission::Queued
	};
	if carly && let Some(pane) = app.session.pane_mut(id) {
		pane.agent.carly_turn = true;
	}
	Ok(admission)
}

/// Queues or submits exactly once; concurrent pending prompts never
/// overwrite.
///
/// # Errors
///
/// A blank prompt, an agent gone, exited or failing, or one with a prompt
/// pending.
pub fn submit(app: &mut Tern, id: u64, prompt: &str) -> Result<(), String> {
	admit(app, Some(id), prompt, false)?.into_result()
}

/// Prompts agent `id` ([`submit`]); `carly` marks Carly's turn
/// ([`Pane::carly_turn`]): `cx.agents:ask` and Carly's `agents` tool.
///
/// # Errors
///
/// As [`submit`].
pub fn ask(app: &mut Tern, id: u64, prompt: &str, carly: bool) -> Result<(), String> {
	admit(app, Some(id), prompt, carly)?.into_result()
}

/// Prompts as [`ask`] does, reporting admission rather than raising for a
/// pending prompt, an ended agent, or a target that no longer exists.
///
/// # Errors
///
/// A blank prompt or a delivery error.
pub fn try_ask(
	app: &mut Tern,
	id: Option<u64>,
	prompt: &str,
	carly: bool,
) -> Result<&'static str, String> {
	Ok(match admit(app, id, prompt, carly)? {
		Admission::Accepted => "accepted",
		Admission::Queued => "queued",
		Admission::Busy => "busy",
		Admission::Exited | Admission::Gone => "exited",
	})
}

/// Interrupts agent `id`'s current turn and leaves its block open.
///
/// omp's composer takes its Stop as the `interrupt` action, whether or not a
/// view draws it: omp reads Ctrl-C as "clear the draft". Any other agent gets
/// Ctrl-C, chats in omp's dialect included, whose composers may not know the
/// action.
///
/// # Errors
///
/// An agent that runs no program.
pub fn interrupt(app: &mut Tern, id: u64) -> Result<(), String> {
	let pane = app
		.session
		.pane_mut(id)
		.filter(|pane| pane.alive() && pane.term.is_some())
		.ok_or_else(|| {
			stencil_i18n::tr!("cli.plugins_cx_agents.agent_runs_no_program").into_owned()
		})?;
	let stop = surface_stop(pane);
	let term = pane.term.as_mut().expect("a running program");
	match stop {
		Some(event) => term.respond(|screen| screen.surface_event(&event)),
		None => term.write(b"\x03"),
	}
	Ok(())
}

/// The `interrupt` action event when `pane` shows a listening chat composer
/// that supports it (omp, or any surface whose composer sets `interrupt:
/// true`).
fn surface_stop(pane: &Pane) -> Option<Json> {
	let is_omp = pane.term.as_ref()?.screen().surfaces().app() == Some("omp");
	let surface = chat(pane).filter(|surface| surface.listens())?;
	let doc = surface.doc();
	let composer = find(doc, doc.get("dock")?, &|node| part::composer(node) == Some("composer"))?;
	let declares_interrupt = composer
		.prop("interrupt")
		.and_then(Json::as_bool)
		.unwrap_or(false);
	if !is_omp && !declares_interrupt {
		return None;
	}
	Some(json!({
		"ev": "action", "sf": surface.id(), "id": composer.id(), "act": "interrupt",
	}))
}

/// Shared delivery path for initial prompts and subsequent conversation asks.
fn type_prompt(pane: &mut Pane, prompt: &str, delivery: Delivery) {
	let term = pane.term.as_mut().expect("ready agent");
	match delivery {
		Delivery::Native(event) => term.respond(|screen| screen.surface_event(&event)),
		Delivery::Pty => {
			term.paste(prompt, Vec::new());
			term.write(b"\r");
		},
	}
	// Mid-turn, the agent folds the prompt into the running turn: no new
	// turn starts to take it up (poll clears `pending` only on entering
	// work), so marking it pending would leave the pane "working" forever
	// and refuse every later ask.
	pane.agent.pending = !pane.working();
}

/// Which sessions an agent inspection includes.
#[derive(Clone, Copy)]
pub struct AgentScope {
	/// Includes other sessions as well as the current one.
	pub all_sessions: bool,
}

/// Agent panes ([`Pane::is_agent`]) in the selected session scope, never
/// ordinary terminals.
pub fn agents(session: &Session, scope: AgentScope) -> impl Iterator<Item = &Pane> {
	session.panes.iter().filter(move |pane| {
		pane.is_agent()
			&& session
				.pane_space(pane.id)
				.is_some_and(|space| scope.all_sessions || space == session.space)
	})
}

/// Agent metadata shared by window plugins and Carly's pane inspection.
pub fn pane_info(app: &Tern, pane: &Pane) -> Json {
	let mut value = crate::view::read::info(app, pane);
	value["host"] = json!(hosts::host_of(pane.id));
	value["session"] = json!(app.session.pane_space(pane.id));
	value["alive"] = json!(pane.alive());
	value["pid"] = json!(app.session.local_child_pid(pane));
	value["agent_command"] = json!(pane.agent.command);
	value["progress"] = pane.progress().as_ref().map_or(
		Json::Null,
		|(state, percent)| json!({ "state": format!("{state:?}").to_lowercase(), "percent": percent }),
	);
	value
}

/// The paged direct inspect agent result, with session scope independent of
/// kind.
pub fn inspect(app: &Tern, caps: &Caps, scope: AgentScope) -> Json {
	let mut values = agents(&app.session, scope).map(|pane| pane_info(app, pane));
	let skipped = values
		.by_ref()
		.take(caps.from.unwrap_or(1).saturating_sub(1))
		.count();
	let rows: Vec<_> = values.by_ref().take(caps.rows).collect();
	let more = values.count();
	json!({ "first": skipped + 1, "total": skipped + rows.len() + more,
		"rows": rows, "more": more })
}
