//! `tern ask`: a question at the shell prompt, answered by omp in the pane.
//!
//! Tern's shell integration runs it for a line that starts with `?`
//! (`lib/term/shell`), as the command that line stands for: the rest of
//! the line is the question ([`Request::question`]), and a command the user
//! takes from the answer becomes the next prompt's line (written to
//! [`Request::out`], which the shell reads). An empty question (nushell's
//! `?` at an empty prompt) is asked for in the pane.
//!
//! omp runs in RPC mode (`omp`) on a fast model ([`MODEL`] with [`THINKING`]
//! thinking unless the request says otherwise), with read-only file tools and
//! two host tools: `docs`, which searches and reads Tern's own documentation,
//! and [`drive`], through which the model ends every turn: it asks the user
//! something, replies, or proposes a command. `transcript::Ask` folds omp's
//! frames and the user's answers into one transcript, which `view` draws as
//! a flow surface in Tern and `plain` prints anywhere else.
//!
//! ```text
//! ❯ ? find the biggest files here              the prompt line, as typed
//!  ( ⁂ …so du sorts them by size )             a glass card while omp works,
//!  ( ⁂ du -ah . | sort -rh | head -n 5  ⌫ ⏎ ) turning into the proposal:
//!      Lists the five largest files            what it does, while it waits
//! ❯ du -ah . | sort -rh | head -n 5            the next prompt, once taken
//! ```

mod backend;
mod docs;
pub mod drive;
mod field;
mod i18n;
mod omp;
mod plain;
mod prompt;
mod transcript;
mod view;

use std::{io::Write as _, path::PathBuf, process::Command};

use serde_json::json;
use tern_sdk::{Font, Input, Options, Session, Surface, SurfaceOptions};

pub use self::transcript::End;
use self::{
	backend::Backend,
	field::Field,
	omp::{Omp, Said},
	plain::Printer,
	transcript::{Ask, Phase},
	view::Msg,
};

/// The model omp answers with unless a request names another.
pub const MODEL: &str = "@smol";

/// The thinking level unless a request names another.
pub const THINKING: &str = "low";

/// The events omp streams (it drops the rest).
const EVENTS: &[&str] =
	&["message_start", "message_update", "tool_execution_start", "tool_execution_end"];

/// One question.
#[derive(Debug)]
pub struct Request {
	/// The question: the `?` line's text after the `?`. Empty asks for it in
	/// the pane.
	pub question: String,
	/// The omp command (Tern's or the user's); `None` when there is none.
	pub omp:      Option<Command>,
	/// Provider-agnostic AI configuration (Direct HTTP / ACP / legacy fallback).
	pub ai:       stencil_ai::AiConfig,
	/// The model ([`MODEL`] by default).
	pub model:    String,
	/// The thinking level ([`THINKING`] by default).
	pub thinking: String,
	/// The shell the line was typed in (`zsh`), which proposed commands are
	/// for.
	pub shell:    Option<String>,
	/// The last command run at that prompt.
	pub last:     Option<String>,
	/// The status the last command left.
	pub status:   Option<i32>,
	/// The directory the question was asked in, which omp works in.
	pub cwd:      PathBuf,
	/// Where a command the user takes goes; `None` prints it.
	pub out:      Option<PathBuf>,
}

/// What can go wrong asking.
#[derive(Debug, thiserror::Error)]
pub enum Error {
	/// The terminal failed under the surface.
	#[error("{0}")]
	Tsp(#[from] tern_sdk::Error),
	/// The command taken could not be handed over.
	#[error("cannot write the command to {path}: {source}")]
	Out {
		/// Where it was going.
		path:   PathBuf,
		/// Why it failed.
		source: std::io::Error,
	},
}

/// Asks `request`'s question: in a flow surface when the terminal speaks
/// TSP, as plain text otherwise, until the user takes a command, omp
/// replies, the user leaves or omp fails.
///
/// # Errors
/// The terminal failed, or the command taken could not be written to
/// [`Request::out`]. omp's own failures end the exchange as
/// [`End::Failed`], said in the pane.
pub fn run(mut request: Request) -> Result<End, Error> {
	let session = Session::<Msg>::connect(Options::new().app("tern-ask"))?;
	let waker = session.as_ref().and_then(Session::waker);
	let mut ask = Ask::new();
	let mut omp = start(&mut request, move || {
		if let Some(waker) = &waker {
			waker.wake();
		}
	})
	.map_err(|why| ask.fail(why))
	.ok();
	let question = request.question.trim();
	if !question.is_empty()
		&& let Some(omp) = &mut omp
	{
		omp.send(&ask.prompt(question, false));
	}
	match session {
		Some(session) => tsp(session, &mut ask, omp.as_mut(), question)?,
		None => plain(&mut ask, omp.as_mut()),
	}
	drop(omp);
	let Phase::Over(end) = ask.phase else {
		return Ok(End::Dismissed);
	};
	if let End::Used(command) = &end {
		match &request.out {
			Some(path) => std::fs::write(path, command)
				.map_err(|source| Error::Out { path: path.clone(), source })?,
			None => {
				let _ = writeln!(std::io::stdout().lock(), "{command}");
			},
		}
	}
	Ok(end)
}

/// Starts the configured backend for `request` (Direct HTTP, ACP + MCP, or
/// `omp`).
fn start(
	request: &mut Request,
	wake: impl Fn() + Send + Sync + 'static,
) -> Result<Backend, String> {
	let system = prompt::system(&prompt::Context {
		shell:  request.shell.as_deref(),
		cwd:    &request.cwd,
		last:   request.last.as_deref(),
		status: request.status,
	});
	let mut ai = request.ai.clone();
	if !request.model.trim().is_empty() && !request.model.trim().starts_with('@') {
		ai.model = request.model.trim().to_owned();
	}
	ai.fast = true;
	let omp_cmd = request.omp.take();
	let cwd = request.cwd.clone();
	let model = request.model.clone();
	let thinking = request.thinking.clone();
	let sys_for_omp = system.clone();
	let wake = std::sync::Arc::new(wake);
	let wake_for_omp = std::sync::Arc::clone(&wake);
	let wake_for_backend = std::sync::Arc::clone(&wake);
	let mut backend = Backend::start(
		ai,
		system,
		cwd.clone(),
		move || {
			let Some(mut command) = omp_cmd else {
				return Err(stencil_i18n::tr!("error.missing").into_owned());
			};
			let args: Vec<String> = [
				"--mode",
				"rpc",
				"--no-session",
				"--no-title",
				"--no-skills",
				"--no-rules",
				"--no-extensions",
				"--no-lsp",
				"--no-context-files",
				"--no-tools",
				"--tools",
				"read,grep,glob",
				"--model",
				&model,
				"--thinking",
				&thinking,
				"--system-prompt",
				&sys_for_omp,
			]
			.map(String::from)
			.to_vec();
			command.current_dir(&cwd);
			Omp::start(command, &args, move || wake_for_omp())
				.map_err(|e| stencil_i18n::tr!("error.start", error = e.to_string()))
		},
		move || wake_for_backend(),
	)?;
	if matches!(backend, Backend::Omp(_)) {
		backend.send(
			&json!({ "type": "set_host_tools", "tools": [docs::definition(), drive::definition()] }),
		);
		backend
			.send(&json!({ "type": "set_event_filter", "events": EVENTS, "messageUpdates": "delta" }));
	}
	Ok(backend)
}

/// Applies what the backend said.
fn hear(ask: &mut Ask, omp: &mut Backend, said: Said) {
	match said {
		Said::Frame(frame) => {
			if let Some(answer) = ask.frame(&frame) {
				omp.send(&answer);
			}
		},
		Said::Ended(why) => ask.fail(why),
	}
}

/// Hides the grid's cursor, which would blink on the row under the surface.
const HIDE_CURSOR: &[u8] = b"\x1b[?25l";
/// Shows it again for the shell.
const SHOW_CURSOR: &[u8] = b"\x1b[?25h";

/// The exchange in a flow surface, until it is over.
fn tsp(
	mut session: Session<Msg>,
	ask: &mut Ask,
	omp: Option<&mut Backend>,
	question: &str,
) -> Result<(), Error> {
	let title = if question.is_empty() {
		String::from("?")
	} else {
		format!("? {question}")
	};
	// The row Tern anchors the surface on. Under Windows a `ConPTY` keeps a
	// screen of its own that would never see a row Tern added for it and
	// would put the shell's next prompt on it, under the surface.
	#[cfg(windows)]
	session.write_raw(b"\r\n")?;
	let sf = session.open(
		SurfaceOptions::flow()
			.role("ask")
			.title(title)
			.font(Font::Sans),
	)?;
	session.write_raw(HIDE_CURSOR)?;
	let exchanged = exchange(&mut session, sf, ask, omp);
	let shown = session.write_raw(SHOW_CURSOR);
	exchanged?;
	shown?;
	session.close()?;
	Ok(())
}

/// Runs the exchange in surface `sf` until it is over.
fn exchange(
	session: &mut Session<Msg>,
	sf: Surface,
	ask: &mut Ask,
	mut omp: Option<&mut Backend>,
) -> Result<(), Error> {
	let mut field = Field::default();
	// The field focused last; it moves with what the user answers.
	let mut focused: Option<String> = None;
	loop {
		if let Some(omp) = omp.as_deref_mut() {
			while let Ok(said) = omp.said().try_recv() {
				hear(ask, omp, said);
			}
		}
		let target = view::field_id(ask, &field);
		// A proposal's field shows once something is typed into it.
		let typing = target.is_some() || matches!(ask.phase, Phase::Deciding { .. });
		if session.is_open(sf) {
			session.render(sf, view::view(ask, &field))?;
			if target != focused {
				session.focus(sf, target.as_deref())?;
				focused = target;
			}
		}
		if ask.over() {
			break;
		}
		let Some(input) = session.next(None)? else {
			continue;
		};
		let frame = match input {
			Input::Key(key) => {
				if key.is("ctrl+c") || (key.is("ctrl+d") && field.text.is_empty()) {
					ask.dismiss();
					None
				} else if key.is("escape") {
					escape(ask, &mut field);
					None
				} else if !typing {
					None
				} else if key.is("enter") {
					ask.submit(&field.take())
				} else {
					field.key(&key);
					None
				}
			},
			Input::Msg(Msg::Submit, _) if typing => ask.submit(&field.take()),
			Input::Msg(Msg::Escape, _) => {
				escape(ask, &mut field);
				None
			},
			Input::Msg(Msg::Focus, _) => {
				focused = None;
				None
			},
			// The surface went (`clear`, the scrollback cleared): nothing is
			// left to answer in.
			Input::Event(_) if !session.is_open(sf) => {
				ask.dismiss();
				None
			},
			Input::Msg(..) | Input::Event(_) | Input::Clipboard(_) => None,
		};
		if let (Some(frame), Some(omp)) = (frame, omp.as_deref_mut()) {
			omp.send(&frame);
		}
	}
	Ok(())
}

/// Esc (the key or its button): clears a field that holds text, else stops
/// omp or leaves the exchange.
fn escape(ask: &mut Ask, field: &mut Field) {
	if field.text.is_empty() || ask.phase == Phase::Working {
		ask.dismiss();
	} else {
		field.take();
	}
}

/// The exchange as plain text, until it is over.
fn plain(ask: &mut Ask, mut omp: Option<&mut Backend>) {
	let mut printer = Printer::new();
	loop {
		printer.print(ask);
		match &ask.phase {
			Phase::Over(_) => break,
			Phase::Working => match omp.as_deref_mut().map(|omp| (omp.said().recv(), omp)) {
				Some((Ok(said), omp)) => hear(ask, omp, said),
				Some((Err(_), _)) | None => ask.fail(stencil_i18n::tr!("error.stopped")),
			},
			phase => match printer.read(phase) {
				None => ask.dismiss(),
				Some(line) => {
					if let (Some(frame), Some(omp)) = (ask.submit(&line), omp.as_deref_mut()) {
						omp.send(&frame);
					}
				},
			},
		}
	}
}
