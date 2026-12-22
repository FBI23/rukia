//! `tern ask [--model M] [--thinking LEVEL] [QUESTION…]`: asks omp at the
//! shell prompt, in the pane it runs in ([`tern_ask`]).
//!
//! The shell integration runs it for a line that starts with `?` (in
//! nushell, for `?` at an empty prompt; `lib/term/shell`), adding what the
//! prompt knows: `--shell`, `--last` (the last command), `--status` (its exit
//! status), `--out FILE`, where a command the user takes goes for the next
//! prompt, and from PowerShell `--cwd DIR`, its location, which is not its
//! process's directory.
//! The model and thinking level are `--model` and `--thinking`, else
//! `TERN_ASK_MODEL` and `TERN_ASK_THINKING`, else `@smol` and `low`.
//!
//! Exits 0 once omp replied or the user took a command, 130 when the user
//! left, 1 when omp failed, 2 on bad arguments.

use std::{
	path::{Path, PathBuf},
	process::ExitCode,
};

use tern_ask::{End, Request};

/// The environment variable naming the provider when `--provider` doesn't.
const PROVIDER_ENV: &str = "TERN_ASK_PROVIDER";
/// The environment variable naming the model when `--model` doesn't.
const MODEL_ENV: &str = "TERN_ASK_MODEL";
/// The environment variable naming the thinking level when `--thinking`
/// doesn't.
const THINKING_ENV: &str = "TERN_ASK_THINKING";

/// Runs `tern ask …` (the process's arguments).
pub fn main() -> ExitCode {
	let mut request = match parse(std::env::args().skip(2), |name| std::env::var(name).ok()) {
		Ok(request) => request,
		Err(error) => {
			stencil_trace::errln!(
				"{}",
				stencil_i18n::tr!("cli.ask.tern_ask", error = stencil_i18n::Arg::display(&error),)
			);
			return ExitCode::from(2);
		},
	};
	request.cwd = workdir(&request.cwd, std::env::current_dir().ok(), crate::session::home_dir());
	#[cfg(desktop)]
	let ai = {
		let settings = crate::settings::Settings::load();
		let mut cfg = settings.ai_config(true);
		if let Some(p) = std::env::var(PROVIDER_ENV)
			.ok()
			.filter(|v| !v.trim().is_empty())
		{
			cfg.provider = stencil_ai::Provider::parse(&p);
		}
		if matches!(request.ai.provider, stencil_ai::Provider::Auto) {
			cfg
		} else {
			cfg.provider = request.ai.provider;
			cfg
		}
	};
	#[cfg(not(desktop))]
	let ai = request.ai;
	match tern_ask::run(Request { omp: crate::omp::command(), ai, ..request }) {
		Ok(End::Used(_) | End::Replied) => ExitCode::SUCCESS,
		Ok(End::Dismissed) => ExitCode::from(130),
		Ok(End::Failed) => ExitCode::FAILURE,
		Err(error) => {
			stencil_trace::errln!(
				"{}",
				stencil_i18n::tr!("cli.ask.tern_ask", error = stencil_i18n::Arg::display(&error),)
			);
			ExitCode::FAILURE
		},
	}
}

/// The directory omp works in: `said`, the directory the prompt is in
/// (`--cwd`), when it names one; else `current`, this process's, which is the
/// prompt's for every shell that changes it (all but PowerShell, whose
/// location is its own: there it is the directory the pane started in);
/// else `home`.
fn workdir(said: &Path, current: Option<PathBuf>, home: PathBuf) -> PathBuf {
	if said.is_absolute() && said.is_dir() {
		return said.to_owned();
	}
	current.filter(|dir| dir.is_dir()).unwrap_or(home)
}

/// The request `args` (after `ask`) make, with defaults from `env`; no omp
/// command yet, and `--cwd` as given (empty without it) for [`workdir`].
fn parse(
	args: impl IntoIterator<Item = String>,
	env: impl Fn(&str) -> Option<String>,
) -> Result<Request, String> {
	let from_env = |name| env(name).filter(|value| !value.trim().is_empty());
	let mut request = Request {
		question: String::new(),
		omp:      None,
		ai:       stencil_ai::AiConfig {
			provider: from_env(PROVIDER_ENV)
				.map(|p| stencil_ai::Provider::parse(&p))
				.unwrap_or_default(),
			fast: true,
			..stencil_ai::AiConfig::default()
		},
		model:    from_env(MODEL_ENV).unwrap_or_else(|| tern_ask::MODEL.to_owned()),
		thinking: from_env(THINKING_ENV).unwrap_or_else(|| tern_ask::THINKING.to_owned()),
		shell:    None,
		last:     None,
		status:   None,
		cwd:      PathBuf::new(),
		out:      None,
	};
	let mut words = Vec::new();
	let mut args = args.into_iter();
	while let Some(arg) = args.next() {
		if arg == "--" {
			words.extend(args.by_ref());
			break;
		}
		let (flag, inline) = match arg.split_once('=') {
			Some((flag, value)) if flag.starts_with("--") => (flag.to_owned(), Some(value.to_owned())),
			_ => (arg.clone(), None),
		};
		let mut value = || {
			inline.clone().or_else(|| args.next()).ok_or_else(|| {
				stencil_i18n::tr!("cli.ask.needs_a_value", flag = stencil_i18n::Arg::display(&flag),)
			})
		};
		match flag.as_str() {
			"--provider" => request.ai.provider = stencil_ai::Provider::parse(&value()?),
			"--model" => request.model = value()?,
			"--thinking" => request.thinking = value()?,
			"--shell" => request.shell = Some(value()?),
			"--last" => request.last = Some(value()?),
			"--status" => {
				let status = value()?;
				request.status = Some(
					status
						.parse()
						.map_err(|_| format!("--status takes a number, not {status:?}"))?,
				);
			},
			"--out" => request.out = Some(PathBuf::from(value()?)),
			"--cwd" => request.cwd = PathBuf::from(value()?),
			_ if flag.starts_with("--") => {
				return Err(stencil_i18n::tr!(
					"cli.ask.unknown_flag",
					flag = stencil_i18n::Arg::display(&flag),
				));
			},
			_ => words.push(arg),
		}
	}
	request.question = words.join(" ");
	Ok(request)
}

#[cfg(test)]
mod tests {
	use super::*;

	fn args(words: &[&str]) -> Vec<String> {
		words.iter().map(|word| (*word).to_owned()).collect()
	}

	#[test]
	fn flags_beat_the_environment_which_beats_the_defaults() {
		let none = |_: &str| None;
		let request = parse(args(&["why", "is", "it", "slow"]), none).unwrap();
		assert_eq!(
			(request.question.as_str(), request.model.as_str(), request.thinking.as_str()),
			("why is it slow", "@smol", "low")
		);
		let env = |name: &str| (name == MODEL_ENV).then(|| String::from("@default"));
		assert_eq!(parse(args(&["x"]), env).unwrap().model, "@default");
		let request = parse(args(&["--model=opus", "--thinking", "high", "x"]), env).unwrap();
		assert_eq!((request.model.as_str(), request.thinking.as_str()), ("opus", "high"));
	}

	#[test]
	fn the_shells_flags_end_at_the_dashes_and_bad_ones_are_named() {
		let none = |_: &str| None;
		let request = parse(
			args(&["--shell", "zsh", "--status", "101", "--last", "cargo b", "--", "--why", "?"]),
			none,
		)
		.unwrap();
		assert_eq!(request.question, "--why ?");
		assert_eq!((request.shell.as_deref(), request.status), (Some("zsh"), Some(101)));
		assert_eq!(request.last.as_deref(), Some("cargo b"));
		assert!(parse(args(&["--status", "x"]), none).is_err());
		assert!(parse(args(&["--colour"]), none).is_err());
		assert!(parse(args(&["--out"]), none).is_err());
	}

	#[test]
	fn omp_works_where_the_prompt_is_never_where_the_shell_started() {
		let root = tempfile::tempdir().expect("tempdir");
		let (home, started, project) =
			(root.path().join("home"), root.path().join("temp"), root.path().join("project"));
		for dir in [&home, &started, &project] {
			std::fs::create_dir(dir).expect("mkdir");
		}
		let place = |said: &Path, current: Option<&Path>| {
			workdir(said, current.map(Path::to_owned), home.clone())
		};
		// PowerShell, `cd`'d into the project, still has its process in the
		// directory the pane started in.
		let given = parse(args(&["--cwd", &project.display().to_string(), "x"]), |_| None).unwrap();
		assert_eq!(place(&given.cwd, Some(&started)), project);
		// Its location was removed; a relative one says nothing: the pane's
		// start.
		assert_eq!(place(&project.join("gone"), Some(&started)), started);
		assert_eq!(place(Path::new("project"), Some(&started)), started);
		// No `--cwd` (cmd, Git Bash, every Unix shell): the process's.
		let none = parse(args(&["x"]), |_| None).unwrap();
		assert_eq!(place(&none.cwd, Some(&started)), started);
		// Nor that: home.
		assert_eq!(place(&none.cwd, Some(&root.path().join("gone"))), home);
		assert_eq!(place(&none.cwd, None), home);
	}
}
