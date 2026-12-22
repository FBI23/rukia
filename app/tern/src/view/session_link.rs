//! Links to omp sessions.
//!
//! Copy link to chat (an omp chat's pane menu, its tab's menu, the palette,
//! ⌥⇧⌘C) puts `tern://omp?…` ([`Link`]) on the clipboard: as text,
//! and as a link named after the chat for notes that keep rich text. The
//! link names the session file omp reported (what `omp --resume` takes) and
//! the pane it ran in, by its daemon's id, with its host by name when that
//! is not this machine.
//!
//! The system hands Tern the link when it is opened later ([`open_url`]),
//! often as it launches Tern: the link then waits for what it names
//! ([`open_held`]), this machine's daemon and, for a session on another
//! host, that host's daemon attached with its panes listed, so the session
//! the launch restores there does not stay in front; a host that cannot be
//! reached says so. Tern comes forward on the pane running that session,
//! wherever its tab moved since: in this window, else (a session on this
//! machine) in the one
//! the daemon says holds it, which a worker asks it to show
//! ([`Show::Pane`]). Once no pane runs the session any more, it resumes in
//! a new tab (`omp --resume`) in a session on its host, once the user
//! agrees: any page or document can offer the link
//! ([`super::ask::resume_session`]). A session omp keeps on this machine
//! (its file is in omp's own sessions folder, where nothing from outside
//! puts one) resumes without the question. A link that names no session
//! file (an omp that never reported one) finds the pane it ran in while
//! that still shows an omp chat.

use std::path::{Path, PathBuf};

use flume::{Receiver, TryRecvError};
use stencil_i18n::tr;
use stencil_kit::ToastLevel;
use stencil_window::ClipboardData;

use super::{Tern, services::Capability};
use crate::{
	daemon::{
		client::Client,
		wire::{ClientKind, PaneInfo, Show},
	},
	session::{
		Launch, Pane,
		hosts::{self, HostId, LOCAL},
	},
	themes,
};

/// What a link starts with: Tern's scheme and the `omp` host.
const PREFIX: &str = "tern://omp";
/// What a generic session link starts with (`tern://session?v=1&kind=acp&...`).
const SESSION_PREFIX: &str = "tern://session";
/// The link format's version (`v`).
const VERSION: &str = "1";
/// The longest link read.
const MAX_LINK: usize = 8 << 10;

/// What kind of agent session a [`Link`] names.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LinkKind {
	/// An omp session (`tern://omp?v=1&...`).
	Omp,
	/// An ACP chat session (`tern://session?v=1&kind=acp&agent=<id>&...`).
	Acp {
		/// The ACP agent id (`claude`, `codex`, custom id, ...).
		agent: String,
	},
}

/// A link to an agent session:
/// - `tern://omp?v=1&pane=<id>[&session=<file>][&host=<name>]`
/// - `tern://session?v=1&kind=acp&agent=<id>&pane=<id>[&session=<id>][&
///   host=<name>]`
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
	/// Whether this link targets an omp or ACP session.
	pub kind:    LinkKind,
	/// The pane the session ran in, as its daemon numbers it.
	pub pane:    u64,
	/// The session file/id, when reported.
	pub session: Option<String>,
	/// The host the session ran on, by name; `None`: this machine.
	pub host:    Option<String>,
}

impl Link {
	/// Reads a link; `None` for anything but a well-formed `tern://omp` or
	/// `tern://session` link of [`VERSION`].
	pub fn parse(url: &str) -> Option<Self> {
		let url = url.trim();
		if url.len() > MAX_LINK || !is_link(url) {
			return None;
		}
		let is_session_url = matches_prefix(url, SESSION_PREFIX);
		let parsed = url::Url::parse(url).ok()?;
		let (mut version, mut pane, mut session, mut host) = (None, None, None, None);
		let (mut kind_name, mut agent) = (None, None);
		for (key, value) in parsed.query_pairs() {
			match &*key {
				"v" => version = Some(value.into_owned()),
				"kind" => kind_name = Some(value.into_owned()),
				"agent" => agent = Some(value.trim().to_owned()).filter(|a| !a.is_empty()),
				"pane" => pane = value.parse::<u64>().ok().filter(|&p| hosts::native(p) == p),
				"session" => session = Some(value.into_owned()).filter(|s| !s.is_empty()),
				"host" => host = Some(value.trim().to_owned()).filter(|h| !h.is_empty()),
				_ => {},
			}
		}
		if version.as_deref() != Some(VERSION) {
			return None;
		}
		let kind = if is_session_url {
			match kind_name.as_deref() {
				Some("acp") => {
					let agent = agent?;
					if !crate::daemon::valid_acp_agent(&agent) {
						return None;
					}
					LinkKind::Acp { agent }
				},
				Some("omp") | None => LinkKind::Omp,
				_ => return None,
			}
		} else {
			LinkKind::Omp
		};
		let session = match &kind {
			LinkKind::Omp => session.and_then(|s| crate::daemon::session_file(&s).map(str::to_owned)),
			LinkKind::Acp { .. } => session.filter(|s| !s.chars().any(char::is_control)),
		};
		Some(Self { kind, pane: pane?, session, host })
	}

	/// The link as text.
	pub fn to_url(&self) -> String {
		let mut query = url::form_urlencoded::Serializer::new(String::new());
		query.append_pair("v", VERSION);
		let prefix = match &self.kind {
			LinkKind::Omp => PREFIX,
			LinkKind::Acp { agent } => {
				query.append_pair("kind", "acp").append_pair("agent", agent);
				SESSION_PREFIX
			},
		};
		query.append_pair("pane", &self.pane.to_string());
		if let Some(session) = &self.session {
			query.append_pair("session", session);
		}
		if let Some(host) = &self.host {
			query.append_pair("host", host);
		}
		format!("{prefix}?{}", query.finish())
	}
}

/// Whether `url` starts with `prefix` (case-insensitive) followed by end, `?`,
/// or `/`.
fn matches_prefix(url: &str, prefix: &str) -> bool {
	let url = url.trim();
	url.get(..prefix.len())
		.is_some_and(|head| head.eq_ignore_ascii_case(prefix))
		&& matches!(url.as_bytes().get(prefix.len()), None | Some(b'?' | b'/'))
}

/// Whether `url` is meant as a session link (whatever is wrong with it):
/// `tern://omp` or `tern://session` in any case, with or without a query.
fn is_link(url: &str) -> bool {
	matches_prefix(url, PREFIX) || matches_prefix(url, SESSION_PREFIX)
}

/// The daemon lookups under way ([`open_url`] of a session not in this
/// window).
#[derive(Default)]
pub struct Lookups {
	/// Each worker's answer, with the link it looked up.
	asks: Vec<Receiver<(Link, Found)>>,
	/// Links that came before what they name could show ([`open_held`]):
	/// while this machine's daemon could still replace the launch's tabs,
	/// or their host was on its way.
	held: Vec<Link>,
}

pub(in crate::view) fn install(app: &mut Tern) {
	app.subscribe(app.stage.root(), &[Capability::SessionLink], poll);
}

/// What the daemon said of a link's session.
enum Found {
	/// A window on this machine holds its pane and was asked to show it.
	Shown,
	/// No pane runs it any more.
	Gone,
	/// The daemon could not be asked, or no window took the ask.
	Failed(String),
}

/// Whether pane `pane` runs a linkable agent chat (omp or ACP).
fn runs_omp(pane: &Pane) -> bool {
	pane.term.is_some()
		&& (pane.shows_omp() || pane.omp_session().is_some() || pane.acp_session().is_some())
}

/// The pane of the active tab a link names: the focused one when it runs
/// omp, else the tab's first that does (Copy link to chat's from the tab
/// menu, the palette and its keys).
pub fn tab_pane(app: &Tern) -> Option<u64> {
	let tab = app.session.tab()?;
	std::iter::once(tab.focus)
		.chain(tab.root.leaves())
		.find(|&id| shows(app, id))
}

/// Whether pane `id` runs an omp chat a link can name (the pane menu offers
/// Copy link to chat).
pub fn shows(app: &Tern, id: u64) -> bool {
	app.session.pane(id).is_some_and(runs_omp)
}

/// Whether tab `id` has a pane running an omp chat (its tab menu offers
/// Copy link to chat).
pub fn tab_shows(app: &Tern, id: u64) -> bool {
	app.session
		.tab_by_id(id)
		.is_some_and(|tab| tab.root.leaves().into_iter().any(|pane| shows(app, pane)))
}

/// The link to pane `id`'s omp or ACP session; `None` when it runs none.
fn link_of(app: &Tern, id: u64) -> Option<Link> {
	let pane = app.session.pane(id).filter(|p| runs_omp(p))?;
	let host = hosts::host_of(id);
	let (kind, session) = if let Some(acp) = pane.acp_session() {
		let (agent, sid) = acp
			.split_once(':')
			.map_or((acp, None), |(a, s)| (a, Some(s.to_owned())));
		(LinkKind::Acp { agent: agent.to_owned() }, sid)
	} else {
		(LinkKind::Omp, pane.omp_session().map(str::to_owned))
	};
	Some(Link {
		kind,
		pane: hosts::native(id),
		session,
		host: (host != LOCAL)
			.then(|| app.session.host(host).map(|h| h.name.clone()))
			.flatten(),
	})
}

/// Copies the link to the active tab's omp session ([`tab_pane`]): the
/// link as text, and a link named after the chat as HTML; a toast says so.
pub fn copy(app: &mut Tern) {
	let Some(id) = tab_pane(app) else {
		return;
	};
	let Some(link) = link_of(app, id) else {
		return;
	};
	let url = link.to_url();
	let name = app.session.pane(id).map_or_default(Pane::label);
	let html = format!("<a href=\"{}\">{}</a>", escape_html(&url), escape_html(&name));
	app.system.set_clipboard(ClipboardData {
		text: Some(url),
		html: Some(html),
		..ClipboardData::default()
	});
	let sub = if link.session.is_some() {
		name
	} else {
		tr!("stage.session_link.omp_has_not_named_its_session_yet").into_owned()
	};
	stencil_kit::toast(&mut app.ui, &tr!("stage.session_link.copied_link_to_session"), &sub);
}

/// `text` with HTML's markup characters escaped, for an element's text or a
/// quoted attribute.
fn escape_html(text: &str) -> String {
	let mut out = String::with_capacity(text.len());
	for c in text.chars() {
		match c {
			'&' => out.push_str("&amp;"),
			'<' => out.push_str("&lt;"),
			'>' => out.push_str("&gt;"),
			'"' => out.push_str("&quot;"),
			_ => out.push(c),
		}
	}
	out
}

/// Comes back to the omp session a link names, which the system opened;
/// `false` for any other link.
pub fn open_url(app: &mut Tern, url: &str) -> bool {
	if !is_link(url) {
		return false;
	}
	if let Some(link) = Link::parse(url) {
		open(app, link);
	} else {
		tracing::warn!(url, "not a session link Tern takes");
		stencil_kit::toast_level(
			&mut app.ui,
			ToastLevel::Error,
			&tr!("stage.session_link.tern_can_t_open_this_link"),
			&tr!("stage.session_link.it_is_not_a_link_to_an"),
		);
	}
	app.render();
	true
}

/// Brings Tern forward on the pane running `link`'s session, asks the
/// daemon for it when this window holds none, else resumes it. A link
/// whose session cannot show yet waits ([`open_held`]).
fn open(app: &mut Tern, link: Link) {
	// A launch's link comes before the window attached: neither the daemon,
	// the tabs it keeps nor the hosts it reconnects were asked yet.
	if !app.session.local_settled() {
		app.desktop.session_links.held.push(link);
		return;
	}
	let host = match &link.host {
		None => LOCAL,
		Some(name) => {
			let Some(host) = app.session.hosts().iter().find(|h| h.name == *name) else {
				stencil_kit::toast_level(
					&mut app.ui,
					ToastLevel::Error,
					&tr!("stage.session_link.not_connected_to", name = AsRef::<str>::as_ref(&name)),
					&tr!("stage.session_link.connect_to_it_in_this_window_then"),
				);
				return;
			};
			// Its sessions, the one the link names among them, show once its
			// daemon attached and listed its panes: the session a relaunch
			// shows there first must not stay in front.
			if app.session.host_arriving(host.id) {
				app.desktop.session_links.held.push(link);
				return;
			}
			if host.link.client().is_none() {
				let why = host.link.state.describe();
				stencil_kit::toast_level(
					&mut app.ui,
					ToastLevel::Error,
					&tr!("stage.session_link.couldn_t_reach", name = AsRef::<str>::as_ref(&name)),
					&why,
				);
				return;
			}
			host.id
		},
	};
	if let Some(id) = find(app, host, &link) {
		super::notices::bring_forward(app, Some(id));
		return;
	}
	// Another window may hold it, or this one before it heard of it.
	if host == LOCAL && app.session.attached() {
		ask_daemon(app, link);
		return;
	}
	match &link.kind {
		LinkKind::Omp => resume(app, host, link.session.as_deref()),
		LinkKind::Acp { agent } => resume_acp(app, host, agent, link.session.as_deref()),
	}
}

/// Follows the links [`open`] held back once this machine's daemon settled;
/// a link to another host's session waits on until that host attached and
/// listed its panes, or failed.
pub(in crate::view) fn open_held(app: &mut Tern) {
	if app.desktop.session_links.held.is_empty() || !app.session.local_settled() {
		return;
	}
	let held = std::mem::take(&mut app.desktop.session_links.held);
	let count = held.len();
	for link in held {
		open(app, link);
	}
	// Only a link that went somewhere changed what shows; one still waiting
	// asks for no frame.
	if app.desktop.session_links.held.len() < count {
		app.render();
	}
}

/// The pane of this window on host `host` whose running omp has `link`'s
/// session (the pane it ran in first), else, for a link naming none, that
/// pane while it shows an omp chat.
fn find(app: &Tern, host: HostId, link: &Link) -> Option<u64> {
	let ran_in = hosts::tagged(host, link.pane);
	let mut panes = app
		.session
		.panes
		.iter()
		.filter(|p| hosts::host_of(p.id) == host && p.term.is_some());
	match (&link.kind, &link.session) {
		(LinkKind::Acp { agent }, Some(session)) => {
			let full = format!("{agent}:{session}");
			panes
				.filter(|p| p.acp_session() == Some(full.as_str()))
				.min_by_key(|p| p.id != ran_in)
				.map(|p| p.id)
		},
		(LinkKind::Omp, Some(session)) => panes
			.filter(|p| p.omp_session() == Some(session.as_str()))
			.min_by_key(|p| p.id != ran_in)
			.map(|p| p.id),
		(_, None) => panes.find(|p| p.id == ran_in && runs_omp(p)).map(|p| p.id),
	}
}

/// Asks this machine's daemon on a worker for the pane running `link`'s
/// session and has the window holding it show it; [`poll`] takes the
/// answer.
fn ask_daemon(app: &mut Tern, link: Link) {
	let (tx, rx) = flume::bounded(1);
	let wake = app.service_wake(Capability::SessionLink);
	let spawned = stencil_thread::Builder::new("tern-session-link", stencil_thread::Qos::User)
		.spawn(move || {
			let _span = tracing::debug_span!("session_link_lookup").entered();
			let found = look_up(&link);
			if tx.send((link, found)).is_ok() {
				wake.wake();
			}
		});
	match spawned {
		Ok(_) => app.desktop.session_links.asks.push(rx),
		Err(error) => {
			tracing::warn!(%error, "cannot start the session link lookup");
			stencil_kit::toast_level(
				&mut app.ui,
				ToastLevel::Error,
				&tr!("stage.session_link.couldn_t_find_the_session"),
				&error.to_string(),
			);
		},
	}
}

/// What this machine's daemon says of `link`'s session, having the window
/// holding its pane show it ([`Show::Pane`]: only command lines and the
/// tray may ask, so the worker connects as one). Blocks.
fn look_up(link: &Link) -> Found {
	let Some(socket) = crate::daemon::socket_path() else {
		return Found::Failed(
			tr!("stage.session_link.no_directory_for_the_daemon_s_socket").into_owned(),
		);
	};
	let client = match Client::connect_as(&socket, ClientKind::Cli, "") {
		Ok((client, _)) => client,
		Err(error) => return Found::Failed(error.to_string()),
	};
	let inspect = match client.inspect() {
		Ok(inspect) => inspect,
		Err(error) => return Found::Failed(error.to_string()),
	};
	let Some(pane) = running(&inspect.panes, link) else {
		return Found::Gone;
	};
	match client.show(Show::Pane(pane)) {
		Ok(true) => Found::Shown,
		Ok(false) => {
			Found::Failed(tr!("stage.session_link.no_tern_window_took_the_session").into_owned())
		},
		Err(error) => Found::Failed(error),
	}
}

/// The pane among a daemon's `panes` whose program still runs `link`'s
/// session (the pane it ran in first), else, for a link naming none, that
/// pane while its program runs.
fn running(panes: &[PaneInfo], link: &Link) -> Option<u64> {
	let mut live = panes.iter().filter(|p| p.exited.is_none());
	match (&link.kind, &link.session) {
		(LinkKind::Acp { agent }, Some(session)) => {
			let full = format!("{agent}:{session}");
			live
				.filter(|p| p.acp_session.as_deref() == Some(full.as_str()))
				.min_by_key(|p| p.pane != link.pane)
				.map(|p| p.pane)
		},
		(LinkKind::Omp, Some(session)) => live
			.filter(|p| p.omp_session_file.as_deref() == Some(session.as_str()))
			.min_by_key(|p| p.pane != link.pane)
			.map(|p| p.pane),
		(_, None) => live.find(|p| p.pane == link.pane).map(|p| p.pane),
	}
}

/// Takes the daemon's answers ([`ask_daemon`]): a session no pane runs any
/// more resumes here.
fn poll(app: &mut Tern) {
	let mut answers = Vec::new();
	app.desktop
		.session_links
		.asks
		.retain(|rx| match rx.try_recv() {
			Ok(answer) => {
				answers.push(answer);
				false
			},
			Err(TryRecvError::Empty) => true,
			Err(TryRecvError::Disconnected) => false,
		});
	for (link, found) in answers {
		match found {
			Found::Shown => {},
			Found::Gone => match &link.kind {
				LinkKind::Omp => resume(app, LOCAL, link.session.as_deref()),
				LinkKind::Acp { agent } => resume_acp(app, LOCAL, agent, link.session.as_deref()),
			},
			Found::Failed(error) => {
				tracing::warn!(%error, "cannot look up a session link in the daemon");
				stencil_kit::toast_level(
					&mut app.ui,
					ToastLevel::Error,
					&tr!("stage.session_link.couldn_t_find_the_session"),
					&error,
				);
			},
		}
		app.render();
	}
}

/// Validates an ACP link target and asks the user before resuming it in a
/// new tab on `host`.
fn resume_acp(app: &mut Tern, host: HostId, agent: &str, session: Option<&str>) {
	let Some(session) = session else {
		stencil_kit::toast_level(
			&mut app.ui,
			ToastLevel::Error,
			&tr!("stage.session_link.the_chat_is_gone"),
			"Its block closed before the agent reported a session id.",
		);
		return;
	};
	if resumable_acp(app, host, agent, session).is_some() {
		let on = host_label(app, host);
		super::ask::resume_acp_session(app, host, agent.to_owned(), session.to_owned(), &on);
	}
}

/// Resumes ACP session `(agent, session)` in a new tab on `host` after the
/// user confirmed the link prompt.
pub fn resume_acp_confirmed(app: &mut Tern, host: HostId, agent: &str, session: &str) {
	let Some((space, line)) = resumable_acp(app, host, agent, session) else {
		return;
	};
	if let Some(space) = space {
		app.session.switch_space(space);
	}
	app.session
		.new_tab_with(Launch { command: Some(line), ..Launch::default() });
	stencil_kit::toast(
		&mut app.ui,
		&tr!("stage.session_link.resumed_the_session"),
		&tr!("stage.session_link.its_block_had_closed"),
	);
	super::notices::bring_forward(app, None);
}

/// Validates and shell-quotes an ACP resume command for `host`.
fn resumable_acp(
	app: &mut Tern,
	host: HostId,
	agent: &str,
	session: &str,
) -> Option<(Option<u64>, String)> {
	let on = host_label(app, host);
	let fail = |app: &mut Tern, title: &str, why: &str| {
		stencil_kit::toast_level(&mut app.ui, ToastLevel::Error, title, why);
	};
	if !crate::daemon::valid_acp_agent(agent) {
		let why = tr!("stage.session_link.unknown_agent_detail", agent = AsRef::<str>::as_ref(agent));
		fail(app, &tr!("stage.session_link.unknown_agent"), &why);
		return None;
	}
	if host == LOCAL && !app.session.agents.list().iter().any(|a| a.id == agent) {
		let why = tr!("stage.session_link.unknown_agent_detail", agent = AsRef::<str>::as_ref(agent));
		fail(app, &tr!("stage.session_link.unknown_agent"), &why);
		return None;
	}
	let space = if hosts::host_of(app.session.space) == host {
		None
	} else {
		let Some(space) = app.session.host_spaces(host).first().map(|s| s.id) else {
			let why = &tr!("stage.session_link.host_no_session");
			fail(app, &tr!("stage.session_link.couldn_t_resume_the_session"), why);
			return None;
		};
		Some(space)
	};
	let shell = shell_on(app, host);
	let Some(line) = crate::daemon::typed_resume_acp(shell.as_deref(), agent, session) else {
		let target = format!("{agent}:{session}");
		let why = tr!(
			"stage.session_link.tern_doesn_t_know_how_s_shell",
			on = AsRef::<str>::as_ref(&on),
			file = stencil_i18n::Arg::display(&target),
		);
		fail(app, &tr!("stage.session_link.couldn_t_resume_the_session"), &why);
		return None;
	};
	Some((space, line))
}

/// Resumes omp session file `session` in a new tab on host `host`
/// ([`resume_confirmed`]): at once when omp keeps the file on this machine
/// ([`kept_by_omp`]), else once the user agrees
/// ([`super::ask::resume_session`]). A toast says why when there is nothing
/// to resume.
fn resume(app: &mut Tern, host: HostId, session: Option<&str>) {
	let Some(file) = session else {
		stencil_kit::toast_level(
			&mut app.ui,
			ToastLevel::Error,
			&tr!("stage.session_link.the_chat_is_gone"),
			&tr!("stage.session_link.its_block_closed_and_omp_never_said"),
		);
		return;
	};
	if host == LOCAL && kept_by_omp(app, file) {
		resume_confirmed(app, host, file);
	} else if resumable(app, host, file).is_some() {
		let on = host_label(app, host);
		super::ask::resume_session(app, host, file.to_owned(), &on);
	}
}

/// Whether omp keeps session file `file` of this machine: it lies in the
/// sessions folder of omp's agent directory (the omp folder setting's, else
/// the environment's: [`themes::Source::find`]) or of the named profile
/// whose folder its path is in.
///
/// Only this user's programs write there, never a page or a download, so a
/// link to such a file needs no question.
fn kept_by_omp(app: &Tern, file: &str) -> bool {
	let profile = Path::new(file)
		.components()
		.skip_while(|c| c.as_os_str() != "profiles")
		.nth(1)
		.and_then(|c| c.as_os_str().to_str())
		.and_then(themes::Source::named);
	let agents = [themes::Source::find(&app.session.settings.omp_dir), profile];
	in_sessions(Path::new(file), agents.into_iter().flatten().map(|omp| omp.dir))
}

/// Whether `file` exists inside the `sessions` folder of one of the omp
/// agent directories `agents`, symbolic links and `..` resolved.
fn in_sessions(file: &Path, agents: impl IntoIterator<Item = PathBuf>) -> bool {
	let Ok(file) = file.canonicalize() else {
		return false;
	};
	agents.into_iter().any(|agent| {
		agent
			.join("sessions")
			.canonicalize()
			.is_ok_and(|sessions| file.starts_with(sessions))
	})
}

/// Resumes omp session file `file` in a new tab of a session on host
/// `host`, the user having agreed to the link's question or the link
/// needing none.
///
/// The session is the current one when it is that host's; Tern is brought
/// forward. A toast says why when it no longer can.
pub fn resume_confirmed(app: &mut Tern, host: HostId, file: &str) {
	let Some((space, line)) = resumable(app, host, file) else {
		return;
	};
	if let Some(space) = space {
		app.session.switch_space(space);
	}
	app.session
		.new_tab_with(Launch { command: Some(line), ..Launch::default() });
	stencil_kit::toast(
		&mut app.ui,
		&tr!("stage.session_link.resumed_the_session"),
		&tr!("stage.session_link.its_block_had_closed"),
	);
	super::notices::bring_forward(app, None);
}

/// How omp session file `file` resumes on host `host`: the session to
/// switch to first (`None`: the current one) and the line its shell is
/// typed. `None`, a toast saying why, when the file is gone, the host has
/// no session open in this window or Tern can't quote for its shell.
fn resumable(app: &mut Tern, host: HostId, file: &str) -> Option<(Option<u64>, String)> {
	let on = host_label(app, host);
	let fail = |app: &mut Tern, title: &str, why: &str| {
		stencil_kit::toast_level(&mut app.ui, ToastLevel::Error, title, why);
	};
	if host == LOCAL && !Path::new(file).is_file() {
		fail(
			app,
			&tr!("stage.session_link.the_session_is_gone"),
			&tr!(
				"stage.session_link.is_no_longer_on",
				file = stencil_i18n::Arg::display(&file),
				on = AsRef::<str>::as_ref(&on),
			),
		);
		return None;
	}
	let space = if hosts::host_of(app.session.space) == host {
		None
	} else {
		let Some(space) = app.session.host_spaces(host).first().map(|s| s.id) else {
			let why = &tr!("stage.session_link.host_no_session");
			fail(app, &tr!("stage.session_link.couldn_t_resume_the_session"), why);
			return None;
		};
		Some(space)
	};
	let shell = shell_on(app, host);
	let Some(line) = crate::cloud::resume_line(shell.as_deref(), file) else {
		let why = tr!(
			"stage.session_link.tern_doesn_t_know_how_s_shell",
			on = AsRef::<str>::as_ref(&on),
			file = stencil_i18n::Arg::display(&file),
		);
		fail(app, &tr!("stage.session_link.couldn_t_resume_the_session"), &why);
		return None;
	};
	Some((space, line))
}

/// The login shell a new block on host `host` runs, as its setting names
/// it: this window's for this machine (empty: the baked one), a remote
/// host's as its daemon said. `None`, a shell Tern doesn't know, while a
/// remote host's is unknown, which its own default (an empty setting) is
/// too.
fn shell_on(app: &Tern, host: HostId) -> Option<String> {
	if host == LOCAL {
		return Some(app.session.settings.shell.clone());
	}
	let prefs = app.session.host(host)?.prefs.as_ref()?;
	let shell = &prefs.settings.as_ref()?.shell;
	(!shell.is_empty()).then(|| shell.clone())
}

/// How prose names host `host` mid-sentence: [`hosts::THIS_MACHINE`] or its
/// name.
fn host_label(app: &Tern, host: HostId) -> String {
	match app.session.host(host) {
		Some(h) if host != LOCAL => h.name.clone(),
		_ => hosts::this_machine().into_owned(),
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	/// A link reads back as it was written, whatever its session file and
	/// host hold; a link of another version, without a pane or not Tern's
	/// reads as none, and a session that is no session file is dropped.
	#[test]
	fn links_round_trip_and_reject_what_they_cannot_find() {
		let link = Link {
			kind:    LinkKind::Omp,
			pane:    42,
			session: Some(String::from("/Users/me/.omp/agent/sessions/a b&c/1_x.jsonl")),
			host:    Some(String::from("build box")),
		};
		assert_eq!(Link::parse(&link.to_url()), Some(link));
		let acp = Link {
			kind:    LinkKind::Acp { agent: String::from("claude") },
			pane:    11,
			session: Some(String::from("sess_123")),
			host:    Some(String::from("dev")),
		};
		assert_eq!(Link::parse(&acp.to_url()), Some(acp));
		assert_eq!(
			Link::parse("tern://session?v=1&kind=acp&pane=7"),
			None,
			"ACP links require agent id"
		);
		assert_eq!(
			Link::parse("tern://session?v=1&kind=acp&pane=1&session=y&agent=x%3Bcurl%20evil%7Csh"),
			None,
			"ACP links reject shell metacharacters in agent id"
		);
		assert_eq!(
			Link::parse("tern://session?v=1&kind=acp&pane=1&session=y&agent=a%20b"),
			None,
			"ACP links reject spaces in agent id"
		);
		let local = Link { kind: LinkKind::Omp, pane: 7, session: None, host: None };
		assert_eq!(local.to_url(), "tern://omp?v=1&pane=7");
		assert_eq!(Link::parse("TERN://OMP?v=1&pane=7"), Some(local));
		assert_eq!(Link::parse("tern://omp?v=2&pane=7"), None);
		assert_eq!(Link::parse("tern://omp?v=1"), None);
		assert_eq!(Link::parse("tern://pair?v=1&pane=7"), None);
		assert!(!is_link("tern://ompx?v=1"));
		assert_eq!(
			Link::parse("tern://omp?v=1&pane=7&session=relative.jsonl").map(|l| l.session),
			Some(None)
		);
	}

	/// Only a file that really lies in an agent directory's sessions folder
	/// is omp's: not one beside the folder, one reached through `..`, or one
	/// a symbolic link inside it points to.
	#[cfg(unix)]
	#[test]
	fn only_files_inside_a_sessions_folder_are_omps() {
		let tmp = tempfile::tempdir().expect("tmp");
		let agent = tmp.path().join("agent");
		let project = agent.join("sessions/project");
		std::fs::create_dir_all(&project).expect("a sessions folder");
		let outside = tmp.path().join("planted.jsonl");
		let kept = project.join("1_a.jsonl");
		for file in [&outside, &kept] {
			std::fs::write(file, "{}\n").expect("a session file");
		}
		let linked = project.join("2_link.jsonl");
		std::os::unix::fs::symlink(&outside, &linked).expect("a link");
		let omps = |file: &Path| in_sessions(file, [agent.clone()]);
		assert!(omps(&kept));
		assert!(!omps(&outside));
		assert!(!omps(&agent.join("sessions/../../planted.jsonl")), "`..` leaves the folder");
		assert!(!omps(&linked), "a link out of the folder");
		assert!(!omps(&project.join("gone.jsonl")), "no such file");
	}

	/// The daemon's pane running the session is found wherever it moved
	/// (the pane it ran in first); an ended one is not.
	#[test]
	fn the_running_pane_is_the_one_with_the_session() {
		let info = |pane, file: Option<&str>, exited| PaneInfo {
			pane,
			program: String::from("/bin/zsh"),
			args: Vec::new(),
			cwd: String::from("/tmp"),
			cols: 80,
			rows: 24,
			width: 0,
			height: 0,
			exited,
			identity: crate::daemon::identity::Identity::local(),
			keep_open: false,
			title: String::new(),
			followed: false,
			omp_session_file: file.map(str::to_owned),
			acp_session: None,
			quiet_ms: 0,
			working: false,
			hibernated: false,
			can_sleep: false,
			keep_awake: false,
		};
		let file = "/s/1.jsonl";
		let link =
			Link { kind: LinkKind::Omp, pane: 3, session: Some(file.to_owned()), host: None };
		let panes = [info(5, Some(file), None), info(3, Some("/s/2.jsonl"), None)];
		assert_eq!(running(&panes, &link), Some(5));
		assert_eq!(running(&[info(5, Some(file), Some(0))], &link), None);
		let unnamed = Link { session: None, ..link };
		assert_eq!(running(&panes, &unnamed), Some(3));

		// ACP session lookup uses PaneInfo::acp_session and ignores exited panes.
		let mut acp_pane = info(9, None, None);
		acp_pane.acp_session = Some(String::from("claude:sess_9"));
		let mut acp_exited = info(10, None, Some(0));
		acp_exited.acp_session = Some(String::from("claude:sess_9"));
		let acp_link = Link {
			kind:    LinkKind::Acp { agent: String::from("claude") },
			pane:    2,
			session: Some(String::from("sess_9")),
			host:    None,
		};
		assert_eq!(running(&[acp_exited, acp_pane], &acp_link), Some(9));
	}

	#[test]
	fn typed_resume_acp_quotes_shell_metacharacters_and_rejects_bad_agents() {
		assert_eq!(crate::daemon::typed_resume_acp(Some("/bin/zsh"), "claude;evil", "abc"), None);
		let quoted = crate::daemon::typed_resume_acp(Some("/bin/zsh"), "claude", "sess'1;id");
		assert_eq!(quoted, None, "parse_acp_session rejects unsafe characters in session id");
		let safe = crate::daemon::typed_resume_acp(Some("/bin/zsh"), "claude", "sess_1-ok");
		assert!(
			safe
				.as_deref()
				.is_some_and(|s| s.contains("acp --resume 'claude:sess_1-ok'")),
			"{safe:?}"
		);
		let fish = crate::daemon::typed_resume_acp(Some("/usr/bin/fish"), "claude", "sess_1-ok");
		assert!(
			fish
				.as_deref()
				.is_some_and(|s| s.contains("acp --resume 'claude:sess_1-ok'")),
			"{fish:?}"
		);
	}
}
