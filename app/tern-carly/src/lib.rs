//! Carly, Tern's personal assistant, without its UI: an omp agent driven
//! over RPC, her memory and her scheduled tasks.
//!
//! Carly runs on the user's own omp (`omp --mode rpc`, on the model role the
//! host picks, `@smol` by default) with omp's file and shell tools (`read`,
//! `grep`, `bash`, `write`, starting in her workspace) and none of its other
//! coding tools: the host app hands in its own as RPC host tools ([`Tool`];
//! Tern's switch tabs and blocks, read them and type into them), answered
//! through [`Agent::answer`], and Carly brings her memory tools, which run
//! here. omp's realtime voice (`live_start`) talks to the user and delegates to
//! the same agent, so voice requests reach the same tools.
//!
//! ```text
//!  window ──ask/task/voice─▶ Carly ──JSON lines──▶ omp --mode rpc
//!     ▲                         │  ◀── frames ──────┘   (model, sign-ins)
//!     └──── Event (reply, tool calls, alerts, voice) ┘
//! ```
//!
//! - [`event`]: what crosses between Carly and her window (tools, calls,
//!   answers, [`Event`]s), on every target.
//! - [`rpc`]: the child process and its line protocol.
//! - [`agent`]: [`Agent`], the queue of work, turns and events.
//! - [`memory`]: the workspace of Markdown files (openclaw's layout).
//! - [`heartbeat`]: the periodic check's prompt and all-clear contract.
//! - [`schedule`]: persistent task definitions, triggers and run history.
//! - [`remote`]: a hosted Carly's API as data, on every target.
//! - [`worker`]: a hosted Carly on a thread of her own, for a daemon.
//! - [`prompt`]: the system prompt, the voice's instructions, requests, and
//!   their parsing back into what the host wrapped around them.
//! - [`history`]: the conversation omp keeps, read back as exchanges for the
//!   window to show.
//!
//! The engine ([`agent`], [`rpc`], [`memory`], [`worker`]) needs threads,
//! processes and a disk, so it is not built for wasm32; the window's types
//! build everywhere.

mod i18n;

#[cfg(native)]
pub mod agent;
#[cfg(native)]
pub mod backend;
pub mod event;
pub mod heartbeat;
pub mod history;
#[cfg(native)]
pub mod memory;
pub mod prompt;
pub mod remote;
#[cfg(native)]
pub mod rpc;
pub mod schedule;
#[cfg(native)]
pub mod worker;

#[cfg(native)]
pub use agent::{Agent, Config, IDLE};
pub use event::{
	Answer, Attachment, Call, Dictation, Event, Image, Origin, Tool, ToolState, Voice,
};
pub use history::{Exchange, Step};
pub use prompt::{Asked, Mention, MentionKind, Request};
#[cfg(native)]
pub use rpc::Launcher;
pub use schedule::{By, Days, Outcome, Run, Schedule, ScheduleError, Task, TaskId, When};
