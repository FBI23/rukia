//! Shared host-tool RPC helpers for bridging assistant tool calls over frame
//! channels (shared by interactive prompt and assistant backends).

use std::{
	collections::HashMap,
	sync::{
		Arc,
		atomic::{AtomicBool, Ordering},
	},
	time::Duration,
};

use flume::{Receiver, RecvTimeoutError, Sender};
use parking_lot::Mutex;
use serde_json::{Value, json};
use stencil_thread::{Builder, Qos};

use crate::{ToolDef, ToolResult};

/// Parses a JSON host tool schema into a [`ToolDef`].
#[must_use]
pub fn to_tool_def(raw: &Value) -> ToolDef {
	ToolDef {
		name:        raw
			.get("name")
			.and_then(Value::as_str)
			.unwrap_or_default()
			.to_owned(),
		description: raw
			.get("description")
			.and_then(Value::as_str)
			.unwrap_or_default()
			.to_owned(),
		parameters:  raw
			.get("parameters")
			.cloned()
			.unwrap_or_else(|| json!({ "type": "object" })),
	}
}

/// Decodes a `host_tool_result` frame into a [`ToolResult`].
#[must_use]
pub fn parse_tool_result(frame: &Value) -> ToolResult {
	let is_error = frame
		.get("isError")
		.and_then(Value::as_bool)
		.unwrap_or(false);
	let text = frame
		.pointer("/result/content")
		.and_then(Value::as_array)
		.map_or_else(String::new, |items| {
			items
				.iter()
				.filter_map(|item| item.get("text").and_then(Value::as_str))
				.collect::<Vec<_>>()
				.join("\n")
		});
	ToolResult { content: text, is_error }
}

/// Thread-safe map of pending host tool calls awaiting `host_tool_result`
/// frames. Mismatched ids are never dropped.
#[derive(Clone, Default)]
pub struct PendingHostCalls {
	inner: Arc<Mutex<HashMap<String, Sender<ToolResult>>>>,
}

impl PendingHostCalls {
	/// Registers a pending call under `id` and returns the receiver for its
	/// result.
	#[must_use]
	pub fn register(&self, id: String) -> Receiver<ToolResult> {
		let (tx, rx) = flume::bounded(1);
		self.inner.lock().insert(id, tx);
		rx
	}

	/// Delivers a `host_tool_result` frame to the matching pending call.
	/// Returns `true` if a waiting call matched.
	pub fn resolve(&self, frame: &Value) -> bool {
		let target_id = frame.get("id").and_then(Value::as_str).unwrap_or("");
		let result = parse_tool_result(frame);
		let tx = {
			let mut guard = self.inner.lock();
			if target_id.is_empty() {
				guard
					.keys()
					.next()
					.cloned()
					.and_then(|only| guard.remove(&only))
			} else {
				guard.remove(target_id)
			}
		};
		if let Some(tx) = tx {
			let _ = tx.send(result);
			return true;
		}
		false
	}

	/// Cancels every waiting host tool call with a `"cancelled"` error result.
	pub fn cancel_all(&self) {
		let waiters: Vec<_> = self.inner.lock().drain().collect();
		for (_, tx) in waiters {
			let _ = tx.send(ToolResult::err("cancelled"));
		}
	}

	/// Removes a single pending call entry (e.g. on timeout or cancellation).
	pub fn remove(&self, id: &str) {
		self.inner.lock().remove(id);
	}

	/// Waits for `rx` while honoring `turn_cancel` and `shutdown`.
	#[must_use]
	pub fn wait(
		&self,
		id: &str,
		rx: &Receiver<ToolResult>,
		turn_cancel: &AtomicBool,
		shutdown: &AtomicBool,
		poll_interval: Duration,
	) -> ToolResult {
		loop {
			if shutdown.load(Ordering::Relaxed) || turn_cancel.load(Ordering::Relaxed) {
				self.remove(id);
				return ToolResult::err("cancelled");
			}
			match rx.recv_timeout(poll_interval) {
				Ok(res) => return res,
				Err(RecvTimeoutError::Timeout) => {},
				Err(RecvTimeoutError::Disconnected) => {
					self.remove(id);
					return ToolResult::err("cancelled");
				},
			}
		}
	}
}

/// Spawns a lightweight router thread reading control frames from `in_rx`:
/// - `host_tool_result` frames resolve matching entries in `pending`.
/// - `abort` frames set `turn_cancel` and unblock every pending host call.
/// - Every other frame is forwarded intact on the returned command receiver so
///   queries (e.g. history reads) are never dropped during a running turn.
/// - Closing `in_rx` sets sticky `shutdown` and `turn_cancel` flags and
///   unblocks pending calls.
#[must_use]
pub fn spawn_input_router(
	thread_name: &'static str,
	in_rx: Receiver<Value>,
	pending: PendingHostCalls,
	turn_cancel: Arc<AtomicBool>,
	shutdown: Arc<AtomicBool>,
) -> Receiver<Value> {
	let (cmd_tx, cmd_rx) = flume::unbounded();
	let _ = Builder::new(thread_name, Qos::Utility).spawn(move || {
		while let Ok(frame) = in_rx.recv() {
			match frame.get("type").and_then(Value::as_str) {
				Some("host_tool_result") => {
					let _ = pending.resolve(&frame);
				},
				Some("abort") => {
					turn_cancel.store(true, Ordering::Relaxed);
					pending.cancel_all();
				},
				_ => {
					if cmd_tx.send(frame).is_err() {
						break;
					}
				},
			}
		}
		shutdown.store(true, Ordering::Relaxed);
		turn_cancel.store(true, Ordering::Relaxed);
		pending.cancel_all();
	});
	cmd_rx
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn pending_host_calls_ignore_mismatched_ids_and_router_forwards_other_frames() {
		let pending = PendingHostCalls::default();
		let rx = pending.register(String::from("c1"));
		assert!(!pending.resolve(&json!({
			"type": "host_tool_result",
			"id": "wrong",
			"result": { "content": [{ "type": "text", "text": "nope" }] }
		})));
		let (in_tx, in_rx) = flume::unbounded();
		let cancel = Arc::new(AtomicBool::new(false));
		let shutdown = Arc::new(AtomicBool::new(false));
		let cmd_rx = spawn_input_router(
			"test-router",
			in_rx,
			pending.clone(),
			Arc::clone(&cancel),
			Arc::clone(&shutdown),
		);
		in_tx
			.send(json!({ "type": "get_messages", "id": "m1" }))
			.unwrap();
		assert_eq!(
			cmd_rx.recv_timeout(Duration::from_secs(2)).unwrap()["type"],
			"get_messages"
		);
		in_tx
			.send(json!({
				"type": "host_tool_result",
				"id": "c1",
				"result": { "content": [{ "type": "text", "text": "ok" }] }
			}))
			.unwrap();
		let res = pending.wait("c1", &rx, &cancel, &shutdown, Duration::from_millis(20));
		assert_eq!(res, ToolResult::ok("ok"));
		drop(in_tx);
		let deadline = std::time::Instant::now() + Duration::from_secs(2);
		while !shutdown.load(Ordering::Relaxed) {
			assert!(std::time::Instant::now() < deadline, "shutdown flag not set on drop");
			std::thread::sleep(Duration::from_millis(10));
		}
		assert!(cancel.load(Ordering::Relaxed));
	}
}
