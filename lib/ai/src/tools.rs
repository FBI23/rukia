//! Bounded local filesystem and shell tools for direct HTTP backends.

use std::{
	fs,
	io::{BufRead as _, BufReader, Read as _},
	path::{Path, PathBuf},
	process::{Command, Stdio},
	sync::atomic::{AtomicBool, Ordering},
	time::{Duration, Instant},
};

use regex::Regex;
use serde_json::{Value, json};
use stencil_thread::{Builder, Qos};

use crate::{ToolDef, ToolResult};

/// Maximum bytes returned from a single `read` call.
const MAX_READ_BYTES: usize = 64 * 1024;
/// Maximum matches returned from `grep` or `glob`.
const MAX_MATCHES: usize = 100;
/// Maximum directory entries walked by `grep`/`glob`.
const MAX_WALKED: usize = 10_000;
/// Maximum bytes returned from `bash`.
const MAX_OUTPUT_BYTES: usize = 32 * 1024;
/// Hard upper bound on a single `bash` command runtime.
const MAX_BASH_TIMEOUT: Duration = Duration::from_secs(60);
/// Directories skipped during recursive walks.
const SKIP_DIRS: &[&str] = &[".git", "target", "node_modules", ".next", "dist", "build"];

/// Read-only local tool definitions (`read`, `grep`, `glob`).
#[must_use]
pub fn read_only_defs() -> Vec<ToolDef> {
	vec![
		ToolDef {
			name:        String::from("read"),
			description: String::from("Read a UTF-8 text file relative to the working directory."),
			parameters:  json!({
				"type": "object",
				"properties": {
					"path": { "type": "string", "description": "File path to read." },
					"offset": { "type": "integer", "description": "1-based start line." },
					"limit": { "type": "integer", "description": "Maximum lines to return." }
				},
				"required": ["path"]
			}),
		},
		ToolDef {
			name:        String::from("grep"),
			description: String::from("Search files for a regex pattern."),
			parameters:  json!({
				"type": "object",
				"properties": {
					"pattern": { "type": "string", "description": "Regex pattern to match." },
					"path": { "type": "string", "description": "Optional directory or file path." }
				},
				"required": ["pattern"]
			}),
		},
		ToolDef {
			name:        String::from("glob"),
			description: String::from("Find files matching a simple glob pattern (* and ?)."),
			parameters:  json!({
				"type": "object",
				"properties": {
					"pattern": { "type": "string", "description": "Filename or path pattern." },
					"path": { "type": "string", "description": "Optional directory root." }
				},
				"required": ["pattern"]
			}),
		},
	]
}

/// Full local tool definitions (`read`, `grep`, `glob`, `write`, `bash`).
#[must_use]
pub fn assistant_defs() -> Vec<ToolDef> {
	let mut defs = read_only_defs();
	defs.push(ToolDef {
		name:        String::from("write"),
		description: String::from("Write UTF-8 text content to a file."),
		parameters:  json!({
			"type": "object",
			"properties": {
				"path": { "type": "string", "description": "File path to write." },
				"content": { "type": "string", "description": "Full file content." }
			},
			"required": ["path", "content"]
		}),
	});
	defs.push(ToolDef {
		name:        String::from("bash"),
		description: String::from("Run a shell command in the working directory."),
		parameters:  json!({
			"type": "object",
			"properties": {
				"command": { "type": "string", "description": "Shell command line." }
			},
			"required": ["command"]
		}),
	});
	defs
}

/// Executes a built-in local tool if `name` matches one.
#[must_use]
pub fn run(
	cwd: &Path,
	name: &str,
	args: &Value,
	allow_write: bool,
	timeout: Duration,
	cancel: &AtomicBool,
) -> Option<ToolResult> {
	match name {
		"read" => Some(read_file(cwd, args)),
		"grep" => Some(grep(cwd, args)),
		"glob" => Some(glob_files(cwd, args)),
		"write" if allow_write => Some(write_file(cwd, args)),
		"bash" if allow_write => Some(run_bash(cwd, args, timeout, cancel)),
		_ => None,
	}
}

fn resolve_path(cwd: &Path, raw: &str) -> PathBuf {
	let p = Path::new(raw);
	if p.is_absolute() {
		p.to_path_buf()
	} else {
		cwd.join(p)
	}
}

fn read_file(cwd: &Path, args: &Value) -> ToolResult {
	let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
		return ToolResult::err("missing `path`");
	};
	let path = resolve_path(cwd, raw_path);
	let file = match fs::File::open(&path) {
		Ok(file) => file,
		Err(e) => return ToolResult::err(format!("cannot read {}: {e}", path.display())),
	};
	let offset = args
		.get("offset")
		.and_then(Value::as_u64)
		.and_then(|v| usize::try_from(v).ok())
		.unwrap_or(1)
		.max(1);
	let limit = args
		.get("limit")
		.and_then(Value::as_u64)
		.and_then(|v| usize::try_from(v).ok())
		.unwrap_or(400)
		.max(1);
	let mut reader = BufReader::new(file);
	let mut out = String::new();
	let mut line_no = 0usize;
	let mut buf = Vec::new();
	let mut emitted = 0usize;
	let max_line_bytes = MAX_READ_BYTES + 1;
	while emitted < limit {
		buf.clear();
		let read = match reader
			.by_ref()
			.take(max_line_bytes as u64)
			.read_until(b'\n', &mut buf)
		{
			Ok(n) => n,
			Err(e) => return ToolResult::err(format!("cannot read {}: {e}", path.display())),
		};
		if read == 0 {
			break;
		}
		line_no += 1;
		// Drain the remainder of an oversized line before counting the next one.
		let line_truncated = buf.len() >= max_line_bytes && !buf.ends_with(b"\n");
		if line_truncated {
			let mut discard = [0u8; 4096];
			while let Ok(n) = reader.read(&mut discard) {
				if n == 0 || discard[..n].contains(&b'\n') {
					break;
				}
			}
		}
		if line_no < offset {
			continue;
		}
		let trimmed = buf
			.strip_suffix(b"\n")
			.unwrap_or(&buf)
			.strip_suffix(b"\r")
			.unwrap_or_else(|| buf.strip_suffix(b"\n").unwrap_or(&buf));
		let line = String::from_utf8_lossy(trimmed);
		let prefix = format!("{line_no}: ");
		let remaining = MAX_READ_BYTES.saturating_sub(out.len());
		if remaining <= prefix.len() + 1 {
			out.push_str("... [truncated]\n");
			break;
		}
		let body_budget = remaining - prefix.len() - 1;
		out.push_str(&prefix);
		if line.len() > body_budget || line_truncated {
			let end = line.floor_char_boundary(body_budget.min(line.len()));
			out.push_str(&line[..end]);
			out.push_str("\n... [truncated]\n");
			break;
		}
		out.push_str(&line);
		out.push('\n');
		emitted += 1;
	}
	ToolResult::ok(out)
}

fn write_file(cwd: &Path, args: &Value) -> ToolResult {
	let Some(raw_path) = args.get("path").and_then(Value::as_str) else {
		return ToolResult::err("missing `path`");
	};
	let Some(content) = args.get("content").and_then(Value::as_str) else {
		return ToolResult::err("missing `content`");
	};
	let path = resolve_path(cwd, raw_path);
	if let Some(parent) = path.parent()
		&& let Err(e) = fs::create_dir_all(parent)
	{
		return ToolResult::err(format!("cannot create {}: {e}", parent.display()));
	}
	match fs::write(&path, content) {
		Ok(()) => ToolResult::ok(format!("wrote {} bytes to {}", content.len(), path.display())),
		Err(e) => ToolResult::err(format!("cannot write {}: {e}", path.display())),
	}
}

fn read_capped(mut stream: impl std::io::Read, cap: usize) -> (Vec<u8>, bool) {
	let mut out = Vec::with_capacity(cap.min(4096));
	let mut truncated = false;
	let mut chunk = [0u8; 4096];
	loop {
		match stream.read(&mut chunk) {
			Ok(0) => break,
			Ok(n) => {
				if out.len() < cap {
					let take = (cap - out.len()).min(n);
					out.extend_from_slice(&chunk[..take]);
					if take < n {
						truncated = true;
					}
				} else {
					truncated = true;
				}
			},
			Err(_) => break,
		}
	}
	(out, truncated)
}

fn kill_process_group(child: &mut std::process::Child) {
	#[cfg(unix)]
	{
		let pid = child.id();
		if pid > 0 {
			// SAFETY: Sending SIGKILL to the child's own process group
			// (created via `process_group(0)`) has no memory-safety preconditions.
			unsafe {
				libc::kill(-(pid as libc::pid_t), libc::SIGKILL);
			}
		}
	}
	let _ = child.kill();
	let _ = child.wait();
}

fn run_bash(cwd: &Path, args: &Value, timeout: Duration, cancel: &AtomicBool) -> ToolResult {
	let Some(command) = args.get("command").and_then(Value::as_str) else {
		return ToolResult::err("missing `command`");
	};
	let effective_timeout = if timeout.is_zero() {
		MAX_BASH_TIMEOUT
	} else {
		timeout.min(MAX_BASH_TIMEOUT)
	};
	let mut cmd = if cfg!(windows) {
		let mut c = Command::new("cmd");
		c.args(["/C", command]);
		c
	} else {
		let mut c = Command::new("sh");
		c.args(["-c", command]);
		c
	};
	cmd.current_dir(cwd)
		.stdin(Stdio::null())
		.stdout(Stdio::piped())
		.stderr(Stdio::piped());
	#[cfg(unix)]
	{
		use std::os::unix::process::CommandExt as _;
		cmd.process_group(0);
	}
	let mut child = match cmd.spawn() {
		Ok(c) => c,
		Err(e) => return ToolResult::err(format!("cannot run command: {e}")),
	};
	let stdout_handle = child.stdout.take().map(|out| {
		Builder::new("ai-bash-out", Qos::Utility)
			.spawn(move || read_capped(out, MAX_OUTPUT_BYTES))
			.ok()
	});
	let stderr_handle = child.stderr.take().map(|err| {
		Builder::new("ai-bash-err", Qos::Utility)
			.spawn(move || read_capped(err, MAX_OUTPUT_BYTES))
			.ok()
	});
	let deadline = Instant::now() + effective_timeout;
	let status = loop {
		if cancel.load(Ordering::Relaxed) {
			kill_process_group(&mut child);
			let _ = stdout_handle.flatten().map(std::thread::JoinHandle::join);
			let _ = stderr_handle.flatten().map(std::thread::JoinHandle::join);
			return ToolResult::err("command cancelled");
		}
		match child.try_wait() {
			Ok(Some(status)) => break status,
			Ok(None) => {
				if Instant::now() >= deadline {
					kill_process_group(&mut child);
					let _ = stdout_handle.flatten().map(std::thread::JoinHandle::join);
					let _ = stderr_handle.flatten().map(std::thread::JoinHandle::join);
					return ToolResult::err("command timed out");
				}
				std::thread::sleep(Duration::from_millis(20));
			},
			Err(e) => {
				kill_process_group(&mut child);
				return ToolResult::err(format!("cannot wait on command: {e}"));
			},
		}
	};
	let (stdout, out_trunc) = stdout_handle
		.flatten()
		.and_then(|h| h.join().ok())
		.unwrap_or_default();
	let (stderr, err_trunc) = stderr_handle
		.flatten()
		.and_then(|h| h.join().ok())
		.unwrap_or_default();
	let mut text = String::new();
	text.push_str(&String::from_utf8_lossy(&stdout));
	if !stderr.is_empty() {
		if !text.is_empty() {
			text.push('\n');
		}
		text.push_str(&String::from_utf8_lossy(&stderr));
	}
	if text.len() > MAX_OUTPUT_BYTES {
		let end = text.floor_char_boundary(MAX_OUTPUT_BYTES);
		text.truncate(end);
		text.push_str("\n... [truncated]");
	} else if out_trunc || err_trunc {
		text.push_str("\n... [truncated]");
	}
	if status.success() {
		ToolResult::ok(text)
	} else {
		ToolResult::err(format!("exit {}: {text}", status.code().unwrap_or(-1)))
	}
}

fn grep(cwd: &Path, args: &Value) -> ToolResult {
	let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
		return ToolResult::err("missing `pattern`");
	};
	let regex = match Regex::new(pattern) {
		Ok(r) => r,
		Err(e) => return ToolResult::err(format!("invalid regex: {e}")),
	};
	let root = args
		.get("path")
		.and_then(Value::as_str)
		.map_or_else(|| cwd.to_path_buf(), |p| resolve_path(cwd, p));
	let mut hits = Vec::new();
	let mut walked = 0;
	walk_files(&root, &mut walked, &mut |file| {
		if hits.len() >= MAX_MATCHES {
			return;
		}
		let Ok(text) = fs::read_to_string(file) else {
			return;
		};
		let shown = file.strip_prefix(cwd).unwrap_or(file).display();
		for (i, line) in text.lines().enumerate() {
			if regex.is_match(line) {
				hits.push(format!("{shown}:{}: {}", i + 1, line.trim()));
				if hits.len() >= MAX_MATCHES {
					return;
				}
			}
		}
	});
	if hits.is_empty() {
		ToolResult::ok("no matches")
	} else {
		ToolResult::ok(hits.join("\n"))
	}
}

fn glob_files(cwd: &Path, args: &Value) -> ToolResult {
	let Some(pattern) = args.get("pattern").and_then(Value::as_str) else {
		return ToolResult::err("missing `pattern`");
	};
	let regex = match glob_to_regex(pattern) {
		Ok(r) => r,
		Err(e) => return ToolResult::err(format!("invalid glob: {e}")),
	};
	let root = args
		.get("path")
		.and_then(Value::as_str)
		.map_or_else(|| cwd.to_path_buf(), |p| resolve_path(cwd, p));
	let mut hits = Vec::new();
	let mut walked = 0;
	walk_files(&root, &mut walked, &mut |file| {
		if hits.len() >= MAX_MATCHES {
			return;
		}
		let rel = file
			.strip_prefix(cwd)
			.unwrap_or(file)
			.to_string_lossy()
			.replace('\\', "/");
		let name = file
			.file_name()
			.and_then(|n| n.to_str())
			.unwrap_or_default();
		if regex.is_match(&rel) || regex.is_match(name) {
			hits.push(rel);
		}
	});
	if hits.is_empty() {
		ToolResult::ok("no matches")
	} else {
		ToolResult::ok(hits.join("\n"))
	}
}

fn walk_files(root: &Path, walked: &mut usize, visit: &mut dyn FnMut(&Path)) {
	if *walked >= MAX_WALKED {
		return;
	}
	if root.is_file() {
		*walked += 1;
		visit(root);
		return;
	}
	let Ok(entries) = fs::read_dir(root) else {
		return;
	};
	for entry in entries.flatten() {
		if *walked >= MAX_WALKED {
			return;
		}
		let path = entry.path();
		let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
			continue;
		};
		if path.is_dir() {
			if SKIP_DIRS.contains(&name) {
				continue;
			}
			walk_files(&path, walked, visit);
		} else if path.is_file() {
			*walked += 1;
			visit(&path);
		}
	}
}

fn glob_to_regex(pattern: &str) -> Result<Regex, regex::Error> {
	let mut out = String::from("^");
	let chars: Vec<char> = pattern.chars().collect();
	let mut i = 0;
	while i < chars.len() {
		match chars[i] {
			'*' if chars.get(i + 1) == Some(&'*') => {
				out.push_str(".*");
				i += 2;
				continue;
			},
			'*' => out.push_str("[^/]*"),
			'?' => out.push('.'),
			c if ".+^$()[]{}|\\".contains(c) => {
				out.push('\\');
				out.push(c);
			},
			c => out.push(c),
		}
		i += 1;
	}
	out.push('$');
	Regex::new(&out)
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn read_write_grep_glob_and_truncation_work() {
		let tmp = tempfile::tempdir().expect("tempdir");
		let cancel = AtomicBool::new(false);
		let big = "abcdefghij\n".repeat(8_000);
		assert!(
			run(
				tmp.path(),
				"write",
				&json!({ "path": "big.txt", "content": big }),
				true,
				Duration::from_secs(5),
				&cancel,
			)
			.is_some_and(|r| !r.is_error)
		);
		let read = run(
			tmp.path(),
			"read",
			&json!({ "path": "big.txt", "offset": 2, "limit": 10000 }),
			false,
			Duration::from_secs(5),
			&cancel,
		)
		.expect("read");
		assert!(!read.is_error);
		assert!(read.content.starts_with("2: abcdefghij\n"));
		assert!(read.content.contains("[truncated]"));
		assert!(read.content.len() <= MAX_READ_BYTES + 64);

		// Write is disabled when allow_write = false.
		assert!(
			run(
				tmp.path(),
				"write",
				&json!({ "path": "no.txt", "content": "x" }),
				false,
				Duration::from_secs(5),
				&cancel,
			)
			.is_none()
		);
		let grep = run(
			tmp.path(),
			"grep",
			&json!({ "pattern": "abcdefghij" }),
			false,
			Duration::from_secs(5),
			&cancel,
		)
		.expect("grep");
		assert!(grep.content.contains("big.txt:1:"));
		let glob = run(
			tmp.path(),
			"glob",
			&json!({ "pattern": "*.txt" }),
			false,
			Duration::from_secs(5),
			&cancel,
		)
		.expect("glob");
		assert!(glob.content.contains("big.txt"));
	}

	#[cfg(unix)]
	#[test]
	fn bash_enforces_timeout_cancel_and_output_cap() {
		let tmp = tempfile::tempdir().expect("tempdir");
		let cancel = AtomicBool::new(false);

		let ok = run(
			tmp.path(),
			"bash",
			&json!({ "command": "echo hi" }),
			true,
			Duration::from_secs(5),
			&cancel,
		)
		.expect("bash");
		assert!(!ok.is_error && ok.content.trim() == "hi");

		let capped = run(
			tmp.path(),
			"bash",
			&json!({ "command": "yes x | head -n 50000" }),
			true,
			Duration::from_secs(5),
			&cancel,
		)
		.expect("capped");
		assert!(!capped.is_error);
		assert!(capped.content.contains("[truncated]"));
		assert!(capped.content.len() <= MAX_OUTPUT_BYTES + 64);

		let start = Instant::now();
		let timed = run(
			tmp.path(),
			"bash",
			&json!({ "command": "sleep 10" }),
			true,
			Duration::from_millis(150),
			&cancel,
		)
		.expect("timeout");
		assert!(timed.is_error && timed.content.contains("timed out"));
		assert!(start.elapsed() < Duration::from_secs(3));

		let cancel2 = AtomicBool::new(false);
		let flag = std::sync::Arc::new(AtomicBool::new(false));
		let flag_t = std::sync::Arc::clone(&flag);
		let _ = Builder::new("cancel-bash", Qos::Utility).spawn(move || {
			std::thread::sleep(Duration::from_millis(100));
			flag_t.store(true, Ordering::Relaxed);
		});
		let start = Instant::now();
		let cancelled = run(
			tmp.path(),
			"bash",
			&json!({ "command": "sleep 10" }),
			true,
			Duration::from_secs(10),
			&flag,
		)
		.expect("cancel");
		assert!(cancelled.is_error && cancelled.content.contains("cancelled"));
		assert!(start.elapsed() < Duration::from_secs(3));
		let _ = cancel2;
	}
}
