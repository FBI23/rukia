//! Bounded local filesystem and shell tools for direct HTTP backends.

use std::{
	fs,
	path::{Path, PathBuf},
	process::Command,
};

use regex::Regex;
use serde_json::{Value, json};

use crate::{ToolDef, ToolResult};

/// Maximum bytes returned from a single `read` call.
const MAX_READ_BYTES: usize = 64 * 1024;
/// Maximum matches returned from `grep` or `glob`.
const MAX_MATCHES: usize = 100;
/// Maximum directory entries walked by `grep`/`glob`.
const MAX_WALKED: usize = 10_000;
/// Maximum bytes returned from `bash`.
const MAX_OUTPUT_BYTES: usize = 32 * 1024;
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
pub fn run(cwd: &Path, name: &str, args: &Value, allow_write: bool) -> Option<ToolResult> {
	match name {
		"read" => Some(read_file(cwd, args)),
		"grep" => Some(grep(cwd, args)),
		"glob" => Some(glob_files(cwd, args)),
		"write" if allow_write => Some(write_file(cwd, args)),
		"bash" if allow_write => Some(run_bash(cwd, args)),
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
	let text = match fs::read_to_string(&path) {
		Ok(text) => text,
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
	let mut out = String::new();
	for (i, line) in text.lines().enumerate().skip(offset - 1).take(limit) {
		let entry = format!("{}: {line}\n", i + 1);
		if out.len() + entry.len() > MAX_READ_BYTES {
			out.push_str("... [truncated]\n");
			break;
		}
		out.push_str(&entry);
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

fn run_bash(cwd: &Path, args: &Value) -> ToolResult {
	let Some(command) = args.get("command").and_then(Value::as_str) else {
		return ToolResult::err("missing `command`");
	};
	let output = if cfg!(windows) {
		Command::new("cmd")
			.args(["/C", command])
			.current_dir(cwd)
			.output()
	} else {
		Command::new("sh")
			.args(["-c", command])
			.current_dir(cwd)
			.output()
	};
	match output {
		Ok(out) => {
			let mut text = String::new();
			text.push_str(&String::from_utf8_lossy(&out.stdout));
			if !out.stderr.is_empty() {
				if !text.is_empty() {
					text.push('\n');
				}
				text.push_str(&String::from_utf8_lossy(&out.stderr));
			}
			if text.len() > MAX_OUTPUT_BYTES {
				let end = text.floor_char_boundary(MAX_OUTPUT_BYTES);
				text.truncate(end);
				text.push_str("\n... [truncated]");
			}
			if out.status.success() {
				ToolResult::ok(text)
			} else {
				ToolResult::err(format!("exit {}: {text}", out.status.code().unwrap_or(-1)))
			}
		},
		Err(e) => ToolResult::err(format!("cannot run command: {e}")),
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
