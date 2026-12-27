use std::fs;
use std::io::{self, Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::Arc;

use globset::{Glob, GlobSetBuilder};
use ignore::WalkBuilder;
use regex::RegexBuilder;
use serde::Deserialize;
use serde_json::json;
use similar::{ChangeTag, TextDiff};

use crate::images::{
    ImageAttachment, ImageLimits, ReadImageArgs, encode_image_attachment, format_human_bytes,
    inspect_image_bytes,
};
use crate::llm::{ToolDefinition, ToolFunctionDef};
use crate::skills::SkillRegistry;

const DEFAULT_READ_LIMIT: usize = 200;
const MAX_READ_LIMIT: usize = 1000;
const MAX_LINE_CHARS: usize = 2000;
const DEFAULT_GLOB_LIMIT: usize = 200;
const MAX_GLOB_LIMIT: usize = 1000;
const DEFAULT_GREP_LIMIT: usize = 100;
const MAX_GREP_LIMIT: usize = 500;
const MAX_GREP_FILE_BYTES: u64 = 2 * 1024 * 1024; // 2 MiB per file

#[derive(Debug, Clone)]
pub struct FileToolOutput {
    /// Text returned to the LLM as the `role: "tool"` message.
    pub llm_output: String,
    /// Concise 1-line summary shown on the TUI tool card header.
    pub summary: String,
    /// Optional colored unified diff preview for `edit_file` / `write_file`.
    pub diff_preview: Option<String>,
    pub is_error: bool,
}

#[derive(Debug, Clone)]
pub struct ImageToolOutput {
    /// Text returned to the LLM as the `role: "tool"` message.
    pub llm_output: String,
    /// Concise 1-line summary shown on the TUI tool card header.
    pub summary: String,
    /// Validated base64 image payload attached in the follow-up synthetic user message.
    pub attachment: Option<ImageAttachment>,
    pub is_error: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReadFileArgs {
    pub path: String,
    pub offset: Option<usize>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EditFileArgs {
    pub path: String,
    pub old_string: String,
    pub new_string: String,
    #[serde(default)]
    pub replace_all: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WriteFileArgs {
    pub path: String,
    pub content: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GlobArgs {
    pub pattern: String,
    pub path: Option<String>,
    pub limit: Option<usize>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GrepArgs {
    pub pattern: String,
    pub path: Option<String>,
    pub include: Option<String>,
    #[serde(default = "default_true")]
    pub case_sensitive: bool,
    #[serde(default)]
    pub literal: bool,
    pub limit: Option<usize>,
}

fn default_true() -> bool {
    true
}

/// Workspace-jailed pure-Rust file and codebase search tools.
pub struct WorkspaceFsTools {
    workspace: PathBuf,
    skills: Arc<SkillRegistry>,
}

impl WorkspaceFsTools {
    pub fn new(workspace: PathBuf, skills: Arc<SkillRegistry>) -> Self {
        let canonical = fs::canonicalize(&workspace).unwrap_or(workspace);
        Self {
            workspace: canonical,
            skills,
        }
    }

    pub fn workspace(&self) -> &Path {
        &self.workspace
    }

    pub fn read_file(&self, args: ReadFileArgs) -> FileToolOutput {
        let resolved = match self.resolve_readable_path(&args.path) {
            Ok(p) => p,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error reading '{}': {err}", args.path),
                    summary: format!("read {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        if resolved.is_dir() {
            return FileToolOutput {
                llm_output: format!(
                    "Error: '{}' is a directory. Use `glob` or `bash` (`ls`) to list directory contents.",
                    args.path
                ),
                summary: format!("read {}", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let bytes = match read_bytes_nofollow(&resolved) {
            Ok(b) => b,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error reading '{}': {err}", args.path),
                    summary: format!("read {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        if is_probably_binary(&bytes) {
            if let Some(meta) = inspect_image_bytes(&bytes) {
                return FileToolOutput {
                    llm_output: format!(
                        "Error: '{}' is an image file ({}). Use `read_image` to inspect images (when vision is enabled).",
                        args.path,
                        meta.format_summary()
                    ),
                    summary: format!("read {} ({})", args.path, meta.format.label()),
                    diff_preview: None,
                    is_error: true,
                };
            }
            return FileToolOutput {
                llm_output: format!(
                    "Error: '{}' appears to be a binary file ({} bytes).",
                    args.path,
                    bytes.len()
                ),
                summary: format!("read {} (binary)", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let text = String::from_utf8_lossy(&bytes);
        let all_lines: Vec<&str> = text.lines().collect();
        let total_lines = all_lines.len();
        let offset = args.offset.unwrap_or(1).max(1);
        let limit = args.limit.unwrap_or(DEFAULT_READ_LIMIT).clamp(1, MAX_READ_LIMIT);

        if total_lines == 0 {
            return FileToolOutput {
                llm_output: format!("File '{}' is empty (0 lines).", args.path),
                summary: format!("read {} (empty)", args.path),
                diff_preview: None,
                is_error: false,
            };
        }

        let start_idx = (offset - 1).min(total_lines);
        let end_idx = (start_idx + limit).min(total_lines);
        let mut out = format!(
            "File: {} (lines {}-{} of {})\n",
            args.path,
            start_idx + 1,
            end_idx,
            total_lines
        );
        for (i, line) in all_lines[start_idx..end_idx].iter().enumerate() {
            let line_no = start_idx + i + 1;
            if line.chars().count() > MAX_LINE_CHARS {
                let truncated: String = line.chars().take(MAX_LINE_CHARS).collect();
                out.push_str(&format!("{line_no}: {truncated}... [line truncated]\n"));
            } else {
                out.push_str(&format!("{line_no}: {line}\n"));
            }
        }
        if end_idx < total_lines {
            out.push_str(&format!(
                "\n... ({} more lines; call read_file with offset={})\n",
                total_lines - end_idx,
                end_idx + 1
            ));
        }

        FileToolOutput {
            llm_output: out,
            summary: format!(
                "read {} ({}-{} of {})",
                args.path,
                start_idx + 1,
                end_idx,
                total_lines
            ),
            diff_preview: None,
            is_error: false,
        }
    }

    pub fn read_image(&self, args: ReadImageArgs, limits: ImageLimits) -> ImageToolOutput {
        let resolved = match self.resolve_readable_path(&args.path) {
            Ok(p) => p,
            Err(err) => {
                return ImageToolOutput {
                    llm_output: format!("Error reading image '{}': {err}", args.path),
                    summary: format!("read_image {}", args.path),
                    attachment: None,
                    is_error: true,
                };
            }
        };

        if resolved.is_dir() {
            return ImageToolOutput {
                llm_output: format!("Error: '{}' is a directory, not an image file.", args.path),
                summary: format!("read_image {}", args.path),
                attachment: None,
                is_error: true,
            };
        }

        let file = match open_read_nofollow(&resolved) {
            Ok(f) => f,
            Err(err) => {
                return ImageToolOutput {
                    llm_output: format!("Error reading image '{}': {err}", args.path),
                    summary: format!("read_image {}", args.path),
                    attachment: None,
                    is_error: true,
                };
            }
        };

        // Enforce raw input file byte cap before reading into host memory (NFR-3).
        let meta = match file.metadata() {
            Ok(m) => m,
            Err(err) => {
                return ImageToolOutput {
                    llm_output: format!("Error reading image metadata '{}': {err}", args.path),
                    summary: format!("read_image {}", args.path),
                    attachment: None,
                    is_error: true,
                };
            }
        };
        if meta.len() > limits.max_input_bytes as u64 {
            return ImageToolOutput {
                llm_output: format!(
                    "Error: image '{}' is {} which exceeds the maximum allowed input size of {}.",
                    args.path,
                    format_human_bytes(meta.len() as usize),
                    format_human_bytes(limits.max_input_bytes)
                ),
                summary: format!("read_image {} (too large)", args.path),
                attachment: None,
                is_error: true,
            };
        }

        let mut bytes =
            Vec::with_capacity(meta.len().min(limits.max_input_bytes as u64) as usize);
        if let Err(err) = file
            .take(limits.max_input_bytes as u64 + 1)
            .read_to_end(&mut bytes)
        {
            return ImageToolOutput {
                llm_output: format!("Error reading image '{}': {err}", args.path),
                summary: format!("read_image {}", args.path),
                attachment: None,
                is_error: true,
            };
        }
        if bytes.len() > limits.max_input_bytes {
            return ImageToolOutput {
                llm_output: format!(
                    "Error: image '{}' exceeds the maximum allowed input size of {}.",
                    args.path,
                    format_human_bytes(limits.max_input_bytes)
                ),
                summary: format!("read_image {} (too large)", args.path),
                attachment: None,
                is_error: true,
            };
        }

        match encode_image_attachment(args.path.clone(), &bytes, limits, args.detail) {
            Ok(attachment) => {
                let info = attachment.describe();
                ImageToolOutput {
                    llm_output: format!(
                        "Loaded image '{}' ({info}). The image is attached in the following user message.",
                        args.path
                    ),
                    summary: format!("read_image {} ({info})", args.path),
                    attachment: Some(attachment),
                    is_error: false,
                }
            }
            Err(err) => ImageToolOutput {
                llm_output: format!("Error reading image '{}': {err}", args.path),
                summary: format!("read_image {} (invalid)", args.path),
                attachment: None,
                is_error: true,
            },
        }
    }

    pub fn edit_file(&self, args: EditFileArgs) -> FileToolOutput {
        if args.old_string.is_empty() {
            return FileToolOutput {
                llm_output: "Error: `old_string` must not be empty.".to_string(),
                summary: format!("edit {}", args.path),
                diff_preview: None,
                is_error: true,
            };
        }
        if args.old_string == args.new_string {
            return FileToolOutput {
                llm_output: "Error: `old_string` and `new_string` are identical.".to_string(),
                summary: format!("edit {}", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let resolved = match self.resolve_writable_path(&args.path, false) {
            Ok(p) => p,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error editing '{}': {err}", args.path),
                    summary: format!("edit {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let original = match read_to_string_nofollow(&resolved) {
            Ok(s) => s,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error reading '{}' for edit: {err}", args.path),
                    summary: format!("edit {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let match_count = original.matches(&args.old_string).count();
        if match_count == 0 {
            return FileToolOutput {
                llm_output: format!(
                    "Error: `old_string` not found in '{}'. Re-read the file with `read_file` to verify exact indentation and text.",
                    args.path
                ),
                summary: format!("edit {} (not found)", args.path),
                diff_preview: None,
                is_error: true,
            };
        }
        if match_count > 1 && !args.replace_all {
            return FileToolOutput {
                llm_output: format!(
                    "Error: `old_string` matched {match_count} locations in '{}'. Include more surrounding context to make it unique, or pass `replace_all: true`.",
                    args.path
                ),
                summary: format!("edit {} (ambiguous: {match_count} matches)", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let updated = if args.replace_all {
            original.replace(&args.old_string, &args.new_string)
        } else {
            original.replacen(&args.old_string, &args.new_string, 1)
        };

        if let Err(err) = write_bytes_nofollow(&resolved, updated.as_bytes(), false) {
            return FileToolOutput {
                llm_output: format!("Error writing '{}': {err}", args.path),
                summary: format!("edit {}", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let (llm_diff, added, removed) = build_unified_diff(&original, &updated, 3, 40);
        let (ui_diff, _, _) = build_unified_diff(&original, &updated, 3, MAX_UI_DIFF_LINES);
        let replaced_n = if args.replace_all { match_count } else { 1 };
        FileToolOutput {
            llm_output: format!(
                "Edited '{}' ({replaced_n} replacement(s), +{added} -{removed} lines).\n\n```diff\n{llm_diff}\n```",
                args.path
            ),
            summary: format!("edit {} (+{added} -{removed})", args.path),
            diff_preview: Some(ui_diff),
            is_error: false,
        }
    }

    pub fn write_file(&self, args: WriteFileArgs) -> FileToolOutput {
        let resolved = match self.resolve_writable_path(&args.path, true) {
            Ok(p) => p,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error writing '{}': {err}", args.path),
                    summary: format!("write {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let previous = read_to_string_nofollow(&resolved).ok();
        if let Some(parent) = resolved.parent() {
            if let Err(err) = fs::create_dir_all(parent) {
                return FileToolOutput {
                    llm_output: format!("Error creating parent directories for '{}': {err}", args.path),
                    summary: format!("write {}", args.path),
                    diff_preview: None,
                    is_error: true,
                };
            }
            match fs::canonicalize(parent) {
                Ok(canon_parent) if canon_parent.starts_with(&self.workspace) => {}
                Ok(_) => {
                    return FileToolOutput {
                        llm_output: format!(
                            "Error writing '{}': parent directory resolves outside workspace root via symlink",
                            args.path
                        ),
                        summary: format!("write {}", args.path),
                        diff_preview: None,
                        is_error: true,
                    };
                }
                Err(err) => {
                    return FileToolOutput {
                        llm_output: format!(
                            "Error verifying parent directory for '{}': {err}",
                            args.path
                        ),
                        summary: format!("write {}", args.path),
                        diff_preview: None,
                        is_error: true,
                    };
                }
            }
        }

        if let Err(err) = write_bytes_nofollow(&resolved, args.content.as_bytes(), true) {
            return FileToolOutput {
                llm_output: format!("Error writing '{}': {err}", args.path),
                summary: format!("write {}", args.path),
                diff_preview: None,
                is_error: true,
            };
        }

        let line_count = args.content.lines().count();
        let (diff_text, added, removed) = match &previous {
            Some(old) => build_unified_diff(old, &args.content, 2, MAX_UI_DIFF_LINES),
            None => build_unified_diff("", &args.content, 0, MAX_UI_DIFF_LINES),
        };
        let action = if previous.is_some() { "Updated" } else { "Created" };
        FileToolOutput {
            llm_output: format!(
                "{action} '{}' ({line_count} lines, {} bytes; +{added} -{removed}).",
                args.path,
                args.content.len()
            ),
            summary: format!(
                "write {} ({}, +{added} -{removed})",
                args.path,
                if previous.is_some() { "updated" } else { "created" }
            ),
            diff_preview: Some(diff_text),
            is_error: false,
        }
    }

    pub fn glob(&self, args: GlobArgs) -> FileToolOutput {
        let root = match &args.path {
            Some(p) => match self.resolve_writable_path(p, false) {
                Ok(r) => r,
                Err(err) => {
                    return FileToolOutput {
                        llm_output: format!("Error in glob path '{p}': {err}"),
                        summary: format!("glob {}", args.pattern),
                        diff_preview: None,
                        is_error: true,
                    };
                }
            },
            None => self.workspace.clone(),
        };

        let glob = match Glob::new(&args.pattern) {
            Ok(g) => g.compile_matcher(),
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error: invalid glob pattern '{}': {err}", args.pattern),
                    summary: format!("glob {}", args.pattern),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let limit = args.limit.unwrap_or(DEFAULT_GLOB_LIMIT).clamp(1, MAX_GLOB_LIMIT);
        let mut matches = Vec::new();
        let mut truncated = false;

        let walker = WalkBuilder::new(&root)
            .hidden(false)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .filter_entry(|e| e.file_name() != ".git")
            .build();

        for entry in walker.flatten() {
            let path = entry.path();
            if path == root {
                continue;
            }
            let Ok(rel_to_root) = path.strip_prefix(&root) else {
                continue;
            };
            if glob.is_match(rel_to_root) {
                let display_rel = path
                    .strip_prefix(&self.workspace)
                    .unwrap_or(rel_to_root)
                    .to_string_lossy()
                    .into_owned();
                matches.push(display_rel);
                if matches.len() >= limit {
                    truncated = true;
                    break;
                }
            }
        }
        matches.sort();

        let count = matches.len();
        let mut out = if matches.is_empty() {
            format!("No files matched pattern '{}'.", args.pattern)
        } else {
            matches.join("\n")
        };
        if truncated {
            out.push_str(&format!("\n... [truncated at {limit} matches]"));
        }

        FileToolOutput {
            llm_output: out,
            summary: format!("glob {} ({count} match{})", args.pattern, if count == 1 { "" } else { "es" }),
            diff_preview: None,
            is_error: false,
        }
    }

    pub fn grep(&self, args: GrepArgs) -> FileToolOutput {
        let root = match &args.path {
            Some(p) => match self.resolve_writable_path(p, false) {
                Ok(r) => r,
                Err(err) => {
                    return FileToolOutput {
                        llm_output: format!("Error in grep path '{p}': {err}"),
                        summary: format!("grep {}", args.pattern),
                        diff_preview: None,
                        is_error: true,
                    };
                }
            },
            None => self.workspace.clone(),
        };

        let raw_pattern = if args.literal {
            regex::escape(&args.pattern)
        } else {
            args.pattern.clone()
        };
        let re = match RegexBuilder::new(&raw_pattern)
            .case_insensitive(!args.case_sensitive)
            .build()
        {
            Ok(r) => r,
            Err(err) => {
                return FileToolOutput {
                    llm_output: format!("Error: invalid regex '{}': {err}", args.pattern),
                    summary: format!("grep {}", args.pattern),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let include_matcher = if let Some(inc) = &args.include {
            let mut b = GlobSetBuilder::new();
            match Glob::new(inc) {
                Ok(g) => {
                    b.add(g);
                    match b.build() {
                        Ok(set) => Some(set),
                        Err(e) => {
                            return FileToolOutput {
                                llm_output: format!("Error: invalid include glob '{inc}': {e}"),
                                summary: format!("grep {}", args.pattern),
                                diff_preview: None,
                                is_error: true,
                            };
                        }
                    }
                }
                Err(e) => {
                    return FileToolOutput {
                        llm_output: format!("Error: invalid include glob '{inc}': {e}"),
                        summary: format!("grep {}", args.pattern),
                        diff_preview: None,
                        is_error: true,
                    };
                }
            }
        } else {
            None
        };

        let limit = args.limit.unwrap_or(DEFAULT_GREP_LIMIT).clamp(1, MAX_GREP_LIMIT);
        let mut results = Vec::new();
        let mut truncated = false;

        let walker = WalkBuilder::new(&root)
            .hidden(false)
            .git_ignore(true)
            .git_global(true)
            .git_exclude(true)
            .filter_entry(|e| e.file_name() != ".git")
            .build();

        for entry in walker.flatten() {
            let path = entry.path();
            let Some(ft) = entry
                .file_type()
                .or_else(|| fs::symlink_metadata(path).ok().map(|m| m.file_type()))
            else {
                continue;
            };
            let target = if ft.is_symlink() {
                let Ok(canon) = fs::canonicalize(path) else {
                    continue;
                };
                if !canon.starts_with(&self.workspace) {
                    continue;
                }
                canon
            } else if ft.is_file() {
                path.to_path_buf()
            } else {
                continue;
            };
            if let Some(matcher) = &include_matcher {
                let fname = path.file_name().and_then(|s| s.to_str()).unwrap_or("");
                let rel = path.strip_prefix(&self.workspace).unwrap_or(path);
                if !matcher.is_match(fname) && !matcher.is_match(rel) {
                    continue;
                }
            }

            let Ok(file) = open_read_nofollow(&target) else {
                continue;
            };
            let Ok(meta) = file.metadata() else {
                continue;
            };
            if !meta.is_file() || meta.len() > MAX_GREP_FILE_BYTES {
                continue;
            }
            let mut bytes = Vec::with_capacity(meta.len() as usize);
            if file
                .take(MAX_GREP_FILE_BYTES + 1)
                .read_to_end(&mut bytes)
                .is_err()
                || bytes.len() as u64 > MAX_GREP_FILE_BYTES
            {
                continue;
            }
            if is_probably_binary(&bytes) {
                continue;
            }
            let text = String::from_utf8_lossy(&bytes);
            let rel_display = path
                .strip_prefix(&self.workspace)
                .unwrap_or(path)
                .to_string_lossy()
                .into_owned();

            for (idx, line) in text.lines().enumerate() {
                if re.is_match(line) {
                    let trimmed = line.trim();
                    let preview = if trimmed.chars().count() > 240 {
                        let s: String = trimmed.chars().take(240).collect();
                        format!("{s}...")
                    } else {
                        trimmed.to_string()
                    };
                    results.push(format!("{rel_display}:{}: {preview}", idx + 1));
                    if results.len() >= limit {
                        truncated = true;
                        break;
                    }
                }
            }
            if truncated {
                break;
            }
        }

        let count = results.len();
        let mut out = if results.is_empty() {
            format!("No matches found for '{}'.", args.pattern)
        } else {
            results.join("\n")
        };
        if truncated {
            out.push_str(&format!("\n... [truncated at {limit} matches]"));
        }

        FileToolOutput {
            llm_output: out,
            summary: format!("grep '{}' ({count} match{})", args.pattern, if count == 1 { "" } else { "es" }),
            diff_preview: None,
            is_error: false,
        }
    }

    /// Resolve a path strictly confined to `self.workspace`, or read-only inside `/skills/<id>/...`.
    fn resolve_readable_path(&self, raw: &str) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("/skills/") {
            let mut parts = rest.splitn(2, '/');
            let skill_id = parts.next().unwrap_or("");
            let sub = parts.next().unwrap_or("");
            let skill = self
                .skills
                .get(skill_id)
                .ok_or_else(|| format!("unknown skill '{skill_id}'"))?;
            let candidate = if sub.is_empty() {
                skill.host_dir.join("SKILL.md")
            } else {
                skill.host_dir.join(sub)
            };
            let canonical = fs::canonicalize(&candidate)
                .map_err(|e| format!("cannot resolve '{}': {e}", raw))?;
            if !canonical.starts_with(&skill.host_dir) {
                return Err("path escapes skill directory".to_string());
            }
            return Ok(canonical);
        }
        self.resolve_writable_path(trimmed, false)
    }

    /// Resolve a path strictly confined inside `self.workspace` (rejecting `..` and symlink escapes).
    fn resolve_writable_path(&self, raw: &str, allow_missing: bool) -> Result<PathBuf, String> {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return Err("path must not be empty".to_string());
        }
        if trimmed.contains('\0') {
            return Err("path contains NUL byte".to_string());
        }

        // Accept `/work/...` container paths transparently as workspace-relative paths.
        let normalized = if trimmed == "/work" {
            PathBuf::from(".")
        } else if let Some(rel) = trimmed.strip_prefix("/work/") {
            PathBuf::from(rel)
        } else {
            PathBuf::from(trimmed)
        };

        let joined = if normalized.is_absolute() {
            normalized
        } else {
            self.workspace.join(&normalized)
        };

        // Clean lexical `..` check before filesystem canonicalization.
        let cleaned = lexical_normalize(&joined);
        if !cleaned.starts_with(&self.workspace) {
            return Err(format!(
                "path '{}' escapes workspace root '{}'",
                raw,
                self.workspace.display()
            ));
        }

        // Use symlink_metadata (lstat) so dangling symlinks are detected as existing
        // entries rather than treated as missing paths that fs::write would follow.
        match fs::symlink_metadata(&cleaned) {
            Ok(meta) => {
                let canonical = fs::canonicalize(&cleaned).map_err(|e| {
                    if meta.file_type().is_symlink() {
                        format!("path '{raw}' traverses an unresolvable symlink ({e})")
                    } else {
                        format!("cannot resolve '{raw}': {e}")
                    }
                })?;
                if !canonical.starts_with(&self.workspace) {
                    return Err(format!(
                        "path '{}' resolves outside workspace root via symlink",
                        raw
                    ));
                }
                Ok(canonical)
            }
            Err(e) if allow_missing && e.kind() == io::ErrorKind::NotFound => {
                // Walk upward with lstat to the deepest existing ancestor (including any
                // symlink) and canonicalize it to defeat both live and dangling symlink escapes.
                let mut ancestor = cleaned.as_path();
                let mut suffix_parts = Vec::new();
                loop {
                    match fs::symlink_metadata(ancestor) {
                        Ok(meta) => {
                            let canon_ancestor = fs::canonicalize(ancestor).map_err(|err| {
                                if meta.file_type().is_symlink() {
                                    format!(
                                        "path '{raw}' traverses an unresolvable symlink ({err})"
                                    )
                                } else {
                                    format!(
                                        "cannot resolve ancestor '{}': {err}",
                                        ancestor.display()
                                    )
                                }
                            })?;
                            if !canon_ancestor.starts_with(&self.workspace) {
                                return Err(format!(
                                    "path '{}' resolves outside workspace root via symlink",
                                    raw
                                ));
                            }
                            let mut final_path = canon_ancestor;
                            for part in suffix_parts.into_iter().rev() {
                                final_path.push(part);
                            }
                            return Ok(final_path);
                        }
                        Err(err) if err.kind() == io::ErrorKind::NotFound => {
                            let Some(name) = ancestor.file_name() else {
                                return Err("path has no existing ancestor".to_string());
                            };
                            suffix_parts.push(name.to_os_string());
                            ancestor = ancestor
                                .parent()
                                .ok_or_else(|| "path has no existing ancestor".to_string())?;
                        }
                        Err(err) => {
                            return Err(format!("cannot resolve '{raw}': {err}"));
                        }
                    }
                }
            }
            Err(e) => Err(format!("cannot resolve '{raw}': {e}")),
        }
    }
}

fn open_read_nofollow(path: &Path) -> io::Result<fs::File> {
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path)
}

fn read_bytes_nofollow(path: &Path) -> io::Result<Vec<u8>> {
    let mut file = open_read_nofollow(path)?;
    let mut buf = Vec::new();
    file.read_to_end(&mut buf)?;
    Ok(buf)
}

fn read_to_string_nofollow(path: &Path) -> io::Result<String> {
    let mut file = open_read_nofollow(path)?;
    let mut buf = String::new();
    file.read_to_string(&mut buf)?;
    Ok(buf)
}

fn write_bytes_nofollow(path: &Path, bytes: &[u8], create: bool) -> io::Result<()> {
    let mut opts = fs::OpenOptions::new();
    opts.write(true).create(create).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut file = opts.open(path)?;
    file.write_all(bytes)
}

fn lexical_normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                out.pop();
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn is_probably_binary(bytes: &[u8]) -> bool {
    let sample = &bytes[..bytes.len().min(8192)];
    sample.contains(&0)
}

/// Maximum unified diff lines retained for expandable TUI diff cards and session logs.
const MAX_UI_DIFF_LINES: usize = 1000;

fn build_unified_diff(
    old: &str,
    new: &str,
    context: usize,
    max_lines: usize,
) -> (String, usize, usize) {
    let diff = TextDiff::from_lines(old, new);
    let mut added = 0usize;
    let mut removed = 0usize;
    let mut out_lines: Vec<String> = Vec::new();

    for group in diff.grouped_ops(context) {
        if let (Some(first), Some(last)) = (group.first(), group.last()) {
            let old_start = first.old_range().start + 1;
            let old_len = last.old_range().end - first.old_range().start;
            let new_start = first.new_range().start + 1;
            let new_len = last.new_range().end - first.new_range().start;
            out_lines.push(format!("@@ -{old_start},{old_len} +{new_start},{new_len} @@"));
        }
        for op in group {
            for change in diff.iter_changes(&op) {
                let sign = match change.tag() {
                    ChangeTag::Delete => {
                        removed += 1;
                        "-"
                    }
                    ChangeTag::Insert => {
                        added += 1;
                        "+"
                    }
                    ChangeTag::Equal => " ",
                };
                let text = change.to_string_lossy();
                let line = text.trim_end_matches(['\r', '\n']);
                out_lines.push(format!("{sign}{line}"));
            }
        }
    }

    if out_lines.len() > max_lines {
        let omitted = out_lines.len() - max_lines;
        out_lines.truncate(max_lines);
        out_lines.push(format!("... ({omitted} more diff lines)"));
    }

    (out_lines.join("\n"), added, removed)
}

pub fn read_file_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "read_file".into(),
            description: "Read a UTF-8 text file inside the workspace (or read-only under /skills/<id>/...) with 1-based line numbers. Prefer this over `bash` cat/head/tail for inspecting source files.".into(),
            parameters: json!({
                "type": "object",
                "required": ["path"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative path (e.g. 'src/main.rs'), '/work/...', or '/skills/<id>/...'."
                    },
                    "offset": {
                        "type": "integer",
                        "minimum": 1,
                        "description": "1-based starting line number (default: 1)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1000,
                        "description": "Maximum lines to read (default: 200, max: 1000)."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

pub fn edit_file_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "edit_file".into(),
            description: "Apply a targeted exact-text replacement inside an existing workspace file. Fails if `old_string` is not found or matches multiple locations (unless `replace_all: true`). Prefer this over `bash` sed/python for code edits.".into(),
            parameters: json!({
                "type": "object",
                "required": ["path", "old_string", "new_string"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative path to edit."
                    },
                    "old_string": {
                        "type": "string",
                        "description": "Exact existing text to replace (without line-number prefixes)."
                    },
                    "new_string": {
                        "type": "string",
                        "description": "Replacement text."
                    },
                    "replace_all": {
                        "type": "boolean",
                        "description": "Replace every occurrence of `old_string` (default: false)."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

pub fn write_file_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "write_file".into(),
            description: "Create a new file or completely overwrite an existing file inside the workspace, creating missing parent directories automatically. Prefer `edit_file` for partial modifications.".into(),
            parameters: json!({
                "type": "object",
                "required": ["path", "content"],
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Workspace-relative file path."
                    },
                    "content": {
                        "type": "string",
                        "description": "Complete file content to write."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

pub fn glob_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "glob".into(),
            description: "Find file paths in the workspace matching a glob pattern (e.g. '**/*.rs', 'src/*.toml'). Respects .gitignore and skips .git.".into(),
            parameters: json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Glob pattern to match workspace paths against."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace-relative subdirectory to search."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 1000,
                        "description": "Maximum matches to return (default: 200)."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

pub fn grep_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "grep".into(),
            description: "Search text file contents in the workspace using regex or literal matching. Respects .gitignore, skips binary files and .git, and returns 'path:line: preview'.".into(),
            parameters: json!({
                "type": "object",
                "required": ["pattern"],
                "properties": {
                    "pattern": {
                        "type": "string",
                        "description": "Regular expression (or literal text when literal=true)."
                    },
                    "path": {
                        "type": "string",
                        "description": "Optional workspace-relative file or subdirectory to search."
                    },
                    "include": {
                        "type": "string",
                        "description": "Optional glob filter for filenames (e.g. '*.rs')."
                    },
                    "case_sensitive": {
                        "type": "boolean",
                        "description": "Case-sensitive matching (default: true)."
                    },
                    "literal": {
                        "type": "boolean",
                        "description": "Treat pattern as exact literal text (default: false)."
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 500,
                        "description": "Maximum matching lines to return (default: 100)."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::fs::symlink;
    use tempfile::TempDir;

    #[test]
    fn read_write_edit_and_jail_enforcement() {
        let ws = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();
        fs::write(outside.path().join("secret.txt"), "top-secret").unwrap();
        symlink(outside.path().join("secret.txt"), ws.path().join("escape_link")).unwrap();

        let tools = WorkspaceFsTools::new(ws.path().to_path_buf(), Arc::new(SkillRegistry::empty()));

        // Write new nested file
        let w = tools.write_file(WriteFileArgs {
            path: "src/hello.rs".into(),
            content: "fn main() {\n    println!(\"old\");\n}\n".into(),
        });
        assert!(!w.is_error, "{}", w.llm_output);
        assert!(w.diff_preview.is_some());

        // Read via both relative and /work/ path
        let r = tools.read_file(ReadFileArgs {
            path: "/work/src/hello.rs".into(),
            offset: Some(1),
            limit: Some(10),
        });
        assert!(!r.is_error);
        assert!(r.llm_output.contains("2:     println!(\"old\");"));

        // Edit file cleanly
        let e = tools.edit_file(EditFileArgs {
            path: "src/hello.rs".into(),
            old_string: "println!(\"old\")".into(),
            new_string: "println!(\"new\")".into(),
            replace_all: false,
        });
        assert!(!e.is_error, "{}", e.llm_output);
        assert!(e.diff_preview.as_deref().unwrap().contains("+    println!(\"new\");"));

        // Reject traversal & symlink escapes
        let esc1 = tools.read_file(ReadFileArgs {
            path: "../etc/passwd".into(),
            offset: None,
            limit: None,
        });
        assert!(esc1.is_error);
        let esc2 = tools.read_file(ReadFileArgs {
            path: "escape_link".into(),
            offset: None,
            limit: None,
        });
        assert!(esc2.is_error);
    }

    #[test]
    fn glob_and_grep_find_workspace_files_and_matches() {
        let ws = TempDir::new().unwrap();
        fs::create_dir_all(ws.path().join("src")).unwrap();
        fs::write(ws.path().join("src/a.rs"), "pub fn alpha() {}\n").unwrap();
        fs::write(ws.path().join("src/b.txt"), "beta alpha\n").unwrap();

        let tools = WorkspaceFsTools::new(ws.path().to_path_buf(), Arc::new(SkillRegistry::empty()));
        let g = tools.glob(GlobArgs {
            pattern: "**/*.rs".into(),
            path: None,
            limit: None,
        });
        assert!(!g.is_error);
        assert_eq!(g.llm_output.trim(), "src/a.rs");

        let gr = tools.grep(GrepArgs {
            pattern: "alpha".into(),
            path: None,
            include: Some("*.rs".into()),
            case_sensitive: true,
            literal: true,
            limit: None,
        });
        assert!(!gr.is_error);
        assert!(gr.llm_output.contains("src/a.rs:1: pub fn alpha() {}"));
        assert!(!gr.llm_output.contains("b.txt"));
    }

    #[test]
    fn read_image_validates_magic_bytes_size_cap_skills_and_jail() {
        let ws = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();

        // Build a valid PNG header (800x600)
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&800u32.to_be_bytes());
        png.extend_from_slice(&600u32.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);

        fs::create_dir_all(ws.path().join("assets")).unwrap();
        fs::write(ws.path().join("assets/ui.png"), &png).unwrap();
        fs::write(ws.path().join("assets/fake.png"), b"plain text not png").unwrap();
        fs::write(outside.path().join("secret.png"), &png).unwrap();
        symlink(
            outside.path().join("secret.png"),
            ws.path().join("assets/escape.png"),
        )
        .unwrap();

        // Skill companion image
        let skill_dir = ws.path().join(".agent/skills/design");
        fs::create_dir_all(&skill_dir).unwrap();
        fs::write(
            skill_dir.join("SKILL.md"),
            "---\nname: Design\ndescription: Visual reference\n---\nCheck mock.png.\n",
        )
        .unwrap();
        fs::write(skill_dir.join("mock.png"), &png).unwrap();
        let skills = Arc::new(SkillRegistry::discover(ws.path(), None, &[]));

        let tools = WorkspaceFsTools::new(ws.path().to_path_buf(), skills);

        let default_limits = ImageLimits {
            max_input_bytes: 4096,
            max_output_bytes: 4096,
            max_dimension: 2048,
        };

        // Valid relative read
        let ok = tools.read_image(
            ReadImageArgs {
                path: "assets/ui.png".into(),
                detail: Some("high".into()),
            },
            default_limits,
        );
        assert!(!ok.is_error, "{}", ok.llm_output);
        let att = ok.attachment.expect("attachment present");
        assert_eq!(att.mime_type, "image/png");
        assert_eq!((att.metadata.width, att.metadata.height), (Some(800), Some(600)));
        assert!(ok.summary.contains("PNG 800x600"));

        // Valid /skills/<id>/... read
        let skill_img = tools.read_image(
            ReadImageArgs {
                path: "/skills/design/mock.png".into(),
                detail: None,
            },
            default_limits,
        );
        assert!(!skill_img.is_error, "{}", skill_img.llm_output);
        assert!(skill_img.attachment.is_some());

        // Rejects oversized raw file before reading
        let too_big = tools.read_image(
            ReadImageArgs {
                path: "assets/ui.png".into(),
                detail: None,
            },
            ImageLimits {
                max_input_bytes: 10,
                max_output_bytes: 10,
                max_dimension: 2048,
            },
        );
        assert!(too_big.is_error);
        assert!(too_big.attachment.is_none());
        assert!(too_big.llm_output.contains("exceeds the maximum allowed input size"));

        // Auto-resizes oversized real PNG exceeding max_output_bytes and max_dimension
        let big_png = crate::images::tests::real_png_bytes(1200, 900, true);
        fs::write(ws.path().join("assets/huge.png"), &big_png).unwrap();
        let resized = tools.read_image(
            ReadImageArgs {
                path: "assets/huge.png".into(),
                detail: None,
            },
            ImageLimits {
                max_input_bytes: 10 * 1024 * 1024,
                max_output_bytes: 60_000,
                max_dimension: 640,
            },
        );
        assert!(!resized.is_error, "{}", resized.llm_output);
        let resized_att = resized.attachment.expect("resized attachment");
        assert!(resized_att.metadata.byte_len <= 60_000);
        assert!(resized_att.metadata.width.unwrap() <= 640);
        assert!(resized_att.metadata.height.unwrap() <= 640);
        assert!(resized.summary.contains("resized to"));
        assert!(resized.llm_output.contains("1200x900"));

        // Rejects fake extension with non-image bytes
        let fake = tools.read_image(
            ReadImageArgs {
                path: "assets/fake.png".into(),
                detail: None,
            },
            default_limits,
        );
        assert!(fake.is_error);
        assert!(fake.attachment.is_none());

        // Rejects symlink and .. escapes
        let esc_sym = tools.read_image(
            ReadImageArgs {
                path: "assets/escape.png".into(),
                detail: None,
            },
            default_limits,
        );
        assert!(esc_sym.is_error);
        let esc_dot = tools.read_image(
            ReadImageArgs {
                path: "../secret.png".into(),
                detail: None,
            },
            default_limits,
        );
        assert!(esc_dot.is_error);

        // read_file gives a helpful pointer to read_image on image files
        let rf = tools.read_file(ReadFileArgs {
            path: "assets/ui.png".into(),
            offset: None,
            limit: None,
        });
        assert!(rf.is_error);
        assert!(rf.llm_output.contains("read_image"));
    }

    #[test]
    fn symlink_escape_guards_for_write_edit_and_grep() {
        let ws = TempDir::new().unwrap();
        let outside = TempDir::new().unwrap();

        let outside_existing = outside.path().join("secret.txt");
        fs::write(&outside_existing, "top-secret-token\n").unwrap();
        let outside_new = outside.path().join("created_via_dangling.txt");
        let outside_missing_dir = outside.path().join("missing_dir");

        // 1. Dangling file symlink pointing outside the workspace
        symlink(&outside_new, ws.path().join("dangling_escape")).unwrap();
        // 2. Dangling directory symlink pointing outside the workspace
        symlink(&outside_missing_dir, ws.path().join("dangling_dir")).unwrap();
        // 3. Live directory symlink pointing outside the workspace
        symlink(outside.path(), ws.path().join("outside_dir")).unwrap();
        // 4. Live file symlink pointing outside the workspace
        symlink(&outside_existing, ws.path().join("outside_file.txt")).unwrap();
        // 5. Symlink loop inside the workspace
        symlink(ws.path().join("loop_link"), ws.path().join("loop_link")).unwrap();

        // 6. Legitimate symlinks staying inside the workspace
        fs::create_dir_all(ws.path().join("real_dir")).unwrap();
        fs::write(ws.path().join("real_dir/inside.txt"), "inside-value\n").unwrap();
        symlink(ws.path().join("real_dir"), ws.path().join("in_dir_link")).unwrap();
        symlink(
            ws.path().join("real_dir/inside.txt"),
            ws.path().join("in_file_link.txt"),
        )
        .unwrap();

        let tools = WorkspaceFsTools::new(ws.path().to_path_buf(), Arc::new(SkillRegistry::empty()));

        // Dangling file symlink must NOT be followed by write_file
        let w1 = tools.write_file(WriteFileArgs {
            path: "dangling_escape".into(),
            content: "escaped!".into(),
        });
        assert!(w1.is_error, "expected dangling symlink write to fail");
        assert!(!outside_new.exists(), "outside file must not be created");

        // Dangling directory symlink must NOT be traversed by write_file
        let w2 = tools.write_file(WriteFileArgs {
            path: "dangling_dir/nested/pwn.txt".into(),
            content: "escaped!".into(),
        });
        assert!(w2.is_error, "expected dangling dir symlink write to fail");
        assert!(!outside_missing_dir.exists());

        // Live outside directory symlink must NOT allow creating new files or subdirs
        let w3 = tools.write_file(WriteFileArgs {
            path: "outside_dir/new_file.txt".into(),
            content: "escaped!".into(),
        });
        assert!(w3.is_error, "expected outside dir symlink write to fail");
        assert!(!outside.path().join("new_file.txt").exists());

        let w4 = tools.write_file(WriteFileArgs {
            path: "outside_dir/sub/new_file.txt".into(),
            content: "escaped!".into(),
        });
        assert!(w4.is_error, "expected outside dir nested write to fail");
        assert!(!outside.path().join("sub").exists());

        // Live outside file symlink must NOT be overwritten or edited
        let w5 = tools.write_file(WriteFileArgs {
            path: "outside_file.txt".into(),
            content: "overwritten!".into(),
        });
        assert!(w5.is_error, "expected outside file symlink write to fail");
        let e1 = tools.edit_file(EditFileArgs {
            path: "outside_file.txt".into(),
            old_string: "top-secret-token".into(),
            new_string: "pwned".into(),
            replace_all: false,
        });
        assert!(e1.is_error, "expected outside file symlink edit to fail");
        assert_eq!(fs::read_to_string(&outside_existing).unwrap(), "top-secret-token\n");

        // Symlink loop must fail cleanly
        let w6 = tools.write_file(WriteFileArgs {
            path: "loop_link".into(),
            content: "loop".into(),
        });
        assert!(w6.is_error);
        let w7 = tools.write_file(WriteFileArgs {
            path: "loop_link/child.txt".into(),
            content: "loop".into(),
        });
        assert!(w7.is_error);

        // grep must NOT leak content from symlinks pointing outside the workspace
        let gr = tools.grep(GrepArgs {
            pattern: "top-secret-token".into(),
            path: None,
            include: None,
            case_sensitive: true,
            literal: true,
            limit: None,
        });
        assert!(!gr.is_error);
        assert!(
            gr.llm_output.starts_with("No matches found"),
            "grep leaked outside symlink target: {}",
            gr.llm_output
        );
        assert!(!gr.llm_output.contains("outside_file.txt"));

        // Legitimate in-workspace symlinks continue to work cleanly
        let ok_write = tools.write_file(WriteFileArgs {
            path: "in_dir_link/created_inside.txt".into(),
            content: "ok-inside\n".into(),
        });
        assert!(!ok_write.is_error, "{}", ok_write.llm_output);
        assert_eq!(
            fs::read_to_string(ws.path().join("real_dir/created_inside.txt")).unwrap(),
            "ok-inside\n"
        );

        let ok_edit = tools.edit_file(EditFileArgs {
            path: "in_file_link.txt".into(),
            old_string: "inside-value".into(),
            new_string: "updated-inside-value".into(),
            replace_all: false,
        });
        assert!(!ok_edit.is_error, "{}", ok_edit.llm_output);
        assert_eq!(
            fs::read_to_string(ws.path().join("real_dir/inside.txt")).unwrap(),
            "updated-inside-value\n"
        );

        let ok_grep = tools.grep(GrepArgs {
            pattern: "updated-inside-value".into(),
            path: None,
            include: None,
            case_sensitive: true,
            literal: true,
            limit: None,
        });
        assert!(!ok_grep.is_error);
        assert!(ok_grep.llm_output.contains("updated-inside-value"));
    }
}
