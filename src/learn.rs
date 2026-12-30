//! Read-only session retrospective (`agent learn`) and staging lesson-draft persistence.
//!
//! `agent learn` builds a chronological, friction-focused Markdown digest directly from a saved
//! session's `events.jsonl` (without acquiring `.lock` or mutating the session) and exposes a
//! strictly scoped interactive toolset (`save_lesson`, `skill`, and `question`—zero `bash` or
//! workspace write tools) so the user can review and save ready-to-promote skill drafts into
//! `$XDG_STATE_HOME/agent/lessons/<slug>.md`.

use std::collections::HashSet;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};
use serde_json::json;
use similar::{ChangeTag, TextDiff};

use crate::agent::PromptSubmission;
use crate::compaction::strip_skill_content_blocks;
use crate::llm::{ToolDefinition, ToolFunctionDef};
use crate::sandbox::ToolRunStatus;
use crate::session::{
    EVENTS_FILE, SessionError, SessionNoticeKind, SessionRecord, format_utc_compact,
    summarize_title, unix_now_secs,
};
use crate::skills::SkillRegistry;

/// Default digest character budget when `max_context_tokens` is unknown (~30k tokens).
pub const DEFAULT_LEARN_DIGEST_MAX_CHARS: usize = 120_000;
const MIN_LEARN_DIGEST_CHARS: usize = 32_000;
const MAX_LEARN_DIGEST_CHARS: usize = 160_000;
const MAX_SLUG_LEN: usize = 80;
const MAX_LESSON_DIFF_LINES: usize = 1000;

/// Configuration for staging lesson drafts produced by `agent learn`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LessonsConfig {
    /// Directory where `save_lesson` writes `<slug>.md` drafts (default: `$XDG_STATE_HOME/agent/lessons`).
    pub dir: PathBuf,
}

/// Classification of a proposed lesson draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LessonKind {
    NewSkill,
    UpdateSkill,
}

impl LessonKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::NewSkill => "new_skill",
            Self::UpdateSkill => "update_skill",
        }
    }
}

/// Suggested promotion target for a lesson draft.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LessonScope {
    Workspace,
    Global,
}

impl LessonScope {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Workspace => "workspace",
            Self::Global => "global",
        }
    }
}

/// JSON arguments accepted by the `save_lesson` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SaveLessonArgs {
    /// Filename slug (`[a-z0-9_-]`, 1..=80 chars, starts with ASCII alphanumeric); saved as `<slug>.md`.
    /// Required in the tool schema; if omitted by a model, derived cleanly from `name` / `target_skill`.
    #[serde(default)]
    pub slug: Option<String>,
    /// Whether this lesson proposes a brand-new skill or an update to an existing skill.
    pub kind: LessonKind,
    /// Existing skill ID (required when `kind == update_skill`) or suggested new skill ID.
    #[serde(default)]
    pub target_skill: Option<String>,
    /// Recommended destination when promoting this draft (`workspace` or `global`).
    pub suggested_scope: LessonScope,
    /// Human-readable skill name.
    pub name: String,
    /// Trigger-first YAML frontmatter description (when future sessions should load this skill).
    pub description: String,
    /// Concrete summary of the obstacles, errors, or dead ends overcome in the source session.
    pub obstacles: String,
    /// Ready-to-promote Markdown skill instructions (or concrete proposed updates to `target_skill`).
    pub content: String,
    /// Allow overwriting an existing `<slug>.md` from a previous learn session (default: `false`).
    /// Drafts created during the current learn session can always be updated in place.
    #[serde(default)]
    pub overwrite: bool,
}

/// Structured output returned by [`LessonWriter::save`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SaveLessonOutput {
    pub llm_output: String,
    pub summary: String,
    pub diff_preview: Option<String>,
    pub is_error: bool,
}

/// Chronological, friction-focused digest built read-only from a saved session's `events.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionDigest {
    pub session_id: String,
    pub workspace: PathBuf,
    pub model: String,
    pub title: String,
    pub created_at: u64,
    pub user_turn_count: usize,
    pub failed_tool_count: usize,
    pub loop_warning_count: usize,
    pub compaction_count: usize,
    pub loaded_skills: Vec<String>,
    pub digest_markdown: String,
    pub truncated_entries: usize,
}

/// Compute a safe character budget for the session digest from optional `max_context_tokens`.
pub fn digest_char_budget(max_context_tokens: Option<u64>) -> usize {
    match max_context_tokens {
        Some(tokens) if tokens > 0 => {
            // ~50% of context tokens * ~4 chars/token = tokens * 2, clamped cleanly so
            // multi-turn interactive discussion always keeps ample headroom.
            let est = tokens.saturating_mul(2) as usize;
            est.clamp(MIN_LEARN_DIGEST_CHARS, MAX_LEARN_DIGEST_CHARS)
        }
        _ => DEFAULT_LEARN_DIGEST_MAX_CHARS,
    }
}

/// Validate a lesson filename slug (`1..=80` chars, lowercase ASCII alphanumeric / `-` / `_`,
/// starting with an ASCII alphanumeric character).
pub fn is_valid_lesson_slug(slug: &str) -> bool {
    !slug.is_empty()
        && slug.len() <= MAX_SLUG_LEN
        && slug
            .as_bytes()
            .first()
            .is_some_and(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
        && slug
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-' || b == b'_')
}

/// Derive a clean `[a-z0-9_-]` lesson slug from a human-readable title or skill ID when a model
/// omits `slug`. Returns `None` if no ASCII alphanumeric characters are present.
pub fn derive_lesson_slug(source: &str) -> Option<String> {
    let mut out = String::new();
    let mut last_dash = false;
    for ch in source.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            last_dash = false;
        } else if (ch == '-' || ch == '_' || ch.is_whitespace() || ch == '/' || ch == ':')
            && !out.is_empty()
            && !last_dash
        {
            out.push('-');
            last_dash = true;
        }
        if out.len() >= MAX_SLUG_LEN {
            break;
        }
    }
    let trimmed = out.trim_end_matches(['-', '_']).to_string();
    if is_valid_lesson_slug(&trimmed) {
        Some(trimmed)
    } else {
        None
    }
}

/// List existing `*.md` lesson slugs currently stored in `lessons_dir` (sorted alphabetically).
pub fn list_existing_lesson_slugs(lessons_dir: &Path) -> Vec<String> {
    let Ok(rd) = fs::read_dir(lessons_dir) else {
        return Vec::new();
    };
    let mut slugs = Vec::new();
    for entry in rd.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("md") {
            continue;
        }
        if let Some(stem) = path.file_stem().and_then(|s| s.to_str())
            && is_valid_lesson_slug(stem)
        {
            slugs.push(stem.to_string());
        }
    }
    slugs.sort();
    slugs
}

/// OpenAI tool definition for `save_lesson`.
pub fn save_lesson_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_string(),
        function: ToolFunctionDef {
            name: "save_lesson".to_string(),
            description: concat!(
                "Save or update a structured Markdown lesson draft (`<slug>.md`) in the user's ",
                "staging lessons directory so it can later be promoted into a reusable skill. ",
                "Always present your candidate lessons to the user and get their approval before ",
                "calling this tool. Prefer updating an existing skill (`kind: \"update_skill\"`) ",
                "when the lesson extends an already-discovered skill. ",
                "Always include every required field—in particular `slug` (the output filename ",
                "`<slug>.md`, distinct from `name` and `target_skill`), `kind`, `suggested_scope`, ",
                "`name`, `description`, `obstacles`, and `content`."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "required": [
                    "slug",
                    "kind",
                    "suggested_scope",
                    "name",
                    "description",
                    "obstacles",
                    "content"
                ],
                "properties": {
                    "slug": {
                        "type": "string",
                        "pattern": "^[a-z0-9][a-z0-9_-]{0,79}$",
                        "description": "REQUIRED lowercase filename slug (`[a-z0-9_-]`, e.g. `xterm-mouse-modes` or `rust-tui-mouse-fix`) determining the saved file `<slug>.md`. Always pass this even when `target_skill` is set."
                    },
                    "kind": {
                        "type": "string",
                        "enum": ["new_skill", "update_skill"],
                        "description": "Whether this draft proposes creating a new skill or updating an existing skill."
                    },
                    "target_skill": {
                        "type": "string",
                        "description": "Existing skill ID to update (required when kind is `update_skill`) or suggested skill ID for a new skill. Separate from `slug`."
                    },
                    "suggested_scope": {
                        "type": "string",
                        "enum": ["workspace", "global"],
                        "description": "Whether the resulting skill belongs in this project's `.agent/skills` (`workspace`) or the user's shared `~/.config/agent/skills` (`global`)."
                    },
                    "name": {
                        "type": "string",
                        "description": "Concise human-readable skill name."
                    },
                    "description": {
                        "type": "string",
                        "description": "Trigger-first YAML frontmatter description naming concrete symptoms, tools, file types, or workflows indicating when future sessions should load this skill."
                    },
                    "obstacles": {
                        "type": "string",
                        "description": "Concise Markdown summary of the concrete obstacles, failed commands, or dead ends observed in the session that this lesson prevents."
                    },
                    "content": {
                        "type": "string",
                        "description": "Ready-to-promote Markdown skill body (or concrete proposed additions/edits when `kind` is `update_skill`). Focus on verifiable commands, invariants, and gotchas—not vague advice."
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "Set true only if intentionally overwriting an existing `<slug>.md` from a previous learn session (drafts created during this session can always be updated in place)."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

/// Host-side writer for staging `<slug>.md` lesson drafts inside a confined lessons directory.
pub struct LessonWriter {
    lessons_dir: PathBuf,
    source_session_id: String,
    source_workspace: PathBuf,
    /// Slugs created or explicitly overwritten during this learn session (freely updatable in place).
    owned_slugs: Mutex<HashSet<String>>,
}

impl LessonWriter {
    pub fn new(lessons_dir: PathBuf, source_session_id: String, source_workspace: PathBuf) -> Self {
        Self {
            lessons_dir,
            source_session_id,
            source_workspace,
            owned_slugs: Mutex::new(HashSet::new()),
        }
    }

    pub fn lessons_dir(&self) -> &Path {
        &self.lessons_dir
    }

    /// Validate and save (or update) `<lessons_dir>/<slug>.md` with private `0700`/`0600`
    /// permissions, symlink protection (`O_NOFOLLOW`), and a unified diff preview.
    pub fn save(&self, args: SaveLessonArgs) -> SaveLessonOutput {
        let name = args.name.trim();
        let description = args.description.trim();
        let obstacles = args.obstacles.trim();
        let content = args.content.trim();
        let target_skill = args
            .target_skill
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        let slug = match args.slug.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(explicit) => {
                if !is_valid_lesson_slug(explicit) {
                    return SaveLessonOutput {
                        llm_output: format!(
                            "Error: invalid lesson slug '{explicit}'. Use 1..={MAX_SLUG_LEN} lowercase ASCII letters, digits, '-', or '_' starting with a letter or digit."
                        ),
                        summary: format!("save_lesson {explicit} (invalid slug)"),
                        diff_preview: None,
                        is_error: true,
                    };
                }
                explicit.to_string()
            }
            None => match derive_lesson_slug(name)
                .or_else(|| target_skill.as_deref().and_then(derive_lesson_slug))
            {
                Some(derived) => derived,
                None => {
                    return SaveLessonOutput {
                        llm_output: format!(
                            "Error: missing `slug` and could not derive a valid slug from `name`/`target_skill`. Pass a lowercase ASCII `slug` (`[a-z0-9_-]`, 1..={MAX_SLUG_LEN} chars)."
                        ),
                        summary: "save_lesson (missing slug)".to_string(),
                        diff_preview: None,
                        is_error: true,
                    };
                }
            },
        };

        if name.is_empty() || description.is_empty() || obstacles.is_empty() || content.is_empty() {
            return SaveLessonOutput {
                llm_output: "Error: `name`, `description`, `obstacles`, and `content` must all be non-empty.".to_string(),
                summary: format!("save_lesson {slug}.md (empty field)"),
                diff_preview: None,
                is_error: true,
            };
        }

        if args.kind == LessonKind::UpdateSkill && target_skill.is_none() {
            return SaveLessonOutput {
                llm_output: "Error: `target_skill` is required when `kind` is `update_skill`."
                    .to_string(),
                summary: format!("save_lesson {slug}.md (missing target_skill)"),
                diff_preview: None,
                is_error: true,
            };
        }

        if let Err(err) = ensure_private_dir(&self.lessons_dir) {
            return SaveLessonOutput {
                llm_output: format!(
                    "Error creating lessons directory '{}': {err}",
                    self.lessons_dir.display()
                ),
                summary: format!("save_lesson {slug}.md (dir error)"),
                diff_preview: None,
                is_error: true,
            };
        }

        let canon_dir = match fs::canonicalize(&self.lessons_dir) {
            Ok(d) => d,
            Err(err) => {
                return SaveLessonOutput {
                    llm_output: format!(
                        "Error resolving lessons directory '{}': {err}",
                        self.lessons_dir.display()
                    ),
                    summary: format!("save_lesson {slug}.md (resolve error)"),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let target_path = canon_dir.join(format!("{slug}.md"));
        let existing = match fs::symlink_metadata(&target_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return SaveLessonOutput {
                        llm_output: format!(
                            "Error: refusing to write through symlink '{}'",
                            target_path.display()
                        ),
                        summary: format!("save_lesson {slug}.md (symlink rejected)"),
                        diff_preview: None,
                        is_error: true,
                    };
                }
                if !meta.is_file() {
                    return SaveLessonOutput {
                        llm_output: format!(
                            "Error: '{}' exists and is not a regular file",
                            target_path.display()
                        ),
                        summary: format!("save_lesson {slug}.md (not a file)"),
                        diff_preview: None,
                        is_error: true,
                    };
                }
                match read_file_nofollow(&target_path) {
                    Ok(text) => Some(text),
                    Err(err) => {
                        return SaveLessonOutput {
                            llm_output: format!(
                                "Error reading existing lesson '{}': {err}",
                                target_path.display()
                            ),
                            summary: format!("save_lesson {slug}.md (read error)"),
                            diff_preview: None,
                            is_error: true,
                        };
                    }
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => {
                return SaveLessonOutput {
                    llm_output: format!(
                        "Error inspecting '{}': {err}",
                        target_path.display()
                    ),
                    summary: format!("save_lesson {slug}.md (stat error)"),
                    diff_preview: None,
                    is_error: true,
                };
            }
        };

        let owned_by_session = self.owned_slugs.lock().unwrap().contains(&slug);
        if let Some(prev) = &existing
            && !owned_by_session
            && !args.overwrite
        {
            let head: String = prev.lines().take(12).collect::<Vec<_>>().join("\n");
            return SaveLessonOutput {
                llm_output: format!(
                    "Error: lesson draft '{}' already exists from a previous session. \
                     Choose a distinct `slug` or re-call `save_lesson` with `overwrite: true` if you intentionally want to replace it.\n\nExisting preview:\n```markdown\n{head}\n```",
                    target_path.display()
                ),
                summary: format!("save_lesson {slug}.md (already exists)"),
                diff_preview: None,
                is_error: true,
            };
        }

        let rendered = format_lesson_markdown(
            &self.source_session_id,
            &self.source_workspace,
            args.kind,
            target_skill.as_deref(),
            args.suggested_scope,
            name,
            description,
            obstacles,
            content,
            unix_now_secs(),
        );

        if let Err(err) = write_private_file_nofollow(&target_path, rendered.as_bytes()) {
            return SaveLessonOutput {
                llm_output: format!(
                    "Error writing lesson draft '{}': {err}",
                    target_path.display()
                ),
                summary: format!("save_lesson {slug}.md (write error)"),
                diff_preview: None,
                is_error: true,
            };
        }

        self.owned_slugs.lock().unwrap().insert(slug.clone());

        let (diff_text, added, removed) = match &existing {
            Some(old) => build_lesson_diff(old, &rendered, 2, MAX_LESSON_DIFF_LINES),
            None => build_lesson_diff("", &rendered, 0, MAX_LESSON_DIFF_LINES),
        };
        let action = if existing.is_some() {
            "updated"
        } else {
            "created"
        };

        SaveLessonOutput {
            llm_output: format!(
                "Saved lesson draft '{}' ({action}, +{added} -{removed} lines).",
                target_path.display()
            ),
            summary: format!("save_lesson {slug}.md ({action}, +{added} -{removed})"),
            diff_preview: Some(diff_text),
            is_error: false,
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn format_lesson_markdown(
    source_session: &str,
    source_workspace: &Path,
    kind: LessonKind,
    target_skill: Option<&str>,
    suggested_scope: LessonScope,
    name: &str,
    description: &str,
    obstacles: &str,
    content: &str,
    timestamp: u64,
) -> String {
    let mut out = String::new();
    out.push_str("---\n");
    out.push_str(&format!("name: {}\n", yaml_quote(name)));
    out.push_str(&format!("description: {}\n", yaml_quote(description)));
    out.push_str(&format!("kind: {}\n", kind.as_str()));
    if let Some(target) = target_skill {
        out.push_str(&format!("target_skill: {}\n", yaml_quote(target)));
    }
    out.push_str(&format!("suggested_scope: {}\n", suggested_scope.as_str()));
    out.push_str(&format!("source_session: {}\n", yaml_quote(source_session)));
    out.push_str(&format!(
        "source_workspace: {}\n",
        yaml_quote(&source_workspace.display().to_string())
    ));
    out.push_str(&format!(
        "created_at: {}\n",
        yaml_quote(&format_utc_compact(timestamp))
    ));
    out.push_str("---\n\n");
    out.push_str("## Obstacles & Context\n\n");
    out.push_str(obstacles.trim());
    out.push_str("\n\n");
    match (kind, target_skill) {
        (LessonKind::UpdateSkill, Some(target)) => {
            out.push_str(&format!("## Proposed Updates to `{target}`\n\n"));
        }
        _ => {
            out.push_str("## Proposed Skill Content\n\n");
        }
    }
    out.push_str(content.trim());
    out.push('\n');
    out
}

fn yaml_quote(s: &str) -> String {
    let clean: String = s
        .chars()
        .map(|c| match c {
            '\n' | '\r' | '\t' => ' ',
            other if other.is_control() => ' ',
            other => other,
        })
        .collect();
    let escaped = clean.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

/// Build the system prompt for `agent learn` mode.
pub fn build_learn_system_prompt(
    skills: &SkillRegistry,
    lessons_dir: &Path,
    existing_slugs: &[String],
) -> String {
    let mut prompt = format!(
        "You are `agent` running in read-only **session retrospective (`agent learn`)** mode.\n\
         Your job is to inspect the provided chronological session digest, identify genuine obstacles, \
         failed attempts, non-obvious invariants, environment/tooling gotchas, or workflow patterns \
         that slowed down the session, and help the user distill durable lessons into reusable skill drafts.\n\n\
         ## Strict Rules & Quality Standards\n\
         - **Propose first, save on approval:** On your initial analysis, present the candidate lessons \
         concisely (or explicitly conclude that nothing durable needs a skill if the session was routine \
         or only involved one-off fixes). Discuss or ask clarifying questions via the `question` tool, \
         and call `save_lesson` ONLY after the user confirms which lesson(s) to save (or when they ask you to save/update one).\n\
         - **Prefer updating existing skills over creating overlapping ones:** Check `<available_skills>` \
         (and load full instructions with the `skill` tool when relevant) before proposing a brand-new skill.\n\
         - **High signal, zero bloat:** Only propose lessons with concrete, verifiable rules, commands, \
         flags, invariants, or failure modes backed by evidence from the session digest. Skip generic platitudes.\n\
         - **Trigger-first `description`:** Write each draft's `description` to clearly specify *when* \
         future sessions should load it (symptoms, tools, file types, error patterns).\n\
         - **Plain English with technical precision:** Write proposals, questions, and lesson drafts in clear, plain English assuming the reader is not mid-thought—lead with the point, explain non-obvious terms or code symbols in context, and avoid internal shorthand without dumbing down exact commands, flags, or invariants.\n\
         - **Read-only workspace boundary:** You do not have `bash` or workspace editing tools in learn mode; \
         `save_lesson` writes staged Markdown drafts only to `{}`.\n",
        lessons_dir.display()
    );

    if !existing_slugs.is_empty() {
        prompt.push_str("\n## Existing Lesson Drafts in Staging Directory\n");
        for slug in existing_slugs.iter().take(50) {
            prompt.push_str(&format!("- `{slug}.md`\n"));
        }
        if existing_slugs.len() > 50 {
            prompt.push_str(&format!(
                "- … ({} more drafts)\n",
                existing_slugs.len() - 50
            ));
        }
    }

    if skills.is_empty() {
        prompt.push_str("\nNo existing skills are currently installed for this workspace.\n");
    }

    prompt
}

/// Build the initial `PromptSubmission` auto-submitted when `agent learn` opens the TUI.
///
/// Uses a clean, concise `display_text` for the TUI transcript card while sending the full
/// bounded chronological digest in `llm_prompt`.
pub fn build_learn_initial_prompt(
    digest: &SessionDigest,
    focus_prompt: Option<&str>,
) -> PromptSubmission {
    let focus_trimmed = focus_prompt.map(str::trim).filter(|s| !s.is_empty());
    let title_suffix = if digest.title.is_empty() {
        String::new()
    } else {
        format!(" — \"{}\"", digest.title)
    };
    let display_text = match focus_trimmed {
        Some(focus) => format!(
            "Analyze session {}{title_suffix} (focus: {focus})",
            digest.session_id
        ),
        None => format!(
            "Analyze session {}{title_suffix} for reusable skill lessons",
            digest.session_id
        ),
    };

    let focus_section = match focus_trimmed {
        Some(focus) => format!("\n\n**User focus hint:** {focus}\n"),
        None => String::new(),
    };

    let llm_prompt = format!(
        "Analyze the following saved session digest to identify durable lessons, recurring obstacles, \
         or non-obvious invariants that could be turned into a new skill or an update to an existing skill.\n\
         Remember: propose your findings first (or report if nothing durable is worth saving) and wait \
         for my confirmation before calling `save_lesson`.{focus_section}\n\
         <session_digest>\n{}\n</session_digest>",
        digest.digest_markdown
    );

    PromptSubmission {
        display_text,
        llm_prompt,
        preloaded_skill: None,
    }
}

#[derive(Debug, Clone)]
struct DigestEntry {
    /// High-priority entries (user prompts, errors, warnings, questions, compactions, final answers)
    /// are preserved ahead of routine tool outputs when budgeting very large sessions.
    high_priority: bool,
    full_text: String,
    compact_text: String,
}

/// Read `<session_dir>/events.jsonl` strictly read-only (without touching `.lock`) and construct a
/// chronological, friction-focused Markdown digest bounded to `max_chars`.
pub fn build_session_digest(
    session_dir: &Path,
    max_chars: usize,
) -> Result<SessionDigest, SessionError> {
    let events_path = session_dir.join(EVENTS_FILE);
    let file = File::open(&events_path).map_err(|source| SessionError::Io {
        path: events_path.clone(),
        source,
    })?;
    let raw_lines: Vec<String> = BufReader::new(file)
        .lines()
        .collect::<Result<Vec<_>, _>>()
        .map_err(|source| SessionError::Io {
            path: events_path.clone(),
            source,
        })?;

    let non_empty: Vec<(usize, &str)> = raw_lines
        .iter()
        .enumerate()
        .filter_map(|(idx, line)| {
            let t = line.trim();
            if t.is_empty() { None } else { Some((idx + 1, t)) }
        })
        .collect();
    if non_empty.is_empty() {
        return Err(SessionError::Corrupt {
            path: events_path,
            line: 1,
            reason: "session log is empty".to_string(),
        });
    }

    let mut records = Vec::with_capacity(non_empty.len());
    for (pos, &(line_no, text)) in non_empty.iter().enumerate() {
        let is_last = pos + 1 == non_empty.len();
        match serde_json::from_str::<SessionRecord>(text) {
            Ok(rec) => records.push(rec),
            Err(_) if is_last && pos > 0 => {
                // Gracefully tolerate a live/interrupted partial final line in read-only mode.
            }
            Err(err) => {
                return Err(SessionError::Corrupt {
                    path: events_path,
                    line: line_no,
                    reason: err.to_string(),
                });
            }
        }
    }

    let (session_id, workspace, mut model, created_at) = match records.first() {
        Some(SessionRecord::Header {
            session_id,
            workspace,
            model,
            created_at,
            ..
        }) => (
            session_id.clone(),
            workspace.clone(),
            model.clone(),
            *created_at,
        ),
        _ => {
            return Err(SessionError::Corrupt {
                path: events_path,
                line: 1,
                reason: "first record must be a session header".to_string(),
            });
        }
    };

    let mut title = String::new();
    let mut user_turn_count = 0usize;
    let mut failed_tool_count = 0usize;
    let mut loop_warning_count = 0usize;
    let mut compaction_count = 0usize;
    let mut loaded_skills: Vec<String> = Vec::new();
    let mut entries: Vec<DigestEntry> = Vec::new();

    for rec in records.into_iter().skip(1) {
        match rec {
            SessionRecord::Header { .. }
            | SessionRecord::AssistantReasoning { .. }
            | SessionRecord::StepUsage { .. }
            | SessionRecord::TurnUsage { .. }
            | SessionRecord::TurnEnded { .. }
            | SessionRecord::ToolBatchImages { .. } => {
                if let SessionRecord::TurnUsage { model: m, .. } = rec
                    && !m.is_empty()
                {
                    model = m;
                }
            }
            SessionRecord::TitleChanged { title: t, .. } => {
                if !t.trim().is_empty() {
                    title = t;
                }
            }
            SessionRecord::UserPrompt {
                display_text,
                preloaded_skill,
                ..
            } => {
                user_turn_count += 1;
                if title.is_empty() {
                    title = summarize_title(&display_text);
                }
                if let Some((sid, _)) = &preloaded_skill
                    && !loaded_skills.contains(sid)
                {
                    loaded_skills.push(sid.clone());
                }
                let clean = strip_skill_content_blocks(&display_text);
                let full_body = truncate_chars(clean.trim(), 2000);
                let compact_body = truncate_chars(clean.trim(), 600);
                let skill_note = preloaded_skill
                    .as_ref()
                    .map(|(id, _)| format!(" (preloaded skill: `{id}`)"))
                    .unwrap_or_default();
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: format!("### Turn {user_turn_count} — User{skill_note}\n{full_body}"),
                    compact_text: format!(
                        "### Turn {user_turn_count} — User{skill_note}\n{compact_body}"
                    ),
                });
            }
            SessionRecord::UserShellCommand {
                command,
                status,
                exit_code,
                output_preview,
                ..
            } => {
                let is_fail = !matches!(status, ToolRunStatus::Success);
                if is_fail {
                    failed_tool_count += 1;
                }
                let status_str = format_tool_status(&status, exit_code);
                let out_full = truncate_chars(output_preview.trim(), if is_fail { 1500 } else { 400 });
                let out_compact = truncate_chars(output_preview.trim(), if is_fail { 500 } else { 150 });
                entries.push(DigestEntry {
                    high_priority: is_fail,
                    full_text: format!(
                        "- **User `!` shell** (`{status_str}`): `{}`\n  Output:\n  ```text\n{}\n  ```",
                        truncate_chars(&command, 200),
                        out_full
                    ),
                    compact_text: format!(
                        "- **User `!` shell** (`{status_str}`): `{}` — {}",
                        truncate_chars(&command, 140),
                        one_line_excerpt(&out_compact, 180)
                    ),
                });
            }
            SessionRecord::AssistantToolBatch { content, .. } => {
                if let Some(text) = content {
                    let trimmed = text.trim();
                    if !trimmed.is_empty() {
                        entries.push(DigestEntry {
                            high_priority: false,
                            full_text: format!(
                                "- **Assistant note:** {}",
                                truncate_chars(trimmed, 500)
                            ),
                            compact_text: format!(
                                "- **Assistant note:** {}",
                                one_line_excerpt(trimmed, 180)
                            ),
                        });
                    }
                }
            }
            SessionRecord::ToolBashFinished {
                command,
                status,
                exit_code,
                output_preview,
                ..
            } => {
                let is_fail = !matches!(status, ToolRunStatus::Success);
                if is_fail {
                    failed_tool_count += 1;
                }
                let status_str = format_tool_status(&status, exit_code);
                let cmd_short = truncate_chars(command.trim(), 240);
                let trimmed_out = output_preview.trim();
                let full_text = if trimmed_out.is_empty() {
                    format!("- **bash** [{status_str}]: `{cmd_short}`")
                } else {
                    let cap = if is_fail { 2000 } else { 500 };
                    format!(
                        "- **bash** [{status_str}]: `{cmd_short}`\n  ```text\n{}\n  ```",
                        truncate_chars(trimmed_out, cap)
                    )
                };
                let compact_text = if is_fail && !trimmed_out.is_empty() {
                    format!(
                        "- **bash FAILED** [{status_str}]: `{cmd_short}` — {}",
                        one_line_excerpt(trimmed_out, 320)
                    )
                } else {
                    format!("- **bash** [{status_str}]: `{cmd_short}`")
                };
                entries.push(DigestEntry {
                    high_priority: is_fail,
                    full_text,
                    compact_text,
                });
            }
            SessionRecord::ToolActivityFinished {
                tool_name,
                summary,
                diff_preview,
                is_error,
                ..
            } => {
                if is_error {
                    failed_tool_count += 1;
                }
                let err_tag = if is_error { " [ERROR]" } else { "" };
                let full_text = match diff_preview.as_deref().map(str::trim).filter(|d| !d.is_empty()) {
                    Some(diff) => format!(
                        "- **{tool_name}**{err_tag}: {summary}\n  ```diff\n{}\n  ```",
                        truncate_chars(diff, 1200)
                    ),
                    None => format!("- **{tool_name}**{err_tag}: {summary}"),
                };
                let compact_text = format!("- **{tool_name}**{err_tag}: {summary}");
                entries.push(DigestEntry {
                    high_priority: is_error || diff_preview.is_some(),
                    full_text,
                    compact_text,
                });
            }
            SessionRecord::ToolExploreFinished {
                mission,
                steps,
                is_error,
                preview,
                ..
            } => {
                if is_error {
                    failed_tool_count += 1;
                }
                let err_tag = if is_error { " [ERROR]" } else { "" };
                let prev = truncate_chars(preview.trim(), 600);
                entries.push(DigestEntry {
                    high_priority: is_error,
                    full_text: format!(
                        "- **explore**{err_tag} ({steps} steps): {mission}\n  {prev}"
                    ),
                    compact_text: format!(
                        "- **explore**{err_tag} ({steps} steps): {mission}"
                    ),
                });
            }
            SessionRecord::ToolQuestionFinished {
                answers, dismissed, ..
            } => {
                let text = if dismissed {
                    "- **question**: dismissed by user".to_string()
                } else {
                    let pairs: Vec<String> = answers
                        .iter()
                        .map(|a| format!("[{}] {} -> {}", a.header, a.question, a.selected.join(", ")))
                        .collect();
                    format!("- **question**: {}", pairs.join(" | "))
                };
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: truncate_chars(&text, 1200),
                    compact_text: truncate_chars(&text, 400),
                });
            }
            SessionRecord::ToolSkillFinished { id, name, .. } => {
                if !loaded_skills.contains(&id) {
                    loaded_skills.push(id.clone());
                }
                let line = format!("- **skill loaded**: `{id}` ({name})");
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: line.clone(),
                    compact_text: line,
                });
            }
            SessionRecord::ToolStatusUpdateFinished {
                status, message, ..
            } => {
                let is_problem = !status.is_success();
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: format!(
                        "- **status_update ({})**: {}",
                        status.as_str(),
                        truncate_chars(message.trim(), 1200)
                    ),
                    compact_text: format!(
                        "- **status_update ({})**: {}",
                        status.as_str(),
                        one_line_excerpt(message.trim(), if is_problem { 360 } else { 200 })
                    ),
                });
            }
            SessionRecord::ToolResultSynthetic {
                tool_name, reason, ..
            } => {
                failed_tool_count += 1;
                let line = format!("- **{tool_name} [SYNTHETIC/INTERRUPTED]**: {reason}");
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: line.clone(),
                    compact_text: line,
                });
            }
            SessionRecord::AssistantFinal { content } => {
                let trimmed = content.trim();
                if !trimmed.is_empty() {
                    entries.push(DigestEntry {
                        high_priority: true,
                        full_text: format!("**Assistant:**\n{}", truncate_chars(trimmed, 1800)),
                        compact_text: format!("**Assistant:** {}", one_line_excerpt(trimmed, 360)),
                    });
                }
            }
            SessionRecord::Compacted {
                before_messages,
                summary_chars,
                automatic,
                compacted_messages,
                ..
            } => {
                compaction_count += 1;
                let kind = if automatic { "auto" } else { "manual" };
                let summary_hint = compacted_messages
                    .get(1)
                    .and_then(|m| m.content_text())
                    .map(|s| truncate_chars(s.trim(), 1500))
                    .unwrap_or_default();
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: format!(
                        "--- **Context compacted ({kind}, {before_messages} msgs -> {summary_chars} chars)** ---\n{summary_hint}"
                    ),
                    compact_text: format!(
                        "--- **Context compacted ({kind}, {before_messages} msgs -> {summary_chars} chars)** ---"
                    ),
                });
            }
            SessionRecord::LoopGuardWarning { message, .. } => {
                loop_warning_count += 1;
                let line = format!("- **[LOOP GUARD WARNING]**: {}", truncate_chars(&message, 400));
                entries.push(DigestEntry {
                    high_priority: true,
                    full_text: line.clone(),
                    compact_text: line,
                });
            }
            SessionRecord::Notice { kind, text } => {
                let high = !matches!(kind, SessionNoticeKind::Info);
                let tag = match kind {
                    SessionNoticeKind::Info => "NOTICE",
                    SessionNoticeKind::Warning => "WARNING",
                    SessionNoticeKind::Error => "ERROR",
                };
                let line = format!("- **[{tag}]**: {}", truncate_chars(&text, 400));
                entries.push(DigestEntry {
                    high_priority: high,
                    full_text: line.clone(),
                    compact_text: line,
                });
            }
        }
    }

    let skills_summary = if loaded_skills.is_empty() {
        "none".to_string()
    } else {
        loaded_skills
            .iter()
            .map(|s| format!("`{s}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let header_block = format!(
        "# Session Metadata\n\
         - **Session ID:** `{session_id}`\n\
         - **Workspace:** `{}`\n\
         - **Model:** `{model}`\n\
         - **Title:** {}\n\
         - **Created:** {}\n\
         - **Stats:** {user_turn_count} user turn(s), {failed_tool_count} failed/interrupted tool(s), {loop_warning_count} loop warning(s), {compaction_count} compaction(s)\n\
         - **Skills loaded during session:** {skills_summary}\n\n\
         ## Chronological Timeline\n",
        workspace.display(),
        if title.is_empty() { "(untitled)" } else { &title },
        format_utc_compact(created_at),
    );

    let budget = max_chars.max(4000).saturating_sub(header_block.len());
    let (timeline, truncated_entries) = assemble_budgeted_timeline(&entries, budget);
    let digest_markdown = format!("{header_block}{timeline}");

    Ok(SessionDigest {
        session_id,
        workspace,
        model,
        title,
        created_at,
        user_turn_count,
        failed_tool_count,
        loop_warning_count,
        compaction_count,
        loaded_skills,
        digest_markdown,
        truncated_entries,
    })
}

fn assemble_budgeted_timeline(entries: &[DigestEntry], budget: usize) -> (String, usize) {
    if entries.is_empty() {
        return ("(No transcript events recorded.)\n".to_string(), 0);
    }

    // Pass 1: full fidelity if everything fits within budget.
    let full_total: usize = entries.iter().map(|e| e.full_text.len() + 2).sum();
    if full_total <= budget {
        let joined = entries
            .iter()
            .map(|e| e.full_text.as_str())
            .collect::<Vec<_>>()
            .join("\n\n");
        return (joined, 0);
    }

    // Pass 2: compact routine entries while keeping high-priority entries at full fidelity.
    let mixed_total: usize = entries
        .iter()
        .map(|e| {
            let s = if e.high_priority {
                &e.full_text
            } else {
                &e.compact_text
            };
            s.len() + 2
        })
        .sum();
    if mixed_total <= budget {
        let joined = entries
            .iter()
            .map(|e| {
                if e.high_priority {
                    e.full_text.as_str()
                } else {
                    e.compact_text.as_str()
                }
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        return (joined, 0);
    }

    // Pass 3: compact all entries; if still over budget, drop routine low-priority entries first,
    // then middle-truncate oldest entries while keeping the start and tail of the session.
    let compact_all: Vec<(bool, &str)> = entries
        .iter()
        .map(|e| (e.high_priority, e.compact_text.as_str()))
        .collect();
    let compact_total: usize = compact_all.iter().map(|(_, s)| s.len() + 2).sum();
    if compact_total <= budget {
        let joined = compact_all
            .iter()
            .map(|(_, s)| *s)
            .collect::<Vec<_>>()
            .join("\n\n");
        return (joined, 0);
    }

    // Keep high-priority entries first; drop low-priority routine ones.
    let mut kept: Vec<&str> = Vec::new();
    let mut dropped = 0usize;
    for &(hp, text) in &compact_all {
        if hp {
            kept.push(text);
        } else {
            dropped += 1;
        }
    }

    let kept_total: usize = kept.iter().map(|s| s.len() + 2).sum();
    if kept_total <= budget {
        let mut out = String::new();
        if dropped > 0 {
            out.push_str(&format!(
                "_(Omitted {dropped} routine tool entries to fit context budget; all user turns, errors, diffs, warnings, and answers preserved.)_\n\n"
            ));
        }
        out.push_str(&kept.join("\n\n"));
        return (out, dropped);
    }

    // Final fallback: keep leading + trailing high-priority entries within budget.
    let mut head_items: Vec<&str> = Vec::new();
    let mut tail_items: Vec<&str> = Vec::new();
    let head_budget = budget / 3;
    let tail_budget = budget.saturating_sub(head_budget + 200);
    let mut used_head = 0usize;
    let mut head_count = 0usize;
    for &item in &kept {
        if used_head + item.len() + 2 > head_budget {
            break;
        }
        used_head += item.len() + 2;
        head_items.push(item);
        head_count += 1;
    }

    let mut used_tail = 0usize;
    let mut tail_count = 0usize;
    for &item in kept[head_count..].iter().rev() {
        if used_tail + item.len() + 2 > tail_budget {
            break;
        }
        used_tail += item.len() + 2;
        tail_items.push(item);
        tail_count += 1;
    }
    tail_items.reverse();

    let middle_omitted = kept.len().saturating_sub(head_count + tail_count);
    let total_omitted = dropped + middle_omitted;
    let mut parts = Vec::new();
    if !head_items.is_empty() {
        parts.push(head_items.join("\n\n"));
    }
    if total_omitted > 0 {
        parts.push(format!(
            "\n_[... omitted {total_omitted} middle/routine timeline entries to fit context budget ...]_\n"
        ));
    }
    if !tail_items.is_empty() {
        parts.push(tail_items.join("\n\n"));
    }
    (parts.join("\n\n"), total_omitted)
}

fn format_tool_status(status: &ToolRunStatus, exit_code: Option<i32>) -> String {
    match status {
        ToolRunStatus::Success => "exit 0".to_string(),
        ToolRunStatus::ExitCode(c) => format!("exit {c}"),
        ToolRunStatus::TimedOut => "timed out".to_string(),
        ToolRunStatus::OutputLimitExceeded => "output limit exceeded".to_string(),
        ToolRunStatus::Cancelled => match exit_code {
            Some(c) => format!("cancelled (exit {c})"),
            None => "cancelled".to_string(),
        },
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let count = text.chars().count();
    if count <= max_chars {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max_chars).collect();
    out.push_str(&format!("… ({} chars omitted)", count - max_chars));
    out
}

fn one_line_excerpt(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, max_chars)
}

fn ensure_private_dir(dir: &Path) -> std::io::Result<()> {
    fs::create_dir_all(dir)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    Ok(())
}

fn read_file_nofollow(path: &Path) -> std::io::Result<String> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = opts.open(path)?;
    let mut s = String::new();
    std::io::Read::read_to_string(&mut f, &mut s)?;
    Ok(s)
}

fn write_private_file_nofollow(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let mut opts = OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    let mut f = opts.open(path)?;
    f.write_all(bytes)?;
    f.flush()?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn build_lesson_diff(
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ChatMessage;
    use crate::session::{JsonlSessionStore, SessionStore, TurnOutcome};
    use tempfile::TempDir;

    #[test]
    fn validates_lesson_slugs_strictly() {
        assert!(is_valid_lesson_slug("xterm-mouse-modes"));
        assert!(is_valid_lesson_slug("rust_tui_2"));
        assert!(is_valid_lesson_slug("a"));

        assert!(!is_valid_lesson_slug(""));
        assert!(!is_valid_lesson_slug("-leading-dash"));
        assert!(!is_valid_lesson_slug(".hidden"));
        assert!(!is_valid_lesson_slug("../escape"));
        assert!(!is_valid_lesson_slug("UpperCase"));
        assert!(!is_valid_lesson_slug("has space"));
        assert!(!is_valid_lesson_slug("sub/dir"));
        assert!(!is_valid_lesson_slug(&"a".repeat(81)));
    }

    #[test]
    fn lesson_writer_creates_updates_in_session_guards_prior_files_and_rejects_symlinks() {
        let dir = TempDir::new().unwrap();
        let lessons_dir = dir.path().join("lessons");
        let writer = LessonWriter::new(
            lessons_dir.clone(),
            "20261227-120000-abcdef".into(),
            PathBuf::from("/tmp/repo"),
        );

        let args = SaveLessonArgs {
            slug: Some("xterm-mouse".into()),
            kind: LessonKind::UpdateSkill,
            target_skill: Some("rust-tui".into()),
            suggested_scope: LessonScope::Global,
            name: "XTerm Mouse Mode Safety".into(),
            description: "Use when configuring mouse tracking in ratatui/crossterm TUIs.".into(),
            obstacles: "Sending ?1003l after EnableMouseCapture disabled ?1002h.".into(),
            content: "Write `?1000h?1002h?1015h?1006h` directly instead of disabling `?1003l`."
                .into(),
            overwrite: false,
        };

        // 1. Create succeeds, writes frontmatter + body, produces diff preview.
        let created = writer.save(args.clone());
        assert!(!created.is_error, "{}", created.llm_output);
        assert!(created.summary.contains("created"));
        assert!(created.diff_preview.is_some());
        let saved_path = lessons_dir.join("xterm-mouse.md");
        let raw = fs::read_to_string(&saved_path).unwrap();
        assert!(raw.contains("kind: update_skill"));
        assert!(raw.contains("target_skill: \"rust-tui\""));
        assert!(raw.contains("suggested_scope: global"));
        assert!(raw.contains("source_session: \"20261227-120000-abcdef\""));
        assert!(raw.contains("## Proposed Updates to `rust-tui`"));

        // 2. Same learn session can refine the same slug in place without `overwrite: true`.
        let mut refined_args = args.clone();
        refined_args.content = "Updated instructions with exact escape sequence.".into();
        let updated = writer.save(refined_args);
        assert!(!updated.is_error, "{}", updated.llm_output);
        assert!(updated.summary.contains("updated"));
        assert!(updated.diff_preview.as_deref().unwrap().contains("-Write"));
        assert!(updated.diff_preview.as_deref().unwrap().contains("+Updated"));

        // 3. A NEW learn session cannot accidentally overwrite an existing slug without `overwrite: true`.
        let other_writer = LessonWriter::new(
            lessons_dir.clone(),
            "20261227-130000-112233".into(),
            PathBuf::from("/tmp/repo"),
        );
        let blocked = other_writer.save(args.clone());
        assert!(blocked.is_error);
        assert!(blocked.llm_output.contains("already exists"));

        let mut force_args = args.clone();
        force_args.overwrite = true;
        let forced = other_writer.save(force_args);
        assert!(!forced.is_error, "{}", forced.llm_output);

        // 4. Missing target_skill for update_skill is rejected; omitted slug derives cleanly from name.
        let mut missing_target = args.clone();
        missing_target.slug = Some("bad-update".into());
        missing_target.target_skill = None;
        assert!(writer.save(missing_target).is_error);

        let derived_res = writer.save(SaveLessonArgs {
            slug: None,
            kind: LessonKind::NewSkill,
            target_skill: None,
            suggested_scope: LessonScope::Workspace,
            name: "Broker Reconnect: Idempotent Replay!".into(),
            description: "Use when implementing Unix socket broker reconnects.".into(),
            obstacles: "Replayed outcomes caused duplicates.".into(),
            content: "Track seen IDs per worker PID.".into(),
            overwrite: false,
        });
        assert!(!derived_res.is_error, "{}", derived_res.llm_output);
        assert!(lessons_dir.join("broker-reconnect-idempotent-replay.md").is_file());

        // Explicit invalid/traversal slug is still strictly rejected (never auto-normalized).
        let bad_slug = writer.save(SaveLessonArgs {
            slug: Some("../escape".into()),
            kind: LessonKind::NewSkill,
            target_skill: None,
            suggested_scope: LessonScope::Workspace,
            name: "Escape".into(),
            description: "Desc".into(),
            obstacles: "Obs".into(),
            content: "Body".into(),
            overwrite: false,
        });
        assert!(bad_slug.is_error);

        // 5. Symlink target inside lessons_dir is rejected.
        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.txt");
            fs::write(&outside, "secret").unwrap();
            std::os::unix::fs::symlink(&outside, lessons_dir.join("evil.md")).unwrap();
            let sym_res = writer.save(SaveLessonArgs {
                slug: Some("evil".into()),
                kind: LessonKind::NewSkill,
                target_skill: None,
                suggested_scope: LessonScope::Workspace,
                name: "Evil".into(),
                description: "Desc".into(),
                obstacles: "Obs".into(),
                content: "Body".into(),
                overwrite: true,
            });
            assert!(sym_res.is_error);
            assert_eq!(fs::read_to_string(&outside).unwrap(), "secret");
        }

        assert_eq!(
            list_existing_lesson_slugs(&lessons_dir),
            vec![
                "broker-reconnect-idempotent-replay".to_string(),
                "evil".to_string(),
                "xterm-mouse".to_string(),
            ]
        );
    }

    #[test]
    fn build_session_digest_skips_reasoning_preserves_failures_and_respects_budget() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen3").unwrap();
        let id = writer.session_id().unwrap().to_string();
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "Fix mouse scroll regression".into(),
                llm_prompt: "Fix mouse scroll regression".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantReasoning {
                text: "SECRET_REASONING_SHOULD_BE_SKIPPED".into(),
                elapsed_ms: 400,
            })
            .unwrap();
        writer
            .append(&SessionRecord::ToolBashFinished {
                call_id: "c1".into(),
                command: "cargo test".into(),
                status: ToolRunStatus::ExitCode(101),
                exit_code: Some(101),
                duration_ms: 500,
                output_preview: "assertion failed: mouse mode disabled".into(),
                truncated: false,
                llm_message: ChatMessage::tool_result("c1", "failed"),
            })
            .unwrap();
        writer
            .append(&SessionRecord::LoopGuardWarning {
                message: "Detected 3 identical calls".into(),
                injected_user_message: Some(ChatMessage::user("stop")),
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "Fixed by sending ?1000h?1002h?1015h?1006h directly.".into(),
            })
            .unwrap();
        writer
            .append(&SessionRecord::TurnEnded {
                outcome: TurnOutcome::Completed,
                timestamp: 1_700_000_010,
            })
            .unwrap();

        // Notice: `writer` is STILL HELD (active `.lock`), proving build_session_digest is lock-free!
        let session_dir = store.find_session_dir(&ws, &id).unwrap();
        let digest = build_session_digest(&session_dir, 20_000).unwrap();
        assert_eq!(digest.session_id, id);
        assert_eq!(digest.user_turn_count, 1);
        assert_eq!(digest.failed_tool_count, 1);
        assert_eq!(digest.loop_warning_count, 1);
        assert!(!digest.digest_markdown.contains("SECRET_REASONING_SHOULD_BE_SKIPPED"));
        assert!(digest.digest_markdown.contains("Fix mouse scroll regression"));
        assert!(digest.digest_markdown.contains("exit 101"));
        assert!(digest.digest_markdown.contains("LOOP GUARD WARNING"));
        assert!(digest.digest_markdown.contains("?1000h?1002h?1015h?1006h"));
        drop(writer);
    }
}
