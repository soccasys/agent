use std::borrow::Cow;
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{DirBuilderExt, OpenOptionsExt, PermissionsExt};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use base64::Engine;
use serde::de::IgnoredAny;
use serde::{Deserialize, Serialize};
use thiserror::Error;

use crate::llm::{ChatMessage, ContentPart, MessageContent, Role, ToolCall};
use crate::question::QuestionAnswer;
use crate::sandbox::ToolRunStatus;
use crate::status::StatusKind;

/// Current on-disk schema version for `events.jsonl` and `meta.json`.
pub const SESSION_SCHEMA_VERSION: u32 = 1;

/// Default tail window loaded on initial `SessionLogFollower::open` when `events.jsonl` is larger
/// than this threshold (1 MiB -> sub-20ms startup even on multi-GiB session logs).
pub const DEFAULT_FOLLOW_INITIAL_TAIL_BYTES: u64 = 1024 * 1024;

/// Default chunk size read backwards when paginating older history in `SessionLogFollower::load_older`.
pub const DEFAULT_FOLLOW_PAGE_CHUNK_BYTES: u64 = 1024 * 1024;

/// Default per-workspace retention cap for idle saved sessions (`0` = unlimited).
pub const DEFAULT_MAX_SESSIONS_PER_WORKSPACE: usize = 50;

/// Default age retention cap in days for idle saved sessions (`0` = unlimited).
pub const DEFAULT_MAX_SESSION_AGE_DAYS: u64 = 30;

/// Synthetic tool result content synthesized on reload when a session crashed mid-tool-batch.
pub const INTERRUPTED_TOOL_MESSAGE: &str =
    "[Tool execution interrupted: session terminated before completion]";

/// Synthetic tool result content committed when the user cancels mid-tool-batch via Esc/Ctrl+C.
pub const CANCELLED_TOOL_MESSAGE: &str =
    "[Tool execution cancelled by user before completion]";

const BLOB_URI_PREFIX: &str = "blob://";
pub(crate) const EVENTS_FILE: &str = "events.jsonl";
const META_FILE: &str = "meta.json";
const LOCK_FILE: &str = ".lock";
const BLOBS_DIR: &str = "blobs";

#[derive(Debug, Error)]
pub enum SessionError {
    #[error("session I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid session ID '{0}' (must contain only ASCII letters, digits, '-' or '_')")]
    InvalidId(String),
    #[error("invalid session title: {0}")]
    InvalidTitle(String),
    #[error("session '{0}' not found for this workspace")]
    NotFound(String),
    #[error("no saved sessions found for workspace '{0}'")]
    NoSessions(PathBuf),
    #[error("session '{0}' is currently open in another agent process")]
    Locked(String),
    #[error(
        "session '{session_id}' belongs to workspace '{recorded}' (current workspace is '{expected}')"
    )]
    WorkspaceMismatch {
        session_id: String,
        recorded: PathBuf,
        expected: PathBuf,
    },
    #[error("unsupported session schema version {found} (expected {expected})")]
    UnsupportedSchema { found: u32, expected: u32 },
    #[error("corrupt session log {path} at line {line}: {reason}")]
    Corrupt {
        path: PathBuf,
        line: usize,
        reason: String,
    },
    #[error("failed to serialize session record: {0}")]
    Serialize(String),
}

/// Configuration for persistent, resumable sessions.
#[derive(Debug, Clone)]
pub struct SessionConfig {
    /// Persist sessions automatically (default: `true`; opt out via `--no-save`).
    pub enabled: bool,
    /// Root directory storing per-workspace session buckets (`$XDG_STATE_HOME/agent/sessions`).
    pub dir: PathBuf,
    /// Maximum idle sessions kept per workspace (`0` = unlimited).
    pub max_sessions_per_workspace: usize,
    /// Optional maximum age in days for idle sessions (`None` = unlimited).
    pub max_age_days: Option<u64>,
    /// Automatically generate/refine concise session titles in the background (default: `true`).
    pub auto_title: bool,
    /// Optional dedicated model override for background title generation (defaults to active model).
    pub title_model: Option<String>,
}

/// Outcome recorded when a turn terminates cleanly or via cancellation/error.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TurnOutcome {
    Completed,
    Cancelled,
    Error,
    MaxTurns,
}

/// Domain-level notice severity (mapped 1:1 to `tui::app::NoticeKind` without coupling `session` to `ratatui`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SessionNoticeKind {
    Info,
    Warning,
    Error,
}

/// Persisted telemetry snapshot for the latest completed turn.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SavedTurnUsage {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub elapsed_ms: u64,
    pub tokens_per_sec: Option<f64>,
    pub model: String,
}

fn default_title_manual_true() -> bool {
    true
}

/// Append-only JSONL record persisted inside `<session-dir>/events.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionRecord {
    Header {
        schema_version: u32,
        session_id: String,
        workspace: PathBuf,
        model: String,
        created_at: u64,
    },
    UserPrompt {
        display_text: String,
        llm_prompt: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        preloaded_skill: Option<(String, String)>,
        timestamp: u64,
    },
    AssistantReasoning {
        text: String,
        elapsed_ms: u64,
    },
    AssistantToolBatch {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        tool_calls: Vec<ToolCall>,
    },
    ToolBashFinished {
        call_id: String,
        command: String,
        status: ToolRunStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        output_preview: String,
        truncated: bool,
        llm_message: ChatMessage,
    },
    ToolActivityFinished {
        call_id: String,
        tool_name: String,
        summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        diff_preview: Option<String>,
        is_error: bool,
        llm_message: ChatMessage,
    },
    ToolExploreFinished {
        call_id: String,
        mission: String,
        steps: usize,
        duration_ms: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        context_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tokens_per_sec: Option<f64>,
        is_error: bool,
        preview: String,
        llm_message: ChatMessage,
    },
    ToolQuestionFinished {
        call_id: String,
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
        llm_message: ChatMessage,
    },
    ToolSkillFinished {
        call_id: String,
        id: String,
        name: String,
        llm_message: ChatMessage,
    },
    /// Turn-ending `status_update` tool call persisted in non-interactive sessions.
    ToolStatusUpdateFinished {
        call_id: String,
        status: StatusKind,
        message: String,
        llm_message: ChatMessage,
    },
    /// Synthetic tool result written when a batch is interrupted or cancelled via Esc/Ctrl+C.
    ToolResultSynthetic {
        call_id: String,
        tool_name: String,
        reason: String,
        llm_message: ChatMessage,
    },
    /// Synthetic `role: "user"` multipart image message appended after a tool batch.
    /// Image payloads are stored as `blob://<sha256>;mime=<mime>` references on disk.
    ToolBatchImages {
        message: ChatMessage,
    },
    AssistantFinal {
        content: String,
    },
    /// Per-step context/speed checkpoint persisted before tool batches or on early turn exit
    /// (cancel/error) so `--resume` restores accurate context occupancy without touching assistant footers.
    StepUsage {
        prompt_tokens: u64,
        completion_tokens: u64,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tokens_per_sec: Option<f64>,
        model: String,
    },
    TurnUsage {
        prompt_tokens: u64,
        completion_tokens: u64,
        elapsed_ms: u64,
        tokens_per_sec: Option<f64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        step_tokens_per_sec: Option<f64>,
        model: String,
    },
    Compacted {
        compacted_messages: Vec<ChatMessage>,
        before_messages: usize,
        summary_chars: usize,
        automatic: bool,
        timestamp: u64,
    },
    LoopGuardWarning {
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        injected_user_message: Option<ChatMessage>,
    },
    Notice {
        kind: SessionNoticeKind,
        text: String,
    },
    TurnEnded {
        outcome: TurnOutcome,
        timestamp: u64,
    },
    /// User-assigned or auto-generated session title (updates `meta.json` without affecting LLM history).
    ///
    /// Legacy records without `manual` deserialize as `manual = true` so previously user-renamed
    /// sessions are never overwritten by automatic title generation.
    TitleChanged {
        title: String,
        #[serde(default = "default_title_manual_true")]
        manual: bool,
        timestamp: u64,
    },
    /// User-invoked `!` sandbox shell command (rendered as a bash card and buffered into the next
    /// submitted prompt on the wire so strict user/assistant alternation holds across all backends).
    UserShellCommand {
        call_id: String,
        command: String,
        status: ToolRunStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        output_preview: String,
        truncated: bool,
        llm_context: String,
        timestamp: u64,
    },
}

/// Lightweight summary of a saved session for `--list-sessions`, `/sessions`, and `agent sessions`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSummary {
    pub id: String,
    pub workspace: PathBuf,
    pub model: String,
    pub created_at: u64,
    pub updated_at: u64,
    pub turn_count: usize,
    pub title: String,
    pub interrupted: bool,
    pub active: bool,
    pub size_bytes: u64,
    pub workspace_exists: bool,
}

/// Categorized idle sessions eligible for deletion by a prune operation.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PrunePlan {
    /// Idle sessions whose recorded workspace directory no longer exists on disk.
    pub orphaned: Vec<SessionSummary>,
    /// Idle sessions exceeding age or per-workspace count retention limits.
    pub expired: Vec<SessionSummary>,
}

impl PrunePlan {
    pub fn total_count(&self) -> usize {
        self.orphaned.len() + self.expired.len()
    }

    pub fn is_empty(&self) -> bool {
        self.orphaned.is_empty() && self.expired.is_empty()
    }

    pub fn total_bytes(&self) -> u64 {
        self.orphaned
            .iter()
            .chain(self.expired.iter())
            .map(|s| s.size_bytes)
            .sum()
    }

    pub fn all_targets(&self) -> Vec<(PathBuf, String)> {
        self.orphaned
            .iter()
            .chain(self.expired.iter())
            .map(|s| (s.workspace.clone(), s.id.clone()))
            .collect()
    }
}

/// Pure retention/orphan planner used by both `agent sessions` prune confirmation and tests.
///
/// Active (locked) sessions are never included. Sessions whose workspace no longer exists are
/// classified under `orphaned` (and not double-counted under `expired`). Remaining idle sessions
/// are grouped per workspace (newest `updated_at` first) and marked `expired` if older than
/// `max_age_days` or exceeding `max_sessions_per_workspace`.
pub fn plan_prune_sessions(
    sessions: &[SessionSummary],
    max_sessions_per_workspace: usize,
    max_age_days: Option<u64>,
    now_secs: u64,
) -> PrunePlan {
    let max_age_secs = max_age_days
        .filter(|&d| d > 0)
        .map(|d| d.saturating_mul(86_400));

    let mut orphaned = Vec::new();
    let mut by_workspace: HashMap<&Path, Vec<&SessionSummary>> = HashMap::new();

    for s in sessions {
        if s.active {
            continue;
        }
        if !s.workspace_exists {
            orphaned.push(s.clone());
        } else {
            by_workspace.entry(s.workspace.as_path()).or_default().push(s);
        }
    }

    let mut expired = Vec::new();
    for mut group in by_workspace.into_values() {
        group.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        let mut kept = 0usize;
        for s in group {
            let too_old =
                max_age_secs.is_some_and(|limit| now_secs.saturating_sub(s.updated_at) > limit);
            let over_cap = max_sessions_per_workspace > 0 && kept >= max_sessions_per_workspace;
            if too_old || over_cap {
                expired.push(s.clone());
            } else {
                kept += 1;
            }
        }
    }

    orphaned.sort_by(|a, b| {
        b.updated_at
            .cmp(&a.updated_at)
            .then_with(|| b.id.cmp(&a.id))
    });
    expired.sort_by(|a, b| {
        b.updated_at
            .cmp(&a.updated_at)
            .then_with(|| b.id.cmp(&a.id))
    });

    PrunePlan { orphaned, expired }
}

/// Pure domain snapshot of a visual transcript block, converted 1:1 into `TranscriptBlock` by the TUI.
#[derive(Debug, Clone, PartialEq)]
pub enum TranscriptSnapshot {
    User {
        text: String,
    },
    Reasoning {
        text: String,
        elapsed_ms: u64,
    },
    AssistantMarkdown {
        text: String,
        footer: Option<String>,
    },
    ToolCall {
        call_id: String,
        command: String,
        status: ToolRunStatus,
        exit_code: Option<i32>,
        duration_ms: u64,
        output: String,
        truncated: bool,
    },
    QuestionSummary {
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
    },
    SkillLoaded {
        id: String,
        name: String,
    },
    ToolActivity {
        tool_name: String,
        summary: String,
        diff_preview: Option<String>,
        is_error: bool,
    },
    ExploreCard {
        call_id: String,
        mission: String,
        steps: usize,
        duration_ms: u64,
        context_tokens: Option<u64>,
        tokens_per_sec: Option<f64>,
        is_error: bool,
        preview: String,
    },
    Notice {
        kind: SessionNoticeKind,
        text: String,
    },
    Compacted {
        before_messages: usize,
        summary_chars: usize,
        automatic: bool,
        message: String,
    },
    StatusUpdate {
        status: StatusKind,
        message: String,
    },
}

/// Fully reconstructed and structurally repaired session returned by `SessionStore::open_*`.
#[derive(Debug, Clone)]
pub struct LoadedSession {
    pub id: String,
    pub workspace: PathBuf,
    pub saved_model: String,
    pub created_at: u64,
    pub messages: Vec<ChatMessage>,
    pub last_prompt_tokens: u64,
    pub last_usage: Option<SavedTurnUsage>,
    pub transcript: Vec<TranscriptSnapshot>,
    /// Unsent `!` shell command summaries executed after the last user prompt (prepended to the next prompt).
    pub pending_shell_context: Vec<String>,
    /// Latest persisted session title (manual rename, auto-title, or initial prompt summary).
    pub title: Option<String>,
    /// Whether the title was explicitly set/renamed by the user (locks out future auto-titling).
    pub title_manually_set: bool,
    /// Number of submitted user prompts recorded in this session so far.
    pub user_turn_count: usize,
    pub interrupted: bool,
    pub can_continue: bool,
    pub repaired_tool_calls: usize,
    pub stripped_images: usize,
    pub warnings: Vec<String>,
}

/// Active writer bound to a single session (holds advisory `.lock` once initialized).
pub trait SessionWriter: Send + Sync {
    /// Current session identifier (available even before the first lazy write).
    fn session_id(&self) -> Option<&str>;

    /// Returns true once at least one user turn has been durably written to disk.
    fn has_persisted_turns(&self) -> bool;

    /// Update the recorded model name for an uninitialized lazy writer (before first write).
    fn set_model(&mut self, _model: &str) {}

    /// Append a domain record and flush immediately to disk.
    fn append(&mut self, record: &SessionRecord) -> Result<(), SessionError>;
}

/// Persistence backend abstraction (mirrors `LlmClient` / `ToolExecutor` for pure headless testing).
pub trait SessionStore: Send + Sync {
    /// Whether this store persists sessions to durable storage.
    fn enabled(&self) -> bool;

    /// Create a fresh lazy session writer (creates directory/files only on first `append`).
    fn create_session(
        &self,
        workspace: &Path,
        model: &str,
    ) -> Result<Box<dyn SessionWriter>, SessionError>;

    /// List all saved sessions for `workspace`, sorted newest `updated_at` first.
    fn list_sessions(&self, workspace: &Path) -> Result<Vec<SessionSummary>, SessionError>;

    /// List all saved sessions across all workspaces, sorted newest `updated_at` first.
    fn list_all_sessions(&self) -> Result<Vec<SessionSummary>, SessionError>;

    /// Lock, load, and repair a specific saved session for `workspace`.
    fn open_session(
        &self,
        workspace: &Path,
        session_id: &str,
        current_system_prompt: &str,
        vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError>;

    /// Lock, load, and repair the most recent idle saved session for `workspace`.
    fn open_latest_session(
        &self,
        workspace: &Path,
        current_system_prompt: &str,
        vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError>;

    /// Rename an idle saved session's title (refuses to modify locked/active sessions).
    fn rename_session(
        &self,
        workspace: &Path,
        session_id: &str,
        new_title: &str,
    ) -> Result<String, SessionError>;

    /// Delete an idle saved session for `workspace` (refuses to delete locked/active sessions).
    fn delete_session(&self, workspace: &Path, session_id: &str) -> Result<(), SessionError>;

    /// Lazily prune oldest idle sessions exceeding configured retention caps.
    fn prune_sessions(&self, workspace: &Path) -> Result<usize, SessionError>;

    /// Return configured `(max_sessions_per_workspace, max_age_days)` retention limits.
    fn retention_limits(&self) -> (usize, Option<u64>) {
        (DEFAULT_MAX_SESSIONS_PER_WORKSPACE, Some(DEFAULT_MAX_SESSION_AGE_DAYS))
    }
}

/// No-op session store used for `--no-save` / `[session] enabled = false` and pure unit tests.
#[derive(Debug, Default, Clone)]
pub struct NoopSessionStore;

struct NoopSessionWriter;

impl SessionWriter for NoopSessionWriter {
    fn session_id(&self) -> Option<&str> {
        None
    }

    fn has_persisted_turns(&self) -> bool {
        false
    }

    fn append(&mut self, _record: &SessionRecord) -> Result<(), SessionError> {
        Ok(())
    }
}

impl SessionStore for NoopSessionStore {
    fn enabled(&self) -> bool {
        false
    }

    fn create_session(
        &self,
        _workspace: &Path,
        _model: &str,
    ) -> Result<Box<dyn SessionWriter>, SessionError> {
        Ok(Box::new(NoopSessionWriter))
    }

    fn list_sessions(&self, _workspace: &Path) -> Result<Vec<SessionSummary>, SessionError> {
        Ok(Vec::new())
    }

    fn list_all_sessions(&self) -> Result<Vec<SessionSummary>, SessionError> {
        Ok(Vec::new())
    }

    fn open_session(
        &self,
        _workspace: &Path,
        session_id: &str,
        _current_system_prompt: &str,
        _vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError> {
        Err(SessionError::NotFound(session_id.to_string()))
    }

    fn open_latest_session(
        &self,
        workspace: &Path,
        _current_system_prompt: &str,
        _vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError> {
        Err(SessionError::NoSessions(workspace.to_path_buf()))
    }

    fn rename_session(
        &self,
        _workspace: &Path,
        session_id: &str,
        _new_title: &str,
    ) -> Result<String, SessionError> {
        Err(SessionError::NotFound(session_id.to_string()))
    }

    fn delete_session(&self, _workspace: &Path, session_id: &str) -> Result<(), SessionError> {
        Err(SessionError::NotFound(session_id.to_string()))
    }

    fn prune_sessions(&self, _workspace: &Path) -> Result<usize, SessionError> {
        Ok(0)
    }

    fn retention_limits(&self) -> (usize, Option<u64>) {
        (0, None)
    }
}

/// Fast sidecar metadata written atomically alongside `events.jsonl` so listing sessions is O(1).
#[derive(Debug, Clone, Serialize, Deserialize)]
struct SessionMeta {
    schema_version: u32,
    id: String,
    workspace: PathBuf,
    model: String,
    created_at: u64,
    updated_at: u64,
    turn_count: usize,
    title: String,
    in_progress: bool,
}

/// Advisory non-blocking exclusive `flock` guard. Dropping closes the fd and releases the lock.
struct SessionLock {
    _file: File,
}

impl SessionLock {
    fn try_acquire(session_dir: &Path, session_id: &str) -> Result<Self, SessionError> {
        let lock_path = session_dir.join(LOCK_FILE);
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .mode(0o600)
            .open(&lock_path)
            .map_err(|source| SessionError::Io {
                path: lock_path.clone(),
                source,
            })?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            if err.kind() == std::io::ErrorKind::WouldBlock
                || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                || err.raw_os_error() == Some(libc::EAGAIN)
            {
                return Err(SessionError::Locked(session_id.to_string()));
            }
            return Err(SessionError::Io {
                path: lock_path,
                source: err,
            });
        }
        Ok(Self { _file: file })
    }

    fn is_locked(session_dir: &Path) -> bool {
        let lock_path = session_dir.join(LOCK_FILE);
        let Ok(file) = OpenOptions::new().read(true).write(true).open(&lock_path) else {
            return false;
        };
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return err.kind() == std::io::ErrorKind::WouldBlock
                || err.raw_os_error() == Some(libc::EWOULDBLOCK)
                || err.raw_os_error() == Some(libc::EAGAIN);
        }
        // Dropping `file` releases the temporary probe lock immediately.
        false
    }
}

/// Durable filesystem-backed JSONL + sidecar-blob session store.
#[derive(Debug, Clone)]
pub struct JsonlSessionStore {
    root_dir: PathBuf,
    max_sessions_per_workspace: usize,
    max_age_days: Option<u64>,
}

impl JsonlSessionStore {
    pub fn new(config: &SessionConfig) -> Self {
        Self {
            root_dir: config.dir.clone(),
            max_sessions_per_workspace: config.max_sessions_per_workspace,
            max_age_days: config.max_age_days,
        }
    }

    pub fn with_root(
        root_dir: PathBuf,
        max_sessions_per_workspace: usize,
        max_age_days: Option<u64>,
    ) -> Self {
        Self {
            root_dir,
            max_sessions_per_workspace,
            max_age_days,
        }
    }

    pub fn workspace_bucket(&self, workspace: &Path) -> PathBuf {
        self.root_dir.join(workspace_hash(workspace))
    }

    pub fn session_dir(&self, workspace: &Path, session_id: &str) -> Result<PathBuf, SessionError> {
        validate_session_id(session_id)?;
        Ok(self.workspace_bucket(workspace).join(session_id))
    }

    /// Locate a session directory by ID across the preferred workspace first and then all other
    /// workspace buckets, without acquiring any advisory lock (for read-only session following).
    pub fn find_session_dir(
        &self,
        preferred_workspace: &Path,
        session_id: &str,
    ) -> Result<PathBuf, SessionError> {
        self.locate_session_dir(preferred_workspace, session_id)
    }

    /// Locate a session directory by ID: checks the current workspace bucket first, then scans
    /// other workspace buckets so a cross-workspace `--resume <id>` surfaces a clear
    /// `WorkspaceMismatch` error instead of a generic `NotFound`.
    fn locate_session_dir(
        &self,
        workspace: &Path,
        session_id: &str,
    ) -> Result<PathBuf, SessionError> {
        let primary = self.session_dir(workspace, session_id)?;
        if primary.join(EVENTS_FILE).is_file() {
            return Ok(primary);
        }
        if let Ok(buckets) = fs::read_dir(&self.root_dir) {
            for entry in buckets.flatten() {
                let candidate = entry.path().join(session_id);
                if candidate.join(EVENTS_FILE).is_file() {
                    return Ok(candidate);
                }
            }
        }
        Err(SessionError::NotFound(session_id.to_string()))
    }
}

struct JsonlSessionWriter {
    session_id: String,
    session_dir: PathBuf,
    workspace: PathBuf,
    model: String,
    meta: SessionMeta,
    lock: Option<SessionLock>,
    events_file: Option<File>,
    initialized: bool,
    persisted_turns: bool,
}

impl JsonlSessionWriter {
    fn new_lazy(session_id: String, session_dir: PathBuf, workspace: PathBuf, model: String) -> Self {
        let now = unix_now_secs();
        let meta = SessionMeta {
            schema_version: SESSION_SCHEMA_VERSION,
            id: session_id.clone(),
            workspace: workspace.clone(),
            model: model.clone(),
            created_at: now,
            updated_at: now,
            turn_count: 0,
            title: String::new(),
            in_progress: false,
        };
        Self {
            session_id,
            session_dir,
            workspace,
            model,
            meta,
            lock: None,
            events_file: None,
            initialized: false,
            persisted_turns: false,
        }
    }

    fn from_existing(
        session_id: String,
        session_dir: PathBuf,
        workspace: PathBuf,
        model: String,
        meta: SessionMeta,
        lock: SessionLock,
    ) -> Result<Self, SessionError> {
        let events_path = session_dir.join(EVENTS_FILE);
        let events_file = open_private_append(&events_path)?;
        let persisted_turns = meta.turn_count > 0;
        Ok(Self {
            session_id,
            session_dir,
            workspace,
            model,
            meta,
            lock: Some(lock),
            events_file: Some(events_file),
            initialized: true,
            persisted_turns,
        })
    }

    fn ensure_initialized(&mut self) -> Result<(), SessionError> {
        if self.initialized {
            return Ok(());
        }
        ensure_private_dir(&self.session_dir)?;
        let lock = SessionLock::try_acquire(&self.session_dir, &self.session_id)?;
        let events_path = self.session_dir.join(EVENTS_FILE);
        let mut file = open_private_append(&events_path)?;
        let header = SessionRecord::Header {
            schema_version: SESSION_SCHEMA_VERSION,
            session_id: self.session_id.clone(),
            workspace: self.workspace.clone(),
            model: self.model.clone(),
            created_at: self.meta.created_at,
        };
        write_jsonl_line(&mut file, &events_path, &header)?;
        write_meta_atomic(&self.session_dir, &self.meta)?;
        self.lock = Some(lock);
        self.events_file = Some(file);
        self.initialized = true;
        Ok(())
    }

    fn prepare_record(&self, record: &SessionRecord) -> Result<SessionRecord, SessionError> {
        match record {
            SessionRecord::ToolBatchImages { message } => {
                let mut cloned = message.clone();
                externalize_message_images(&self.session_dir, &mut cloned)?;
                Ok(SessionRecord::ToolBatchImages { message: cloned })
            }
            other => Ok(other.clone()),
        }
    }
}

impl SessionWriter for JsonlSessionWriter {
    fn session_id(&self) -> Option<&str> {
        Some(self.session_id.as_str())
    }

    fn has_persisted_turns(&self) -> bool {
        self.persisted_turns
    }

    fn set_model(&mut self, model: &str) {
        if !self.initialized {
            self.model = model.to_string();
            self.meta.model = model.to_string();
        }
    }

    fn append(&mut self, record: &SessionRecord) -> Result<(), SessionError> {
        self.ensure_initialized()?;
        let prepared = self.prepare_record(record)?;
        let events_path = self.session_dir.join(EVENTS_FILE);
        if let Some(file) = self.events_file.as_mut() {
            write_jsonl_line(file, &events_path, &prepared)?;
        }

        let mut meta_dirty = false;
        match &prepared {
            SessionRecord::UserPrompt {
                display_text,
                timestamp,
                ..
            } => {
                self.meta.turn_count += 1;
                self.meta.updated_at = *timestamp;
                self.meta.in_progress = true;
                if self.meta.title.is_empty() {
                    self.meta.title = summarize_title(display_text);
                }
                self.persisted_turns = true;
                meta_dirty = true;
            }
            SessionRecord::TurnEnded { timestamp, .. } => {
                self.meta.updated_at = *timestamp;
                self.meta.in_progress = false;
                meta_dirty = true;
            }
            SessionRecord::Compacted { timestamp, .. } => {
                self.meta.updated_at = *timestamp;
                meta_dirty = true;
            }
            SessionRecord::StepUsage { model, .. } | SessionRecord::TurnUsage { model, .. }
                if !model.is_empty() && self.meta.model != *model =>
            {
                self.meta.model = model.clone();
                meta_dirty = true;
            }
            SessionRecord::TitleChanged {
                title, timestamp, ..
            } => {
                self.meta.title = title.clone();
                self.meta.updated_at = *timestamp;
                meta_dirty = true;
            }
            SessionRecord::UserShellCommand {
                command, timestamp, ..
            } => {
                self.meta.turn_count += 1;
                self.meta.updated_at = *timestamp;
                if self.meta.title.is_empty() {
                    self.meta.title = summarize_title(&format!("!{command}"));
                }
                self.persisted_turns = true;
                meta_dirty = true;
            }
            _ => {}
        }

        if meta_dirty {
            write_meta_atomic(&self.session_dir, &self.meta)?;
        }
        Ok(())
    }
}

impl SessionStore for JsonlSessionStore {
    fn enabled(&self) -> bool {
        true
    }

    fn create_session(
        &self,
        workspace: &Path,
        model: &str,
    ) -> Result<Box<dyn SessionWriter>, SessionError> {
        let session_id = generate_session_id();
        let session_dir = self.session_dir(workspace, &session_id)?;
        Ok(Box::new(JsonlSessionWriter::new_lazy(
            session_id,
            session_dir,
            workspace.to_path_buf(),
            model.to_string(),
        )))
    }

    fn list_sessions(&self, workspace: &Path) -> Result<Vec<SessionSummary>, SessionError> {
        let bucket = self.workspace_bucket(workspace);
        if !bucket.is_dir() {
            return Ok(Vec::new());
        }
        let mut summaries = scan_bucket_dir(&bucket, Some(workspace))?;
        summaries.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(summaries)
    }

    fn list_all_sessions(&self) -> Result<Vec<SessionSummary>, SessionError> {
        if !self.root_dir.is_dir() {
            return Ok(Vec::new());
        }
        let buckets = fs::read_dir(&self.root_dir).map_err(|source| SessionError::Io {
            path: self.root_dir.clone(),
            source,
        })?;
        let mut summaries = Vec::new();
        for entry in buckets.flatten() {
            let bucket = entry.path();
            if !bucket.is_dir() {
                continue;
            }
            if let Ok(mut items) = scan_bucket_dir(&bucket, None) {
                summaries.append(&mut items);
            }
        }
        summaries.sort_by(|a, b| {
            b.updated_at
                .cmp(&a.updated_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(summaries)
    }

    fn open_session(
        &self,
        workspace: &Path,
        session_id: &str,
        current_system_prompt: &str,
        vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError> {
        validate_session_id(session_id)?;
        let session_dir = self.locate_session_dir(workspace, session_id)?;
        let lock = SessionLock::try_acquire(&session_dir, session_id)?;
        let loaded = load_and_repair_session(
            &session_dir,
            workspace,
            current_system_prompt,
            vision_enabled,
        )?;
        let meta = read_meta(&session_dir)
            .unwrap_or_else(|| SessionMeta {
                schema_version: SESSION_SCHEMA_VERSION,
                id: loaded.id.clone(),
                workspace: loaded.workspace.clone(),
                model: loaded.saved_model.clone(),
                created_at: loaded.created_at,
                updated_at: unix_now_secs(),
                turn_count: loaded
                    .transcript
                    .iter()
                    .filter(|b| matches!(b, TranscriptSnapshot::User { .. }))
                    .count(),
                title: loaded
                    .transcript
                    .iter()
                    .find_map(|b| match b {
                        TranscriptSnapshot::User { text } => Some(summarize_title(text)),
                        _ => None,
                    })
                    .unwrap_or_default(),
                in_progress: loaded.interrupted,
            });
        let writer = JsonlSessionWriter::from_existing(
            loaded.id.clone(),
            session_dir,
            loaded.workspace.clone(),
            loaded.saved_model.clone(),
            meta,
            lock,
        )?;
        Ok((loaded, Box::new(writer)))
    }

    fn open_latest_session(
        &self,
        workspace: &Path,
        current_system_prompt: &str,
        vision_enabled: bool,
    ) -> Result<(LoadedSession, Box<dyn SessionWriter>), SessionError> {
        let sessions = self.list_sessions(workspace)?;
        if sessions.is_empty() {
            return Err(SessionError::NoSessions(workspace.to_path_buf()));
        }
        let mut saw_locked = None;
        for summary in &sessions {
            if summary.active {
                saw_locked.get_or_insert_with(|| summary.id.clone());
                continue;
            }
            match self.open_session(workspace, &summary.id, current_system_prompt, vision_enabled) {
                Ok(res) => return Ok(res),
                Err(SessionError::Locked(id)) => {
                    saw_locked.get_or_insert(id);
                }
                Err(err) => return Err(err),
            }
        }
        if let Some(id) = saw_locked {
            Err(SessionError::Locked(id))
        } else {
            Err(SessionError::NoSessions(workspace.to_path_buf()))
        }
    }

    fn rename_session(
        &self,
        workspace: &Path,
        session_id: &str,
        new_title: &str,
    ) -> Result<String, SessionError> {
        validate_session_id(session_id)?;
        let normalized = normalize_custom_title(new_title)?;
        let session_dir = self.session_dir(workspace, session_id)?;
        if !session_dir.join(EVENTS_FILE).is_file() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // Acquire exclusive lock so we never race with an active agent process.
        let _lock = SessionLock::try_acquire(&session_dir, session_id)?;
        let mut meta = match read_meta(&session_dir) {
            Some(m) => m,
            None => reconstruct_meta_from_events(&session_dir, session_id, workspace)?,
        };
        let events_path = session_dir.join(EVENTS_FILE);
        let mut events_file = open_private_append(&events_path)?;
        write_jsonl_line(
            &mut events_file,
            &events_path,
            &SessionRecord::TitleChanged {
                title: normalized.clone(),
                manual: true,
                timestamp: unix_now_secs(),
            },
        )?;
        meta.title = normalized.clone();
        write_meta_atomic(&session_dir, &meta)?;
        Ok(normalized)
    }

    fn delete_session(&self, workspace: &Path, session_id: &str) -> Result<(), SessionError> {
        validate_session_id(session_id)?;
        let session_dir = self.session_dir(workspace, session_id)?;
        if !session_dir.exists() {
            return Err(SessionError::NotFound(session_id.to_string()));
        }
        // Acquire exclusive lock first so we never delete an active session.
        let lock = SessionLock::try_acquire(&session_dir, session_id)?;
        drop(lock);
        fs::remove_dir_all(&session_dir).map_err(|source| SessionError::Io {
            path: session_dir.clone(),
            source,
        })?;
        // Best-effort cleanup of empty workspace bucket directory.
        if let Some(bucket) = session_dir.parent() {
            let _ = fs::remove_dir(bucket);
        }
        Ok(())
    }

    fn prune_sessions(&self, workspace: &Path) -> Result<usize, SessionError> {
        let sessions = self.list_sessions(workspace)?;
        if sessions.is_empty() {
            return Ok(0);
        }
        let now = unix_now_secs();
        let max_age_secs = self
            .max_age_days
            .filter(|&d| d > 0)
            .map(|d| d.saturating_mul(86_400));

        let mut removed = 0usize;
        let mut kept_idle = 0usize;
        for summary in &sessions {
            if summary.active {
                continue;
            }
            let too_old = max_age_secs.is_some_and(|limit| now.saturating_sub(summary.updated_at) > limit);
            let over_cap = self.max_sessions_per_workspace > 0
                && kept_idle >= self.max_sessions_per_workspace;
            if too_old || over_cap {
                if self.delete_session(workspace, &summary.id).is_ok() {
                    removed += 1;
                }
            } else {
                kept_idle += 1;
            }
        }
        Ok(removed)
    }

    fn retention_limits(&self) -> (usize, Option<u64>) {
        (self.max_sessions_per_workspace, self.max_age_days)
    }
}

fn scan_bucket_dir(
    bucket: &Path,
    fallback_workspace: Option<&Path>,
) -> Result<Vec<SessionSummary>, SessionError> {
    let entries = fs::read_dir(bucket).map_err(|source| SessionError::Io {
        path: bucket.to_path_buf(),
        source,
    })?;
    let mut summaries = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() || !path.join(EVENTS_FILE).is_file() {
            continue;
        }
        let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if validate_session_id(dir_name).is_err() {
            continue;
        }
        let active = SessionLock::is_locked(&path);
        let fallback_ws = fallback_workspace.unwrap_or_else(|| Path::new(""));
        let meta = match read_meta(&path) {
            Some(m) => m,
            None => match reconstruct_meta_from_events(&path, dir_name, fallback_ws) {
                Ok(m) if !m.workspace.as_os_str().is_empty() => m,
                _ => continue,
            },
        };
        if meta.turn_count == 0 {
            continue;
        }
        let size_bytes = dir_size_bytes(&path);
        let workspace_exists = meta.workspace.is_dir();
        summaries.push(SessionSummary {
            id: meta.id,
            workspace: meta.workspace,
            model: meta.model,
            created_at: meta.created_at,
            updated_at: meta.updated_at,
            turn_count: meta.turn_count,
            title: if meta.title.is_empty() {
                "(untitled session)".to_string()
            } else {
                meta.title
            },
            interrupted: !active && meta.in_progress,
            active,
            size_bytes,
            workspace_exists,
        });
    }
    Ok(summaries)
}

fn dir_size_bytes(dir: &Path) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let path = entry.path();
        if let Ok(md) = fs::symlink_metadata(&path) {
            if md.is_file() {
                total = total.saturating_add(md.len());
            } else if md.is_dir() {
                total = total.saturating_add(dir_size_bytes(&path));
            }
        }
    }
    total
}

struct PendingToolBatch {
    assistant_msg: ChatMessage,
    tool_calls: Vec<ToolCall>,
    completed_results: HashMap<String, ChatMessage>,
}

/// Controls which heavy LLM-only JSON fields can be validated-and-skipped via `IgnoredAny`
/// without heap allocation during direct tag-dispatched JSONL parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RecordParseMode {
    /// Parse every field (used for lines from the final `Compacted` checkpoint onward on `--resume`).
    Full,
    /// Pre-compaction replay on `--resume`: keeps `tool_calls` for interrupted-batch repair and
    /// all visual transcript fields, while skipping superseded `llm_message` / `llm_prompt` /
    /// `llm_context` / `ToolBatchImages.message` payloads with zero allocation.
    PreCompactionReplay,
    /// Read-only `follow` mode: skips all LLM-only fields (`llm_message`, `tool_calls`,
    /// `llm_prompt`, `llm_context`, `injected_user_message`, `ToolBatchImages.message`).
    Follow,
}

#[derive(Deserialize)]
struct RecordTagOnly<'a> {
    #[serde(rename = "type", borrow)]
    kind: Cow<'a, str>,
}

/// Fast zero-allocation peek at a JSONL record's `"type"` discriminator.
///
/// Matches the canonical `{"type":"...` prefix emitted by `serde_json` in O(1), falling back to
/// a minimal streaming serde scan if keys were reordered or formatted with whitespace.
fn peek_record_type(trimmed: &str) -> Option<Cow<'_, str>> {
    if let Some(rest) = trimmed.strip_prefix("{\"type\":\"") {
        let bytes = rest.as_bytes();
        for (i, &b) in bytes.iter().enumerate() {
            if b == b'"' {
                return Some(Cow::Borrowed(&rest[..i]));
            }
            if b == b'\\' {
                break;
            }
        }
    }
    serde_json::from_str::<RecordTagOnly<'_>>(trimmed)
        .ok()
        .map(|t| t.kind)
}

fn dummy_tool_msg() -> ChatMessage {
    ChatMessage::tool_result(String::new(), String::new())
}

/// Deserialize a single JSONL line into [`SessionRecord`] using direct tag dispatch so we avoid
/// serde's internally-tagged enum buffering (`serde::__private::de::Content`) and can skip unused
/// LLM wire payloads with zero heap allocation via `IgnoredAny`.
fn parse_session_record_fast(
    trimmed: &str,
    mode: RecordParseMode,
) -> Result<SessionRecord, serde_json::Error> {
    let Some(kind) = peek_record_type(trimmed) else {
        // Delegate to full enum deserializer to produce the canonical serde error message.
        return serde_json::from_str::<SessionRecord>(trimmed);
    };

    let skip_llm = matches!(
        mode,
        RecordParseMode::PreCompactionReplay | RecordParseMode::Follow
    );
    let skip_tool_calls = matches!(mode, RecordParseMode::Follow);

    match kind.as_ref() {
        "header" => {
            #[derive(Deserialize)]
            struct Raw {
                schema_version: u32,
                session_id: String,
                workspace: PathBuf,
                model: String,
                created_at: u64,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::Header {
                schema_version: r.schema_version,
                session_id: r.session_id,
                workspace: r.workspace,
                model: r.model,
                created_at: r.created_at,
            })
        }
        "user_prompt" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    display_text: String,
                    #[allow(dead_code)]
                    llm_prompt: IgnoredAny,
                    #[serde(default)]
                    preloaded_skill: Option<(String, String)>,
                    timestamp: u64,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::UserPrompt {
                    display_text: r.display_text,
                    llm_prompt: String::new(),
                    preloaded_skill: r.preloaded_skill,
                    timestamp: r.timestamp,
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    display_text: String,
                    llm_prompt: String,
                    #[serde(default)]
                    preloaded_skill: Option<(String, String)>,
                    timestamp: u64,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::UserPrompt {
                    display_text: r.display_text,
                    llm_prompt: r.llm_prompt,
                    preloaded_skill: r.preloaded_skill,
                    timestamp: r.timestamp,
                })
            }
        }
        "assistant_reasoning" => {
            #[derive(Deserialize)]
            struct Raw {
                text: String,
                elapsed_ms: u64,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::AssistantReasoning {
                text: r.text,
                elapsed_ms: r.elapsed_ms,
            })
        }
        "assistant_tool_batch" => {
            if skip_tool_calls {
                #[derive(Deserialize)]
                struct Raw {
                    #[serde(default)]
                    content: Option<String>,
                    #[allow(dead_code)]
                    tool_calls: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::AssistantToolBatch {
                    content: r.content,
                    tool_calls: Vec::new(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    #[serde(default)]
                    content: Option<String>,
                    tool_calls: Vec<ToolCall>,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::AssistantToolBatch {
                    content: r.content,
                    tool_calls: r.tool_calls,
                })
            }
        }
        "tool_bash_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    command: String,
                    status: ToolRunStatus,
                    exit_code: Option<i32>,
                    duration_ms: u64,
                    output_preview: String,
                    truncated: bool,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolBashFinished {
                    call_id: r.call_id,
                    command: r.command,
                    status: r.status,
                    exit_code: r.exit_code,
                    duration_ms: r.duration_ms,
                    output_preview: r.output_preview,
                    truncated: r.truncated,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    command: String,
                    status: ToolRunStatus,
                    exit_code: Option<i32>,
                    duration_ms: u64,
                    output_preview: String,
                    truncated: bool,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolBashFinished {
                    call_id: r.call_id,
                    command: r.command,
                    status: r.status,
                    exit_code: r.exit_code,
                    duration_ms: r.duration_ms,
                    output_preview: r.output_preview,
                    truncated: r.truncated,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_activity_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    tool_name: String,
                    summary: String,
                    #[serde(default)]
                    diff_preview: Option<String>,
                    is_error: bool,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolActivityFinished {
                    call_id: r.call_id,
                    tool_name: r.tool_name,
                    summary: r.summary,
                    diff_preview: r.diff_preview,
                    is_error: r.is_error,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    tool_name: String,
                    summary: String,
                    #[serde(default)]
                    diff_preview: Option<String>,
                    is_error: bool,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolActivityFinished {
                    call_id: r.call_id,
                    tool_name: r.tool_name,
                    summary: r.summary,
                    diff_preview: r.diff_preview,
                    is_error: r.is_error,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_explore_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    mission: String,
                    steps: usize,
                    duration_ms: u64,
                    #[serde(default)]
                    context_tokens: Option<u64>,
                    #[serde(default)]
                    tokens_per_sec: Option<f64>,
                    is_error: bool,
                    preview: String,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolExploreFinished {
                    call_id: r.call_id,
                    mission: r.mission,
                    steps: r.steps,
                    duration_ms: r.duration_ms,
                    context_tokens: r.context_tokens,
                    tokens_per_sec: r.tokens_per_sec,
                    is_error: r.is_error,
                    preview: r.preview,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    mission: String,
                    steps: usize,
                    duration_ms: u64,
                    #[serde(default)]
                    context_tokens: Option<u64>,
                    #[serde(default)]
                    tokens_per_sec: Option<f64>,
                    is_error: bool,
                    preview: String,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolExploreFinished {
                    call_id: r.call_id,
                    mission: r.mission,
                    steps: r.steps,
                    duration_ms: r.duration_ms,
                    context_tokens: r.context_tokens,
                    tokens_per_sec: r.tokens_per_sec,
                    is_error: r.is_error,
                    preview: r.preview,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_question_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    answers: Vec<QuestionAnswer>,
                    dismissed: bool,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolQuestionFinished {
                    call_id: r.call_id,
                    answers: r.answers,
                    dismissed: r.dismissed,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    answers: Vec<QuestionAnswer>,
                    dismissed: bool,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolQuestionFinished {
                    call_id: r.call_id,
                    answers: r.answers,
                    dismissed: r.dismissed,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_skill_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    id: String,
                    name: String,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolSkillFinished {
                    call_id: r.call_id,
                    id: r.id,
                    name: r.name,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    id: String,
                    name: String,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolSkillFinished {
                    call_id: r.call_id,
                    id: r.id,
                    name: r.name,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_status_update_finished" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    status: StatusKind,
                    message: String,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolStatusUpdateFinished {
                    call_id: r.call_id,
                    status: r.status,
                    message: r.message,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    status: StatusKind,
                    message: String,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolStatusUpdateFinished {
                    call_id: r.call_id,
                    status: r.status,
                    message: r.message,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_result_synthetic" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    tool_name: String,
                    reason: String,
                    #[allow(dead_code)]
                    llm_message: IgnoredAny,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolResultSynthetic {
                    call_id: r.call_id,
                    tool_name: r.tool_name,
                    reason: r.reason,
                    llm_message: dummy_tool_msg(),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    tool_name: String,
                    reason: String,
                    llm_message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolResultSynthetic {
                    call_id: r.call_id,
                    tool_name: r.tool_name,
                    reason: r.reason,
                    llm_message: r.llm_message,
                })
            }
        }
        "tool_batch_images" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    #[allow(dead_code)]
                    message: IgnoredAny,
                }
                let _r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolBatchImages {
                    message: ChatMessage::user(String::new()),
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    message: ChatMessage,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::ToolBatchImages { message: r.message })
            }
        }
        "assistant_final" => {
            #[derive(Deserialize)]
            struct Raw {
                content: String,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::AssistantFinal { content: r.content })
        }
        "step_usage" => {
            #[derive(Deserialize)]
            struct Raw {
                prompt_tokens: u64,
                completion_tokens: u64,
                #[serde(default)]
                tokens_per_sec: Option<f64>,
                model: String,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::StepUsage {
                prompt_tokens: r.prompt_tokens,
                completion_tokens: r.completion_tokens,
                tokens_per_sec: r.tokens_per_sec,
                model: r.model,
            })
        }
        "turn_usage" => {
            #[derive(Deserialize)]
            struct Raw {
                prompt_tokens: u64,
                completion_tokens: u64,
                elapsed_ms: u64,
                tokens_per_sec: Option<f64>,
                #[serde(default)]
                step_tokens_per_sec: Option<f64>,
                model: String,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::TurnUsage {
                prompt_tokens: r.prompt_tokens,
                completion_tokens: r.completion_tokens,
                elapsed_ms: r.elapsed_ms,
                tokens_per_sec: r.tokens_per_sec,
                step_tokens_per_sec: r.step_tokens_per_sec,
                model: r.model,
            })
        }
        "compacted" => {
            #[derive(Deserialize)]
            struct Raw {
                compacted_messages: Vec<ChatMessage>,
                before_messages: usize,
                summary_chars: usize,
                automatic: bool,
                timestamp: u64,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::Compacted {
                compacted_messages: r.compacted_messages,
                before_messages: r.before_messages,
                summary_chars: r.summary_chars,
                automatic: r.automatic,
                timestamp: r.timestamp,
            })
        }
        "loop_guard_warning" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    message: String,
                    #[serde(default)]
                    #[allow(dead_code)]
                    injected_user_message: Option<IgnoredAny>,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::LoopGuardWarning {
                    message: r.message,
                    injected_user_message: None,
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    message: String,
                    #[serde(default)]
                    injected_user_message: Option<ChatMessage>,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::LoopGuardWarning {
                    message: r.message,
                    injected_user_message: r.injected_user_message,
                })
            }
        }
        "notice" => {
            #[derive(Deserialize)]
            struct Raw {
                kind: SessionNoticeKind,
                text: String,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::Notice {
                kind: r.kind,
                text: r.text,
            })
        }
        "turn_ended" => {
            #[derive(Deserialize)]
            struct Raw {
                outcome: TurnOutcome,
                timestamp: u64,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::TurnEnded {
                outcome: r.outcome,
                timestamp: r.timestamp,
            })
        }
        "title_changed" => {
            #[derive(Deserialize)]
            struct Raw {
                title: String,
                #[serde(default = "default_title_manual_true")]
                manual: bool,
                timestamp: u64,
            }
            let r: Raw = serde_json::from_str(trimmed)?;
            Ok(SessionRecord::TitleChanged {
                title: r.title,
                manual: r.manual,
                timestamp: r.timestamp,
            })
        }
        "user_shell_command" => {
            if skip_llm {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    command: String,
                    status: ToolRunStatus,
                    exit_code: Option<i32>,
                    duration_ms: u64,
                    output_preview: String,
                    truncated: bool,
                    #[allow(dead_code)]
                    llm_context: IgnoredAny,
                    timestamp: u64,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::UserShellCommand {
                    call_id: r.call_id,
                    command: r.command,
                    status: r.status,
                    exit_code: r.exit_code,
                    duration_ms: r.duration_ms,
                    output_preview: r.output_preview,
                    truncated: r.truncated,
                    llm_context: String::new(),
                    timestamp: r.timestamp,
                })
            } else {
                #[derive(Deserialize)]
                struct Raw {
                    call_id: String,
                    command: String,
                    status: ToolRunStatus,
                    exit_code: Option<i32>,
                    duration_ms: u64,
                    output_preview: String,
                    truncated: bool,
                    llm_context: String,
                    timestamp: u64,
                }
                let r: Raw = serde_json::from_str(trimmed)?;
                Ok(SessionRecord::UserShellCommand {
                    call_id: r.call_id,
                    command: r.command,
                    status: r.status,
                    exit_code: r.exit_code,
                    duration_ms: r.duration_ms,
                    output_preview: r.output_preview,
                    truncated: r.truncated,
                    llm_context: r.llm_context,
                    timestamp: r.timestamp,
                })
            }
        }
        _ => serde_json::from_str::<SessionRecord>(trimmed),
    }
}

fn load_and_repair_session(
    session_dir: &Path,
    expected_workspace: &Path,
    current_system_prompt: &str,
    vision_enabled: bool,
) -> Result<LoadedSession, SessionError> {
    let events_path = session_dir.join(EVENTS_FILE);

    // Pass 1: fast streaming byte scan (reusing one line buffer, zero per-line allocations)
    // to locate the final non-empty line and the last valid `Compacted` checkpoint so Pass 2
    // can skip heap-allocating superseded pre-compaction `llm_message` payloads.
    let (last_non_empty_line_no, last_compacted_line_no) = {
        let file = File::open(&events_path).map_err(|source| SessionError::Io {
            path: events_path.clone(),
            source,
        })?;
        let mut reader = BufReader::with_capacity(64 * 1024, file);
        let mut line_buf: Vec<u8> = Vec::with_capacity(8 * 1024);
        let mut line_no = 0usize;
        let mut last_non_empty = 0usize;
        let mut prev_compacted: Option<usize> = None;
        let mut last_compacted: Option<usize> = None;
        let mut last_compacted_raw: Option<Vec<u8>> = None;

        loop {
            line_buf.clear();
            let n = reader.read_until(b'\n', &mut line_buf).map_err(|source| {
                SessionError::Io {
                    path: events_path.clone(),
                    source,
                }
            })?;
            if n == 0 {
                break;
            }
            line_no += 1;
            let trimmed_bytes = trim_ascii_whitespace(&line_buf);
            if trimmed_bytes.is_empty() {
                continue;
            }
            last_non_empty = line_no;
            if let Ok(s) = std::str::from_utf8(trimmed_bytes)
                && matches!(peek_record_type(s).as_deref(), Some("compacted"))
            {
                prev_compacted = last_compacted;
                last_compacted = Some(line_no);
                last_compacted_raw = Some(trimmed_bytes.to_vec());
            }
        }

        if last_non_empty == 0 {
            return Err(SessionError::Corrupt {
                path: events_path,
                line: 1,
                reason: "session log is empty".to_string(),
            });
        }

        // Guard against a crash-truncated `Compacted` record sitting on the final line:
        // if it fails JSON validation, fall back to the previous compaction boundary so Pass 2
        // still preserves full LLM messages from the preceding window.
        let effective_compacted = if last_compacted == Some(last_non_empty) {
            let valid = last_compacted_raw
                .as_deref()
                .and_then(|b| std::str::from_utf8(b).ok())
                .is_some_and(|s| parse_session_record_fast(s, RecordParseMode::Full).is_ok());
            if valid { last_compacted } else { prev_compacted }
        } else {
            last_compacted
        };

        (last_non_empty, effective_compacted)
    };

    // Pass 2: streaming single-pass replay with a reusable line buffer (no full-file `Vec<String>`
    // or `Vec<SessionRecord>` retained in RAM).
    let file = File::open(&events_path).map_err(|source| SessionError::Io {
        path: events_path.clone(),
        source,
    })?;
    let mut reader = BufReader::with_capacity(64 * 1024, file);
    let mut line_buf: Vec<u8> = Vec::with_capacity(8 * 1024);

    let mut warnings = Vec::new();
    let mut truncated_tail = false;

    let mut header_info: Option<(String, PathBuf, String, u64)> = None;
    let mut messages = vec![ChatMessage::system(current_system_prompt)];
    let mut transcript: Vec<TranscriptSnapshot> = Vec::new();
    let mut pending_shell_context: Vec<String> = Vec::new();
    let mut pending_batch: Option<PendingToolBatch> = None;
    let mut last_prompt_tokens: u64 = 0;
    let mut last_usage: Option<SavedTurnUsage> = None;
    let mut current_title: Option<String> = None;
    let mut title_manually_set = false;
    let mut user_turn_count: usize = 0;
    let mut in_turn = false;
    let mut repaired_tool_calls = 0usize;
    let mut stripped_images = 0usize;

    let flush_incomplete_batch = |pending: &mut Option<PendingToolBatch>,
                                  messages: &mut Vec<ChatMessage>,
                                  transcript: &mut Vec<TranscriptSnapshot>,
                                  repaired: &mut usize| {
        if let Some(mut batch) = pending.take() {
            messages.push(batch.assistant_msg);
            for tc in batch.tool_calls {
                if let Some(done_msg) = batch.completed_results.remove(&tc.id) {
                    messages.push(done_msg);
                } else {
                    *repaired += 1;
                    messages.push(ChatMessage::tool_result(
                        tc.id.clone(),
                        INTERRUPTED_TOOL_MESSAGE,
                    ));
                    transcript.push(interrupted_tool_snapshot(&tc));
                }
            }
        }
    };

    let maybe_commit_complete_batch =
        |pending: &mut Option<PendingToolBatch>, messages: &mut Vec<ChatMessage>| {
            let is_complete = pending.as_ref().is_some_and(|b| {
                b.tool_calls
                    .iter()
                    .all(|tc| b.completed_results.contains_key(&tc.id))
            });
            if is_complete && let Some(mut batch) = pending.take() {
                messages.push(batch.assistant_msg);
                for tc in batch.tool_calls {
                    if let Some(msg) = batch.completed_results.remove(&tc.id) {
                        messages.push(msg);
                    }
                }
            }
        };

    let mut line_no = 0usize;
    let mut non_empty_seen = 0usize;
    loop {
        line_buf.clear();
        let n = reader.read_until(b'\n', &mut line_buf).map_err(|source| {
            SessionError::Io {
                path: events_path.clone(),
                source,
            }
        })?;
        if n == 0 {
            break;
        }
        line_no += 1;
        let trimmed_bytes = trim_ascii_whitespace(&line_buf);
        if trimmed_bytes.is_empty() {
            continue;
        }
        let pos = non_empty_seen;
        non_empty_seen += 1;
        let is_last = line_no == last_non_empty_line_no;

        let text = match std::str::from_utf8(trimmed_bytes) {
            Ok(s) => s,
            Err(_) if is_last && pos > 0 => {
                truncated_tail = true;
                warnings.push(
                    "Ignored an incomplete trailing record from an interrupted write.".to_string(),
                );
                continue;
            }
            Err(err) => {
                return Err(SessionError::Corrupt {
                    path: events_path,
                    line: line_no,
                    reason: err.to_string(),
                });
            }
        };

        let parse_mode = if pos == 0
            || last_compacted_line_no.is_none_or(|comp_line| line_no >= comp_line)
        {
            RecordParseMode::Full
        } else {
            RecordParseMode::PreCompactionReplay
        };

        let record = match parse_session_record_fast(text, parse_mode) {
            Ok(rec) => rec,
            Err(_) if is_last && pos > 0 => {
                truncated_tail = true;
                warnings.push(
                    "Ignored an incomplete trailing record from an interrupted write.".to_string(),
                );
                continue;
            }
            Err(err) => {
                return Err(SessionError::Corrupt {
                    path: events_path,
                    line: line_no,
                    reason: err.to_string(),
                });
            }
        };

        if pos == 0 {
            match record {
                SessionRecord::Header {
                    schema_version,
                    session_id,
                    workspace,
                    model,
                    created_at,
                } => {
                    if schema_version != SESSION_SCHEMA_VERSION {
                        return Err(SessionError::UnsupportedSchema {
                            found: schema_version,
                            expected: SESSION_SCHEMA_VERSION,
                        });
                    }
                    if workspace != expected_workspace {
                        return Err(SessionError::WorkspaceMismatch {
                            session_id,
                            recorded: workspace,
                            expected: expected_workspace.to_path_buf(),
                        });
                    }
                    header_info = Some((session_id, workspace, model, created_at));
                    continue;
                }
                _ => {
                    return Err(SessionError::Corrupt {
                        path: events_path,
                        line: 1,
                        reason: "first record must be a session header".to_string(),
                    });
                }
            }
        }

        match record {
            SessionRecord::Header { .. } => {}
            SessionRecord::UserPrompt {
                display_text,
                llm_prompt,
                preloaded_skill,
                ..
            } => {
                flush_incomplete_batch(
                    &mut pending_batch,
                    &mut messages,
                    &mut transcript,
                    &mut repaired_tool_calls,
                );
                // Any prior `!` commands were already folded into `llm_prompt` when persisted.
                pending_shell_context.clear();
                user_turn_count += 1;
                if current_title.is_none() {
                    let fallback = summarize_title(&display_text);
                    if !fallback.is_empty() {
                        current_title = Some(fallback);
                    }
                }
                messages.push(ChatMessage::user(llm_prompt));
                transcript.push(TranscriptSnapshot::User { text: display_text });
                if let Some((id, name)) = preloaded_skill {
                    transcript.push(TranscriptSnapshot::SkillLoaded { id, name });
                }
                in_turn = true;
            }
            SessionRecord::AssistantReasoning { text, elapsed_ms } => {
                transcript.push(TranscriptSnapshot::Reasoning { text, elapsed_ms });
            }
            SessionRecord::AssistantToolBatch {
                content,
                tool_calls,
            } => {
                flush_incomplete_batch(
                    &mut pending_batch,
                    &mut messages,
                    &mut transcript,
                    &mut repaired_tool_calls,
                );
                if let Some(text) = &content
                    && !text.is_empty()
                {
                    transcript.push(TranscriptSnapshot::AssistantMarkdown {
                        text: text.clone(),
                        footer: None,
                    });
                }
                pending_batch = Some(PendingToolBatch {
                    assistant_msg: ChatMessage::assistant(content, Some(tool_calls.clone())),
                    tool_calls,
                    completed_results: HashMap::new(),
                });
            }
            SessionRecord::ToolBashFinished {
                call_id,
                command,
                status,
                exit_code,
                duration_ms,
                output_preview,
                truncated,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::ToolCall {
                    call_id: call_id.clone(),
                    command,
                    status,
                    exit_code,
                    duration_ms,
                    output: output_preview,
                    truncated,
                });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolActivityFinished {
                call_id,
                tool_name,
                summary,
                diff_preview,
                is_error,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::ToolActivity {
                    tool_name,
                    summary,
                    diff_preview,
                    is_error,
                });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolExploreFinished {
                call_id,
                mission,
                steps,
                duration_ms,
                context_tokens,
                tokens_per_sec,
                is_error,
                preview,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::ExploreCard {
                    call_id: call_id.clone(),
                    mission,
                    steps,
                    duration_ms,
                    context_tokens,
                    tokens_per_sec,
                    is_error,
                    preview,
                });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolQuestionFinished {
                call_id,
                answers,
                dismissed,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::QuestionSummary { answers, dismissed });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolSkillFinished {
                call_id,
                id,
                name,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::SkillLoaded { id, name });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolStatusUpdateFinished {
                call_id,
                status,
                message,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::StatusUpdate { status, message });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolResultSynthetic {
                call_id,
                tool_name,
                reason,
                llm_message,
            } => {
                transcript.push(TranscriptSnapshot::ToolActivity {
                    tool_name: tool_name.clone(),
                    summary: format!("{tool_name} ({reason})"),
                    diff_preview: None,
                    is_error: true,
                });
                if let Some(batch) = &mut pending_batch {
                    batch.completed_results.insert(call_id, llm_message);
                }
                maybe_commit_complete_batch(&mut pending_batch, &mut messages);
            }
            SessionRecord::ToolBatchImages { message } => {
                // Defer blob hydration/stripping until after all records (including any
                // `Compacted` checkpoints) have been replayed so superseded pre-compaction
                // image blobs are never read or base64-encoded from disk.
                messages.push(message);
            }
            SessionRecord::AssistantFinal { content } => {
                flush_incomplete_batch(
                    &mut pending_batch,
                    &mut messages,
                    &mut transcript,
                    &mut repaired_tool_calls,
                );
                messages.push(ChatMessage::assistant(Some(content.clone()), None));
                transcript.push(TranscriptSnapshot::AssistantMarkdown {
                    text: content,
                    footer: None,
                });
            }
            SessionRecord::StepUsage {
                prompt_tokens,
                completion_tokens,
                tokens_per_sec,
                model,
            } => {
                last_prompt_tokens = prompt_tokens;
                let carried_tps = tokens_per_sec
                    .or_else(|| last_usage.as_ref().and_then(|u| u.tokens_per_sec));
                last_usage = Some(SavedTurnUsage {
                    prompt_tokens,
                    completion_tokens,
                    elapsed_ms: 0,
                    tokens_per_sec: carried_tps,
                    model,
                });
            }
            SessionRecord::TurnUsage {
                prompt_tokens,
                completion_tokens,
                elapsed_ms,
                tokens_per_sec,
                step_tokens_per_sec,
                model,
            } => {
                last_prompt_tokens = prompt_tokens;
                let tps = tokens_per_sec
                    .map(|v| format!(" · {v:.1} tok/s"))
                    .unwrap_or_default();
                let meta = format!(
                    "{model} · {:.1}s{tps}",
                    Duration::from_millis(elapsed_ms).as_secs_f64()
                );
                if let Some(TranscriptSnapshot::AssistantMarkdown { footer, .. }) = transcript
                    .iter_mut()
                    .rev()
                    .find(|b| matches!(b, TranscriptSnapshot::AssistantMarkdown { .. }))
                {
                    *footer = Some(meta);
                }
                let bar_tps = step_tokens_per_sec
                    .or(tokens_per_sec)
                    .or_else(|| last_usage.as_ref().and_then(|u| u.tokens_per_sec));
                last_usage = Some(SavedTurnUsage {
                    prompt_tokens,
                    completion_tokens,
                    elapsed_ms,
                    tokens_per_sec: bar_tps,
                    model,
                });
            }
            SessionRecord::Compacted {
                mut compacted_messages,
                before_messages,
                summary_chars,
                automatic,
                ..
            } => {
                flush_incomplete_batch(
                    &mut pending_batch,
                    &mut messages,
                    &mut transcript,
                    &mut repaired_tool_calls,
                );
                if compacted_messages.is_empty() {
                    compacted_messages.push(ChatMessage::system(current_system_prompt));
                } else {
                    compacted_messages[0] = ChatMessage::system(current_system_prompt);
                }
                messages = compacted_messages;
                pending_shell_context.clear();
                last_prompt_tokens = 0;
                last_usage = None;
                let message = crate::compaction::extract_compacted_message(&messages);
                transcript.push(TranscriptSnapshot::Compacted {
                    before_messages,
                    summary_chars,
                    automatic,
                    message,
                });
            }
            SessionRecord::LoopGuardWarning {
                message,
                injected_user_message,
            } => {
                transcript.push(TranscriptSnapshot::Notice {
                    kind: SessionNoticeKind::Warning,
                    text: message,
                });
                if let Some(user_msg) = injected_user_message {
                    messages.push(user_msg);
                }
            }
            SessionRecord::Notice { kind, text } => {
                transcript.push(TranscriptSnapshot::Notice { kind, text });
            }
            SessionRecord::TurnEnded { .. } => {
                flush_incomplete_batch(
                    &mut pending_batch,
                    &mut messages,
                    &mut transcript,
                    &mut repaired_tool_calls,
                );
                in_turn = false;
            }
            SessionRecord::TitleChanged { title, manual, .. } => {
                if !title.trim().is_empty() {
                    current_title = Some(title);
                }
                if manual {
                    title_manually_set = true;
                }
            }
            SessionRecord::UserShellCommand {
                call_id,
                command,
                status,
                exit_code,
                duration_ms,
                output_preview,
                truncated,
                llm_context,
                ..
            } => {
                if current_title.is_none() {
                    let fallback = summarize_title(&format!("!{command}"));
                    if !fallback.is_empty() {
                        current_title = Some(fallback);
                    }
                }
                transcript.push(TranscriptSnapshot::ToolCall {
                    call_id,
                    command,
                    status,
                    exit_code,
                    duration_ms,
                    output: output_preview,
                    truncated,
                });
                if !llm_context.is_empty() {
                    pending_shell_context.push(llm_context);
                }
            }
        }
    }

    let Some((session_id, recorded_workspace, saved_model, created_at)) = header_info else {
        return Err(SessionError::Corrupt {
            path: events_path,
            line: 1,
            reason: "first record must be a session header".to_string(),
        });
    };

    flush_incomplete_batch(
        &mut pending_batch,
        &mut messages,
        &mut transcript,
        &mut repaired_tool_calls,
    );

    // Hydrate `blob://` sidecar image references (or strip images when vision is disabled)
    // once over only the surviving post-compaction messages.
    for msg in &mut messages {
        let (stripped, blob_warnings) =
            hydrate_or_strip_message_images(session_dir, msg, vision_enabled);
        stripped_images += stripped;
        warnings.extend(blob_warnings);
    }

    let interrupted = in_turn || repaired_tool_calls > 0 || truncated_tail;
    let can_continue = messages.len() > 1
        && matches!(
            messages.last().map(|m| &m.role),
            Some(Role::User | Role::Tool)
        );

    Ok(LoadedSession {
        id: session_id,
        workspace: recorded_workspace,
        saved_model,
        created_at,
        messages,
        last_prompt_tokens,
        last_usage,
        transcript,
        pending_shell_context,
        title: current_title,
        title_manually_set,
        user_turn_count,
        interrupted,
        can_continue,
        repaired_tool_calls,
        stripped_images,
        warnings,
    })
}

fn trim_ascii_whitespace(mut bytes: &[u8]) -> &[u8] {
    while let Some(&first) = bytes.first() {
        if first.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    while let Some(&last) = bytes.last() {
        if last.is_ascii_whitespace() {
            bytes = &bytes[..bytes.len() - 1];
        } else {
            break;
        }
    }
    bytes
}

fn parse_follow_line(
    line_bytes: &[u8],
    records: &mut Vec<SessionRecord>,
    warnings: &mut Vec<String>,
) {
    let trimmed_bytes = trim_ascii_whitespace(line_bytes);
    if trimmed_bytes.is_empty() {
        return;
    }
    let line_str = String::from_utf8_lossy(trimmed_bytes);
    let trimmed = line_str.trim();
    if trimmed.is_empty() {
        return;
    }
    match parse_session_record_fast(trimmed, RecordParseMode::Follow) {
        Ok(rec) => records.push(rec),
        Err(err) => warnings.push(format!("Skipped malformed session record: {err}")),
    }
}

/// Scan complete `\n`-terminated lines in `buf` in strict O(N) time without shifting elements,
/// returning the byte offset immediately after the final `\n` consumed.
fn parse_complete_follow_lines(
    buf: &[u8],
    records: &mut Vec<SessionRecord>,
    warnings: &mut Vec<String>,
) -> usize {
    let mut consumed = 0usize;
    while let Some(rel_nl) = buf[consumed..].iter().position(|&b| b == b'\n') {
        let line_end = consumed + rel_nl;
        parse_follow_line(&buf[consumed..line_end], records, warnings);
        consumed = line_end + 1;
    }
    consumed
}

/// Result of a single incremental read-only poll against an active or idle session's `events.jsonl`.
#[derive(Debug, Clone)]
pub struct FollowBatch {
    pub records: Vec<SessionRecord>,
    /// Whether the session's advisory `.lock` is currently held by a live agent process.
    pub active: bool,
    /// Non-fatal decode warnings for malformed complete lines.
    pub warnings: Vec<String>,
    /// Remaining unloaded bytes of earlier history before the earliest loaded record (`0` = at start).
    pub earlier_bytes: u64,
}

/// Result of loading one older chunk of history backwards in [`SessionLogFollower::load_older`].
#[derive(Debug, Clone)]
pub struct FollowOlderBatch {
    pub records: Vec<SessionRecord>,
    pub warnings: Vec<String>,
    /// Remaining unloaded bytes before the newly updated head offset (`0` = reached beginning).
    pub earlier_bytes: u64,
    /// Exact byte span read for this chunk.
    pub loaded_bytes: u64,
}

/// Incremental, lock-free read-only follower for `<session_dir>/events.jsonl`.
///
/// Opens large logs directly on the recent tail (`DEFAULT_FOLLOW_INITIAL_TAIL_BYTES`) for O(1)
/// startup, streams live appends in O(new bytes) while buffering partial trailing writes until
/// `\n` arrives, and supports lazy backwards pagination via [`Self::load_older`].
pub struct SessionLogFollower {
    session_dir: PathBuf,
    events_path: PathBuf,
    /// Byte offset immediately after line 1 (`Header`), or `0` when loaded from byte 0.
    header_end_offset: u64,
    /// Earliest loaded line-start byte offset in `events.jsonl`.
    head_offset: u64,
    /// Live tail read cursor (advances forward on `poll()`).
    tail_offset: u64,
    pending_bytes: Vec<u8>,
    initial_tail_bytes: u64,
    page_chunk_bytes: u64,
    initialized: bool,
}

impl SessionLogFollower {
    pub fn open(session_dir: PathBuf) -> Result<Self, SessionError> {
        Self::open_with_window(
            session_dir,
            DEFAULT_FOLLOW_INITIAL_TAIL_BYTES,
            DEFAULT_FOLLOW_PAGE_CHUNK_BYTES,
        )
    }

    /// Open a follower with custom initial tail window and backward pagination chunk sizes.
    pub fn open_with_window(
        session_dir: PathBuf,
        initial_tail_bytes: u64,
        page_chunk_bytes: u64,
    ) -> Result<Self, SessionError> {
        let events_path = session_dir.join(EVENTS_FILE);
        if !events_path.is_file() {
            let id = session_dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("<unknown>")
                .to_string();
            return Err(SessionError::NotFound(id));
        }
        Ok(Self {
            session_dir,
            events_path,
            header_end_offset: 0,
            head_offset: 0,
            tail_offset: 0,
            pending_bytes: Vec::new(),
            initial_tail_bytes: initial_tail_bytes.max(1),
            page_chunk_bytes: page_chunk_bytes.max(1),
            initialized: false,
        })
    }

    pub fn session_dir(&self) -> &Path {
        &self.session_dir
    }

    pub fn is_active(&self) -> bool {
        SessionLock::is_locked(&self.session_dir)
    }

    /// Remaining unloaded bytes of earlier history before the earliest loaded record.
    pub fn earlier_bytes(&self) -> u64 {
        self.head_offset.saturating_sub(self.header_end_offset)
    }

    /// Whether older history remains before the currently loaded tail window.
    pub fn has_earlier_history(&self) -> bool {
        self.earlier_bytes() > 0
    }

    /// Read any newly flushed complete JSONL lines since the last poll without locking `.lock`.
    ///
    /// On the first call, files smaller than `initial_tail_bytes` are read from byte 0, while
    /// larger files read line 1 (`Header`) + sidecar `meta.json` and seek directly to the recent
    /// tail window so startup stays O(1) even on multi-GiB session logs.
    pub fn poll(&mut self) -> Result<FollowBatch, SessionError> {
        let mut file = File::open(&self.events_path).map_err(|source| SessionError::Io {
            path: self.events_path.clone(),
            source,
        })?;
        let file_len = file
            .metadata()
            .map_err(|source| SessionError::Io {
                path: self.events_path.clone(),
                source,
            })?
            .len();

        let mut records = Vec::new();
        let mut warnings = Vec::new();

        if !self.initialized {
            self.initialized = true;
            if file_len == 0 {
                return Ok(FollowBatch {
                    records,
                    active: self.is_active(),
                    warnings,
                    earlier_bytes: 0,
                });
            }

            if file_len <= self.initial_tail_bytes {
                self.pending_bytes.reserve(file_len as usize);
                let prev_len = self.pending_bytes.len();
                file.read_to_end(&mut self.pending_bytes)
                    .map_err(|source| SessionError::Io {
                        path: self.events_path.clone(),
                        source,
                    })?;
                let bytes_read = self.pending_bytes.len().saturating_sub(prev_len) as u64;
                self.header_end_offset = 0;
                self.head_offset = 0;
                self.tail_offset = bytes_read;

                let consumed =
                    parse_complete_follow_lines(&self.pending_bytes, &mut records, &mut warnings);
                self.compact_pending(consumed);
            } else {
                // Large session log: read line 1 (`Header`) + `meta.json` for accurate header/title,
                // then seek backwards from EOF to load only the recent tail window.
                let mut header_buf = Vec::with_capacity(512);
                {
                    let mut reader = BufReader::new(&mut file);
                    reader
                        .read_until(b'\n', &mut header_buf)
                        .map_err(|source| SessionError::Io {
                            path: self.events_path.clone(),
                            source,
                        })?;
                }
                self.header_end_offset = header_buf.len() as u64;
                parse_follow_line(&header_buf, &mut records, &mut warnings);

                if let Some(meta) = read_meta(&self.session_dir) {
                    if let Some(SessionRecord::Header { model, .. }) = records.first_mut()
                        && !meta.model.is_empty()
                    {
                        *model = meta.model.clone();
                    }
                    if !meta.title.trim().is_empty() {
                        records.push(SessionRecord::TitleChanged {
                            title: meta.title,
                            manual: true,
                            timestamp: meta.updated_at,
                        });
                    }
                }

                // Expand window backwards if a single record exceeds `initial_tail_bytes`.
                let mut window = self.initial_tail_bytes;
                let (tail_buf, start_in_buf, head_offset, actual_end) = loop {
                    let seek_start = file_len
                        .saturating_sub(window)
                        .max(self.header_end_offset);
                    file.seek(SeekFrom::Start(seek_start))
                        .map_err(|source| SessionError::Io {
                            path: self.events_path.clone(),
                            source,
                        })?;
                    let mut buf = Vec::with_capacity(
                        file_len.saturating_sub(seek_start).min(64 * 1024 * 1024) as usize,
                    );
                    file.read_to_end(&mut buf).map_err(|source| SessionError::Io {
                        path: self.events_path.clone(),
                        source,
                    })?;
                    let end_pos = seek_start.saturating_add(buf.len() as u64);

                    if seek_start <= self.header_end_offset {
                        break (buf, 0usize, self.header_end_offset, end_pos);
                    }
                    if let Some(first_nl) = buf.iter().position(|&b| b == b'\n')
                        && buf[first_nl + 1..].contains(&b'\n')
                    {
                        let start = first_nl + 1;
                        let head = seek_start.saturating_add(start as u64);
                        break (buf, start, head, end_pos);
                    }
                    window = window.saturating_mul(2);
                };

                self.head_offset = head_offset;
                self.tail_offset = actual_end;
                let tail_slice = &tail_buf[start_in_buf..];
                let consumed =
                    parse_complete_follow_lines(tail_slice, &mut records, &mut warnings);
                if consumed < tail_slice.len() {
                    self.pending_bytes.extend_from_slice(&tail_slice[consumed..]);
                }
            }

            return Ok(FollowBatch {
                records,
                active: self.is_active(),
                warnings,
                earlier_bytes: self.earlier_bytes(),
            });
        }

        if file_len > self.tail_offset {
            file.seek(SeekFrom::Start(self.tail_offset))
                .map_err(|source| SessionError::Io {
                    path: self.events_path.clone(),
                    source,
                })?;
            let prev_len = self.pending_bytes.len();
            let to_reserve = file_len
                .saturating_sub(self.tail_offset)
                .min(64 * 1024 * 1024) as usize;
            self.pending_bytes.reserve(to_reserve);
            file.read_to_end(&mut self.pending_bytes)
                .map_err(|source| SessionError::Io {
                    path: self.events_path.clone(),
                    source,
                })?;
            let bytes_read = self.pending_bytes.len().saturating_sub(prev_len) as u64;
            self.tail_offset = self.tail_offset.saturating_add(bytes_read);

            // Consume all complete `\n`-terminated lines in O(N); shift remaining partial tail once.
            let consumed =
                parse_complete_follow_lines(&self.pending_bytes, &mut records, &mut warnings);
            self.compact_pending(consumed);
        }

        Ok(FollowBatch {
            records,
            active: self.is_active(),
            warnings,
            earlier_bytes: self.earlier_bytes(),
        })
    }

    /// Read the previous chunk of earlier history backwards from `head_offset` (stopping at
    /// `header_end_offset` so line 1 is never duplicated).
    pub fn load_older(&mut self) -> Result<FollowOlderBatch, SessionError> {
        if !self.has_earlier_history() {
            return Ok(FollowOlderBatch {
                records: Vec::new(),
                warnings: Vec::new(),
                earlier_bytes: 0,
                loaded_bytes: 0,
            });
        }

        let mut file = File::open(&self.events_path).map_err(|source| SessionError::Io {
            path: self.events_path.clone(),
            source,
        })?;
        let chunk_end = self.head_offset;
        let mut window = self.page_chunk_bytes;

        let (buf, start_in_buf, new_head) = loop {
            let raw_start = chunk_end
                .saturating_sub(window)
                .max(self.header_end_offset);
            let to_read = chunk_end.saturating_sub(raw_start);
            file.seek(SeekFrom::Start(raw_start))
                .map_err(|source| SessionError::Io {
                    path: self.events_path.clone(),
                    source,
                })?;
            let mut buf = Vec::with_capacity(to_read.min(64 * 1024 * 1024) as usize);
            Read::by_ref(&mut file)
                .take(to_read)
                .read_to_end(&mut buf)
                .map_err(|source| SessionError::Io {
                    path: self.events_path.clone(),
                    source,
                })?;

            if raw_start <= self.header_end_offset {
                break (buf, 0usize, self.header_end_offset);
            }
            if let Some(first_nl) = buf.iter().position(|&b| b == b'\n')
                && first_nl + 1 < buf.len()
            {
                let start = first_nl + 1;
                let head = raw_start.saturating_add(start as u64);
                break (buf, start, head);
            }
            window = window.saturating_mul(2);
        };

        let mut records = Vec::new();
        let mut warnings = Vec::new();
        let slice = &buf[start_in_buf..];
        let consumed = parse_complete_follow_lines(slice, &mut records, &mut warnings);
        // If `chunk_end` had an edge-case line without trailing `\n` (not normally possible),
        // parse any leftover bytes cleanly.
        if consumed < slice.len() {
            parse_follow_line(&slice[consumed..], &mut records, &mut warnings);
        }

        let loaded_bytes = chunk_end.saturating_sub(new_head);
        self.head_offset = new_head;

        Ok(FollowOlderBatch {
            records,
            warnings,
            earlier_bytes: self.earlier_bytes(),
            loaded_bytes,
        })
    }

    fn compact_pending(&mut self, consumed: usize) {
        if consumed == 0 {
            return;
        }
        if consumed >= self.pending_bytes.len() {
            self.pending_bytes.clear();
            // Avoid retaining an oversized buffer after a large initial/burst read.
            if self.pending_bytes.capacity() > 256 * 1024 {
                self.pending_bytes.shrink_to(64 * 1024);
            }
        } else {
            let remaining = self.pending_bytes.len() - consumed;
            self.pending_bytes.copy_within(consumed.., 0);
            self.pending_bytes.truncate(remaining);
        }
    }
}

fn interrupted_tool_snapshot(tc: &ToolCall) -> TranscriptSnapshot {
    match tc.function.name.as_str() {
        "bash" => {
            let cmd = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                .ok()
                .and_then(|v| v.get("command").and_then(|c| c.as_str()).map(String::from))
                .unwrap_or_else(|| "<interrupted command>".to_string());
            TranscriptSnapshot::ToolCall {
                call_id: tc.id.clone(),
                command: cmd,
                status: ToolRunStatus::Cancelled,
                exit_code: None,
                duration_ms: 0,
                output: "Interrupted before completion.".to_string(),
                truncated: false,
            }
        }
        "explore" => {
            let mission = serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                .ok()
                .and_then(|v| v.get("mission").and_then(|m| m.as_str()).map(String::from))
                .unwrap_or_else(|| "explore".to_string());
            TranscriptSnapshot::ExploreCard {
                call_id: tc.id.clone(),
                mission,
                steps: 0,
                duration_ms: 0,
                context_tokens: None,
                tokens_per_sec: None,
                is_error: true,
                preview: "Interrupted before completion.".to_string(),
            }
        }
        other => TranscriptSnapshot::ToolActivity {
            tool_name: other.to_string(),
            summary: format!("{other} (interrupted before completion)"),
            diff_preview: None,
            is_error: true,
        },
    }
}

fn externalize_message_images(
    session_dir: &Path,
    message: &mut ChatMessage,
) -> Result<(), SessionError> {
    let Some(MessageContent::Parts(parts)) = &mut message.content else {
        return Ok(());
    };
    let blobs_dir = session_dir.join(BLOBS_DIR);
    for part in parts.iter_mut() {
        if let ContentPart::ImageUrl { image_url } = part
            && let Some((mime, b64)) = parse_data_uri(&image_url.url)
            && let Ok(raw) = base64::engine::general_purpose::STANDARD.decode(b64)
        {
            ensure_private_dir(&blobs_dir)?;
            let digest = sha256_hex(&raw);
            let blob_path = blobs_dir.join(&digest);
            if !blob_path.exists() {
                write_private_file(&blob_path, &raw)?;
            }
            image_url.url = format!("{BLOB_URI_PREFIX}{digest};mime={mime}");
        }
    }
    Ok(())
}

fn hydrate_or_strip_message_images(
    session_dir: &Path,
    message: &mut ChatMessage,
    vision_enabled: bool,
) -> (usize, Vec<String>) {
    let mut stripped = 0usize;
    let mut warnings = Vec::new();
    let Some(MessageContent::Parts(parts)) = &mut message.content else {
        return (0, warnings);
    };

    for part in parts.iter_mut() {
        let ContentPart::ImageUrl { image_url } = part else {
            continue;
        };
        if !vision_enabled {
            *part = ContentPart::Text {
                text: "[Image data omitted: vision is disabled for this session]".to_string(),
            };
            stripped += 1;
            continue;
        }
        if let Some(rest) = image_url.url.strip_prefix(BLOB_URI_PREFIX) {
            let (hash, mime) = match rest.split_once(";mime=") {
                Some((h, m)) => (h, m),
                None => (rest, "image/png"),
            };
            if is_valid_sha256_hex(hash) {
                let blob_path = session_dir.join(BLOBS_DIR).join(hash);
                match fs::read(&blob_path) {
                    Ok(raw) => {
                        let b64 = base64::engine::general_purpose::STANDARD.encode(raw);
                        image_url.url = format!("data:{mime};base64,{b64}");
                    }
                    Err(_) => {
                        warnings.push(format!(
                            "Image blob {} is missing on disk; substituted text placeholder.",
                            &hash[..12]
                        ));
                        *part = ContentPart::Text {
                            text: format!(
                                "[Image data unavailable: blob {} missing on disk]",
                                &hash[..12]
                            ),
                        };
                        stripped += 1;
                    }
                }
            } else {
                warnings.push("Ignored invalid image blob reference in session log.".to_string());
                *part = ContentPart::Text {
                    text: "[Image data unavailable: invalid blob reference]".to_string(),
                };
                stripped += 1;
            }
        }
    }

    collapse_text_only_parts(message);
    (stripped, warnings)
}

fn collapse_text_only_parts(msg: &mut ChatMessage) {
    let should_collapse = matches!(
        &msg.content,
        Some(MessageContent::Parts(parts))
            if !parts.iter().any(|p| matches!(p, ContentPart::ImageUrl { .. }))
    );
    if should_collapse && let Some(MessageContent::Parts(parts)) = msg.content.take() {
        let joined = parts
            .into_iter()
            .filter_map(|p| match p {
                ContentPart::Text { text } => Some(text),
                ContentPart::ImageUrl { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        msg.content = Some(MessageContent::Text(joined));
    }
}

fn parse_data_uri(url: &str) -> Option<(&str, &str)> {
    let rest = url.strip_prefix("data:")?;
    let (mime, b64) = rest.split_once(";base64,")?;
    if mime.is_empty() || b64.is_empty() {
        None
    } else {
        Some((mime, b64))
    }
}

fn read_meta(session_dir: &Path) -> Option<SessionMeta> {
    let raw = fs::read_to_string(session_dir.join(META_FILE)).ok()?;
    let meta: SessionMeta = serde_json::from_str(&raw).ok()?;
    if meta.schema_version == SESSION_SCHEMA_VERSION {
        Some(meta)
    } else {
        None
    }
}

fn reconstruct_meta_from_events(
    session_dir: &Path,
    fallback_id: &str,
    fallback_workspace: &Path,
) -> Result<SessionMeta, SessionError> {
    let events_path = session_dir.join(EVENTS_FILE);
    let file = File::open(&events_path).map_err(|source| SessionError::Io {
        path: events_path.clone(),
        source,
    })?;
    let mut meta = SessionMeta {
        schema_version: SESSION_SCHEMA_VERSION,
        id: fallback_id.to_string(),
        workspace: fallback_workspace.to_path_buf(),
        model: String::new(),
        created_at: 0,
        updated_at: 0,
        turn_count: 0,
        title: String::new(),
        in_progress: false,
    };
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(rec) = serde_json::from_str::<SessionRecord>(trimmed) else {
            break;
        };
        match rec {
            SessionRecord::Header {
                session_id,
                workspace,
                model,
                created_at,
                ..
            } => {
                meta.id = session_id;
                meta.workspace = workspace;
                meta.model = model;
                meta.created_at = created_at;
                meta.updated_at = created_at;
            }
            SessionRecord::UserPrompt {
                display_text,
                timestamp,
                ..
            } => {
                meta.turn_count += 1;
                meta.updated_at = timestamp;
                meta.in_progress = true;
                if meta.title.is_empty() {
                    meta.title = summarize_title(&display_text);
                }
            }
            SessionRecord::TurnEnded { timestamp, .. } => {
                meta.updated_at = timestamp;
                meta.in_progress = false;
            }
            SessionRecord::Compacted { timestamp, .. } => {
                meta.updated_at = timestamp;
            }
            SessionRecord::TitleChanged { title, .. } => {
                meta.title = title;
            }
            SessionRecord::UserShellCommand {
                command, timestamp, ..
            } => {
                meta.turn_count += 1;
                meta.updated_at = timestamp;
                if meta.title.is_empty() {
                    meta.title = summarize_title(&format!("!{command}"));
                }
            }
            _ => {}
        }
    }
    Ok(meta)
}

fn write_jsonl_line(
    file: &mut File,
    path: &Path,
    record: &SessionRecord,
) -> Result<(), SessionError> {
    let mut line = serde_json::to_string(record).map_err(|e| SessionError::Serialize(e.to_string()))?;
    line.push('\n');
    file.write_all(line.as_bytes())
        .and_then(|()| file.flush())
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn write_meta_atomic(session_dir: &Path, meta: &SessionMeta) -> Result<(), SessionError> {
    let payload =
        serde_json::to_vec_pretty(meta).map_err(|e| SessionError::Serialize(e.to_string()))?;
    let tmp_path = session_dir.join(format!("{META_FILE}.tmp.{}", std::process::id()));
    let final_path = session_dir.join(META_FILE);
    write_private_file(&tmp_path, &payload)?;
    fs::rename(&tmp_path, &final_path).map_err(|source| {
        let _ = fs::remove_file(&tmp_path);
        SessionError::Io {
            path: final_path,
            source,
        }
    })
}

fn ensure_private_dir(path: &Path) -> Result<(), SessionError> {
    if path.is_dir() {
        return Ok(());
    }
    let mut builder = fs::DirBuilder::new();
    builder.recursive(true).mode(0o700);
    builder.create(path).map_err(|source| SessionError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o700));
    Ok(())
}

fn open_private_append(path: &Path) -> Result<File, SessionError> {
    OpenOptions::new()
        .create(true)
        .append(true)
        .mode(0o600)
        .open(path)
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })
}

fn write_private_file(path: &Path, bytes: &[u8]) -> Result<(), SessionError> {
    let mut file = OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .mode(0o600)
        .open(path)
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })?;
    file.write_all(bytes)
        .and_then(|()| file.flush())
        .map_err(|source| SessionError::Io {
            path: path.to_path_buf(),
            source,
        })
}

pub fn validate_session_id(id: &str) -> Result<(), SessionError> {
    if id.is_empty()
        || id.len() > 128
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(SessionError::InvalidId(id.to_string()));
    }
    Ok(())
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

pub fn summarize_title(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for ch in collapsed.chars().take(72) {
        out.push(ch);
    }
    if collapsed.chars().count() > 72 {
        out.push('…');
    }
    out
}

/// Normalize a user-provided custom session title (collapses whitespace, rejects empty, caps at 120 chars).
pub fn normalize_custom_title(text: &str) -> Result<String, SessionError> {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        return Err(SessionError::InvalidTitle(
            "session title cannot be empty".to_string(),
        ));
    }
    let mut out = String::new();
    for ch in collapsed.chars().take(120) {
        out.push(ch);
    }
    if collapsed.chars().count() > 120 {
        out.push('…');
    }
    Ok(out)
}

/// Human-friendly binary byte count (`512 B`, `14.2 KiB`, `2.3 MiB`, `1.1 GiB`).
pub fn format_bytes_compact(bytes: u64) -> String {
    const KIB: f64 = 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    let b = bytes as f64;
    if bytes < 1024 {
        format!("{bytes} B")
    } else if b < MIB {
        let v = b / KIB;
        if v >= 100.0 {
            format!("{v:.0} KiB")
        } else {
            format!("{v:.1} KiB")
        }
    } else if b < GIB {
        let v = b / MIB;
        if v >= 100.0 {
            format!("{v:.0} MiB")
        } else {
            format!("{v:.1} MiB")
        }
    } else {
        format!("{:.1} GiB", b / GIB)
    }
}

/// Deterministic 16-hex-char bucket name derived from canonicalized workspace path.
pub fn workspace_hash(workspace: &Path) -> String {
    let bytes = workspace.as_os_str().as_encoded_bytes();
    sha256_hex(bytes)[..16].to_string()
}

pub fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Generate a sortable, collision-resistant session ID (`YYYYMMDD-HHMMSS-<6hex>`).
pub fn generate_session_id() -> String {
    let now = unix_now_secs();
    let ts = format_session_id_timestamp(now);
    let rand_bytes = random_3_bytes();
    format!(
        "{ts}-{:02x}{:02x}{:02x}",
        rand_bytes[0], rand_bytes[1], rand_bytes[2]
    )
}

fn random_3_bytes() -> [u8; 3] {
    let mut buf = [0u8; 3];
    if let Ok(mut f) = File::open("/dev/urandom")
        && std::io::Read::read_exact(&mut f, &mut buf).is_ok()
    {
        return buf;
    }
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.subsec_nanos())
        .unwrap_or(0);
    let mix = nanos ^ std::process::id().wrapping_mul(2_654_435_761);
    [(mix >> 16) as u8, (mix >> 8) as u8, mix as u8]
}

/// Convert Unix epoch seconds to `(year, month, day, hour, minute, second)` in UTC
/// using Howard Hinnant's civil-from-days algorithm (zero external crate dependencies).
fn utc_components(epoch_secs: u64) -> (i64, u32, u32, u32, u32, u32) {
    let secs_of_day = (epoch_secs % 86_400) as u32;
    let hour = secs_of_day / 3600;
    let minute = (secs_of_day % 3600) / 60;
    let second = secs_of_day % 60;

    let z = (epoch_secs / 86_400) as i64 + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64; // [0, 146096]
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365; // [0, 399]
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100); // [0, 365]
    let mp = (5 * doy + 2) / 153; // [0, 11]
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32; // [1, 31]
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32; // [1, 12]
    let year = y + if m <= 2 { 1 } else { 0 };
    (year, m, d, hour, minute, second)
}

pub fn format_session_id_timestamp(epoch_secs: u64) -> String {
    let (y, m, d, hh, mm, ss) = utc_components(epoch_secs);
    format!("{y:04}{m:02}{d:02}-{hh:02}{mm:02}{ss:02}")
}

/// Human-friendly compact UTC timestamp (`YYYY-MM-DD HH:MM UTC`) for CLI and `/sessions` UI.
pub fn format_utc_compact(epoch_secs: u64) -> String {
    let (y, m, d, hh, mm, _) = utc_components(epoch_secs);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02} UTC")
}

/// Short UTC timestamp (`YYYY-MM-DD HH:MM`) for dense table/list columns.
pub fn format_utc_short(epoch_secs: u64) -> String {
    let (y, m, d, hh, mm, _) = utc_components(epoch_secs);
    format!("{y:04}-{m:02}-{d:02} {hh:02}:{mm:02}")
}

/// Pure-Rust FIPS 180-4 SHA-256 returning lowercase 64-char hex digest (zero external deps).
pub fn sha256_hex(data: &[u8]) -> String {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];

    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64).wrapping_mul(8);
    let mut padded = data.to_vec();
    padded.push(0x80);
    while (padded.len() % 64) != 56 {
        padded.push(0);
    }
    padded.extend_from_slice(&bit_len.to_be_bytes());

    for chunk in padded.as_chunks::<64>().0 {
        let mut w = [0u32; 64];
        for (i, word) in chunk.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_be_bytes(*word);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }

        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut hex = String::with_capacity(64);
    for word in h {
        hex.push_str(&format!("{word:08x}"));
    }
    hex
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::agent::is_history_structurally_valid;
    use crate::llm::{ImageUrl, ToolCallFunction};
    use tempfile::TempDir;

    fn sample_tool_call(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: id.to_string(),
            kind: "function".to_string(),
            function: ToolCallFunction {
                name: name.to_string(),
                arguments: args.to_string(),
            },
        }
    }

    #[test]
    fn sha256_matches_standard_fips_test_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn utc_formatting_handles_epoch_and_leap_years() {
        assert_eq!(format_utc_compact(0), "1970-01-01 00:00 UTC");
        // 2024-02-29 12:34:56 UTC = 1709210096
        assert_eq!(format_utc_compact(1_709_210_096), "2024-02-29 12:34 UTC");
        assert_eq!(
            format_session_id_timestamp(1_709_210_096),
            "20240229-123456"
        );
    }

    #[test]
    fn lazy_creation_skips_disk_until_first_append_and_enforces_private_permissions() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen-test").unwrap();
        let id = writer.session_id().unwrap().to_string();
        assert!(!writer.has_persisted_turns());
        assert!(store.list_sessions(&ws).unwrap().is_empty());

        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "hello world".into(),
                llm_prompt: "hello world".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        assert!(writer.has_persisted_turns());

        let sdir = store.session_dir(&ws, &id).unwrap();
        let dir_mode = fs::metadata(&sdir).unwrap().permissions().mode() & 0o777;
        let file_mode = fs::metadata(sdir.join(EVENTS_FILE))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(dir_mode, 0o700);
        assert_eq!(file_mode, 0o600);

        // Lock is held while writer is alive.
        let list = store.list_sessions(&ws).unwrap();
        assert_eq!(list.len(), 1);
        assert!(list[0].active);
        assert!(matches!(
            store.open_session(&ws, &id, "sys", false),
            Err(SessionError::Locked(_))
        ));

        // Dropping writer releases lock; session now shows as interrupted (no TurnEnded yet).
        drop(writer);
        let list = store.list_sessions(&ws).unwrap();
        assert!(!list[0].active);
        assert!(list[0].interrupted);
    }

    #[test]
    fn reload_repairs_incomplete_tool_batch_and_truncated_trailing_line() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen-test").unwrap();
        let id = writer.session_id().unwrap().to_string();

        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "edit and test".into(),
                llm_prompt: "edit and test".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantReasoning {
                text: "Let me edit foo.rs then run cargo test.".into(),
                elapsed_ms: 420,
            })
            .unwrap();
        let tc1 = sample_tool_call("c1", "edit_file", r#"{"path":"foo.rs"}"#);
        let tc2 = sample_tool_call("c2", "bash", r#"{"command":"cargo test"}"#);
        writer
            .append(&SessionRecord::AssistantToolBatch {
                content: None,
                tool_calls: vec![tc1, tc2],
            })
            .unwrap();
        // Tool 1 finishes, then simulate crash before tool 2 completes + truncated line.
        writer
            .append(&SessionRecord::ToolActivityFinished {
                call_id: "c1".into(),
                tool_name: "edit_file".into(),
                summary: "edit foo.rs (+1 -1)".into(),
                diff_preview: Some("-old\n+new".into()),
                is_error: false,
                llm_message: ChatMessage::tool_result("c1", "Edited foo.rs"),
            })
            .unwrap();
        drop(writer);

        // Append a half-written corrupted trailing line simulating SIGKILL mid-write.
        let events_path = store.session_dir(&ws, &id).unwrap().join(EVENTS_FILE);
        let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
        f.write_all(b"{\"type\":\"tool_bash_finished\",\"call_id\":\"c2\"")
            .unwrap();
        drop(f);

        let (loaded, _writer) = store.open_session(&ws, &id, "fresh system", false).unwrap();
        assert!(loaded.interrupted);
        assert!(loaded.can_continue);
        assert_eq!(loaded.repaired_tool_calls, 1);
        assert!(!loaded.warnings.is_empty());
        assert!(is_history_structurally_valid(&loaded.messages));

        // messages: [system(fresh), user, assistant(2 tool_calls), tool(c1), tool(c2 interrupted)]
        assert_eq!(loaded.messages.len(), 5);
        assert_eq!(loaded.messages[0].content_text(), Some("fresh system"));
        assert_eq!(loaded.messages[3].content_text(), Some("Edited foo.rs"));
        assert_eq!(
            loaded.messages[4].content_text(),
            Some(INTERRUPTED_TOOL_MESSAGE)
        );
        // Full TUI fidelity: User, Reasoning, ToolActivity(diff), ToolCall(interrupted)
        assert!(matches!(
            loaded.transcript[1],
            TranscriptSnapshot::Reasoning { elapsed_ms: 420, .. }
        ));
        assert!(matches!(
            loaded.transcript[2],
            TranscriptSnapshot::ToolActivity {
                diff_preview: Some(_),
                ..
            }
        ));
        assert!(matches!(
            loaded.transcript[3],
            TranscriptSnapshot::ToolCall {
                status: ToolRunStatus::Cancelled,
                ..
            }
        ));
    }

    #[test]
    fn sidecar_image_blobs_hydrate_when_vision_enabled_and_strip_when_disabled() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let raw_png = b"\x89PNG\r\n\x1a\nFAKEPNGDATA";
        let b64 = base64::engine::general_purpose::STANDARD.encode(raw_png);
        let data_uri = format!("data:image/png;base64,{b64}");

        let mut writer = store.create_session(&ws, "qwen-vl").unwrap();
        let id = writer.session_id().unwrap().to_string();
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "inspect img".into(),
                llm_prompt: "inspect img".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        writer
            .append(&SessionRecord::ToolBatchImages {
                message: ChatMessage::user_parts(vec![
                    ContentPart::Text {
                        text: "[Tool image attachment: shot.png]".into(),
                    },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: data_uri.clone(),
                            detail: None,
                        },
                    },
                ]),
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "Looks good.".into(),
            })
            .unwrap();
        writer
            .append(&SessionRecord::TurnEnded {
                outcome: TurnOutcome::Completed,
                timestamp: 1_700_000_010,
            })
            .unwrap();
        drop(writer);

        // Verify JSONL contains blob:// reference instead of raw base64 payload.
        let events_raw =
            fs::read_to_string(store.session_dir(&ws, &id).unwrap().join(EVENTS_FILE)).unwrap();
        assert!(events_raw.contains("blob://"));
        assert!(!events_raw.contains(&b64));

        // Hydrated when vision_enabled = true.
        let (loaded_v, w1) = store.open_session(&ws, &id, "sys", true).unwrap();
        assert_eq!(loaded_v.stripped_images, 0);
        assert!(loaded_v.messages[2].content.as_ref().unwrap().has_images());
        if let Some(MessageContent::Parts(parts)) = &loaded_v.messages[2].content {
            match &parts[1] {
                ContentPart::ImageUrl { image_url } => assert_eq!(image_url.url, data_uri),
                other => panic!("expected hydrated ImageUrl, got {other:?}"),
            }
        }
        drop(w1);

        // Stripped cleanly when vision_enabled = false.
        let (loaded_nov, _w2) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert_eq!(loaded_nov.stripped_images, 1);
        assert!(!loaded_nov.messages[2].content.as_ref().unwrap().has_images());
        assert!(
            loaded_nov.messages[2]
                .content_text()
                .unwrap()
                .contains("vision is disabled")
        );
        drop(_w2);

        // After compaction discards the pre-compaction image message, removing the obsolete blob
        // file on disk must neither fail nor emit missing-blob warnings / stripped_images counts.
        let mut w3 = store.open_session(&ws, &id, "sys", true).unwrap().1;
        w3.append(&SessionRecord::Compacted {
            compacted_messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::user("Compacted summary without images."),
            ],
            before_messages: 4,
            summary_chars: 33,
            automatic: true,
            timestamp: 1_700_000_020,
        })
        .unwrap();
        drop(w3);

        let blobs_dir = store.session_dir(&ws, &id).unwrap().join("blobs");
        if blobs_dir.exists() {
            fs::remove_dir_all(&blobs_dir).unwrap();
        }
        let (loaded_post_compact, _w4) = store.open_session(&ws, &id, "sys", true).unwrap();
        assert_eq!(loaded_post_compact.stripped_images, 0);
        assert!(
            loaded_post_compact.warnings.is_empty(),
            "superseded pre-compaction blobs should not be hydrated: {:?}",
            loaded_post_compact.warnings
        );
    }

    #[test]
    fn workspace_mismatch_rejected_and_retention_prunes_oldest_idle_sessions() {
        let dir = TempDir::new().unwrap();
        let ws_a = dir.path().join("repo-a");
        let ws_b = dir.path().join("repo-b");
        fs::create_dir_all(&ws_a).unwrap();
        fs::create_dir_all(&ws_b).unwrap();

        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 2, Some(30));
        let now = unix_now_secs();

        let mut ids = Vec::new();
        for i in 0..3u64 {
            let mut w = store.create_session(&ws_a, "m").unwrap();
            let id = w.session_id().unwrap().to_string();
            w.append(&SessionRecord::UserPrompt {
                display_text: format!("prompt {i}"),
                llm_prompt: format!("prompt {i}"),
                preloaded_skill: None,
                timestamp: now - 100 + i * 10,
            })
            .unwrap();
            w.append(&SessionRecord::AssistantFinal {
                content: format!("reply {i}"),
            })
            .unwrap();
            w.append(&SessionRecord::TurnEnded {
                outcome: TurnOutcome::Completed,
                timestamp: now - 95 + i * 10,
            })
            .unwrap();
            ids.push(id);
        }

        // Cross-workspace resume must fail with WorkspaceMismatch.
        assert!(matches!(
            store.open_session(&ws_b, &ids[2], "sys", false),
            Err(SessionError::WorkspaceMismatch { .. })
        ));

        // Hold lock on oldest session (ids[0]); pruning to cap=2 skips locked ids[0]
        // and keeps newest 2 idle sessions? Wait: only 2 idle sessions remain so nothing removed!
        let (_loaded, locked_oldest) = store.open_session(&ws_a, &ids[0], "sys", false).unwrap();
        assert_eq!(store.prune_sessions(&ws_a).unwrap(), 0);
        drop(locked_oldest);

        // Now all 3 are idle -> oldest (ids[0]) is pruned, leaving newest 2.
        assert_eq!(store.prune_sessions(&ws_a).unwrap(), 1);
        let remaining = store.list_sessions(&ws_a).unwrap();
        assert_eq!(remaining.len(), 2);
        assert_eq!(remaining[0].id, ids[2]);
        assert_eq!(remaining[1].id, ids[1]);
    }

    #[test]
    fn compaction_replays_full_visual_transcript_while_resetting_llm_messages() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut w = store.create_session(&ws, "m").unwrap();
        let id = w.session_id().unwrap().to_string();
        w.append(&SessionRecord::UserPrompt {
            display_text: "first question".into(),
            llm_prompt: "first question".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_000,
        })
        .unwrap();
        w.append(&SessionRecord::AssistantFinal {
            content: "first answer".into(),
        })
        .unwrap();
        w.append(&SessionRecord::TurnEnded {
            outcome: TurnOutcome::Completed,
            timestamp: 1_700_000_005,
        })
        .unwrap();
        w.append(&SessionRecord::Compacted {
            compacted_messages: vec![
                ChatMessage::system("old sys"),
                ChatMessage::user("[Context compacted] summary"),
            ],
            before_messages: 3,
            summary_chars: 28,
            automatic: false,
            timestamp: 1_700_000_010,
        })
        .unwrap();
        drop(w);

        let (loaded, _w) = store.open_session(&ws, &id, "new sys", false).unwrap();
        // LLM history starts from compacted handoff with refreshed system prompt.
        assert_eq!(loaded.messages.len(), 2);
        assert_eq!(loaded.messages[0].content_text(), Some("new sys"));
        assert!(loaded.messages[1].content_text().unwrap().contains("summary"));
        // Visual transcript still preserves earlier User + AssistantMarkdown + compaction Notice!
        assert_eq!(loaded.transcript.len(), 3);
        assert!(matches!(
            &loaded.transcript[0],
            TranscriptSnapshot::User { text } if text == "first question"
        ));
        assert!(matches!(
            &loaded.transcript[1],
            TranscriptSnapshot::AssistantMarkdown { text, .. } if text == "first answer"
        ));
        assert!(matches!(
            &loaded.transcript[2],
            TranscriptSnapshot::Compacted {
                before_messages: 3,
                summary_chars: 28,
                automatic: false,
                message,
            } if message == "[Context compacted] summary"
        ));
    }

    #[test]
    fn list_all_sessions_aggregates_across_workspaces_tracks_size_and_missing_dirs() {
        let dir = TempDir::new().unwrap();
        let ws_a = dir.path().join("repo-a");
        let ws_b = dir.path().join("repo-b");
        fs::create_dir_all(&ws_a).unwrap();
        fs::create_dir_all(&ws_b).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut wa = store.create_session(&ws_a, "model-a").unwrap();
        let id_a = wa.session_id().unwrap().to_string();
        wa.append(&SessionRecord::UserPrompt {
            display_text: "Work in A".into(),
            llm_prompt: "Work in A".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_100,
        })
        .unwrap();
        wa.append(&SessionRecord::TurnEnded {
            outcome: TurnOutcome::Completed,
            timestamp: 1_700_000_110,
        })
        .unwrap();
        drop(wa);

        let mut wb = store.create_session(&ws_b, "model-b").unwrap();
        let id_b = wb.session_id().unwrap().to_string();
        wb.append(&SessionRecord::UserPrompt {
            display_text: "Work in B".into(),
            llm_prompt: "Work in B".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_200,
        })
        .unwrap();
        wb.append(&SessionRecord::TurnEnded {
            outcome: TurnOutcome::Completed,
            timestamp: 1_700_000_220,
        })
        .unwrap();
        drop(wb);

        // Remove ws_b from disk to verify missing-workspace detection.
        fs::remove_dir_all(&ws_b).unwrap();

        let all = store.list_all_sessions().unwrap();
        assert_eq!(all.len(), 2);
        // Sorted newest updated_at first -> id_b then id_a.
        assert_eq!(all[0].id, id_b);
        assert_eq!(all[0].workspace, ws_b);
        assert!(!all[0].workspace_exists);
        assert!(all[0].size_bytes > 0);

        assert_eq!(all[1].id, id_a);
        assert_eq!(all[1].workspace, ws_a);
        assert!(all[1].workspace_exists);
        assert!(all[1].size_bytes > 0);

        // Deleting sole session in ws_b also removes its now-empty bucket directory.
        let bucket_b = store.workspace_bucket(&ws_b);
        assert!(bucket_b.is_dir());
        store.delete_session(&ws_b, &id_b).unwrap();
        assert!(!bucket_b.exists());
    }

    #[test]
    fn rename_session_persists_across_meta_and_reconstruction_and_respects_locks() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut w = store.create_session(&ws, "qwen").unwrap();
        let id = w.session_id().unwrap().to_string();
        w.append(&SessionRecord::UserPrompt {
            display_text: "initial prompt text".into(),
            llm_prompt: "initial prompt text".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_000,
        })
        .unwrap();
        w.append(&SessionRecord::AssistantFinal {
            content: "reply".into(),
        })
        .unwrap();
        w.append(&SessionRecord::TurnEnded {
            outcome: TurnOutcome::Completed,
            timestamp: 1_700_000_010,
        })
        .unwrap();

        // While locked, rename must fail with Locked.
        assert!(matches!(
            store.rename_session(&ws, &id, "New Title"),
            Err(SessionError::Locked(_))
        ));
        drop(w);

        // Empty / whitespace-only title rejected.
        assert!(matches!(
            store.rename_session(&ws, &id, "   \n\t "),
            Err(SessionError::InvalidTitle(_))
        ));

        // Valid rename updates meta.json and keeps updated_at unchanged.
        let saved = store
            .rename_session(&ws, &id, "  Fix   auth   bug  ")
            .unwrap();
        assert_eq!(saved, "Fix auth bug");
        let list = store.list_sessions(&ws).unwrap();
        assert_eq!(list[0].title, "Fix auth bug");
        assert_eq!(list[0].updated_at, 1_700_000_010);

        // Deleting meta.json still reconstructs the custom title from TitleChanged in events.jsonl.
        let meta_path = store.session_dir(&ws, &id).unwrap().join(META_FILE);
        fs::remove_file(&meta_path).unwrap();
        let rebuilt = store.list_all_sessions().unwrap();
        assert_eq!(rebuilt.len(), 1);
        assert_eq!(rebuilt[0].title, "Fix auth bug");

        // Opening the renamed session keeps LLM messages and visual transcript structurally valid.
        let (loaded, _lock) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert!(is_history_structurally_valid(&loaded.messages));
        assert_eq!(loaded.messages.len(), 3); // system + user + assistant
        assert_eq!(loaded.transcript.len(), 2);
    }

    #[test]
    fn plan_prune_sessions_separates_orphaned_and_expired_and_skips_active() {
        let now = 2_000_000_000u64;
        let old = now - 40 * 86_400;
        let recent = now - 3600;
        let mk = |id: &str, ws: &str, updated_at: u64, active: bool, ws_exists: bool, size: u64| {
            SessionSummary {
                id: id.into(),
                workspace: PathBuf::from(ws),
                model: "m".into(),
                created_at: updated_at,
                updated_at,
                turn_count: 1,
                title: id.into(),
                interrupted: false,
                active,
                size_bytes: size,
                workspace_exists: ws_exists,
            }
        };

        let sessions = vec![
            mk("active-old", "/a", old, true, true, 100),
            mk("active-orphan", "/gone", old, true, false, 200),
            mk("idle-orphan-old", "/gone", old, false, false, 300),
            mk("ws-a-newest", "/a", recent, false, true, 400),
            mk("ws-a-second", "/a", recent - 10, false, true, 500),
            mk("ws-a-overcap", "/a", recent - 20, false, true, 600),
            mk("ws-b-too-old", "/b", old, false, true, 700),
        ];

        // Cap 2 per workspace, max age 30 days.
        let plan = plan_prune_sessions(&sessions, 2, Some(30), now);
        assert_eq!(plan.orphaned.len(), 1);
        assert_eq!(plan.orphaned[0].id, "idle-orphan-old");

        let expired_ids: Vec<&str> = plan.expired.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(expired_ids, vec!["ws-a-overcap", "ws-b-too-old"]);
        assert_eq!(plan.total_count(), 3);
        assert_eq!(plan.total_bytes(), 300 + 600 + 700);
    }

    #[test]
    fn format_bytes_compact_formats_units_cleanly() {
        assert_eq!(format_bytes_compact(0), "0 B");
        assert_eq!(format_bytes_compact(512), "512 B");
        assert_eq!(format_bytes_compact(1024), "1.0 KiB");
        assert_eq!(format_bytes_compact(1536), "1.5 KiB");
        assert_eq!(format_bytes_compact(150 * 1024), "150 KiB");
        assert_eq!(format_bytes_compact(2 * 1024 * 1024 + 512 * 1024), "2.5 MiB");
        assert_eq!(format_bytes_compact(2 * 1024 * 1024 * 1024), "2.0 GiB");
    }

    #[test]
    fn replay_handles_step_usage_compaction_telemetry_reset_and_explore_telemetry() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut w = store.create_session(&ws, "qwen3").unwrap();
        let id = w.session_id().unwrap().to_string();
        w.append(&SessionRecord::UserPrompt {
            display_text: "q1".into(),
            llm_prompt: "q1".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_000,
        })
        .unwrap();
        w.append(&SessionRecord::ToolExploreFinished {
            call_id: "x1".into(),
            mission: "inspect src".into(),
            steps: 2,
            duration_ms: 1500,
            context_tokens: Some(4_200),
            tokens_per_sec: Some(52.3),
            is_error: false,
            preview: "ok".into(),
            llm_message: ChatMessage::tool_result("x1", "ok"),
        })
        .unwrap();
        w.append(&SessionRecord::AssistantFinal {
            content: "answer 1".into(),
        })
        .unwrap();
        w.append(&SessionRecord::TurnUsage {
            prompt_tokens: 15_000,
            completion_tokens: 200,
            elapsed_ms: 4_000,
            tokens_per_sec: Some(50.0),
            step_tokens_per_sec: Some(44.0),
            model: "qwen3".into(),
        })
        .unwrap();
        w.append(&SessionRecord::StepUsage {
            prompt_tokens: 28_000,
            completion_tokens: 100,
            tokens_per_sec: Some(38.5),
            model: "qwen3".into(),
        })
        .unwrap();
        drop(w);

        let (loaded, mut w2) = store.open_session(&ws, &id, "sys", false).unwrap();
        // StepUsage updates context/speed without overwriting turn 1's assistant footer.
        assert_eq!(loaded.last_prompt_tokens, 28_000);
        let usage = loaded.last_usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, 28_000);
        assert_eq!(usage.completion_tokens, 100);
        assert_eq!(usage.tokens_per_sec, Some(38.5));
        assert!(loaded.transcript.iter().any(|b| matches!(
            b,
            TranscriptSnapshot::AssistantMarkdown { footer: Some(f), .. } if f.contains("50.0 tok/s")
        )));
        assert!(loaded.transcript.iter().any(|b| matches!(
            b,
            TranscriptSnapshot::ExploreCard {
                context_tokens: Some(4_200),
                tokens_per_sec: Some(tps),
                ..
            } if (*tps - 52.3).abs() < 1e-6
        )));

        // Compacting must clear both last_prompt_tokens and last_usage on replay.
        w2.append(&SessionRecord::Compacted {
            compacted_messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::user("[Context compacted] summary"),
            ],
            before_messages: 4,
            summary_chars: 28,
            automatic: false,
            timestamp: 1_700_000_020,
        })
        .unwrap();
        drop(w2);

        let (loaded_after, _w3) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert_eq!(loaded_after.last_prompt_tokens, 0);
        assert!(loaded_after.last_usage.is_none());
    }

    #[test]
    fn session_log_follower_reads_incrementally_buffers_partial_lines_and_replays_status_update() {
        let root = TempDir::new().unwrap();
        let ws_dir = TempDir::new().unwrap();
        let ws = std::fs::canonicalize(ws_dir.path()).unwrap();
        let store = JsonlSessionStore::with_root(root.path().to_path_buf(), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen3").unwrap();
        let id = writer.session_id().unwrap().to_string();
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "Fix bug".into(),
                llm_prompt: "Fix bug".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();

        let session_dir = store.find_session_dir(&ws, &id).unwrap();
        let mut follower = SessionLogFollower::open(session_dir.clone()).unwrap();

        // While writer holds advisory lock, follower reads without blocking and sees active=true.
        let batch1 = follower.poll().unwrap();
        assert!(batch1.active);
        assert!(batch1.warnings.is_empty());
        assert_eq!(batch1.records.len(), 2); // Header + UserPrompt

        // Simulate a partial concurrent write (no trailing newline yet): must buffer cleanly.
        let status_rec = SessionRecord::ToolStatusUpdateFinished {
            call_id: "su-1".into(),
            status: StatusKind::Completed,
            message: "Bug fixed and tested.".into(),
            llm_message: ChatMessage::tool_result("su-1", "Status update (completed) recorded."),
        };
        let full_line = format!("{}\n", serde_json::to_string(&status_rec).unwrap());
        let split_at = full_line.len() / 2;
        let events_path = session_dir.join(EVENTS_FILE);
        {
            let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
            f.write_all(&full_line.as_bytes()[..split_at]).unwrap();
            f.flush().unwrap();
        }
        let partial_batch = follower.poll().unwrap();
        assert!(partial_batch.records.is_empty());
        assert!(partial_batch.warnings.is_empty());

        // Complete the trailing line -> follower emits the parsed ToolStatusUpdateFinished record.
        {
            let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
            f.write_all(&full_line.as_bytes()[split_at..]).unwrap();
            f.flush().unwrap();
        }
        let batch2 = follower.poll().unwrap();
        assert!(batch2.active);
        assert_eq!(batch2.records.len(), 1);
        assert!(matches!(
            &batch2.records[0],
            SessionRecord::ToolStatusUpdateFinished {
                status: StatusKind::Completed,
                message,
                ..
            } if message == "Bug fixed and tested."
        ));

        // Dropping writer releases `.lock` -> follower observes active=false and resume replays cleanly.
        drop(writer);
        let batch3 = follower.poll().unwrap();
        assert!(!batch3.active);
        assert!(batch3.records.is_empty());

        let (loaded, _w2) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert!(loaded.transcript.iter().any(|b| matches!(
            b,
            TranscriptSnapshot::StatusUpdate {
                status: StatusKind::Completed,
                message,
            } if message == "Bug fixed and tested."
        )));
    }

    #[test]
    fn title_changed_tracks_manual_flag_and_defaults_legacy_records_to_manual() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        // 1. Auto-title (`manual: false`) updates meta.json without setting `title_manually_set`.
        let mut writer = store.create_session(&ws, "qwen").unwrap();
        let id = writer.session_id().unwrap().to_string();
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "initial vague prompt".into(),
                llm_prompt: "initial vague prompt".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        writer
            .append(&SessionRecord::TitleChanged {
                title: "Auto Generated Goal".into(),
                manual: false,
                timestamp: 1_700_000_005,
            })
            .unwrap();
        drop(writer);

        assert_eq!(store.list_sessions(&ws).unwrap()[0].title, "Auto Generated Goal");
        let (loaded_auto, w2) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert_eq!(loaded_auto.title.as_deref(), Some("Auto Generated Goal"));
        assert!(!loaded_auto.title_manually_set);
        assert_eq!(loaded_auto.user_turn_count, 1);
        drop(w2);

        // 2. Legacy `TitleChanged` record lacking `manual` field defaults to `manual = true`.
        let events_path = store.session_dir(&ws, &id).unwrap().join(EVENTS_FILE);
        {
            let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
            writeln!(
                f,
                r#"{{"type":"title_changed","title":"Legacy Manual Rename","timestamp":1700000010}}"#
            )
            .unwrap();
        }
        let (loaded_legacy, _w3) = store.open_session(&ws, &id, "sys", false).unwrap();
        assert_eq!(loaded_legacy.title.as_deref(), Some("Legacy Manual Rename"));
        assert!(loaded_legacy.title_manually_set);
    }

    #[test]
    fn follower_tail_window_paginates_backwards_without_duplicates_gaps_or_oversized_line_failure() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen-tail").unwrap();
        let id = writer.session_id().unwrap().to_string();

        // Write 30 turns including one oversized bash output (> chunk size) so we exercise
        // window expansion, multi-chunk backward pagination, and live tail appends.
        let total_turns = 30usize;
        for i in 0..total_turns {
            writer
                .append(&SessionRecord::UserPrompt {
                    display_text: format!("turn-{i:02}"),
                    llm_prompt: format!("full llm prompt for turn {i:02} {}", "x".repeat(120)),
                    preloaded_skill: None,
                    timestamp: 1_700_000_000 + i as u64,
                })
                .unwrap();
            let preview = if i == 12 {
                format!("oversized-line-{} ", "Z".repeat(4096))
            } else {
                format!("output-{i:02}")
            };
            writer
                .append(&SessionRecord::ToolBashFinished {
                    call_id: format!("c-{i}"),
                    command: format!("echo {i}"),
                    status: ToolRunStatus::Success,
                    exit_code: Some(0),
                    duration_ms: 10,
                    output_preview: preview,
                    truncated: false,
                    llm_message: ChatMessage::tool_result(
                        format!("c-{i}"),
                        format!("huge llm_message {}", "M".repeat(512)),
                    ),
                })
                .unwrap();
            writer
                .append(&SessionRecord::AssistantFinal {
                    content: format!("reply-{i:02}"),
                })
                .unwrap();
        }
        writer
            .append(&SessionRecord::TitleChanged {
                title: "Long Running Investigation".into(),
                manual: true,
                timestamp: 1_700_001_000,
            })
            .unwrap();

        let session_dir = store.session_dir(&ws, &id).unwrap();
        // Tiny 1 KiB tail window & 1 KiB page chunks to force multiple backward pages and
        // window-doubling across the 4 KiB oversized record.
        let mut follower = SessionLogFollower::open_with_window(session_dir, 1024, 1024).unwrap();
        let initial = follower.poll().unwrap();
        assert!(initial.active);
        assert!(initial.warnings.is_empty(), "{:?}", initial.warnings);
        assert!(initial.earlier_bytes > 0);
        assert!(follower.has_earlier_history());
        // Header + TitleChanged (from meta.json) + tail records must be present.
        assert!(matches!(initial.records.first(), Some(SessionRecord::Header { .. })));

        // Collect all AssistantFinal replies from tail + backwards pages in exact chronological order.
        let mut pages: Vec<Vec<SessionRecord>> = vec![initial.records];
        let mut page_count = 0usize;
        while follower.has_earlier_history() {
            let older = follower.load_older().unwrap();
            assert!(older.warnings.is_empty(), "{:?}", older.warnings);
            assert!(older.loaded_bytes > 0);
            // Header must never be duplicated in older pages.
            assert!(
                !older
                    .records
                    .iter()
                    .any(|r| matches!(r, SessionRecord::Header { .. }))
            );
            pages.push(older.records);
            page_count += 1;
        }
        assert!(page_count >= 3, "expected multiple backward pages, got {page_count}");
        assert_eq!(follower.earlier_bytes(), 0);

        pages.reverse();
        let all_replies: Vec<String> = pages
            .into_iter()
            .flatten()
            .filter_map(|r| match r {
                SessionRecord::AssistantFinal { content } => Some(content),
                _ => None,
            })
            .collect();
        let expected: Vec<String> = (0..total_turns).map(|i| format!("reply-{i:02}")).collect();
        assert_eq!(all_replies, expected);

        // Live tail appends continue seamlessly after backward pagination finishes.
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "reply-live".into(),
            })
            .unwrap();
        let live = follower.poll().unwrap();
        assert_eq!(live.earlier_bytes, 0);
        assert!(live.records.iter().any(|r| matches!(
            r,
            SessionRecord::AssistantFinal { content } if content == "reply-live"
        )));
    }

    #[test]
    fn streaming_loader_skips_pre_compaction_llm_payloads_and_handles_truncated_compacted_tail() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        fs::create_dir_all(&ws).unwrap();
        let store = JsonlSessionStore::with_root(dir.path().join("sessions"), 50, Some(30));

        let mut writer = store.create_session(&ws, "qwen").unwrap();
        let id = writer.session_id().unwrap().to_string();

        // Pre-compaction turn with a tool batch.
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "pre-compact prompt".into(),
                llm_prompt: "pre-compact llm prompt".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_000,
            })
            .unwrap();
        let tc = sample_tool_call("c1", "bash", r#"{"command":"ls"}"#);
        writer
            .append(&SessionRecord::AssistantToolBatch {
                content: Some("checking files".into()),
                tool_calls: vec![tc],
            })
            .unwrap();
        writer
            .append(&SessionRecord::ToolBashFinished {
                call_id: "c1".into(),
                command: "ls".into(),
                status: ToolRunStatus::Success,
                exit_code: Some(0),
                duration_ms: 5,
                output_preview: "README.md".into(),
                truncated: false,
                llm_message: ChatMessage::tool_result("c1", "pre-compaction tool output"),
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "pre-compact reply".into(),
            })
            .unwrap();
        // Compaction #1 resets LLM history.
        writer
            .append(&SessionRecord::Compacted {
                compacted_messages: vec![
                    ChatMessage::system("old sys"),
                    ChatMessage::user("[Compacted #1] carry-over context"),
                ],
                before_messages: 5,
                summary_chars: 34,
                automatic: true,
                timestamp: 1_700_000_010,
            })
            .unwrap();
        // Post-compaction turn that must survive into LoadedSession::messages.
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: "post-compact prompt".into(),
                llm_prompt: "post-compact llm prompt".into(),
                preloaded_skill: None,
                timestamp: 1_700_000_020,
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "post-compact reply".into(),
            })
            .unwrap();
        writer
            .append(&SessionRecord::TurnEnded {
                outcome: TurnOutcome::Completed,
                timestamp: 1_700_000_025,
            })
            .unwrap();
        drop(writer);

        // Append a crash-truncated `compacted` line at EOF; Pass 1 must fall back to Compaction #1
        // so post-compaction messages are still loaded in Full mode.
        let events_path = store.session_dir(&ws, &id).unwrap().join(EVENTS_FILE);
        {
            let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
            f.write_all(b"{\"type\":\"compacted\",\"compacted_messages\":[{\"role\":\"user\"")
                .unwrap();
        }

        let (loaded, _w) = store.open_session(&ws, &id, "fresh sys", false).unwrap();
        assert!(loaded.interrupted);
        assert!(!loaded.warnings.is_empty());
        // messages: [fresh sys, compacted #1 handoff, post-compact user, post-compact assistant]
        assert_eq!(loaded.messages.len(), 4);
        assert_eq!(loaded.messages[0].content_text(), Some("fresh sys"));
        assert!(loaded.messages[1].content_text().unwrap().contains("[Compacted #1]"));
        assert_eq!(loaded.messages[2].content_text(), Some("post-compact llm prompt"));
        assert_eq!(loaded.messages[3].content_text(), Some("post-compact reply"));
        // Visual transcript preserves ALL pre- and post-compaction blocks!
        assert!(loaded.transcript.iter().any(|b| matches!(
            b,
            TranscriptSnapshot::ToolCall { output, .. } if output == "README.md"
        )));
        assert!(loaded.transcript.iter().any(|b| matches!(
            b,
            TranscriptSnapshot::Compacted { before_messages: 5, .. }
        )));
    }
}
