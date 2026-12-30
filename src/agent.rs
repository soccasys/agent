use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::compaction::{
    COMPACTION_SYSTEM_INSTRUCTION, LoadedSkillRef, ToolLoopDetector,
    append_compaction_instruction, build_compacted_history, deduplicate_read_only_tool_outputs,
    detect_streaming_repetition, diagnose_empty_compaction_summary, extract_compacted_message,
    extract_loaded_skill_ids, prune_images_in_history, strip_images_for_compaction,
    strip_images_with_placeholder, strip_skill_content_blocks,
};
use crate::config::{DEFAULT_COMPACT_THRESHOLD_RATIO, ResumeTarget};
use crate::explore::{
    ExploreArgs, ExploreOptions, ExploreRunner, ExploreUpdate, explore_tool_definition,
};
use crate::fs_tools::{
    EditFileArgs, GlobArgs, GrepArgs, ReadFileArgs, WorkspaceFsTools, WriteFileArgs,
    edit_file_tool_definition, glob_tool_definition, grep_tool_definition,
    read_file_tool_definition, write_file_tool_definition,
};
use crate::images::{
    DEFAULT_MAX_IMAGES_IN_CONTEXT, ImageAttachment, ImageLimits, ReadImageArgs,
    read_image_tool_definition,
};
use crate::learn::{LessonWriter, SaveLessonArgs, save_lesson_tool_definition};
use crate::llm::{
    ChatMessage, ChatRequest, LlmClient, LlmError, ModelInfo, RetryPolicy, Role, StreamDelta,
    ToolCall, ToolCallAssembler, ToolDefinition, Usage, finalize_model_info, format_backoff,
    format_exhausted_error, lookup_model_info, sleep_with_cancel,
};
use crate::question::{
    QuestionAnswer, QuestionArgs, QuestionPrompter, QuestionResponse, format_answers_for_llm,
    question_tool_definition, validate_question_args,
};
use crate::sandbox::{BashToolArgs, ToolExecutor, ToolRunStatus, bash_tool_definition};
use crate::session::{
    CANCELLED_TOOL_MESSAGE, LoadedSession, NoopSessionStore, SessionNoticeKind, SessionRecord,
    SessionStore, SessionWriter, TurnOutcome, normalize_custom_title, summarize_title,
    unix_now_secs,
};
use crate::skills::{SkillRegistry, SkillToolArgs, format_skill_content};
use crate::status::{
    DEFAULT_IDLE_NUDGE_LIMIT, StatusUpdate, StatusUpdateArgs, status_update_tool_definition,
    validate_status_update_args,
};
use crate::webfetch::{
    WebFetchArgs, WebFetcher, sanitize_url_for_display, webfetch_tool_definition_with_vision,
};

/// Prompt submission carrying both the user-visible display text (e.g. `/debug fix bug`)
/// and the expanded LLM prompt (e.g. `<skill_content>...`), so persisted transcripts restore
/// with full TUI fidelity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PromptSubmission {
    pub display_text: String,
    pub llm_prompt: String,
    pub preloaded_skill: Option<(String, String)>,
}

impl PromptSubmission {
    pub fn plain(text: impl Into<String>) -> Self {
        let s = text.into();
        Self {
            display_text: s.clone(),
            llm_prompt: s,
            preloaded_skill: None,
        }
    }
}

#[derive(Debug, Clone)]
pub enum UiCommand {
    SubmitPrompt(PromptSubmission),
    RunShellCommand(String),
    ContinueTurn,
    Compact,
    ClearHistory,
    SwitchSession(String),
    SetSessionTitle(String),
    SwitchModel {
        model: ModelInfo,
        lookup_metadata: bool,
        initial: bool,
    },
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    TurnStarted,
    AssistantStepStarted,
    ReasoningDelta(String),
    ContentDelta(String),
    /// Emitted when the model starts streaming a tool call (or switches to a new tool call in a batch).
    ToolCallPreparing {
        tool_name: Option<String>,
    },
    ToolStarted {
        call_id: String,
        command: String,
    },
    ToolFinished {
        call_id: String,
        command: String,
        status: ToolRunStatus,
        exit_code: Option<i32>,
        duration: Duration,
        output_preview: String,
        truncated: bool,
    },
    /// Live notification that a `webfetch` HTTP request is in flight.
    WebFetchStarted {
        call_id: String,
        url: String,
    },
    /// Compact card for fast pure-Rust tools (`read_file`, `edit_file`, `write_file`, `glob`, `grep`, `webfetch`).
    ToolActivity {
        call_id: String,
        tool_name: String,
        summary: String,
        diff_preview: Option<String>,
        is_error: bool,
    },
    ExploreStarted {
        call_id: String,
        mission: String,
    },
    ExploreProgress {
        call_id: String,
        status: String,
    },
    ExploreUsage {
        call_id: String,
        context_tokens: Option<u64>,
        tokens_per_sec: Option<f64>,
    },
    ExploreFinished {
        call_id: String,
        steps: usize,
        duration: Duration,
        context_tokens: Option<u64>,
        tokens_per_sec: Option<f64>,
        is_error: bool,
        preview: String,
    },
    QuestionAnswered {
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
    },
    StatusUpdated(StatusUpdate),
    SkillLoaded {
        id: String,
        name: String,
    },
    CompactionStarted {
        automatic: bool,
    },
    ContextCompacted {
        before_messages: usize,
        summary_chars: usize,
        automatic: bool,
        message: String,
    },
    LoopGuardWarning(String),
    /// Per-step context occupancy and decode speed emitted as soon as each LLM step finishes.
    StepUsage {
        prompt_tokens: u64,
        completion_tokens: u64,
        tokens_per_sec: Option<f64>,
    },
    TurnUsage {
        prompt_tokens: u64,
        completion_tokens: u64,
        elapsed: Duration,
        tokens_per_sec: Option<f64>,
    },
    MaxTurnsReached(usize),
    TurnCancelled,
    TurnError(String),
    TurnFinished,
    /// Emitted when a direct user `!` sandbox command finishes (returns TUI cleanly to `Idle`).
    ShellCommandFinished,
    /// Emitted after `/sessions` switches into a persisted session (replaces TUI transcript).
    SessionRestored(Box<LoadedSession>),
    /// Emitted after `/clear` starts a new lazy session ID or when a lazy session first flushes to disk.
    SessionChanged {
        session_id: Option<String>,
        persisted: bool,
    },
    /// Emitted after startup model selection or `/model` completes capability/context resolution.
    ModelSwitched {
        model: String,
        max_context_tokens: Option<u64>,
        vision_enabled: bool,
        stripped_images: usize,
        initial: bool,
    },
    /// Emitted when the active session title is updated manually (`/title`) or by background auto-titling.
    TitleChanged {
        title: String,
        manual: bool,
    },
    /// Non-fatal session persistence or switch error surfaced as a notice/toast.
    SessionWarning(String),
}

/// Out-of-band title generation job produced by [`Agent`] on Turn 1, Turn 3, or compaction
/// and executed asynchronously in the background when the worker returns to `Idle`.
#[derive(Debug, Clone)]
pub struct TitleGenerationJob {
    pub session_id: String,
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub max_tokens: Option<u32>,
}

/// Bounded timeout for background automatic session title generation.
pub const TITLE_GENERATION_TIMEOUT: Duration = Duration::from_secs(15);

const TITLE_GENERATION_SYSTEM_PROMPT: &str = concat!(
    "Generate a concise 3 to 7 word title describing the user's goal in this coding session. ",
    "Output ONLY the plain title text on a single line—no quotes, no markdown, ",
    "no prefixes like \"Title:\", and no trailing period."
);

#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub model: String,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub max_turns: Option<usize>,
    pub allow_network: bool,
    pub max_context_tokens: Option<u64>,
    pub compact_threshold_ratio: f64,
    pub subagent_max_turns: Option<usize>,
    pub vision_enabled: bool,
    pub image_limits: ImageLimits,
    pub max_images_in_context: usize,
    /// When `true`, exposes `status_update` and nudges the model if it tries to end a turn with plain text.
    pub non_interactive: bool,
    /// Consecutive plain-text stop nudges permitted in non-interactive mode before failing the turn.
    pub idle_nudge_limit: usize,
    /// Automatically generate/refine session titles in the background after Turn 1, Turn 3, and compaction.
    pub auto_title: bool,
    /// Optional dedicated model ID for background title generation (defaults to active `model`).
    pub title_model: Option<String>,
    /// Read-only session retrospective mode (`agent learn`): exposes only `save_lesson`, `question`, and `skill`.
    pub learn_mode: bool,
    /// Bounded retry/backoff policy for transient LLM transport and gateway errors.
    pub retry_policy: RetryPolicy,
}

impl AgentOptions {
    pub fn basic(
        model: String,
        system_prompt: String,
        temperature: Option<f32>,
        max_tokens: Option<u32>,
        max_turns: Option<usize>,
        allow_network: bool,
    ) -> Self {
        Self {
            model,
            system_prompt,
            temperature,
            max_tokens,
            max_turns,
            allow_network,
            max_context_tokens: None,
            compact_threshold_ratio: DEFAULT_COMPACT_THRESHOLD_RATIO,
            subagent_max_turns: None,
            vision_enabled: false,
            image_limits: ImageLimits::default(),
            max_images_in_context: DEFAULT_MAX_IMAGES_IN_CONTEXT,
            non_interactive: false,
            idle_nudge_limit: DEFAULT_IDLE_NUDGE_LIMIT,
            auto_title: false,
            title_model: None,
            learn_mode: false,
            retry_policy: RetryPolicy::default(),
        }
    }
}

pub struct AgentToolbox {
    pub bash: Arc<dyn ToolExecutor>,
    pub ro_bash: Option<Arc<dyn ToolExecutor>>,
    pub fs_tools: Option<Arc<WorkspaceFsTools>>,
    pub webfetch: Option<Arc<dyn WebFetcher>>,
    pub prompter: Option<Arc<dyn QuestionPrompter>>,
    pub skills: Arc<SkillRegistry>,
}

pub struct Agent {
    llm: Arc<dyn LlmClient>,
    toolbox: AgentToolbox,
    options: AgentOptions,
    vision_override: Option<bool>,
    max_context_override: Option<u64>,
    effective_system_prompt: String,
    tool_defs: Vec<ToolDefinition>,
    messages: Vec<ChatMessage>,
    pending_shell_context: Vec<String>,
    next_shell_seq: u64,
    last_prompt_tokens: u64,
    loop_detector: ToolLoopDetector,
    session_store: Arc<dyn SessionStore>,
    session_writer: Box<dyn SessionWriter>,
    workspace: PathBuf,
    session_write_warned: bool,
    session_title: Option<String>,
    title_manually_set: bool,
    pending_manual_title: Option<String>,
    user_turn_count: usize,
    last_auto_title_turn: Option<usize>,
    pending_title_job: Option<TitleGenerationJob>,
    lesson_writer: Option<Arc<LessonWriter>>,
}

impl Agent {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        options: AgentOptions,
    ) -> Self {
        Self::with_toolbox(
            llm,
            AgentToolbox {
                bash: tools,
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            options,
        )
    }

    pub fn with_question_prompter(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        prompter: Arc<dyn QuestionPrompter>,
        options: AgentOptions,
    ) -> Self {
        Self::with_toolbox(
            llm,
            AgentToolbox {
                bash: tools,
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: Some(prompter),
                skills: Arc::new(SkillRegistry::empty()),
            },
            options,
        )
    }

    pub fn with_interactive_skills(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        prompter: Arc<dyn QuestionPrompter>,
        skills: Arc<SkillRegistry>,
        options: AgentOptions,
    ) -> Self {
        Self::with_toolbox(
            llm,
            AgentToolbox {
                bash: tools,
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: Some(prompter),
                skills,
            },
            options,
        )
    }

    pub fn with_toolbox(
        llm: Arc<dyn LlmClient>,
        toolbox: AgentToolbox,
        options: AgentOptions,
    ) -> Self {
        let (tool_defs, effective_system_prompt) = build_tools_and_prompt(&toolbox, &options, false);

        let messages = vec![ChatMessage::system(effective_system_prompt.clone())];
        let noop_store: Arc<dyn SessionStore> = Arc::new(NoopSessionStore);
        let session_writer = noop_store
            .create_session(std::path::Path::new("."), &options.model)
            .expect("NoopSessionStore::create_session cannot fail");
        Self {
            llm,
            toolbox,
            options,
            vision_override: None,
            max_context_override: None,
            effective_system_prompt,
            tool_defs,
            messages,
            pending_shell_context: Vec::new(),
            next_shell_seq: 0,
            last_prompt_tokens: 0,
            loop_detector: ToolLoopDetector::new(3),
            session_store: noop_store,
            session_writer,
            workspace: PathBuf::new(),
            session_write_warned: false,
            session_title: None,
            title_manually_set: false,
            pending_manual_title: None,
            user_turn_count: 0,
            last_auto_title_turn: None,
            pending_title_job: None,
            lesson_writer: None,
        }
    }

    /// Attach a host-side [`LessonWriter`] for read-only `agent learn` mode and rebuild the
    /// restricted tool list (`save_lesson`, `question`, and `skill`).
    pub fn attach_lesson_writer(&mut self, writer: Arc<LessonWriter>) {
        self.lesson_writer = Some(writer);
        let (tool_defs, effective_system_prompt) =
            build_tools_and_prompt(&self.toolbox, &self.options, true);
        self.tool_defs = tool_defs;
        self.effective_system_prompt = effective_system_prompt;
        if let Some(sys) = self.messages.first_mut() {
            *sys = ChatMessage::system(self.effective_system_prompt.clone());
        }
    }

    /// Record explicit user overrides for vision and max context tokens so model switches
    /// respect pinned flags/config while auto-updating unpinned capabilities.
    pub fn set_capability_overrides(
        &mut self,
        vision_override: Option<bool>,
        max_context_override: Option<u64>,
    ) {
        self.vision_override = vision_override;
        self.max_context_override = max_context_override;
    }

    pub fn model(&self) -> &str {
        &self.options.model
    }

    pub fn vision_enabled(&self) -> bool {
        self.options.vision_enabled
    }

    pub fn max_context_tokens(&self) -> Option<u64> {
        self.options.max_context_tokens
    }

    pub fn tool_definitions(&self) -> &[ToolDefinition] {
        &self.tool_defs
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn effective_system_prompt(&self) -> &str {
        &self.effective_system_prompt
    }

    pub fn session_id(&self) -> Option<&str> {
        self.session_writer.session_id()
    }

    /// Returns the active session ID if and only if at least one user turn was durably persisted.
    pub fn persisted_session_id(&self) -> Option<String> {
        if self.session_writer.has_persisted_turns() {
            self.session_writer.session_id().map(String::from)
        } else {
            None
        }
    }

    /// Whether `/continue` can resume the agentic loop directly from a pending `User` or `Tool` message.
    pub fn can_continue(&self) -> bool {
        self.messages.len() > 1
            && matches!(
                self.messages.last().map(|m| &m.role),
                Some(Role::User | Role::Tool)
            )
    }

    /// Attach a durable session store and fresh lazy writer for this agent.
    pub fn attach_session(
        &mut self,
        store: Arc<dyn SessionStore>,
        workspace: PathBuf,
        writer: Box<dyn SessionWriter>,
    ) {
        self.session_store = store;
        self.workspace = workspace;
        self.session_writer = writer;
        self.session_write_warned = false;
    }

    /// Restore conversation history and token tracking from a loaded persisted session.
    pub fn restore_session(
        &mut self,
        loaded: &LoadedSession,
        store: Arc<dyn SessionStore>,
        workspace: PathBuf,
        writer: Box<dyn SessionWriter>,
    ) {
        self.messages = loaded.messages.clone();
        if self.messages.is_empty() {
            self.messages
                .push(ChatMessage::system(self.effective_system_prompt.clone()));
        } else {
            self.messages[0] = ChatMessage::system(self.effective_system_prompt.clone());
        }
        self.last_prompt_tokens = loaded.last_prompt_tokens;
        self.pending_shell_context = loaded.pending_shell_context.clone();
        self.loop_detector.reset();
        self.session_store = store;
        self.workspace = workspace;
        self.session_writer = writer;
        self.session_write_warned = false;
        self.session_title = loaded.title.clone();
        self.title_manually_set = loaded.title_manually_set;
        self.pending_manual_title = None;
        self.user_turn_count = loaded.user_turn_count;
        self.last_auto_title_turn = None;
        self.pending_title_job = None;
    }

    /// Switch into another saved idle session for the active workspace (triggered by `/sessions`).
    pub async fn switch_session(&mut self, session_id: &str, events: &mpsc::Sender<AgentEvent>) {
        if !self.session_store.enabled() {
            let _ = events
                .send(AgentEvent::SessionWarning(
                    "Session persistence is disabled (--no-save).".into(),
                ))
                .await;
            return;
        }
        match self.session_store.open_session(
            &self.workspace,
            session_id,
            &self.effective_system_prompt,
            self.options.vision_enabled,
        ) {
            Ok((loaded, new_writer)) => {
                self.messages = loaded.messages.clone();
                if self.messages.is_empty() {
                    self.messages
                        .push(ChatMessage::system(self.effective_system_prompt.clone()));
                } else {
                    self.messages[0] = ChatMessage::system(self.effective_system_prompt.clone());
                }
                self.last_prompt_tokens = loaded.last_prompt_tokens;
                self.pending_shell_context = loaded.pending_shell_context.clone();
                self.loop_detector.reset();
                // Replacing `session_writer` drops the old writer and releases its advisory lock.
                self.session_writer = new_writer;
                self.session_write_warned = false;
                self.session_title = loaded.title.clone();
                self.title_manually_set = loaded.title_manually_set;
                self.pending_manual_title = None;
                self.user_turn_count = loaded.user_turn_count;
                self.last_auto_title_turn = None;
                self.pending_title_job = None;
                let _ = events
                    .send(AgentEvent::SessionRestored(Box::new(loaded)))
                    .await;
            }
            Err(err) => {
                let _ = events
                    .send(AgentEvent::SessionWarning(format!(
                        "Failed to open session '{session_id}': {err}"
                    )))
                    .await;
            }
        }
    }

    /// Switch the active model (either during startup selection or mid-conversation via `/model`),
    /// resolving metadata/vision support, rebuilding tool definitions and system prompt, updating
    /// `webfetch` vision state, and stripping in-memory images on a vision→text-only transition.
    pub async fn switch_model(
        &mut self,
        model: ModelInfo,
        lookup_metadata: bool,
        initial: bool,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        let probe_vision = self.vision_override.is_none();
        let resolved = if lookup_metadata {
            lookup_model_info(self.llm.as_ref(), &model.id, probe_vision).await
        } else {
            finalize_model_info(self.llm.as_ref(), model, probe_vision).await
        };

        let old_vision = self.options.vision_enabled;
        let new_vision = self
            .vision_override
            .or(resolved.supports_vision)
            .unwrap_or(false);
        let new_max_context = self.max_context_override.or(resolved.max_model_len);

        let stripped_images = if old_vision && !new_vision {
            strip_images_with_placeholder(
                &mut self.messages,
                "[Image data omitted: switched to non-vision model]",
            )
        } else {
            0
        };

        self.options.model = resolved.id.clone();
        self.options.vision_enabled = new_vision;
        self.options.max_context_tokens = new_max_context;

        let (tool_defs, effective_system_prompt) =
            build_tools_and_prompt(&self.toolbox, &self.options, self.lesson_writer.is_some());
        self.tool_defs = tool_defs;
        self.effective_system_prompt = effective_system_prompt;
        if self.messages.is_empty() {
            self.messages
                .push(ChatMessage::system(self.effective_system_prompt.clone()));
        } else {
            self.messages[0] = ChatMessage::system(self.effective_system_prompt.clone());
        }

        if let Some(wf) = &self.toolbox.webfetch {
            wf.set_vision_enabled(new_vision);
        }
        self.session_writer.set_model(&resolved.id);

        if !initial && self.session_writer.has_persisted_turns() {
            let mut note = format!("Switched model to {}", resolved.id);
            if new_vision != old_vision {
                note.push_str(if new_vision {
                    " (vision enabled)"
                } else {
                    " (vision disabled)"
                });
            }
            self.persist_record(
                &SessionRecord::Notice {
                    kind: SessionNoticeKind::Info,
                    text: note,
                },
                Some(events),
            );
            if stripped_images > 0 {
                let plural = if stripped_images == 1 { "" } else { "s" };
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: format!(
                            "Stripped {stripped_images} image{plural} from conversation history after switching to a non-vision model."
                        ),
                    },
                    Some(events),
                );
            }
        }

        let _ = events
            .send(AgentEvent::ModelSwitched {
                model: resolved.id,
                max_context_tokens: new_max_context,
                vision_enabled: new_vision,
                stripped_images,
                initial,
            })
            .await;
    }

    /// Open a deferred `--resume` target once startup model selection has finalized vision/prompt.
    pub async fn resume_pending(
        &mut self,
        target: ResumeTarget,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        if !self.session_store.enabled() {
            return;
        }
        let res = match &target {
            ResumeTarget::Latest => self.session_store.open_latest_session(
                &self.workspace,
                &self.effective_system_prompt,
                self.options.vision_enabled,
            ),
            ResumeTarget::Id(id) => self.session_store.open_session(
                &self.workspace,
                id,
                &self.effective_system_prompt,
                self.options.vision_enabled,
            ),
        };
        match res {
            Ok((loaded, new_writer)) => {
                self.messages = loaded.messages.clone();
                if self.messages.is_empty() {
                    self.messages
                        .push(ChatMessage::system(self.effective_system_prompt.clone()));
                } else {
                    self.messages[0] = ChatMessage::system(self.effective_system_prompt.clone());
                }
                self.last_prompt_tokens = loaded.last_prompt_tokens;
                self.pending_shell_context = loaded.pending_shell_context.clone();
                self.loop_detector.reset();
                self.session_writer = new_writer;
                self.session_write_warned = false;
                self.session_title = loaded.title.clone();
                self.title_manually_set = loaded.title_manually_set;
                self.pending_manual_title = None;
                self.user_turn_count = loaded.user_turn_count;
                self.last_auto_title_turn = None;
                self.pending_title_job = None;
                let _ = events
                    .send(AgentEvent::SessionRestored(Box::new(loaded)))
                    .await;
            }
            Err(err) => {
                let _ = events
                    .send(AgentEvent::SessionWarning(format!(
                        "Failed to resume session: {err}"
                    )))
                    .await;
            }
        }
    }

    pub fn clear_history(&mut self) {
        self.messages.clear();
        self.messages
            .push(ChatMessage::system(self.effective_system_prompt.clone()));
        self.pending_shell_context.clear();
        self.last_prompt_tokens = 0;
        self.loop_detector.reset();
        self.session_title = None;
        self.title_manually_set = false;
        self.pending_manual_title = None;
        self.user_turn_count = 0;
        self.last_auto_title_turn = None;
        self.pending_title_job = None;
        // Start a fresh lazy session ID non-destructively, releasing the old session's lock.
        if let Ok(new_writer) = self
            .session_store
            .create_session(&self.workspace, &self.options.model)
        {
            self.session_writer = new_writer;
            self.session_write_warned = false;
        }
    }

    /// Take any queued out-of-band title generation job produced by the most recent turn or compaction.
    pub fn take_pending_title_job(&mut self) -> Option<TitleGenerationJob> {
        self.pending_title_job.take()
    }

    /// Update the active session title either manually (`/title <text>`) or from a completed
    /// background auto-title job, strictly preserving single-writer session durability and
    /// manual-rename precedence.
    pub async fn set_session_title(
        &mut self,
        raw_title: &str,
        manual: bool,
        expected_session_id: Option<&str>,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        if let Some(expected) = expected_session_id
            && self.session_id() != Some(expected)
        {
            return;
        }
        if !manual && self.title_manually_set {
            return;
        }

        let cleaned = if manual {
            match normalize_custom_title(raw_title) {
                Ok(t) => t,
                Err(err) => {
                    let _ = events
                        .send(AgentEvent::SessionWarning(err.to_string()))
                        .await;
                    return;
                }
            }
        } else {
            let Some(t) = sanitize_generated_title(raw_title) else {
                return;
            };
            t
        };

        if manual {
            self.title_manually_set = true;
            self.pending_title_job = None;
        }
        self.session_title = Some(cleaned.clone());

        if self.session_writer.has_persisted_turns() {
            self.pending_manual_title = None;
            self.persist_record(
                &SessionRecord::TitleChanged {
                    title: cleaned.clone(),
                    manual,
                    timestamp: unix_now_secs(),
                },
                Some(events),
            );
        } else if manual {
            // Preserve lazy session creation until the first prompt/command writes to disk.
            self.pending_manual_title = Some(cleaned.clone());
        }

        let _ = events
            .send(AgentEvent::TitleChanged {
                title: cleaned,
                manual,
            })
            .await;
    }

    fn flush_pending_manual_title(&mut self, events: &mpsc::Sender<AgentEvent>) {
        if self.session_writer.has_persisted_turns()
            && let Some(title) = self.pending_manual_title.take()
        {
            self.persist_record(
                &SessionRecord::TitleChanged {
                    title,
                    manual: true,
                    timestamp: unix_now_secs(),
                },
                Some(events),
            );
        }
    }

    fn effective_title_model(&self) -> Option<String> {
        let model = self
            .options
            .title_model
            .as_deref()
            .filter(|m| !m.trim().is_empty())
            .unwrap_or(self.options.model.as_str())
            .trim();
        if model.is_empty() {
            None
        } else {
            Some(model.to_string())
        }
    }

    fn maybe_queue_turn_title_job(&mut self) {
        if !self.options.auto_title || self.title_manually_set || !self.session_store.enabled() {
            return;
        }
        if !matches!(self.user_turn_count, 1 | 3)
            || self.last_auto_title_turn == Some(self.user_turn_count)
        {
            return;
        }
        let Some(session_id) = self.persisted_session_id() else {
            return;
        };
        let Some(model) = self.effective_title_model() else {
            return;
        };
        let context = build_turn_title_context(&self.messages);
        if context.is_empty() {
            return;
        }
        self.last_auto_title_turn = Some(self.user_turn_count);
        self.pending_title_job = Some(TitleGenerationJob {
            session_id,
            model,
            messages: vec![
                ChatMessage::system(TITLE_GENERATION_SYSTEM_PROMPT),
                ChatMessage::user(context),
            ],
            max_tokens: self.options.max_tokens.map(|m| m.max(512)),
        });
    }

    fn maybe_queue_compaction_title_job(&mut self, summary: &str) {
        if !self.options.auto_title || self.title_manually_set || !self.session_store.enabled() {
            return;
        }
        let Some(session_id) = self.persisted_session_id() else {
            return;
        };
        let Some(model) = self.effective_title_model() else {
            return;
        };
        let trimmed = summary.trim();
        if trimmed.is_empty() {
            return;
        }
        let excerpt: String = trimmed.chars().take(2400).collect();
        self.pending_title_job = Some(TitleGenerationJob {
            session_id,
            model,
            messages: vec![
                ChatMessage::system(TITLE_GENERATION_SYSTEM_PROMPT),
                ChatMessage::user(format!("Compacted session summary:\n\n{excerpt}")),
            ],
            max_tokens: self.options.max_tokens.map(|m| m.max(512)),
        });
    }

    fn persist_record(&mut self, record: &SessionRecord, events: Option<&mpsc::Sender<AgentEvent>>) {
        let was_persisted = self.session_writer.has_persisted_turns();
        match self.session_writer.append(record) {
            Ok(()) => {
                if !was_persisted
                    && self.session_writer.has_persisted_turns()
                    && let Some(tx) = events
                {
                    let _ = tx.try_send(AgentEvent::SessionChanged {
                        session_id: self.session_writer.session_id().map(String::from),
                        persisted: true,
                    });
                }
            }
            Err(err) => {
                if !self.session_write_warned {
                    self.session_write_warned = true;
                    if let Some(tx) = events {
                        let _ = tx.try_send(AgentEvent::SessionWarning(format!(
                            "Session persistence error (continuing in memory): {err}"
                        )));
                    }
                }
            }
        }
    }

    /// Manually compact conversation history (invoked by `/compact` in the TUI).
    pub async fn compact_now(
        &mut self,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        if self.messages.len() <= 2 {
            let _ = events
                .send(AgentEvent::LoopGuardWarning(
                    "Nothing to compact yet (conversation is nearly empty).".into(),
                ))
                .await;
            let _ = events.send(AgentEvent::TurnFinished).await;
            return;
        }
        let _ = events.send(AgentEvent::TurnStarted).await;
        if let Err(err) = self.compact_history(cancel, events, false, None).await {
            match err {
                LlmError::Cancelled => {
                    let _ = events.send(AgentEvent::TurnCancelled).await;
                }
                other => {
                    let _ = events
                        .send(AgentEvent::TurnError(format!("Compaction failed: {other}")))
                        .await;
                }
            }
        }
        let _ = events.send(AgentEvent::TurnFinished).await;
    }

    fn should_auto_compact(&self) -> bool {
        let Some(limit) = self.options.max_context_tokens else {
            return false;
        };
        let trigger = ((limit as f64) * self.options.compact_threshold_ratio) as u64;
        self.last_prompt_tokens >= trigger && self.messages.len() > 3
    }

    async fn compact_history(
        &mut self,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
        automatic: bool,
        active_goal: Option<&str>,
    ) -> Result<(), LlmError> {
        let _ = events
            .send(AgentEvent::CompactionStarted { automatic })
            .await;

        let before = self.messages.len();
        let mut req_msgs = self.messages.clone();
        strip_images_for_compaction(&mut req_msgs);
        let compact_instruction = if self.pending_shell_context.is_empty() {
            COMPACTION_SYSTEM_INSTRUCTION.to_string()
        } else {
            format!(
                "{}\n\n{COMPACTION_SYSTEM_INSTRUCTION}",
                self.pending_shell_context.join("\n\n")
            )
        };
        append_compaction_instruction(&mut req_msgs, &compact_instruction);

        let req = ChatRequest {
            model: self.options.model.clone(),
            messages: req_msgs,
            tools: Vec::new(), // Strictly tool-free summarization
            temperature: self.options.temperature,
            max_tokens: self.options.max_tokens,
        };

        let mut retry_attempt = 0usize;
        let summary = loop {
            let mut stream = match self.llm.chat_stream(req.clone(), cancel.clone()).await {
                Ok(s) => s,
                Err(err) => {
                    if err.is_transient()
                        && let Some(delay) =
                            self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                    {
                        retry_attempt += 1;
                        let warn = format!(
                            "Transient compaction error ({err}); retrying ({retry_attempt}/{}) in {}...",
                            self.options.retry_policy.max_retries,
                            format_backoff(delay),
                        );
                        let _ = events.send(AgentEvent::SessionWarning(warn)).await;
                        if !sleep_with_cancel(delay, &cancel).await {
                            return Err(LlmError::Cancelled);
                        }
                        continue;
                    }
                    return Err(err);
                }
            };

            let mut summary = String::new();
            let mut reasoning = String::new();
            let mut tool_asm = ToolCallAssembler::default();
            let mut finish_reason: Option<String> = None;
            let mut completion_tokens: Option<u64> = None;
            let mut stream_err: Option<LlmError> = None;

            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamDelta::Content(c)) => {
                        summary.push_str(&c);
                        if detect_streaming_repetition(&summary) {
                            return Err(LlmError::CompactionFailed(
                                "compaction stream entered a repetition loop before completing summary"
                                    .into(),
                            ));
                        }
                    }
                    Ok(StreamDelta::Reasoning(r)) => {
                        reasoning.push_str(&r);
                        if detect_streaming_repetition(&reasoning) {
                            return Err(LlmError::CompactionFailed(
                                "compaction stream entered a reasoning repetition loop before emitting summary"
                                    .into(),
                            ));
                        }
                    }
                    Ok(StreamDelta::ToolCallDelta {
                        index,
                        id,
                        name,
                        arguments,
                    }) => {
                        tool_asm.push(index, id, name, arguments);
                    }
                    Ok(StreamDelta::FinishReason(reason)) => {
                        finish_reason = Some(reason);
                    }
                    Ok(StreamDelta::Usage(u)) => {
                        completion_tokens = Some(u.completion_tokens);
                    }
                    Err(err) => {
                        stream_err = Some(err);
                        break;
                    }
                }
            }

            if let Some(err) = stream_err {
                if err.is_transient()
                    && let Some(delay) =
                        self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                {
                    retry_attempt += 1;
                    let warn = format!(
                        "Transient compaction stream error ({err}); retrying ({retry_attempt}/{}) in {}...",
                        self.options.retry_policy.max_retries,
                        format_backoff(delay),
                    );
                    let _ = events.send(AgentEvent::SessionWarning(warn)).await;
                    if !sleep_with_cancel(delay, &cancel).await {
                        return Err(LlmError::Cancelled);
                    }
                    continue;
                }
                return Err(err);
            }

            if summary.trim().is_empty() {
                let tool_call_count = tool_asm.finish().len();
                return Err(LlmError::CompactionFailed(
                    diagnose_empty_compaction_summary(
                        finish_reason.as_deref(),
                        reasoning.chars().count(),
                        tool_call_count,
                        completion_tokens,
                    ),
                ));
            }
            break summary;
        };

        let summary_chars = summary.chars().count();
        let loaded_skills: Vec<LoadedSkillRef> = extract_loaded_skill_ids(&self.messages)
            .into_iter()
            .filter_map(|id| {
                let skill = self.toolbox.skills.get(&id)?;
                Some(LoadedSkillRef {
                    id: skill.id.clone(),
                    name: skill.name.clone(),
                })
            })
            .collect();
        self.messages = build_compacted_history(
            &self.effective_system_prompt,
            &summary,
            active_goal,
            &loaded_skills,
        );
        self.pending_shell_context.clear();
        self.last_prompt_tokens = 0;
        self.loop_detector.reset();

        let compacted_message = extract_compacted_message(&self.messages);

        self.persist_record(
            &SessionRecord::Compacted {
                compacted_messages: self.messages.clone(),
                before_messages: before,
                summary_chars,
                automatic,
                timestamp: unix_now_secs(),
            },
            Some(events),
        );
        self.maybe_queue_compaction_title_job(&summary);

        let _ = events
            .send(AgentEvent::ContextCompacted {
                before_messages: before,
                summary_chars,
                automatic,
                message: compacted_message,
            })
            .await;
        Ok(())
    }

    /// Execute one full plain-text user prompt (potentially spanning multiple autonomous tool calls).
    pub async fn run_turn(
        &mut self,
        user_prompt: String,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        self.run_submission(PromptSubmission::plain(user_prompt), cancel, events)
            .await;
    }

    /// Execute a single user-invoked `!` command inside the Linux sandbox without triggering an LLM
    /// turn, persisting the result to the active session and buffering its context for the next prompt.
    pub async fn run_shell_command(
        &mut self,
        command: String,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        if self.options.learn_mode {
            let _ = events
                .send(AgentEvent::SessionWarning(
                    "Direct `!` sandbox commands are disabled in read-only `agent learn` mode."
                        .into(),
                ))
                .await;
            let _ = events.send(AgentEvent::ShellCommandFinished).await;
            return;
        }
        self.next_shell_seq += 1;
        let call_id = format!("shell_{}", self.next_shell_seq);
        let _ = events
            .send(AgentEvent::ToolStarted {
                call_id: call_id.clone(),
                command: command.clone(),
            })
            .await;

        let args = BashToolArgs {
            command: command.clone(),
            timeout: None,
            max_lines: None,
            output_limit: None,
        };

        let (status, exit_code, duration, output_preview, truncated, llm_output) =
            match self.toolbox.bash.execute_bash(args, cancel).await {
                Ok(out) => (
                    out.status,
                    out.exit_code,
                    out.duration,
                    out.display_output,
                    out.truncated,
                    out.llm_output,
                ),
                Err(err) => {
                    let msg = format!("Sandbox execution error: {err}");
                    (
                        ToolRunStatus::ExitCode(1),
                        Some(1),
                        Duration::ZERO,
                        msg.clone(),
                        false,
                        msg,
                    )
                }
            };

        let llm_context =
            format_user_shell_context(&command, &status, exit_code, duration, &llm_output);
        self.pending_shell_context.push(llm_context.clone());

        self.persist_record(
            &SessionRecord::UserShellCommand {
                call_id: call_id.clone(),
                command: command.clone(),
                status: status.clone(),
                exit_code,
                duration_ms: duration.as_millis() as u64,
                output_preview: output_preview.clone(),
                truncated,
                llm_context,
                timestamp: unix_now_secs(),
            },
            Some(events),
        );
        self.flush_pending_manual_title(events);

        let _ = events
            .send(AgentEvent::ToolFinished {
                call_id,
                command,
                status,
                exit_code,
                duration,
                output_preview,
                truncated,
            })
            .await;
        let _ = events.send(AgentEvent::ShellCommandFinished).await;
    }

    /// Execute a structured prompt submission (supporting display text vs. expanded skill payload).
    pub async fn run_submission(
        &mut self,
        submission: PromptSubmission,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        self.run_turn_inner(Some(submission), cancel, events).await;
    }

    /// Resume an interrupted turn directly from the pending `User` or `Tool` message in history
    /// without injecting a redundant user message (invoked by `/continue`).
    pub async fn continue_turn(
        &mut self,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        if !self.can_continue() {
            let _ = events
                .send(AgentEvent::LoopGuardWarning(
                    "Nothing interrupted to continue (send a new prompt instead).".into(),
                ))
                .await;
            let _ = events.send(AgentEvent::TurnFinished).await;
            return;
        }
        self.run_turn_inner(None, cancel, events).await;
    }

    async fn run_turn_inner(
        &mut self,
        submission: Option<PromptSubmission>,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        let _ = events.send(AgentEvent::TurnStarted).await;
        let active_goal = match submission {
            Some(mut sub) => {
                let goal = sub.display_text.clone();
                if !self.pending_shell_context.is_empty() {
                    let shell_prefix = std::mem::take(&mut self.pending_shell_context).join("\n\n");
                    sub.llm_prompt = format!("{shell_prefix}\n\n{}", sub.llm_prompt);
                }
                self.persist_record(
                    &SessionRecord::UserPrompt {
                        display_text: sub.display_text,
                        llm_prompt: sub.llm_prompt.clone(),
                        preloaded_skill: sub.preloaded_skill,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                self.flush_pending_manual_title(events);
                self.user_turn_count += 1;
                if self.session_title.is_none() {
                    let fallback = summarize_title(&goal);
                    if !fallback.is_empty() {
                        self.session_title = Some(fallback);
                    }
                }
                self.messages.push(ChatMessage::user(sub.llm_prompt));
                Some(goal)
            }
            None => self
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::User)
                .and_then(|m| m.content_text().map(strip_skill_content_blocks))
                .filter(|s| !s.is_empty()),
        };
        self.loop_detector.reset();

        let turn_started = Instant::now();
        let mut last_step_prompt_tokens: u64 = 0;
        let mut last_step_completion_tokens: u64 = 0;
        let mut last_step_tps: Option<f64> = None;
        let mut step_usage_persisted = true;
        let mut total_completion_tokens: u64 = 0;
        let mut total_stream_time = Duration::ZERO;
        let mut auto_compact_failed_this_turn = false;
        let mut consecutive_idle_nudges: usize = 0;

        for iteration in 0usize.. {
            if let Some(limit) = self.options.max_turns
                && iteration >= limit
            {
                let elapsed = turn_started.elapsed();
                let tps = compute_tokens_per_sec(total_completion_tokens, total_stream_time);
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: format!(
                            "Reached max agentic tool turns ({limit}). Inspect progress or send a follow-up prompt."
                        ),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnUsage {
                        prompt_tokens: last_step_prompt_tokens,
                        completion_tokens: last_step_completion_tokens,
                        elapsed_ms: elapsed.as_millis() as u64,
                        tokens_per_sec: tps,
                        step_tokens_per_sec: last_step_tps,
                        model: self.options.model.clone(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::MaxTurns,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::MaxTurnsReached(limit)).await;
                emit_usage(
                    events,
                    last_step_prompt_tokens,
                    last_step_completion_tokens,
                    elapsed,
                    tps,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }
            if cancel.is_cancelled() {
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: "Turn cancelled by user.".into(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::Cancelled,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::TurnCancelled).await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            // 1. Deduplicate superseded identical read-only tool outputs and enforce rolling image cap.
            deduplicate_read_only_tool_outputs(&mut self.messages);
            prune_images_in_history(&mut self.messages, self.options.max_images_in_context);

            // 2. Auto-compact context if usage crossed configured threshold.
            if !auto_compact_failed_this_turn && self.should_auto_compact() {
                match self
                    .compact_history(cancel.clone(), events, true, active_goal.as_deref())
                    .await
                {
                    Ok(()) => {
                        last_step_prompt_tokens = 0;
                        last_step_completion_tokens = 0;
                        last_step_tps = None;
                        step_usage_persisted = true;
                    }
                    Err(err) => {
                        if matches!(err, LlmError::Cancelled) {
                            self.persist_record(
                                &SessionRecord::Notice {
                                    kind: SessionNoticeKind::Warning,
                                    text: "Turn cancelled by user.".into(),
                                },
                                Some(events),
                            );
                            self.persist_record(
                                &SessionRecord::TurnEnded {
                                    outcome: TurnOutcome::Cancelled,
                                    timestamp: unix_now_secs(),
                                },
                                Some(events),
                            );
                            let _ = events.send(AgentEvent::TurnCancelled).await;
                            let _ = events.send(AgentEvent::TurnFinished).await;
                            return;
                        }
                        auto_compact_failed_this_turn = true;
                        let warn = format!(
                            "Auto-compaction failed ({err}); continuing with existing context."
                        );
                        self.persist_record(
                            &SessionRecord::LoopGuardWarning {
                                message: warn.clone(),
                                injected_user_message: None,
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::LoopGuardWarning(warn)).await;
                    }
                }
            }

            let req = ChatRequest {
                model: self.options.model.clone(),
                messages: self.messages.clone(),
                tools: self.tool_defs.clone(),
                temperature: self.options.temperature,
                max_tokens: self.options.max_tokens,
            };

            let mut retry_attempt = 0usize;
            let (
                reasoning,
                reasoning_started,
                reasoning_elapsed,
                content,
                tool_asm,
                step_usage,
                stream_err,
                repetition_detected,
                step_elapsed,
            ) = loop {
                let _ = events.send(AgentEvent::AssistantStepStarted).await;
                let stream_started = Instant::now();
                let mut first_token_at: Option<Instant> = None;

                let mut stream = match self.llm.chat_stream(req.clone(), cancel.clone()).await {
                    Ok(s) => s,
                    Err(LlmError::Cancelled) => {
                        self.persist_record(
                            &SessionRecord::Notice {
                                kind: SessionNoticeKind::Warning,
                                text: "Turn cancelled by user.".into(),
                            },
                            Some(events),
                        );
                        self.persist_record(
                            &SessionRecord::TurnEnded {
                                outcome: TurnOutcome::Cancelled,
                                timestamp: unix_now_secs(),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::TurnCancelled).await;
                        let _ = events.send(AgentEvent::TurnFinished).await;
                        return;
                    }
                    Err(err) => {
                        if err.is_transient()
                            && let Some(delay) =
                                self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                        {
                            retry_attempt += 1;
                            let warn = format!(
                                "Transient LLM error ({err}); retrying ({retry_attempt}/{}) in {}...",
                                self.options.retry_policy.max_retries,
                                format_backoff(delay),
                            );
                            let _ = events.send(AgentEvent::SessionWarning(warn)).await;
                            if !sleep_with_cancel(delay, &cancel).await {
                                self.persist_record(
                                    &SessionRecord::Notice {
                                        kind: SessionNoticeKind::Warning,
                                        text: "Turn cancelled by user.".into(),
                                    },
                                    Some(events),
                                );
                                self.persist_record(
                                    &SessionRecord::TurnEnded {
                                        outcome: TurnOutcome::Cancelled,
                                        timestamp: unix_now_secs(),
                                    },
                                    Some(events),
                                );
                                let _ = events.send(AgentEvent::TurnCancelled).await;
                                let _ = events.send(AgentEvent::TurnFinished).await;
                                return;
                            }
                            continue;
                        }
                        let msg = format_exhausted_error(&err, retry_attempt);
                        self.persist_record(
                            &SessionRecord::Notice {
                                kind: SessionNoticeKind::Error,
                                text: msg.clone(),
                            },
                            Some(events),
                        );
                        self.persist_record(
                            &SessionRecord::TurnEnded {
                                outcome: TurnOutcome::Error,
                                timestamp: unix_now_secs(),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::TurnError(msg)).await;
                        let _ = events.send(AgentEvent::TurnFinished).await;
                        return;
                    }
                };

                let mut reasoning = String::new();
                let mut reasoning_started: Option<Instant> = None;
                let mut reasoning_elapsed: Option<Duration> = None;
                let mut content = String::new();
                let mut tool_asm = ToolCallAssembler::default();
                let mut last_announced_tool_prep: Option<(usize, Option<String>)> = None;
                let mut step_usage: Option<Usage> = None;
                let mut stream_err: Option<LlmError> = None;
                let mut repetition_detected = false;

                while let Some(item) = stream.next().await {
                    match item {
                        Ok(StreamDelta::Reasoning(chunk)) => {
                            first_token_at.get_or_insert_with(Instant::now);
                            reasoning_started.get_or_insert_with(Instant::now);
                            reasoning.push_str(&chunk);
                            let _ = events.send(AgentEvent::ReasoningDelta(chunk)).await;
                            if detect_streaming_repetition(&reasoning) {
                                repetition_detected = true;
                                break;
                            }
                        }
                        Ok(StreamDelta::Content(chunk)) => {
                            first_token_at.get_or_insert_with(Instant::now);
                            if let Some(started) = reasoning_started {
                                reasoning_elapsed.get_or_insert_with(|| started.elapsed());
                            }
                            content.push_str(&chunk);
                            let _ = events.send(AgentEvent::ContentDelta(chunk)).await;
                            if detect_streaming_repetition(&content) {
                                repetition_detected = true;
                                break;
                            }
                        }
                        Ok(StreamDelta::ToolCallDelta {
                            index,
                            id,
                            name,
                            arguments,
                        }) => {
                            first_token_at.get_or_insert_with(Instant::now);
                            if let Some(started) = reasoning_started {
                                reasoning_elapsed.get_or_insert_with(|| started.elapsed());
                            }
                            tool_asm.push(index, id, name, arguments);
                            let current_name = tool_asm.current_name(index).map(str::to_string);
                            let next_prep = (index, current_name);
                            if last_announced_tool_prep.as_ref() != Some(&next_prep) {
                                let _ = events
                                    .send(AgentEvent::ToolCallPreparing {
                                        tool_name: next_prep.1.clone(),
                                    })
                                    .await;
                                last_announced_tool_prep = Some(next_prep);
                            }
                        }
                        Ok(StreamDelta::Usage(u)) => {
                            step_usage = Some(u);
                        }
                        Ok(StreamDelta::FinishReason(_)) => {}
                        Err(e) => {
                            stream_err = Some(e);
                            break;
                        }
                    }
                }

                if let Some(ref err) = stream_err
                    && !matches!(err, LlmError::Cancelled)
                    && err.is_transient()
                    && let Some(delay) =
                        self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                {
                    retry_attempt += 1;
                    let warn = format!(
                        "Transient LLM stream error ({err}); retrying ({retry_attempt}/{}) in {}...",
                        self.options.retry_policy.max_retries,
                        format_backoff(delay),
                    );
                    let _ = events.send(AgentEvent::SessionWarning(warn)).await;
                    if !sleep_with_cancel(delay, &cancel).await {
                        self.persist_record(
                            &SessionRecord::Notice {
                                kind: SessionNoticeKind::Warning,
                                text: "Turn cancelled by user.".into(),
                            },
                            Some(events),
                        );
                        self.persist_record(
                            &SessionRecord::TurnEnded {
                                outcome: TurnOutcome::Cancelled,
                                timestamp: unix_now_secs(),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::TurnCancelled).await;
                        let _ = events.send(AgentEvent::TurnFinished).await;
                        return;
                    }
                    continue;
                }

                let step_elapsed = first_token_at
                    .map(|t| t.elapsed())
                    .filter(|d| !d.is_zero())
                    .unwrap_or_else(|| stream_started.elapsed());

                break (
                    reasoning,
                    reasoning_started,
                    reasoning_elapsed,
                    content,
                    tool_asm,
                    step_usage,
                    stream_err,
                    repetition_detected,
                    step_elapsed,
                );
            };
            total_stream_time += step_elapsed;

            if let Some(u) = step_usage {
                self.last_prompt_tokens = u.prompt_tokens;
                last_step_prompt_tokens = u.prompt_tokens;
                last_step_completion_tokens = u.completion_tokens;
                total_completion_tokens += u.completion_tokens;
                let step_tps = compute_step_tokens_per_sec(u.completion_tokens, step_elapsed);
                if step_tps.is_some() {
                    last_step_tps = step_tps;
                }
                step_usage_persisted = false;
                let _ = events
                    .send(AgentEvent::StepUsage {
                        prompt_tokens: u.prompt_tokens,
                        completion_tokens: u.completion_tokens,
                        tokens_per_sec: step_tps,
                    })
                    .await;
            }

            if !reasoning.is_empty() {
                let elapsed_ms = reasoning_elapsed
                    .unwrap_or_else(|| {
                        reasoning_started
                            .map(|s| s.elapsed())
                            .unwrap_or(Duration::ZERO)
                    })
                    .as_millis() as u64;
                self.persist_record(
                    &SessionRecord::AssistantReasoning {
                        text: reasoning,
                        elapsed_ms,
                    },
                    Some(events),
                );
            }

            if repetition_detected {
                if !step_usage_persisted {
                    self.persist_record(
                        &SessionRecord::StepUsage {
                            prompt_tokens: last_step_prompt_tokens,
                            completion_tokens: last_step_completion_tokens,
                            tokens_per_sec: last_step_tps,
                            model: self.options.model.clone(),
                        },
                        Some(events),
                    );
                    step_usage_persisted = true;
                }
                let ui_warn =
                    "Streaming repetition detected; interrupting and prompting model to recover."
                        .to_string();
                let llm_warn = ChatMessage::user(
                    "SYSTEM WARNING: Your previous stream entered a repetition loop and was aborted. \
                     Step back, avoid repeating yourself, and try a concise, different approach.",
                );
                self.persist_record(
                    &SessionRecord::LoopGuardWarning {
                        message: ui_warn.clone(),
                        injected_user_message: Some(llm_warn.clone()),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::LoopGuardWarning(ui_warn)).await;
                self.messages.push(llm_warn);
                continue;
            }

            if let Some(err) = stream_err {
                if !step_usage_persisted {
                    self.persist_record(
                        &SessionRecord::StepUsage {
                            prompt_tokens: last_step_prompt_tokens,
                            completion_tokens: last_step_completion_tokens,
                            tokens_per_sec: last_step_tps,
                            model: self.options.model.clone(),
                        },
                        Some(events),
                    );
                }
                match err {
                    LlmError::Cancelled => {
                        self.persist_record(
                            &SessionRecord::Notice {
                                kind: SessionNoticeKind::Warning,
                                text: "Turn cancelled by user.".into(),
                            },
                            Some(events),
                        );
                        self.persist_record(
                            &SessionRecord::TurnEnded {
                                outcome: TurnOutcome::Cancelled,
                                timestamp: unix_now_secs(),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::TurnCancelled).await;
                    }
                    other => {
                        let msg = format_exhausted_error(&other, retry_attempt);
                        self.persist_record(
                            &SessionRecord::Notice {
                                kind: SessionNoticeKind::Error,
                                text: msg.clone(),
                            },
                            Some(events),
                        );
                        self.persist_record(
                            &SessionRecord::TurnEnded {
                                outcome: TurnOutcome::Error,
                                timestamp: unix_now_secs(),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::TurnError(msg)).await;
                    }
                }
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            if cancel.is_cancelled() {
                if !step_usage_persisted {
                    self.persist_record(
                        &SessionRecord::StepUsage {
                            prompt_tokens: last_step_prompt_tokens,
                            completion_tokens: last_step_completion_tokens,
                            tokens_per_sec: last_step_tps,
                            model: self.options.model.clone(),
                        },
                        Some(events),
                    );
                }
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: "Turn cancelled by user.".into(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::Cancelled,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::TurnCancelled).await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            let tool_calls = tool_asm.finish();
            if tool_calls.is_empty() {
                if self.options.non_interactive {
                    consecutive_idle_nudges += 1;
                    if consecutive_idle_nudges <= self.options.idle_nudge_limit {
                        let assistant_text = if content.trim().is_empty() {
                            "(empty response)".to_string()
                        } else {
                            content.clone()
                        };
                        self.messages
                            .push(ChatMessage::assistant(Some(assistant_text.clone()), None));
                        self.persist_record(
                            &SessionRecord::AssistantFinal {
                                content: assistant_text,
                            },
                            Some(events),
                        );

                        let ui_warn = format!(
                            "Model replied without calling `status_update` (nudge {}/{}); prompting to continue or call `status_update`.",
                            consecutive_idle_nudges, self.options.idle_nudge_limit
                        );
                        let llm_nudge = if self.toolbox.prompter.is_some() {
                            "SYSTEM REMINDER: You are running in non-interactive mode and cannot finish a turn with plain text. Either continue working with tools, ask the user via the `question` tool if you need input to proceed, or call `status_update` (`{\"status\": \"completed\" | \"blocked\" | \"failed\", \"message\": \"...\"}`) to conclude this turn."
                        } else {
                            "SYSTEM REMINDER: You are running in non-interactive mode and cannot finish a turn with plain text. Either continue working with tools or call `status_update` (`{\"status\": \"completed\" | \"blocked\" | \"failed\", \"message\": \"...\"}`) to conclude this turn."
                        };
                        let llm_warn = ChatMessage::user(llm_nudge);
                        self.persist_record(
                            &SessionRecord::LoopGuardWarning {
                                message: ui_warn.clone(),
                                injected_user_message: Some(llm_warn.clone()),
                            },
                            Some(events),
                        );
                        let _ = events.send(AgentEvent::LoopGuardWarning(ui_warn)).await;
                        self.messages.push(llm_warn);
                        continue;
                    }

                    let err_msg = format!(
                        "Model stopped without calling `status_update` after {} consecutive nudge(s).",
                        self.options.idle_nudge_limit
                    );
                    self.persist_record(
                        &SessionRecord::Notice {
                            kind: SessionNoticeKind::Error,
                            text: err_msg.clone(),
                        },
                        Some(events),
                    );
                    self.persist_record(
                        &SessionRecord::TurnEnded {
                            outcome: TurnOutcome::Error,
                            timestamp: unix_now_secs(),
                        },
                        Some(events),
                    );
                    let _ = events.send(AgentEvent::TurnError(err_msg)).await;
                    let _ = events.send(AgentEvent::TurnFinished).await;
                    return;
                }

                self.messages
                    .push(ChatMessage::assistant(Some(content.clone()), None));
                self.persist_record(&SessionRecord::AssistantFinal { content }, Some(events));
                let elapsed = turn_started.elapsed();
                let tps = compute_tokens_per_sec(total_completion_tokens, total_stream_time);
                self.persist_record(
                    &SessionRecord::TurnUsage {
                        prompt_tokens: last_step_prompt_tokens,
                        completion_tokens: last_step_completion_tokens,
                        elapsed_ms: elapsed.as_millis() as u64,
                        tokens_per_sec: tps,
                        step_tokens_per_sec: last_step_tps,
                        model: self.options.model.clone(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::Completed,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                self.maybe_queue_turn_title_job();
                emit_usage(
                    events,
                    last_step_prompt_tokens,
                    last_step_completion_tokens,
                    elapsed,
                    tps,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            // Any real tool call batch resets the consecutive plain-text stop nudge counter.
            consecutive_idle_nudges = 0;

            if !step_usage_persisted {
                self.persist_record(
                    &SessionRecord::StepUsage {
                        prompt_tokens: last_step_prompt_tokens,
                        completion_tokens: last_step_completion_tokens,
                        tokens_per_sec: last_step_tps,
                        model: self.options.model.clone(),
                    },
                    Some(events),
                );
                step_usage_persisted = true;
            }

            // Detect 3 consecutive identical tool-call batches and break the loop cleanly.
            if self.loop_detector.observe(&tool_calls) {
                let ui_warn =
                    "Repeated identical tool call detected (3x); nudging model to change approach."
                        .to_string();
                let llm_warn = ChatMessage::user(
                    "SYSTEM WARNING: You requested the exact same tool call(s) 3 times in a row. \
                     This is a loop. Analyze the previous output and try a different approach or summarize what is blocking you.",
                );
                self.persist_record(
                    &SessionRecord::LoopGuardWarning {
                        message: ui_warn.clone(),
                        injected_user_message: Some(llm_warn.clone()),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::LoopGuardWarning(ui_warn)).await;
                self.messages.push(llm_warn);
                continue;
            }

            let opt_content = if content.is_empty() {
                None
            } else {
                Some(content)
            };
            let assistant_msg =
                ChatMessage::assistant(opt_content.clone(), Some(tool_calls.clone()));

            // Per-tool checkpointing: persist the assistant tool-call intent before executing tools
            // so a crash mid-batch repairs cleanly without losing completed earlier tool effects.
            self.persist_record(
                &SessionRecord::AssistantToolBatch {
                    content: opt_content,
                    tool_calls: tool_calls.clone(),
                },
                Some(events),
            );

            let mut staged_results = Vec::with_capacity(tool_calls.len());
            let mut staged_images: Vec<ImageAttachment> = Vec::new();
            let mut batch_cancelled = false;
            let mut reported_status: Option<StatusUpdate> = None;

            for tc in &tool_calls {
                if batch_cancelled || cancel.is_cancelled() {
                    batch_cancelled = true;
                    let msg = ChatMessage::tool_result(tc.id.clone(), CANCELLED_TOOL_MESSAGE);
                    self.persist_record(
                        &SessionRecord::ToolResultSynthetic {
                            call_id: tc.id.clone(),
                            tool_name: tc.function.name.clone(),
                            reason: "cancelled by user".into(),
                            llm_message: msg.clone(),
                        },
                        Some(events),
                    );
                    staged_results.push(msg);
                    continue;
                }

                match self.execute_single_tool(tc, cancel.clone(), events).await {
                    ToolStepOutcome::Completed {
                        message,
                        image,
                        record,
                    } => {
                        if let SessionRecord::ToolResultSynthetic {
                            call_id,
                            tool_name,
                            reason,
                            ..
                        } = &record
                        {
                            let detail = message
                                .content_text()
                                .and_then(|t| t.lines().next())
                                .map(str::trim)
                                .filter(|s| !s.is_empty());
                            let summary = match detail {
                                Some(d) => format!("{tool_name} ({reason}: {d})"),
                                None => format!("{tool_name} ({reason})"),
                            };
                            let _ = events
                                .send(AgentEvent::ToolActivity {
                                    call_id: call_id.clone(),
                                    tool_name: tool_name.clone(),
                                    summary,
                                    diff_preview: None,
                                    is_error: true,
                                })
                                .await;
                        }
                        self.persist_record(&record, Some(events));
                        staged_results.push(message);
                        if let Some(att) = image {
                            staged_images.push(*att);
                        }
                    }
                    ToolStepOutcome::StatusUpdate {
                        message,
                        record,
                        update,
                    } => {
                        self.persist_record(&record, Some(events));
                        staged_results.push(message);
                        reported_status = Some(update);
                    }
                    ToolStepOutcome::Cancelled { partial_record } => {
                        batch_cancelled = true;
                        let msg = ChatMessage::tool_result(tc.id.clone(), CANCELLED_TOOL_MESSAGE);
                        if let Some(rec) = partial_record {
                            self.persist_record(&rec, Some(events));
                        } else {
                            self.persist_record(
                                &SessionRecord::ToolResultSynthetic {
                                    call_id: tc.id.clone(),
                                    tool_name: tc.function.name.clone(),
                                    reason: "cancelled by user".into(),
                                    llm_message: msg.clone(),
                                },
                                Some(events),
                            );
                        }
                        staged_results.push(msg);
                    }
                }
            }

            // Commit the complete batch (preserving Core Invariant #6 under both normal completion
            // and mid-batch Esc/Ctrl+C cancellation so memory, disk, and TUI stay 100% in sync).
            self.messages.push(assistant_msg);
            self.messages.extend(staged_results);
            if !staged_images.is_empty() {
                let img_msg = ChatMessage::user_with_images(&staged_images);
                self.persist_record(
                    &SessionRecord::ToolBatchImages {
                        message: img_msg.clone(),
                    },
                    Some(events),
                );
                self.messages.push(img_msg);
            }

            if batch_cancelled {
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: "Turn cancelled by user.".into(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::Cancelled,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::TurnCancelled).await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            if let Some(update) = reported_status {
                let elapsed = turn_started.elapsed();
                let tps = compute_tokens_per_sec(total_completion_tokens, total_stream_time);
                self.persist_record(
                    &SessionRecord::TurnUsage {
                        prompt_tokens: last_step_prompt_tokens,
                        completion_tokens: last_step_completion_tokens,
                        elapsed_ms: elapsed.as_millis() as u64,
                        tokens_per_sec: tps,
                        step_tokens_per_sec: last_step_tps,
                        model: self.options.model.clone(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::Completed,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                self.maybe_queue_turn_title_job();
                let _ = events.send(AgentEvent::StatusUpdated(update)).await;
                emit_usage(
                    events,
                    last_step_prompt_tokens,
                    last_step_completion_tokens,
                    elapsed,
                    tps,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            if let Some(limit) = self.options.max_turns
                && iteration + 1 >= limit
            {
                let elapsed = turn_started.elapsed();
                let tps = compute_tokens_per_sec(total_completion_tokens, total_stream_time);
                self.persist_record(
                    &SessionRecord::Notice {
                        kind: SessionNoticeKind::Warning,
                        text: format!(
                            "Reached max agentic tool turns ({limit}). Inspect progress or send a follow-up prompt."
                        ),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnUsage {
                        prompt_tokens: last_step_prompt_tokens,
                        completion_tokens: last_step_completion_tokens,
                        elapsed_ms: elapsed.as_millis() as u64,
                        tokens_per_sec: tps,
                        step_tokens_per_sec: last_step_tps,
                        model: self.options.model.clone(),
                    },
                    Some(events),
                );
                self.persist_record(
                    &SessionRecord::TurnEnded {
                        outcome: TurnOutcome::MaxTurns,
                        timestamp: unix_now_secs(),
                    },
                    Some(events),
                );
                let _ = events.send(AgentEvent::MaxTurnsReached(limit)).await;
                emit_usage(
                    events,
                    last_step_prompt_tokens,
                    last_step_completion_tokens,
                    elapsed,
                    tps,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }
        }
    }

    async fn execute_single_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        if self.options.learn_mode
            && !matches!(
                tc.function.name.as_str(),
                "save_lesson" | "question" | "skill"
            )
        {
            let summary = format!("{} (disabled in learn mode)", tc.function.name);
            let msg = format!(
                "Error: tool '{}' is unavailable in read-only `agent learn` mode. Only `save_lesson`, `question`, and `skill` are available.",
                tc.function.name
            );
            let _ = events
                .send(AgentEvent::ToolActivity {
                    call_id: tc.id.clone(),
                    tool_name: tc.function.name.clone(),
                    summary: summary.clone(),
                    diff_preview: None,
                    is_error: true,
                })
                .await;
            return ToolStepOutcome::activity(
                tc.id.clone(),
                tc.function.name.clone(),
                summary,
                None,
                true,
                ChatMessage::tool_result(tc.id.clone(), msg),
                None,
            );
        }
        match tc.function.name.as_str() {
            "bash" => self.execute_bash_tool(tc, cancel, events).await,
            "read_file" => self.execute_fs_read(tc, events).await,
            "read_image" => self.execute_fs_read_image(tc, events).await,
            "edit_file" => self.execute_fs_edit(tc, events).await,
            "write_file" => self.execute_fs_write(tc, events).await,
            "glob" => self.execute_fs_glob(tc, events).await,
            "grep" => self.execute_fs_grep(tc, events).await,
            "webfetch" => self.execute_webfetch(tc, cancel, events).await,
            "explore" => self.execute_explore(tc, cancel, events).await,
            "question" => self.execute_question_tool(tc, cancel, events).await,
            "status_update" => self.execute_status_update_tool(tc),
            "save_lesson" => self.execute_save_lesson_tool(tc, events).await,
            "skill" => self.execute_skill_tool(tc, events).await,
            other => {
                let names: Vec<&str> = self
                    .tool_defs
                    .iter()
                    .map(|t| t.function.name.as_str())
                    .collect();
                let msg = format!(
                    "Error: unknown tool '{other}'. Available tools: {}.",
                    names.join(", ")
                );
                let summary = format!("unknown tool '{other}'");
                let _ = events
                    .send(AgentEvent::ToolActivity {
                        call_id: tc.id.clone(),
                        tool_name: other.to_string(),
                        summary: summary.clone(),
                        diff_preview: None,
                        is_error: true,
                    })
                    .await;
                ToolStepOutcome::activity(
                    tc.id.clone(),
                    other.to_string(),
                    summary,
                    None,
                    true,
                    ChatMessage::tool_result(tc.id.clone(), msg),
                    None,
                )
            }
        }
    }

    async fn execute_fs_read(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: read_file is disabled.".into(),
            );
        };
        let args: ReadFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for read_file: {e}"),
                );
            }
        };
        let out = fs_tools.read_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "read_file".into(),
                summary: out.summary.clone(),
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "read_file".into(),
            out.summary,
            None,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    async fn execute_fs_read_image(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        if !self.options.vision_enabled {
            let msg = "Error: read_image is unavailable because vision is disabled for this model (launch with --vision if your model supports image inputs).".to_string();
            let summary = "read_image (vision disabled)".to_string();
            let _ = events
                .send(AgentEvent::ToolActivity {
                    call_id: tc.id.clone(),
                    tool_name: "read_image".into(),
                    summary: summary.clone(),
                    diff_preview: None,
                    is_error: true,
                })
                .await;
            return ToolStepOutcome::activity(
                tc.id.clone(),
                "read_image".into(),
                summary,
                None,
                true,
                ChatMessage::tool_result(tc.id.clone(), msg),
                None,
            );
        }
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: read_image is disabled.".into(),
            );
        };
        let args: ReadImageArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for read_image: {e}"),
                );
            }
        };
        let fs_tools = Arc::clone(fs_tools);
        let limits = self.options.image_limits;
        let out = match tokio::task::spawn_blocking(move || fs_tools.read_image(args, limits)).await
        {
            Ok(out) => out,
            Err(err) => crate::fs_tools::ImageToolOutput {
                llm_output: format!("Error reading image: background task failed ({err})"),
                summary: "read_image (error)".into(),
                attachment: None,
                is_error: true,
            },
        };
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "read_image".into(),
                summary: out.summary.clone(),
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "read_image".into(),
            out.summary,
            None,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            out.attachment.map(Box::new),
        )
    }

    async fn execute_fs_edit(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: edit_file is disabled.".into(),
            );
        };
        let args: EditFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for edit_file: {e}"),
                );
            }
        };
        let out = fs_tools.edit_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "edit_file".into(),
                summary: out.summary.clone(),
                diff_preview: out.diff_preview.clone(),
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "edit_file".into(),
            out.summary,
            out.diff_preview,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    async fn execute_fs_write(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: write_file is disabled.".into(),
            );
        };
        let args: WriteFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for write_file: {e}"),
                );
            }
        };
        let out = fs_tools.write_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "write_file".into(),
                summary: out.summary.clone(),
                diff_preview: out.diff_preview.clone(),
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "write_file".into(),
            out.summary,
            out.diff_preview,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    async fn execute_fs_glob(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: glob is disabled.".into(),
            );
        };
        let args: GlobArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for glob: {e}"),
                );
            }
        };
        let out = fs_tools.glob(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "glob".into(),
                summary: out.summary.clone(),
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "glob".into(),
            out.summary,
            None,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    async fn execute_fs_grep(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: grep is disabled.".into(),
            );
        };
        let args: GrepArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for grep: {e}"),
                );
            }
        };
        let out = fs_tools.grep(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "grep".into(),
                summary: out.summary.clone(),
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "grep".into(),
            out.summary,
            None,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    async fn execute_webfetch(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fetcher) = &self.toolbox.webfetch else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: webfetch is disabled in configuration.".into(),
            );
        };
        let args: WebFetchArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for webfetch: {e}"),
                );
            }
        };
        let display_url = sanitize_url_for_display(&args.url);
        let _ = events
            .send(AgentEvent::WebFetchStarted {
                call_id: tc.id.clone(),
                url: display_url,
            })
            .await;
        let out = fetcher.fetch(args, cancel.clone()).await;
        if cancel.is_cancelled() {
            return ToolStepOutcome::Cancelled {
                partial_record: None,
            };
        }
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "webfetch".into(),
                summary: out.summary.clone(),
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::activity(
            tc.id.clone(),
            "webfetch".into(),
            out.summary,
            None,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            if self.options.vision_enabled {
                out.attachment.map(Box::new)
            } else {
                None
            },
        )
    }

    async fn execute_explore(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let (Some(fs_tools), Some(ro_bash)) = (&self.toolbox.fs_tools, &self.toolbox.ro_bash)
        else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "disabled",
                "Error: explore subagent is not configured.".into(),
            );
        };
        let args: ExploreArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error: invalid JSON for explore: {e}"),
                );
            }
        };

        let mission = args.mission.clone();
        let _ = events
            .send(AgentEvent::ExploreStarted {
                call_id: tc.id.clone(),
                mission: mission.clone(),
            })
            .await;

        let runner = ExploreRunner::new(
            Arc::clone(&self.llm),
            Arc::clone(fs_tools),
            Arc::clone(ro_bash),
            ExploreOptions {
                model: self.options.model.clone(),
                temperature: self.options.temperature,
                max_tokens: self.options.max_tokens,
                max_turns: self.options.subagent_max_turns,
                allow_network: self.options.allow_network,
                max_context_tokens: self.options.max_context_tokens,
                compact_threshold_ratio: self.options.compact_threshold_ratio,
                vision_enabled: self.options.vision_enabled,
                image_limits: self.options.image_limits,
                max_images_in_context: self.options.max_images_in_context,
                retry_policy: self.options.retry_policy,
            },
        );

        let call_id_for_cb = tc.id.clone();
        let events_for_cb = events.clone();
        let outcome = runner
            .run(args, cancel, move |update| match update {
                ExploreUpdate::Status(status) => {
                    let _ = events_for_cb.try_send(AgentEvent::ExploreProgress {
                        call_id: call_id_for_cb.clone(),
                        status,
                    });
                }
                ExploreUpdate::Usage {
                    context_tokens,
                    tokens_per_sec,
                } => {
                    let _ = events_for_cb.try_send(AgentEvent::ExploreUsage {
                        call_id: call_id_for_cb.clone(),
                        context_tokens,
                        tokens_per_sec,
                    });
                }
            })
            .await;

        if outcome.cancelled {
            let llm_message = ChatMessage::tool_result(tc.id.clone(), CANCELLED_TOOL_MESSAGE);
            return ToolStepOutcome::Cancelled {
                partial_record: Some(SessionRecord::ToolExploreFinished {
                    call_id: tc.id.clone(),
                    mission,
                    steps: outcome.steps_taken,
                    duration_ms: outcome.duration.as_millis() as u64,
                    context_tokens: outcome.context_tokens,
                    tokens_per_sec: outcome.tokens_per_sec,
                    is_error: true,
                    preview: "Cancelled by user.".to_string(),
                    llm_message,
                }),
            };
        }

        const MAX_EXPLORE_PREVIEW_LINES: usize = 400;
        const MAX_EXPLORE_PREVIEW_BYTES: usize = 32 * 1024;
        let preview = truncate_explore_preview(
            &outcome.findings,
            MAX_EXPLORE_PREVIEW_LINES,
            MAX_EXPLORE_PREVIEW_BYTES,
        );
        let _ = events
            .send(AgentEvent::ExploreFinished {
                call_id: tc.id.clone(),
                steps: outcome.steps_taken,
                duration: outcome.duration,
                context_tokens: outcome.context_tokens,
                tokens_per_sec: outcome.tokens_per_sec,
                is_error: outcome.is_error,
                preview: preview.clone(),
            })
            .await;

        let llm_message = ChatMessage::tool_result(tc.id.clone(), outcome.findings);
        ToolStepOutcome::Completed {
            record: SessionRecord::ToolExploreFinished {
                call_id: tc.id.clone(),
                mission,
                steps: outcome.steps_taken,
                duration_ms: outcome.duration.as_millis() as u64,
                context_tokens: outcome.context_tokens,
                tokens_per_sec: outcome.tokens_per_sec,
                is_error: outcome.is_error,
                preview,
                llm_message: llm_message.clone(),
            },
            message: llm_message,
            image: None,
        }
    }

    async fn execute_question_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(prompter) = &self.toolbox.prompter else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "unavailable",
                "Error: 'question' tool is not available in non-interactive mode.".into(),
            );
        };

        let parsed: QuestionArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!(
                        "Error: invalid JSON arguments for 'question' tool: {err}. Raw arguments: {}",
                        tc.function.arguments
                    ),
                );
            }
        };

        if let Err(err) = validate_question_args(&parsed) {
            return ToolStepOutcome::synthetic_error(
                tc,
                "invalid parameters",
                format!("Error: invalid 'question' tool parameters: {err}"),
            );
        }

        let response = prompter
            .ask(tc.id.clone(), parsed.questions, cancel)
            .await;

        match &response {
            QuestionResponse::Answered(answers) => {
                let _ = events
                    .send(AgentEvent::QuestionAnswered {
                        answers: answers.clone(),
                        dismissed: false,
                    })
                    .await;
                let formatted = format_answers_for_llm(&response);
                let llm_message = ChatMessage::tool_result(tc.id.clone(), formatted);
                ToolStepOutcome::Completed {
                    record: SessionRecord::ToolQuestionFinished {
                        call_id: tc.id.clone(),
                        answers: answers.clone(),
                        dismissed: false,
                        llm_message: llm_message.clone(),
                    },
                    message: llm_message,
                    image: None,
                }
            }
            QuestionResponse::Dismissed => {
                let _ = events
                    .send(AgentEvent::QuestionAnswered {
                        answers: Vec::new(),
                        dismissed: true,
                    })
                    .await;
                let formatted = format_answers_for_llm(&response);
                let llm_message = ChatMessage::tool_result(tc.id.clone(), formatted);
                ToolStepOutcome::Completed {
                    record: SessionRecord::ToolQuestionFinished {
                        call_id: tc.id.clone(),
                        answers: Vec::new(),
                        dismissed: true,
                        llm_message: llm_message.clone(),
                    },
                    message: llm_message,
                    image: None,
                }
            }
            QuestionResponse::Cancelled => ToolStepOutcome::Cancelled {
                partial_record: None,
            },
        }
    }

    async fn execute_save_lesson_tool(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(writer) = &self.lesson_writer else {
            return ToolStepOutcome::synthetic_error(
                tc,
                "unavailable",
                "Error: `save_lesson` is only available in `agent learn` mode.".into(),
            );
        };
        let parsed: SaveLessonArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!("Error parsing `save_lesson` arguments: {err}"),
                );
            }
        };

        let out = writer.save(parsed);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "save_lesson".to_string(),
                summary: out.summary.clone(),
                diff_preview: out.diff_preview.clone(),
                is_error: out.is_error,
            })
            .await;

        ToolStepOutcome::activity(
            tc.id.clone(),
            "save_lesson".to_string(),
            out.summary,
            out.diff_preview,
            out.is_error,
            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
            None,
        )
    }

    fn execute_status_update_tool(&self, tc: &ToolCall) -> ToolStepOutcome {
        if !self.options.non_interactive {
            return ToolStepOutcome::synthetic_error(
                tc,
                "unavailable",
                "Error: 'status_update' tool is only available in non-interactive mode.".into(),
            );
        }

        let parsed: StatusUpdateArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!(
                        "Error: invalid JSON arguments for 'status_update' tool: {err}. Expected {{\"status\": \"completed\"|\"blocked\"|\"failed\", \"message\": \"...\"}}."
                    ),
                );
            }
        };

        if let Err(err) = validate_status_update_args(&parsed) {
            return ToolStepOutcome::synthetic_error(
                tc,
                "invalid parameters",
                format!("Error: invalid 'status_update' tool parameters: {err}"),
            );
        }

        let llm_message = ChatMessage::tool_result(
            tc.id.clone(),
            format!(
                "Status update ({}) recorded. Turn complete.",
                parsed.status.as_str()
            ),
        );
        let update = StatusUpdate {
            id: tc.id.clone(),
            status: parsed.status,
            message: parsed.message.clone(),
        };
        ToolStepOutcome::StatusUpdate {
            record: SessionRecord::ToolStatusUpdateFinished {
                call_id: tc.id.clone(),
                status: parsed.status,
                message: parsed.message,
                llm_message: llm_message.clone(),
            },
            message: llm_message,
            update,
        }
    }

    async fn execute_skill_tool(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let parsed: SkillToolArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                return ToolStepOutcome::synthetic_error(
                    tc,
                    "invalid arguments",
                    format!(
                        "Error: invalid JSON arguments for 'skill' tool: {err}. Expected {{\"id\": \"<skill-id>\"}}."
                    ),
                );
            }
        };

        let Some(skill) = self.toolbox.skills.get(&parsed.id) else {
            let valid: Vec<&str> = self.toolbox.skills.iter().map(|s| s.id.as_str()).collect();
            return ToolStepOutcome::synthetic_error(
                tc,
                "unknown skill",
                format!(
                    "Error: unknown skill '{}'. Available skills: {}",
                    parsed.id,
                    if valid.is_empty() {
                        "(none)".to_string()
                    } else {
                        valid.join(", ")
                    }
                ),
            );
        };

        let _ = events
            .send(AgentEvent::SkillLoaded {
                id: skill.id.clone(),
                name: skill.name.clone(),
            })
            .await;

        let payload = format_skill_content(skill);
        let llm_message = ChatMessage::tool_result(tc.id.clone(), payload);
        ToolStepOutcome::Completed {
            record: SessionRecord::ToolSkillFinished {
                call_id: tc.id.clone(),
                id: skill.id.clone(),
                name: skill.name.clone(),
                llm_message: llm_message.clone(),
            },
            message: llm_message,
            image: None,
        }
    }

    async fn execute_bash_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let parsed: BashToolArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                let msg = format!(
                    "Error: invalid JSON arguments for 'bash' tool: {err}. Raw arguments: {}",
                    tc.function.arguments
                );
                let _ = events
                    .send(AgentEvent::ToolStarted {
                        call_id: tc.id.clone(),
                        command: "<invalid arguments>".to_string(),
                    })
                    .await;
                let _ = events
                    .send(AgentEvent::ToolFinished {
                        call_id: tc.id.clone(),
                        command: "<invalid arguments>".to_string(),
                        status: ToolRunStatus::ExitCode(1),
                        exit_code: Some(1),
                        duration: Duration::ZERO,
                        output_preview: msg.clone(),
                        truncated: false,
                    })
                    .await;
                let llm_message = ChatMessage::tool_result(tc.id.clone(), msg.clone());
                return ToolStepOutcome::Completed {
                    record: SessionRecord::ToolBashFinished {
                        call_id: tc.id.clone(),
                        command: "<invalid arguments>".to_string(),
                        status: ToolRunStatus::ExitCode(1),
                        exit_code: Some(1),
                        duration_ms: 0,
                        output_preview: msg,
                        truncated: false,
                        llm_message: llm_message.clone(),
                    },
                    message: llm_message,
                    image: None,
                };
            }
        };

        let _ = events
            .send(AgentEvent::ToolStarted {
                call_id: tc.id.clone(),
                command: parsed.command.clone(),
            })
            .await;

        match self.toolbox.bash.execute_bash(parsed.clone(), cancel).await {
            Ok(out) => {
                let was_cancelled = out.status == ToolRunStatus::Cancelled;
                let _ = events
                    .send(AgentEvent::ToolFinished {
                        call_id: tc.id.clone(),
                        command: out.command.clone(),
                        status: out.status.clone(),
                        exit_code: out.exit_code,
                        duration: out.duration,
                        output_preview: out.display_output.clone(),
                        truncated: out.truncated,
                    })
                    .await;
                if was_cancelled {
                    let llm_message =
                        ChatMessage::tool_result(tc.id.clone(), CANCELLED_TOOL_MESSAGE);
                    ToolStepOutcome::Cancelled {
                        partial_record: Some(SessionRecord::ToolBashFinished {
                            call_id: tc.id.clone(),
                            command: out.command,
                            status: out.status,
                            exit_code: out.exit_code,
                            duration_ms: out.duration.as_millis() as u64,
                            output_preview: out.display_output,
                            truncated: out.truncated,
                            llm_message,
                        }),
                    }
                } else {
                    let llm_message = ChatMessage::tool_result(tc.id.clone(), out.llm_output);
                    ToolStepOutcome::Completed {
                        record: SessionRecord::ToolBashFinished {
                            call_id: tc.id.clone(),
                            command: out.command,
                            status: out.status,
                            exit_code: out.exit_code,
                            duration_ms: out.duration.as_millis() as u64,
                            output_preview: out.display_output,
                            truncated: out.truncated,
                            llm_message: llm_message.clone(),
                        },
                        message: llm_message,
                        image: None,
                    }
                }
            }
            Err(err) => {
                let msg = format!("Error executing sandboxed bash tool: {err}");
                let _ = events
                    .send(AgentEvent::ToolFinished {
                        call_id: tc.id.clone(),
                        command: parsed.command.clone(),
                        status: ToolRunStatus::ExitCode(126),
                        exit_code: Some(126),
                        duration: Duration::ZERO,
                        output_preview: msg.clone(),
                        truncated: false,
                    })
                    .await;
                let llm_message = ChatMessage::tool_result(tc.id.clone(), msg.clone());
                ToolStepOutcome::Completed {
                    record: SessionRecord::ToolBashFinished {
                        call_id: tc.id.clone(),
                        command: parsed.command,
                        status: ToolRunStatus::ExitCode(126),
                        exit_code: Some(126),
                        duration_ms: 0,
                        output_preview: msg,
                        truncated: false,
                        llm_message: llm_message.clone(),
                    },
                    message: llm_message,
                    image: None,
                }
            }
        }
    }
}

enum ToolStepOutcome {
    Completed {
        message: ChatMessage,
        image: Option<Box<ImageAttachment>>,
        record: SessionRecord,
    },
    StatusUpdate {
        message: ChatMessage,
        record: SessionRecord,
        update: StatusUpdate,
    },
    Cancelled {
        partial_record: Option<SessionRecord>,
    },
}

impl ToolStepOutcome {
    fn activity(
        call_id: String,
        tool_name: String,
        summary: String,
        diff_preview: Option<String>,
        is_error: bool,
        message: ChatMessage,
        image: Option<Box<ImageAttachment>>,
    ) -> Self {
        Self::Completed {
            record: SessionRecord::ToolActivityFinished {
                call_id,
                tool_name,
                summary,
                diff_preview,
                is_error,
                llm_message: message.clone(),
            },
            message,
            image,
        }
    }

    fn synthetic_error(tc: &ToolCall, reason: &str, error_text: String) -> Self {
        let message = ChatMessage::tool_result(tc.id.clone(), error_text);
        Self::Completed {
            record: SessionRecord::ToolResultSynthetic {
                call_id: tc.id.clone(),
                tool_name: tc.function.name.clone(),
                reason: reason.to_string(),
                llm_message: message.clone(),
            },
            message,
            image: None,
        }
    }
}

pub(crate) const STEP_TPS_MIN_COMPLETION_TOKENS: u64 = 8;
pub(crate) const STEP_TPS_MIN_ELAPSED: Duration = Duration::from_millis(100);

pub(crate) fn compute_tokens_per_sec(
    completion_tokens: u64,
    stream_time: Duration,
) -> Option<f64> {
    if completion_tokens > 0 && stream_time.as_secs_f64() > 0.001 {
        Some(completion_tokens as f64 / stream_time.as_secs_f64())
    } else {
        None
    }
}

/// Compute per-step decode throughput, suppressing tiny/sub-100ms steps whose timer jitter
/// would otherwise produce noisy `tok/s` spikes in the live status bar.
pub(crate) fn compute_step_tokens_per_sec(
    completion_tokens: u64,
    step_elapsed: Duration,
) -> Option<f64> {
    if completion_tokens >= STEP_TPS_MIN_COMPLETION_TOKENS
        && step_elapsed >= STEP_TPS_MIN_ELAPSED
    {
        Some(completion_tokens as f64 / step_elapsed.as_secs_f64())
    } else {
        None
    }
}

async fn emit_usage(
    events: &mpsc::Sender<AgentEvent>,
    prompt_tokens: u64,
    completion_tokens: u64,
    elapsed: Duration,
    tokens_per_sec: Option<f64>,
) {
    let _ = events
        .send(AgentEvent::TurnUsage {
            prompt_tokens,
            completion_tokens,
            elapsed,
            tokens_per_sec,
        })
        .await;
}

/// Core Invariant #6 checker: every assistant message with `tool_calls` must be immediately
/// followed by matching `role: "tool"` messages for every `tool_call_id`.
pub fn is_history_structurally_valid(messages: &[ChatMessage]) -> bool {
    let mut i = 0;
    while i < messages.len() {
        let msg = &messages[i];
        if msg.role == Role::Assistant
            && let Some(calls) = &msg.tool_calls
            && !calls.is_empty()
        {
            if i + calls.len() >= messages.len() {
                return false;
            }
            for (offset, call) in calls.iter().enumerate() {
                let follow = &messages[i + 1 + offset];
                if follow.role != Role::Tool || follow.tool_call_id.as_deref() != Some(&call.id) {
                    return false;
                }
            }
            i += 1 + calls.len();
            continue;
        }
        if msg.role == Role::Tool {
            return false;
        }
        i += 1;
    }
    true
}

fn format_user_shell_context(
    command: &str,
    status: &ToolRunStatus,
    exit_code: Option<i32>,
    duration: Duration,
    output: &str,
) -> String {
    let status_desc = match status {
        ToolRunStatus::Success => "exit 0".to_string(),
        ToolRunStatus::ExitCode(c) => format!("exit {c}"),
        ToolRunStatus::TimedOut => "timed out".to_string(),
        ToolRunStatus::OutputLimitExceeded => "output limit exceeded".to_string(),
        ToolRunStatus::Cancelled => "cancelled by user".to_string(),
    };
    let exit_note = match exit_code {
        Some(c) if !matches!(status, ToolRunStatus::Success | ToolRunStatus::ExitCode(_)) => {
            format!(" (code {c})")
        }
        _ => String::new(),
    };
    let body = if output.trim().is_empty() {
        "(no output)".to_string()
    } else {
        output.to_string()
    };
    format!(
        "<user_shell_command>\n$ {command}\nstatus: {status_desc}{exit_note} ({:.2}s)\noutput:\n{body}\n</user_shell_command>",
        duration.as_secs_f64()
    )
}

fn build_tools_and_prompt(
    toolbox: &AgentToolbox,
    options: &AgentOptions,
    has_lesson_writer: bool,
) -> (Vec<ToolDefinition>, String) {
    let mut tool_defs = Vec::new();
    let mut effective_system_prompt = options.system_prompt.clone();

    if options.learn_mode {
        if has_lesson_writer {
            tool_defs.push(save_lesson_tool_definition());
        }
        if toolbox.prompter.is_some() {
            tool_defs.push(question_tool_definition());
        }
        if !toolbox.skills.is_empty() {
            tool_defs.push(toolbox.skills.skill_tool_definition());
            effective_system_prompt.push_str(&toolbox.skills.format_catalog_for_system_prompt());
        }
        return (tool_defs, effective_system_prompt);
    }

    if toolbox.fs_tools.is_some() {
        tool_defs.push(read_file_tool_definition());
        if options.vision_enabled {
            tool_defs.push(read_image_tool_definition());
        }
        tool_defs.push(edit_file_tool_definition());
        tool_defs.push(write_file_tool_definition());
        tool_defs.push(glob_tool_definition());
        tool_defs.push(grep_tool_definition());
    }
    tool_defs.push(bash_tool_definition(options.allow_network));
    if toolbox.webfetch.is_some() {
        tool_defs.push(webfetch_tool_definition_with_vision(options.vision_enabled));
    }
    if toolbox.fs_tools.is_some() && toolbox.ro_bash.is_some() {
        tool_defs.push(explore_tool_definition());
    }
    if toolbox.prompter.is_some() {
        tool_defs.push(question_tool_definition());
    }
    if options.non_interactive {
        tool_defs.push(status_update_tool_definition());
    }

    if options.non_interactive {
        let non_interactive_guidance = if toolbox.prompter.is_some() {
            "Non-interactive mode (broker attached):\n\
             - The end user CANNOT see your intermediate assistant prose, reasoning, or tool outputs—the ONLY content relayed to the user is what you pass to `question` and `status_update`.\n\
             - Make every `question` (using `context` for all relevant findings, code snippets, options, and trade-offs) and every `status_update` `message` completely self-contained and written in clear, plain English (keeping exact technical details explained in context, without internal shorthand); never refer to 'above', 'earlier output', or unshared prose.\n\
             - Never end a turn with plain text alone. Always conclude by calling `status_update` with `status` (`completed`, `blocked`, or `failed`) and a clear, plain-English, self-contained Markdown `message`.\n\
             - When you need user input or a decision mid-turn to continue working, call `question` (it suspends and relays through the broker). Reserve `status_update` with `status: \"blocked\"` for situations where you cannot proceed and must hand control back to the caller."
        } else {
            "Non-interactive mode (one-shot, no broker):\n\
             - The caller CANNOT see your intermediate assistant prose, reasoning, or tool outputs—only your final `status_update` `message` is emitted, so make it completely self-contained and written in clear, plain English (keeping exact technical details explained in context, without internal shorthand).\n\
             - Never end a turn with plain text alone. Always conclude by calling `status_update` with `status` (`completed`, `blocked`, or `failed`) and a clear, plain-English, self-contained Markdown `message`.\n\
             - No interactive user or broker is attached, so `question` is unavailable. Proceed with reasonable defaults when safe, or call `status_update` with `status: \"blocked\"` if critical input or host prerequisites are missing."
        };
        effective_system_prompt.push_str("\n\n");
        effective_system_prompt.push_str(non_interactive_guidance);
    }
    if options.vision_enabled && !effective_system_prompt.contains("read_image") {
        let web_note = if toolbox.webfetch.is_some() {
            " `webfetch` can also fetch remote PNG/JPEG/WebP/GIF image URLs for visual inspection."
        } else {
            ""
        };
        effective_system_prompt.push_str(&format!(
            "\n\nVision tools enabled: use `read_image` to inspect local PNG/JPEG/WebP/GIF images inside the workspace (or `/skills/<id>/...`).{web_note}"
        ));
    }
    if !toolbox.skills.is_empty() {
        tool_defs.push(toolbox.skills.skill_tool_definition());
        effective_system_prompt.push_str(&toolbox.skills.format_catalog_for_system_prompt());
    }
    (tool_defs, effective_system_prompt)
}

/// Build a compact conversation excerpt (up to ~2,400 chars) for out-of-band title generation,
/// focusing on user prompts and concise final assistant answers while skipping skill payloads and
/// raw tool dumps.
fn build_turn_title_context(messages: &[ChatMessage]) -> String {
    const MAX_TOTAL_CHARS: usize = 2400;
    const MAX_USER_CHARS: usize = 600;
    const MAX_ASSISTANT_CHARS: usize = 400;

    let mut sections: Vec<String> = Vec::new();
    let mut total_chars = 0usize;

    for msg in messages {
        match msg.role {
            Role::User => {
                let Some(raw) = msg.content_text() else {
                    continue;
                };
                // Skip synthetic image-only follow-ups.
                if msg.content.as_ref().is_some_and(|c| c.has_images()) {
                    continue;
                }
                let stripped = strip_skill_content_blocks(raw);
                let trimmed = stripped.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let snippet: String = trimmed.chars().take(MAX_USER_CHARS).collect();
                let entry = format!("User: {snippet}");
                if total_chars + entry.len() > MAX_TOTAL_CHARS && !sections.is_empty() {
                    break;
                }
                total_chars += entry.len();
                sections.push(entry);
            }
            Role::Assistant if msg.tool_calls.is_none() => {
                let Some(raw) = msg.content_text() else {
                    continue;
                };
                let trimmed = raw.trim();
                if trimmed.is_empty() {
                    continue;
                }
                let snippet: String = trimmed.chars().take(MAX_ASSISTANT_CHARS).collect();
                let entry = format!("Assistant: {snippet}");
                if total_chars + entry.len() > MAX_TOTAL_CHARS && !sections.is_empty() {
                    break;
                }
                total_chars += entry.len();
                sections.push(entry);
            }
            _ => {}
        }
    }

    sections.join("\n\n")
}

/// Sanitize raw LLM title output into a clean, single-line session title (`<= 72` chars),
/// stripping markdown formatting, quotes, common `Title:` prefixes, and control characters.
pub fn sanitize_generated_title(raw: &str) -> Option<String> {
    let first_line = raw
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())?;

    let mut s = first_line
        .chars()
        .filter(|c| !c.is_control())
        .collect::<String>();

    // Strip leading markdown heading markers / list bullets.
    let mut cur = s.trim();
    cur = cur.trim_start_matches('#').trim_start();
    if let Some(rest) = cur
        .strip_prefix("- ")
        .or_else(|| cur.strip_prefix("* "))
        .or_else(|| cur.strip_prefix("• "))
    {
        cur = rest.trim_start();
    }

    // Strip common prefixes case-insensitively (`Title:`, `Session title:`, `Goal:`).
    let lower = cur.to_ascii_lowercase();
    for prefix in ["session title:", "title:", "goal:", "topic:"] {
        if lower.starts_with(prefix) {
            cur = cur[prefix.len()..].trim_start();
            break;
        }
    }

    // Strip wrapping markdown emphasis / quotes / backticks and trailing punctuation repeatedly
    // so combinations like `"**Fix bug**."` or `` `Fix bug`! `` unwrap cleanly in any order.
    loop {
        let before = cur;
        cur = cur.trim().trim_end_matches(['.', ':', ';', '!']).trim();
        for (open, close) in [
            ("**", "**"),
            ("__", "__"),
            ("\"", "\""),
            ("'", "'"),
            ("`", "`"),
            ("*", "*"),
            ("_", "_"),
        ] {
            if let Some(inner) = cur.strip_prefix(open).and_then(|x| x.strip_suffix(close)) {
                cur = inner.trim();
            }
        }
        if cur == before {
            break;
        }
    }

    s = summarize_title(cur);
    if s.chars().count() < 2 {
        return None;
    }
    Some(s)
}

/// Execute an out-of-band, tool-free background LLM request to generate a concise session title.
///
/// Best-effort: returns `None` on cancellation, timeout, transport error, or unusable output,
/// and silently ignores `StreamDelta::Reasoning` tokens from thinking models.
pub async fn generate_session_title(
    llm: Arc<dyn LlmClient>,
    job: TitleGenerationJob,
    cancel: CancellationToken,
) -> Option<String> {
    let req = ChatRequest {
        model: job.model,
        messages: job.messages,
        tools: Vec::new(),
        temperature: Some(0.2),
        max_tokens: job.max_tokens,
    };

    let work = async {
        let mut stream = llm.chat_stream(req, cancel.clone()).await.ok()?;
        let mut content = String::new();
        while let Some(item) = stream.next().await {
            if cancel.is_cancelled() {
                return None;
            }
            match item {
                Ok(StreamDelta::Content(chunk)) => {
                    content.push_str(&chunk);
                    if content.len() >= 512 {
                        break;
                    }
                }
                Ok(StreamDelta::Reasoning(_))
                | Ok(StreamDelta::ToolCallDelta { .. })
                | Ok(StreamDelta::Usage(_))
                | Ok(StreamDelta::FinishReason(_)) => {}
                Err(_) => return None,
            }
        }
        sanitize_generated_title(&content)
    };

    tokio::select! {
        biased;
        _ = cancel.cancelled() => None,
        res = tokio::time::timeout(TITLE_GENERATION_TIMEOUT, work) => res.ok().flatten(),
    }
}

fn truncate_explore_preview(findings: &str, max_lines: usize, max_bytes: usize) -> String {
    let mut out = String::new();
    for (idx, line) in findings.lines().enumerate() {
        if idx >= max_lines {
            break;
        }
        let needed = line.len() + usize::from(idx > 0);
        if out.len() + needed > max_bytes {
            break;
        }
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::{DeltaStream, LlmError};
    use crate::sandbox::{SandboxError, ToolExecutionOutput};
    use async_trait::async_trait;
    use std::sync::Mutex;
    use tempfile::TempDir;

    struct ScriptedLlm {
        responses: Mutex<Vec<Vec<Result<StreamDelta, LlmError>>>>,
    }

    impl ScriptedLlm {
        fn new(responses: Vec<Vec<Result<StreamDelta, LlmError>>>) -> Self {
            Self {
                responses: Mutex::new(responses),
            }
        }
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn list_models(&self) -> Result<Vec<String>, LlmError> {
            Ok(vec!["test-model".to_string()])
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            _cancel: CancellationToken,
        ) -> Result<DeltaStream, LlmError> {
            let mut guard = self.responses.lock().unwrap();
            let batch = if guard.is_empty() {
                vec![]
            } else {
                guard.remove(0)
            };
            Ok(Box::pin(futures_util::stream::iter(batch)))
        }
    }

    struct MockExecutor {
        cancel_during_run: bool,
    }

    #[async_trait]
    impl ToolExecutor for MockExecutor {
        async fn execute_bash(
            &self,
            args: BashToolArgs,
            cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput, SandboxError> {
            if self.cancel_during_run {
                cancel.cancel();
                return Ok(ToolExecutionOutput {
                    command: args.command,
                    status: ToolRunStatus::Cancelled,
                    exit_code: None,
                    duration: Duration::from_millis(5),
                    llm_output: "cancelled".into(),
                    display_output: "cancelled".into(),
                    truncated: true,
                });
            }
            Ok(ToolExecutionOutput {
                command: args.command.clone(),
                status: ToolRunStatus::Success,
                exit_code: Some(0),
                duration: Duration::from_millis(10),
                llm_output: format!("Command: {}\nStatus: SUCCESS\nOutput:\nok", args.command),
                display_output: "ok".into(),
                truncated: false,
            })
        }
    }

    fn test_opts(max_turns: usize) -> AgentOptions {
        AgentOptions::basic(
            "test-model".into(),
            "sys".into(),
            None,
            None,
            Some(max_turns),
            false,
        )
    }

    #[tokio::test]
    async fn tool_loop_executes_bash_and_finishes_with_valid_history() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![
                Ok(StreamDelta::Reasoning("thinking...".into())),
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("call_1".into()),
                    name: Some("bash".into()),
                    arguments: Some(r#"{"command":"echo ok"}"#.into()),
                }),
                Ok(StreamDelta::FinishReason("tool_calls".into())),
            ],
            vec![
                Ok(StreamDelta::Content("Done!".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 100,
                    completion_tokens: 20,
                    total_tokens: 120,
                })),
            ],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let mut agent = Agent::new(llm, tools, test_opts(5));
        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("run echo".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        assert_eq!(agent.messages().len(), 5);

        let mut saw_tool_done = false;
        let mut saw_final_content = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentEvent::ToolFinished { .. } => saw_tool_done = true,
                AgentEvent::ContentDelta(c) => saw_final_content.push_str(&c),
                _ => {}
            }
        }
        assert!(saw_tool_done);
        assert_eq!(saw_final_content, "Done!");
    }

    #[tokio::test]
    async fn cancelling_mid_tool_preserves_structurally_valid_history() {
        let llm = Arc::new(ScriptedLlm::new(vec![vec![
            Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_abort".into()),
                name: Some("bash".into()),
                arguments: Some(r#"{"command":"sleep 60"}"#.into()),
            }),
            Ok(StreamDelta::FinishReason("tool_calls".into())),
        ]]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: true,
        });
        let mut agent = Agent::new(llm, tools, test_opts(5));
        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("sleep".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        // Unified cancellation commits [system, user, assistant(tool_call), tool(CANCELLED_TOOL_MESSAGE)]
        // so memory, TUI, and persisted JSONL stay 100% in sync.
        assert_eq!(agent.messages().len(), 4);
        assert_eq!(
            agent.messages()[3].content_text(),
            Some(CANCELLED_TOOL_MESSAGE)
        );
        let mut saw_cancelled = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::TurnCancelled) {
                saw_cancelled = true;
            }
        }
        assert!(saw_cancelled);
    }

    #[tokio::test]
    async fn malformed_tool_json_returns_error_tool_result_instead_of_crashing() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_bad".into()),
                name: Some("bash".into()),
                arguments: Some("{not-json".into()),
            })],
            vec![Ok(StreamDelta::Content("Recovered".into()))],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let mut agent = Agent::new(llm, tools, test_opts(5));
        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("test".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let tool_msg = &agent.messages()[3];
        assert_eq!(tool_msg.role, Role::Tool);
        assert!(
            tool_msg
                .content_text()
                .unwrap()
                .contains("invalid JSON arguments")
        );

        let mut saw_error_card = false;
        while let Ok(ev) = rx.try_recv() {
            if let AgentEvent::ToolFinished {
                status: ToolRunStatus::ExitCode(1),
                output_preview,
                ..
            } = ev
                && output_preview.contains("invalid JSON arguments")
            {
                saw_error_card = true;
            }
        }
        assert!(
            saw_error_card,
            "malformed bash JSON arguments must emit a visible error card to the TUI"
        );
    }

    #[tokio::test]
    async fn max_turns_guardrail_halts_infinite_tool_loops() {
        let make_tool_turn = |n: usize| {
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some(format!("call_loop_{n}")),
                name: Some("bash".into()),
                arguments: Some(format!(r#"{{"command":"echo step {n}"}}"#)),
            })]
        };
        let llm = Arc::new(ScriptedLlm::new(vec![
            make_tool_turn(1),
            make_tool_turn(2),
            make_tool_turn(3),
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let mut agent = Agent::new(llm, tools, test_opts(2));
        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("loop".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let mut saw_limit = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::MaxTurnsReached(2)) {
                saw_limit = true;
            }
        }
        assert!(saw_limit);
    }

    #[tokio::test]
    async fn unlimited_max_turns_runs_past_twenty_steps_without_halting() {
        let mut responses: Vec<Vec<Result<StreamDelta, LlmError>>> = (1..=25)
            .map(|n| {
                vec![Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some(format!("call_step_{n}")),
                    name: Some("bash".into()),
                    arguments: Some(format!(r#"{{"command":"echo step {n}"}}"#)),
                })]
            })
            .collect();
        responses.push(vec![Ok(StreamDelta::Content(
            "Completed all 25 steps.".into(),
        ))]);

        let llm = Arc::new(ScriptedLlm::new(responses));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let opts = AgentOptions::basic("test-model".into(), "sys".into(), None, None, None, false);
        let mut agent = Agent::new(llm, tools, opts);
        let (tx, mut rx) = mpsc::channel(256);
        agent
            .run_turn("run long task".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let mut tool_finished = 0usize;
        let mut saw_limit = false;
        let mut final_content = String::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentEvent::ToolFinished { .. } => tool_finished += 1,
                AgentEvent::MaxTurnsReached(_) => saw_limit = true,
                AgentEvent::ContentDelta(c) => final_content.push_str(&c),
                _ => {}
            }
        }
        assert_eq!(tool_finished, 25);
        assert!(!saw_limit);
        assert_eq!(final_content, "Completed all 25 steps.");
    }

    struct MockPrompter {
        response: QuestionResponse,
    }

    #[async_trait]
    impl QuestionPrompter for MockPrompter {
        async fn ask(
            &self,
            _call_id: String,
            _questions: Vec<crate::question::QuestionItem>,
            _cancel: CancellationToken,
        ) -> QuestionResponse {
            self.response.clone()
        }
    }

    #[tokio::test]
    async fn question_tool_returns_user_answers_and_maintains_valid_history() {
        let args = serde_json::json!({
            "questions": [{
                "header": "Database",
                "question": "Which database?",
                "options": [
                    {"label": "SQLite", "description": "Embedded file DB"},
                    {"label": "Postgres", "description": "Server DB"}
                ]
            }]
        })
        .to_string();

        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_q1".into()),
                name: Some("question".into()),
                arguments: Some(args),
            })],
            vec![Ok(StreamDelta::Content("Great, using SQLite.".into()))],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let prompter = Arc::new(MockPrompter {
            response: QuestionResponse::Answered(vec![QuestionAnswer {
                header: "Database".into(),
                context: None,
                question: "Which database?".into(),
                selected: vec!["SQLite".into()],
            }]),
        });

        let mut agent = Agent::with_question_prompter(llm, tools, prompter, test_opts(5));
        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("pick a db".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let tool_msg = &agent.messages()[3];
        assert_eq!(tool_msg.role, Role::Tool);
        assert!(tool_msg.content_text().unwrap().contains("SQLite"));

        let mut saw_answered = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::QuestionAnswered { dismissed: false, .. }) {
                saw_answered = true;
            }
        }
        assert!(saw_answered);
    }

    #[tokio::test]
    async fn skill_tool_loads_skill_content_and_emits_event() {
        let skill = crate::skills::Skill {
            id: "grill-me".into(),
            name: "Grill Me".into(),
            description: "Pressure test ideas".into(),
            body: "# Grill Me\nBe direct and sharp.".into(),
            host_dir: std::path::PathBuf::from("/tmp/grill-me"),
            files: vec!["references/checklist.md".into()],
        };
        let registry = Arc::new(SkillRegistry::from_skills(vec![skill]));

        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_sk1".into()),
                name: Some("skill".into()),
                arguments: Some(r#"{"id":"grill-me"}"#.into()),
            })],
            vec![Ok(StreamDelta::Content("Let's stress-test your idea.".into()))],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let prompter = Arc::new(MockPrompter {
            response: QuestionResponse::Dismissed,
        });

        let mut agent =
            Agent::with_interactive_skills(llm, tools, prompter, registry, test_opts(5));
        assert!(
            agent.messages()[0]
                .content_text()
                .unwrap()
                .contains("<id>grill-me</id>")
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("grill my idea".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let tool_msg = &agent.messages()[3];
        assert_eq!(tool_msg.role, Role::Tool);
        let body = tool_msg.content_text().unwrap();
        assert!(body.contains("<skill_content name=\"Grill Me\">"));
        assert!(body.contains("Base directory: /skills/grill-me"));

        let mut saw_skill_event = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::SkillLoaded { ref id, .. } if id == "grill-me") {
                saw_skill_event = true;
            }
        }
        assert!(saw_skill_event);
    }

    #[tokio::test]
    async fn auto_compaction_and_explore_subagent_work_end_to_end() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("lib.rs"), "pub fn answer() -> u32 { 42 }\n").unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        // Scripted sequence:
        // 1. Main calls explore
        // 2. Explore calls read_file("lib.rs")
        // 3. Explore calls report_findings("answer() returns 42")
        // 4. Main receives explore result, emits Usage exceeding compact threshold + calls read_file
        // 5. Auto-compaction tool-free summary call
        // 6. Main final answer after compaction
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_exp".into()),
                name: Some("explore".into()),
                arguments: Some(r#"{"mission":"find answer()"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("sub_1".into()),
                name: Some("read_file".into()),
                arguments: Some(r#"{"path":"lib.rs"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("sub_2".into()),
                name: Some("report_findings".into()),
                arguments: Some(r#"{"findings":"lib.rs defines answer() -> 42"}"#.into()),
            })],
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("call_r".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"lib.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 900,
                    completion_tokens: 20,
                    total_tokens: 920,
                })),
            ],
            vec![Ok(StreamDelta::Content(
                "Summary: found answer() -> 42 in lib.rs.".into(),
            ))],
            vec![Ok(StreamDelta::Content(
                "Verified: `answer()` returns 42.".into(),
            ))],
        ]));

        let bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let ro_bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });

        let mut opts = test_opts(8);
        opts.max_context_tokens = Some(1000);
        opts.compact_threshold_ratio = 0.75;

        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash,
                ro_bash: Some(ro_bash),
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("check answer".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let mut saw_explore = false;
        let mut saw_compact = false;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentEvent::ExploreFinished { .. } => saw_explore = true,
                AgentEvent::ContextCompacted { automatic: true, .. } => saw_compact = true,
                _ => {}
            }
        }
        assert!(saw_explore, "expected explore subagent to finish");
        assert!(saw_compact, "expected auto-compaction to trigger");
    }

    struct RecordingLlm {
        requests: Mutex<Vec<ChatRequest>>,
        responses: Mutex<Vec<Vec<Result<StreamDelta, LlmError>>>>,
    }

    impl RecordingLlm {
        fn new(responses: Vec<Vec<Result<StreamDelta, LlmError>>>) -> Self {
            Self {
                requests: Mutex::new(Vec::new()),
                responses: Mutex::new(responses),
            }
        }
    }

    #[async_trait]
    impl LlmClient for RecordingLlm {
        async fn list_models(&self) -> Result<Vec<String>, LlmError> {
            Ok(vec!["vision-model".into()])
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            _cancel: CancellationToken,
        ) -> Result<DeltaStream, LlmError> {
            self.requests.lock().unwrap().push(request);
            let mut guard = self.responses.lock().unwrap();
            let batch = if guard.is_empty() {
                vec![]
            } else {
                guard.remove(0)
            };
            Ok(Box::pin(futures_util::stream::iter(batch)))
        }
    }

    struct MockImageWebFetcher {
        attachment: ImageAttachment,
    }

    #[async_trait]
    impl WebFetcher for MockImageWebFetcher {
        async fn fetch(
            &self,
            _args: WebFetchArgs,
            _cancel: CancellationToken,
        ) -> crate::webfetch::WebFetchOutput {
            crate::webfetch::WebFetchOutput {
                llm_output: "Fetched remote image.".into(),
                summary: "webfetch example.com (PNG 100x50)".into(),
                attachment: Some(self.attachment.clone()),
                is_error: false,
            }
        }
    }

    fn make_test_png(width: u32, height: u32) -> Vec<u8> {
        let mut png = Vec::new();
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&width.to_be_bytes());
        png.extend_from_slice(&height.to_be_bytes());
        png.extend_from_slice(&[8, 6, 0, 0, 0, 0, 0, 0, 0]);
        png
    }

    #[tokio::test]
    async fn vision_tools_inject_user_image_followup_enforce_rolling_cap_and_strip_on_compact() {
        let ws = TempDir::new().unwrap();
        let png = make_test_png(400, 300);
        std::fs::write(ws.path().join("a.png"), &png).unwrap();
        std::fs::write(ws.path().join("b.png"), &png).unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let remote_att = crate::images::encode_image_attachment(
            "https://example.com/c.png",
            &png,
            ImageLimits::default(),
            None,
        )
        .unwrap();
        let webfetch: Arc<dyn WebFetcher> = Arc::new(MockImageWebFetcher {
            attachment: remote_att,
        });

        // Turn 1: batched read_image(a.png) + webfetch(c.png) -> 2 images attached after BOTH tool msgs
        // Turn 2: read_image(b.png) -> total 3 images, rolling cap=2 prunes oldest (a.png)
        // Turn 3: final answer
        // Then manual /compact -> strips all remaining images in compaction request
        let llm = Arc::new(RecordingLlm::new(vec![
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    name: Some("read_image".into()),
                    arguments: Some(r#"{"path":"a.png"}"#.into()),
                }),
                Ok(StreamDelta::ToolCallDelta {
                    index: 1,
                    id: Some("c2".into()),
                    name: Some("webfetch".into()),
                    arguments: Some(r#"{"url":"https://example.com/c.png"}"#.into()),
                }),
            ],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("c3".into()),
                name: Some("read_image".into()),
                arguments: Some(r#"{"path":"b.png"}"#.into()),
            })],
            vec![Ok(StreamDelta::Content("All images inspected.".into()))],
            vec![Ok(StreamDelta::Content("Compacted image summary.".into()))],
        ]));

        let mut opts = test_opts(6);
        opts.vision_enabled = true;
        opts.max_images_in_context = 2;

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: Some(Arc::new(MockExecutor {
                    cancel_during_run: false,
                })),
                fs_tools: Some(fs_tools),
                webfetch: Some(webfetch),
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, _rx) = mpsc::channel(64);
        agent
            .run_turn("inspect images".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));

        // Trigger /compact and verify compaction request had zero ImageUrl parts
        agent.compact_now(CancellationToken::new(), &tx).await;
        assert!(is_history_structurally_valid(agent.messages()));

        let reqs = llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 4);

        // Request 0 advertised read_image
        assert!(
            reqs[0]
                .tools
                .iter()
                .any(|t| t.function.name == "read_image")
        );

        // Request 1 must have [sys, user, assistant(c1,c2), tool(c1), tool(c2), user(images a.png + c.png)]
        let r1 = &reqs[1].messages;
        assert_eq!(r1[3].role, Role::Tool);
        assert_eq!(r1[4].role, Role::Tool);
        assert_eq!(r1[5].role, Role::User);
        assert!(r1[5].content.as_ref().unwrap().has_images());

        // Request 2 has rolling cap = 2: total ImageUrl parts sent must be <= 2
        let img_count_r2: usize = reqs[2]
            .messages
            .iter()
            .filter_map(|m| match &m.content {
                Some(crate::llm::MessageContent::Parts(parts)) => Some(
                    parts
                        .iter()
                        .filter(|p| matches!(p, crate::llm::ContentPart::ImageUrl { .. }))
                        .count(),
                ),
                _ => None,
            })
            .sum();
        assert_eq!(img_count_r2, 2);

        // Request 3 (compaction) must have zero images and zero tools
        assert!(reqs[3].tools.is_empty());
        for m in &reqs[3].messages {
            if let Some(c) = &m.content {
                assert!(!c.has_images(), "compaction request must strip all images");
            }
        }
    }

    #[tokio::test]
    async fn vision_disabled_omits_read_image_tool_and_rejects_calls() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("a.png"), make_test_png(100, 100)).unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(RecordingLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("c1".into()),
                name: Some("read_image".into()),
                arguments: Some(r#"{"path":"a.png"}"#.into()),
            })],
            vec![Ok(StreamDelta::Content("Okay, no vision.".into()))],
        ]));

        let mut opts = test_opts(4);
        opts.vision_enabled = false;

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, _rx) = mpsc::channel(64);
        agent
            .run_turn("read a.png".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let reqs = llm.requests.lock().unwrap();
        assert!(
            !reqs[0]
                .tools
                .iter()
                .any(|t| t.function.name == "read_image")
        );
        // No synthetic user image message was added
        for m in agent.messages() {
            if let Some(c) = &m.content {
                assert!(!c.has_images());
            }
        }
        assert!(
            agent.messages()[3]
                .content_text()
                .unwrap()
                .contains("vision is disabled")
        );
    }

    #[tokio::test]
    async fn explore_subagent_uses_read_image_when_vision_enabled() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("diagram.png"), make_test_png(640, 480)).unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(RecordingLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("exp_1".into()),
                name: Some("explore".into()),
                arguments: Some(r#"{"mission":"inspect diagram.png"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("sub_img".into()),
                name: Some("read_image".into()),
                arguments: Some(r#"{"path":"diagram.png"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("sub_rep".into()),
                name: Some("report_findings".into()),
                arguments: Some(r#"{"findings":"diagram.png is a 640x480 PNG."}"#.into()),
            })],
            vec![Ok(StreamDelta::Content("Diagram checked.".into()))],
        ]));

        let mut opts = test_opts(4);
        opts.vision_enabled = true;

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: Some(Arc::new(MockExecutor {
                    cancel_during_run: false,
                })),
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, _rx) = mpsc::channel(64);
        agent
            .run_turn("check diagram".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let reqs = llm.requests.lock().unwrap();
        // reqs[1] is explore's first call (must advertise read_image)
        assert!(
            reqs[1]
                .tools
                .iter()
                .any(|t| t.function.name == "read_image")
        );
        // reqs[2] is explore's follow-up call (must carry the synthetic user image message)
        assert!(
            reqs[2]
                .messages
                .iter()
                .any(|m| m.role == Role::User && m.content.as_ref().is_some_and(crate::llm::MessageContent::has_images))
        );
    }

    #[tokio::test]
    async fn mid_batch_cancellation_commits_completed_tools_and_matches_persisted_jsonl() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("hello.txt"), "old value\n").unwrap();

        let store: Arc<dyn SessionStore> = Arc::new(crate::session::JsonlSessionStore::with_root(
            dir.path().join("sessions"),
            50,
            Some(30),
        ));
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.clone(),
            Arc::new(SkillRegistry::empty()),
        ));
        // Batch: tool 0 edits hello.txt (succeeds), tool 1 runs bash (cancelled).
        let llm = Arc::new(RecordingLlm::new(vec![
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c_edit".into()),
                    name: Some("edit_file".into()),
                    arguments: Some(
                        r#"{"path":"hello.txt","old_string":"old value","new_string":"new value"}"#
                            .into(),
                    ),
                }),
                Ok(StreamDelta::ToolCallDelta {
                    index: 1,
                    id: Some("c_bash".into()),
                    name: Some("bash".into()),
                    arguments: Some(r#"{"command":"sleep 60"}"#.into()),
                }),
            ],
            vec![Ok(StreamDelta::Content("Resumed and finished cleanly.".into()))],
        ]));

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: true,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools.clone()),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(5),
        );
        let writer = store.create_session(&ws, "test-model").unwrap();
        let session_id = writer.session_id().unwrap().to_string();
        agent.attach_session(Arc::clone(&store), ws.clone(), writer);

        let (tx, _rx) = mpsc::channel(64);
        agent
            .run_turn("update hello.txt and run tests".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        assert_eq!(agent.messages().len(), 5);
        assert!(agent.messages()[3].content_text().unwrap().contains("hello.txt"));
        assert_eq!(agent.messages()[4].content_text(), Some(CANCELLED_TOOL_MESSAGE));
        assert!(agent.can_continue());
        let in_memory_messages = agent.messages().to_vec();
        drop(agent);

        // Reload from disk and verify memory == persisted JSONL, then continue via /continue!
        let (loaded, resumed_writer) = store
            .open_session(&ws, &session_id, "sys", false)
            .unwrap();
        assert_eq!(loaded.messages, in_memory_messages);
        assert!(loaded.can_continue);

        let mut resumed_agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(5),
        );
        resumed_agent.restore_session(&loaded, Arc::clone(&store), ws.clone(), resumed_writer);
        resumed_agent
            .continue_turn(CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(resumed_agent.messages()));
        assert_eq!(
            resumed_agent.messages().last().unwrap().content_text(),
            Some("Resumed and finished cleanly.")
        );
        // Verify /continue did NOT inject a duplicate User message after Role::Tool!
        let reqs = llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 2);
        assert_eq!(reqs[1].messages.last().unwrap().role, Role::Tool);
    }

    #[tokio::test]
    async fn switch_model_rebuilds_tools_updates_webfetch_and_strips_images_on_vision_downgrade() {
        use std::sync::atomic::{AtomicBool, Ordering};

        struct SpyWebFetcher {
            vision: AtomicBool,
        }

        #[async_trait]
        impl WebFetcher for SpyWebFetcher {
            fn set_vision_enabled(&self, enabled: bool) {
                self.vision.store(enabled, Ordering::SeqCst);
            }
            async fn fetch(
                &self,
                _args: WebFetchArgs,
                _cancel: CancellationToken,
            ) -> crate::webfetch::WebFetchOutput {
                crate::webfetch::WebFetchOutput {
                    llm_output: "ok".into(),
                    summary: "ok".into(),
                    attachment: None,
                    is_error: false,
                }
            }
        }

        let ws = TempDir::new().unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));
        let webfetch = Arc::new(SpyWebFetcher {
            vision: AtomicBool::new(true),
        });
        let llm = Arc::new(RecordingLlm::new(vec![]));

        let mut opts = test_opts(4);
        opts.model = "vl-model".into();
        opts.vision_enabled = true;
        opts.max_context_tokens = Some(131_072);

        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: Some(Arc::clone(&webfetch) as Arc<dyn WebFetcher>),
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );
        assert!(agent.tool_definitions().iter().any(|t| t.function.name == "read_image"));

        // Seed an in-memory multimodal image message.
        agent.messages.push(ChatMessage::user_parts(vec![
            crate::llm::ContentPart::Text {
                text: "[Tool image attachment: ui.png]".into(),
            },
            crate::llm::ContentPart::ImageUrl {
                image_url: crate::llm::ImageUrl {
                    url: "data:image/png;base64,AAAA".into(),
                    detail: None,
                },
            },
        ]));

        let (tx, mut rx) = mpsc::channel(16);
        agent
            .switch_model(
                ModelInfo {
                    id: "text-only-model".into(),
                    max_model_len: Some(32_768),
                    supports_vision: Some(false),
                },
                false,
                false,
                &tx,
            )
            .await;

        assert_eq!(agent.model(), "text-only-model");
        assert!(!agent.vision_enabled());
        assert_eq!(agent.max_context_tokens(), Some(32_768));
        assert!(!webfetch.vision.load(Ordering::SeqCst));
        assert!(
            !agent
                .tool_definitions()
                .iter()
                .any(|t| t.function.name == "read_image")
        );
        // Existing image payload must be stripped cleanly.
        assert!(
            !agent
                .messages()
                .iter()
                .any(|m| m.content.as_ref().is_some_and(crate::llm::MessageContent::has_images))
        );

        let ev = rx.recv().await.unwrap();
        match ev {
            AgentEvent::ModelSwitched {
                model,
                max_context_tokens,
                vision_enabled,
                stripped_images,
                initial,
            } => {
                assert_eq!(model, "text-only-model");
                assert_eq!(max_context_tokens, Some(32_768));
                assert!(!vision_enabled);
                assert_eq!(stripped_images, 1);
                assert!(!initial);
            }
            other => panic!("expected ModelSwitched, got {other:?}"),
        }

        // Pinned overrides must be preserved when switching models.
        agent.set_capability_overrides(Some(true), Some(64_000));
        agent
            .switch_model(
                ModelInfo {
                    id: "another-model".into(),
                    max_model_len: Some(8_192),
                    supports_vision: Some(false),
                },
                false,
                false,
                &tx,
            )
            .await;
        assert!(agent.vision_enabled());
        assert_eq!(agent.max_context_tokens(), Some(64_000));
        assert!(webfetch.vision.load(Ordering::SeqCst));
        assert!(agent.tool_definitions().iter().any(|t| t.function.name == "read_image"));
    }

    #[tokio::test]
    async fn user_shell_command_executes_persists_and_coalesces_into_next_prompt() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("repo");
        std::fs::create_dir_all(&ws).unwrap();

        let store: Arc<dyn SessionStore> = Arc::new(crate::session::JsonlSessionStore::with_root(
            dir.path().join("sessions"),
            50,
            Some(30),
        ));
        let writer = store.create_session(&ws, "test-model").unwrap();
        let sid = writer.session_id().unwrap().to_string();

        let llm = Arc::new(RecordingLlm::new(vec![vec![Ok(StreamDelta::Content(
            "Fixed the test failure.".into(),
        ))]]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });

        let mut agent = Agent::new(Arc::clone(&llm) as Arc<dyn LlmClient>, tools.clone(), test_opts(4));
        agent.attach_session(Arc::clone(&store), ws.clone(), writer);

        let (tx, mut rx) = mpsc::channel(32);
        agent
            .run_shell_command("git status".into(), CancellationToken::new(), &tx)
            .await;
        agent
            .run_shell_command("cargo test".into(), CancellationToken::new(), &tx)
            .await;

        // Running `!` commands must NOT invoke the LLM or leave an orphan Role::User for /continue.
        assert!(llm.requests.lock().unwrap().is_empty());
        assert!(!agent.can_continue());
        assert!(is_history_structurally_valid(agent.messages()));

        let mut finished_count = 0usize;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::ShellCommandFinished) {
                finished_count += 1;
            }
        }
        assert_eq!(finished_count, 2);

        // Drop first agent to release flock and reload persisted session before sending a prompt.
        drop(agent);
        let (loaded, writer2) = store
            .open_session(&ws, &sid, "sys", false)
            .expect("session with ! commands should be persisted and resumable");
        assert_eq!(loaded.transcript.len(), 2);
        assert_eq!(loaded.pending_shell_context.len(), 2);
        assert!(loaded.pending_shell_context[0].contains("git status"));
        assert!(loaded.pending_shell_context[1].contains("cargo test"));
        assert!(!loaded.can_continue);

        // Restore into a new agent and submit a normal user prompt: both shell commands coalesce
        // into that single Role::User message (strict user/assistant alternation).
        let mut agent2 = Agent::new(Arc::clone(&llm) as Arc<dyn LlmClient>, tools, test_opts(4));
        agent2.restore_session(&loaded, Arc::clone(&store), ws.clone(), writer2);
        let (tx2, _rx2) = mpsc::channel(32);
        agent2
            .run_turn("fix the failure".into(), CancellationToken::new(), &tx2)
            .await;

        assert!(is_history_structurally_valid(agent2.messages()));
        let reqs = llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 1);
        assert_eq!(reqs[0].messages.len(), 2); // [system, single user message]
        let user_text = reqs[0].messages[1].content_text().unwrap();
        assert!(user_text.contains("<user_shell_command>"));
        assert!(user_text.contains("$ git status"));
        assert!(user_text.contains("$ cargo test"));
        assert!(user_text.ends_with("fix the failure"));

        // Reloading again after the user prompt must NOT re-queue already-sent shell context.
        drop(agent2);
        let (loaded2, _writer3) = store.open_session(&ws, &sid, "sys", false).unwrap();
        assert!(loaded2.pending_shell_context.is_empty());
    }

    #[test]
    fn step_tokens_per_sec_guard_suppresses_tiny_or_sub_100ms_steps() {
        assert_eq!(compute_step_tokens_per_sec(0, Duration::from_millis(500)), None);
        assert_eq!(compute_step_tokens_per_sec(7, Duration::from_millis(500)), None);
        assert_eq!(compute_step_tokens_per_sec(20, Duration::from_millis(99)), None);
        let tps = compute_step_tokens_per_sec(20, Duration::from_millis(500)).unwrap();
        assert!((tps - 40.0).abs() < 1e-6);
    }

    #[tokio::test]
    async fn multi_step_turn_emits_live_step_usage_persists_before_cancel_and_avoids_double_counting() {
        let dir = TempDir::new().unwrap();
        let ws = dir.path().join("ws");
        std::fs::create_dir_all(&ws).unwrap();
        std::fs::write(ws.join("a.txt"), "hello\n").unwrap();
        let store: Arc<dyn SessionStore> = Arc::new(crate::session::JsonlSessionStore::with_root(
            dir.path().join("sessions"),
            50,
            Some(30),
        ));
        let writer = store.create_session(&ws, "test-model").unwrap();
        let sid = writer.session_id().unwrap().to_string();

        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.clone(),
            Arc::new(SkillRegistry::empty()),
        ));

        // Turn 1: 2 steps (read_file then final answer). Verify StepUsage arrives before
        // ToolActivity and TurnUsage uses latest step's completion_tokens (not summed!).
        // Turn 2: 1 tool step succeeds (growing context to 22_000 + 80), then step 2 errors.
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"a.txt"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 10_000,
                    completion_tokens: 300,
                    total_tokens: 10_300,
                })),
            ],
            vec![
                Ok(StreamDelta::Content("Read a.txt.".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 12_000,
                    completion_tokens: 50,
                    total_tokens: 12_050,
                })),
            ],
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c2".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"a.txt"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 22_000,
                    completion_tokens: 80,
                    total_tokens: 22_080,
                })),
            ],
            vec![Err(LlmError::Decode("simulated mid-turn error".into()))],
        ]));

        let bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash,
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(6),
        );
        agent.attach_session(Arc::clone(&store), ws.clone(), writer);

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("turn one".into(), CancellationToken::new(), &tx)
            .await;

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        let step1_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    AgentEvent::StepUsage {
                        prompt_tokens: 10_000,
                        completion_tokens: 300,
                        ..
                    }
                )
            })
            .expect("expected StepUsage for step 1");
        let tool1_idx = events
            .iter()
            .position(|e| matches!(e, AgentEvent::ToolActivity { .. }))
            .expect("expected ToolActivity after step 1");
        assert!(
            step1_idx < tool1_idx,
            "StepUsage must fire before tool execution"
        );
        let turn_usage = events
            .iter()
            .find_map(|e| match e {
                AgentEvent::TurnUsage {
                    prompt_tokens,
                    completion_tokens,
                    ..
                } => Some((*prompt_tokens, *completion_tokens)),
                _ => None,
            })
            .expect("expected TurnUsage");
        // Latest step's completion tokens (50), NOT summed (300 + 50 = 350).
        assert_eq!(turn_usage, (12_000, 50));

        // Turn 2: step 1 succeeds, step 2 errors.
        agent
            .run_turn("turn two".into(), CancellationToken::new(), &tx)
            .await;

        drop(agent);
        let (loaded, _w2) = store.open_session(&ws, &sid, "sys", false).unwrap();
        // Reloaded context must reflect turn 2's completed step 1 (22_000 + 80), not stale turn 1.
        assert_eq!(loaded.last_prompt_tokens, 22_000);
        let saved = loaded.last_usage.expect("expected saved step usage");
        assert_eq!(saved.prompt_tokens, 22_000);
        assert_eq!(saved.completion_tokens, 80);
        // Earlier assistant message footer from turn 1 must remain intact.
        let turn1_footer = loaded.transcript.iter().find_map(|b| match b {
            crate::session::TranscriptSnapshot::AssistantMarkdown { footer, .. } => footer.clone(),
            _ => None,
        });
        assert!(turn1_footer.is_some());
    }

    #[tokio::test]
    async fn explore_subagent_emits_own_usage_without_polluting_main_step_usage() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("lib.rs"), "pub fn ok() {}\n").unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(ScriptedLlm::new(vec![
            // Main step 1: invoke explore
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("call_exp".into()),
                    name: Some("explore".into()),
                    arguments: Some(r#"{"mission":"check lib.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 40_000,
                    completion_tokens: 40,
                    total_tokens: 40_040,
                })),
            ],
            // Subagent step 1: read_file
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("sub_1".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"lib.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 1_500,
                    completion_tokens: 30,
                    total_tokens: 1_530,
                })),
            ],
            // Subagent step 2: report_findings
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("sub_2".into()),
                    name: Some("report_findings".into()),
                    arguments: Some(r#"{"findings":"lib.rs defines ok()"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 2_200,
                    completion_tokens: 60,
                    total_tokens: 2_260,
                })),
            ],
            // Main step 2: final answer
            vec![
                Ok(StreamDelta::Content("All good.".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 42_000,
                    completion_tokens: 20,
                    total_tokens: 42_020,
                })),
            ],
        ]));

        let bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let ro_bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash,
                ro_bash: Some(ro_bash),
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(6),
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("check lib".into(), CancellationToken::new(), &tx)
            .await;

        let mut main_prompts = Vec::new();
        let mut explore_ctxs = Vec::new();
        let mut explore_finished_ctx = None;
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentEvent::StepUsage { prompt_tokens, .. } => main_prompts.push(prompt_tokens),
                AgentEvent::ExploreUsage { context_tokens, .. } => explore_ctxs.push(context_tokens),
                AgentEvent::ExploreFinished { context_tokens, .. } => {
                    explore_finished_ctx = context_tokens;
                }
                _ => {}
            }
        }
        assert_eq!(main_prompts, vec![40_000, 42_000]);
        assert_eq!(explore_ctxs, vec![Some(1_530), Some(2_260)]);
        assert_eq!(explore_finished_ctx, Some(2_260));
    }

    #[tokio::test]
    async fn compaction_uses_configured_sampling_handles_reasoning_and_emits_started_event() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("a.rs"), "pub fn a() {}\n").unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(RecordingLlm::new(vec![
            // Step 1: read_file with usage above threshold (900 >= 750)
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"a.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 900,
                    completion_tokens: 40,
                    total_tokens: 940,
                })),
            ],
            // Step 2 (auto-compaction): reasoning followed by summary content
            vec![
                Ok(StreamDelta::Reasoning(
                    "Synthesizing the conversation history carefully...".into(),
                )),
                Ok(StreamDelta::Content(
                    "Summary: read a.rs defining pub fn a().".into(),
                )),
                Ok(StreamDelta::FinishReason("stop".into())),
            ],
            // Step 3: final answer after compaction
            vec![Ok(StreamDelta::Content("Done inspecting a.rs.".into()))],
        ]));

        let mut opts = test_opts(6);
        opts.temperature = Some(0.6);
        opts.max_tokens = None;
        opts.max_context_tokens = Some(1000);
        opts.compact_threshold_ratio = 0.75;

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("check a.rs".into(), CancellationToken::new(), &tx)
            .await;

        let reqs = llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 3);
        let compact_req = &reqs[1];
        assert!(compact_req.tools.is_empty());
        assert_eq!(compact_req.temperature, Some(0.6));
        assert_eq!(compact_req.max_tokens, None);
        for pair in compact_req.messages.windows(2) {
            assert!(
                !(pair[0].role == Role::User && pair[1].role == Role::User),
                "compaction request must not contain consecutive User messages"
            );
        }

        let mut events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            events.push(ev);
        }
        let started_idx = events
            .iter()
            .position(|e| matches!(e, AgentEvent::CompactionStarted { automatic: true }))
            .expect("expected CompactionStarted { automatic: true }");
        let compacted_idx = events
            .iter()
            .position(|e| {
                matches!(
                    e,
                    AgentEvent::ContextCompacted {
                        automatic: true,
                        message,
                        ..
                    } if message.contains("## Session Summary")
                )
            })
            .expect("expected ContextCompacted { automatic: true } with compacted handoff message");
        assert!(
            started_idx < compacted_idx,
            "CompactionStarted must precede ContextCompacted"
        );
    }

    #[tokio::test]
    async fn auto_compaction_empty_summary_reports_diagnostics_and_skips_rest_of_turn() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("a.rs"), "pub fn a() {}\n").unwrap();
        std::fs::write(ws.path().join("b.rs"), "pub fn b() {}\n").unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(RecordingLlm::new(vec![
            // Turn 1, Step 1: read a.rs + high prompt usage (850 >= 750)
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"a.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 850,
                    completion_tokens: 30,
                    total_tokens: 880,
                })),
            ],
            // Turn 1, Auto-compaction attempt: reasoning only + length truncation (empty content!)
            vec![
                Ok(StreamDelta::Reasoning(
                    "Long chain of thought that exhausts max_tokens...".into(),
                )),
                Ok(StreamDelta::FinishReason("length".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 880,
                    completion_tokens: 2048,
                    total_tokens: 2928,
                })),
            ],
            // Turn 1, Step 2: continues with existing context, reads b.rs, usage still high (920)
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c2".into()),
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"b.rs"}"#.into()),
                }),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 920,
                    completion_tokens: 25,
                    total_tokens: 945,
                })),
            ],
            // Turn 1, Step 3: NO second compaction retry in same turn; finishes cleanly
            vec![
                Ok(StreamDelta::Content("Read both files.".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 960,
                    completion_tokens: 15,
                    total_tokens: 975,
                })),
            ],
            // Turn 2, Step 0: new user prompt re-enables auto-compaction and succeeds!
            vec![
                Ok(StreamDelta::Content(
                    "Compacted summary of a.rs and b.rs.".into(),
                )),
                Ok(StreamDelta::FinishReason("stop".into())),
            ],
            // Turn 2, Step 1: answers after compaction
            vec![Ok(StreamDelta::Content("All caught up.".into()))],
        ]));

        let mut opts = test_opts(6);
        opts.max_context_tokens = Some(1000);
        opts.compact_threshold_ratio = 0.75;

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("read both files".into(), CancellationToken::new(), &tx)
            .await;

        let mut turn1_compact_starts = 0usize;
        let mut warnings = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            match ev {
                AgentEvent::CompactionStarted { automatic: true } => turn1_compact_starts += 1,
                AgentEvent::LoopGuardWarning(w) => warnings.push(w),
                _ => {}
            }
        }
        assert_eq!(
            turn1_compact_starts, 1,
            "failed auto-compaction must not retry on subsequent steps of the same turn"
        );
        assert_eq!(warnings.len(), 1);
        assert!(
            warnings[0].contains("hit max_tokens limit during reasoning"),
            "warning: {}",
            warnings[0]
        );
        assert!(
            warnings[0].contains("finish_reason=length"),
            "warning: {}",
            warnings[0]
        );
        assert!(
            !warnings[0].contains("failed to decode LLM response JSON"),
            "must not report misleading JSON decode prefix: {}",
            warnings[0]
        );

        // Turn 2: cooldown resets on next user prompt; compaction now succeeds and avoids consecutive User msgs.
        agent
            .run_turn("next question".into(), CancellationToken::new(), &tx)
            .await;

        let mut turn2_compacted = false;
        while let Ok(ev) = rx.try_recv() {
            if matches!(ev, AgentEvent::ContextCompacted { automatic: true, .. }) {
                turn2_compacted = true;
            }
        }
        assert!(
            turn2_compacted,
            "auto-compaction should re-enable on the next user turn"
        );
        let reqs = llm.requests.lock().unwrap();
        assert_eq!(reqs.len(), 6);
        let turn2_compact_req = &reqs[4];
        for pair in turn2_compact_req.messages.windows(2) {
            assert!(
                !(pair[0].role == Role::User && pair[1].role == Role::User),
                "step-0 auto-compaction must merge into trailing User message"
            );
        }
    }

    #[tokio::test]
    async fn tool_call_after_reasoning_emits_preparing_tool_events_without_spam() {
        let ws = TempDir::new().unwrap();
        std::fs::write(ws.path().join("a.rs"), "pub fn hello() {}\n").unwrap();
        let fs_tools = Arc::new(WorkspaceFsTools::new(
            ws.path().to_path_buf(),
            Arc::new(SkillRegistry::empty()),
        ));

        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![
                Ok(StreamDelta::Reasoning("Need to inspect a.rs first.".into())),
                // First tool call: id arrives before name, then name, then argument chunks
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("c1".into()),
                    name: None,
                    arguments: None,
                }),
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: None,
                    name: Some("read_file".into()),
                    arguments: Some(r#"{"path":"#.into()),
                }),
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: None,
                    name: None,
                    arguments: Some(r#""a.rs"}"#.into()),
                }),
                // Second parallel tool call in the same step
                Ok(StreamDelta::ToolCallDelta {
                    index: 1,
                    id: Some("c2".into()),
                    name: Some("grep".into()),
                    arguments: Some(r#"{"pattern":"hello"}"#.into()),
                }),
            ],
            vec![Ok(StreamDelta::Content("Found hello().".into()))],
        ]));

        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: Some(fs_tools),
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(4),
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("find hello".into(), CancellationToken::new(), &tx)
            .await;

        let mut preps = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let AgentEvent::ToolCallPreparing { tool_name } = ev {
                preps.push(tool_name);
            }
        }
        assert_eq!(
            preps,
            vec![None, Some("read_file".into()), Some("grep".into())]
        );
    }

    #[tokio::test]
    async fn lazy_session_emits_session_changed_persisted_once_on_first_turn() {
        let dir = tempfile::tempdir().unwrap();
        let ws = std::fs::canonicalize(dir.path()).unwrap();
        let sessions_root = tempfile::tempdir().unwrap();
        let store = Arc::new(crate::session::JsonlSessionStore::new(
            &crate::session::SessionConfig {
                enabled: true,
                dir: sessions_root.path().to_path_buf(),
                max_sessions_per_workspace: 50,
                max_age_days: Some(30),
                auto_title: false,
                title_model: None,
            },
        ));
        let writer = store.create_session(&ws, "test-model").unwrap();
        let expected_id = writer.session_id().unwrap().to_string();

        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::Content("First reply.".into()))],
            vec![Ok(StreamDelta::Content("Second reply.".into()))],
        ]));
        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            test_opts(4),
        );
        agent.attach_session(store, ws, writer);

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("hello".into(), CancellationToken::new(), &tx)
            .await;
        agent
            .run_turn("again".into(), CancellationToken::new(), &tx)
            .await;

        let mut session_events = Vec::new();
        while let Ok(ev) = rx.try_recv() {
            if let AgentEvent::SessionChanged {
                session_id,
                persisted,
            } = ev
            {
                session_events.push((session_id, persisted));
            }
        }
        assert_eq!(session_events, vec![(Some(expected_id), true)]);
    }

    #[test]
    fn non_interactive_system_prompt_warns_about_visibility_and_gates_question_tool() {
        let llm = Arc::new(ScriptedLlm::new(vec![]));
        let bash = Arc::new(MockExecutor {
            cancel_during_run: false,
        });

        let mut opts = test_opts(4);
        opts.non_interactive = true;

        // Without a broker/prompter: `question` must NOT be exposed and prompt notes only `status_update` is visible.
        let one_shot = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::clone(&bash) as Arc<dyn ToolExecutor>,
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts.clone(),
        );
        let one_shot_tools: Vec<&str> = one_shot
            .tool_definitions()
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert!(one_shot_tools.contains(&"status_update"));
        assert!(!one_shot_tools.contains(&"question"));
        assert!(
            one_shot
                .effective_system_prompt()
                .contains("CANNOT see your intermediate assistant prose")
        );
        assert!(
            one_shot
                .effective_system_prompt()
                .contains("`question` is unavailable")
        );

        // With a broker/prompter: both `question` and `status_update` are exposed and prompt warns
        // that the user can ONLY see `question` and `status_update` payloads.
        let prompter = Arc::new(MockPrompter {
            response: QuestionResponse::Dismissed,
        });
        let brokered = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash,
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: Some(prompter),
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );
        let brokered_tools: Vec<&str> = brokered
            .tool_definitions()
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert!(brokered_tools.contains(&"status_update"));
        assert!(brokered_tools.contains(&"question"));
        assert!(
            brokered
                .effective_system_prompt()
                .contains("ONLY content relayed to the user is what you pass to `question` and `status_update`")
        );
    }

    #[test]
    fn sanitize_generated_title_strips_markdown_quotes_and_prefixes() {
        assert_eq!(
            sanitize_generated_title(
                "\n  # Title: \"**Fix async socket reconnect**.\"  \nsecond line"
            ),
            Some("Fix async socket reconnect".to_string())
        );
        assert_eq!(
            sanitize_generated_title("Session title: `Add auto-titling support`!"),
            Some("Add auto-titling support".to_string())
        );
        assert_eq!(sanitize_generated_title("   \n\"\"  "), None);
        assert_eq!(sanitize_generated_title("."), None);
    }

    #[tokio::test]
    async fn auto_title_triggers_on_turn_1_turn_3_and_compaction_and_respects_manual_override() {
        let dir = tempfile::tempdir().unwrap();
        let ws = std::fs::canonicalize(dir.path()).unwrap();
        let sessions_root = tempfile::tempdir().unwrap();
        let store = Arc::new(crate::session::JsonlSessionStore::new(
            &crate::session::SessionConfig {
                enabled: true,
                dir: sessions_root.path().to_path_buf(),
                max_sessions_per_workspace: 50,
                max_age_days: Some(30),
                auto_title: true,
                title_model: Some("fast-title-model".into()),
            },
        ));
        let writer = store.create_session(&ws, "main-model").unwrap();
        let sid = writer.session_id().unwrap().to_string();

        let llm = Arc::new(ScriptedLlm::new(vec![
            // Turn 1 main reply
            vec![Ok(StreamDelta::Content("Let's inspect auth.rs.".into()))],
            // Turn 1 background title generation (includes reasoning tokens that must be ignored)
            vec![
                Ok(StreamDelta::Reasoning(
                    "The user wants to inspect auth.".into(),
                )),
                Ok(StreamDelta::Content(
                    "Title: \"Debug Auth Token Refresh.\"".into(),
                )),
            ],
            // Turn 2 main reply (no title job!)
            vec![Ok(StreamDelta::Content("Found the bug in jwt.rs.".into()))],
            // Turn 3 main reply
            vec![Ok(StreamDelta::Content("Fixed and verified tests.".into()))],
            // Turn 3 background title refinement
            vec![Ok(StreamDelta::Content("**Fix JWT Refresh Expiry**".into()))],
            // Manual /compact summary
            vec![Ok(StreamDelta::Content(
                "Summary: fixed JWT refresh expiry and added tests.".into(),
            ))],
            // Post-compaction title refresh
            vec![Ok(StreamDelta::Content(
                "JWT Refresh Fix and Tests".into(),
            ))],
        ]));
        let mut opts = AgentOptions::basic(
            "main-model".into(),
            "sys".into(),
            None,
            Some(256),
            None,
            false,
        );
        opts.auto_title = true;
        opts.title_model = Some("fast-title-model".into());

        let mut agent = Agent::with_toolbox(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: None,
                skills: Arc::new(SkillRegistry::empty()),
            },
            opts,
        );
        agent.attach_session(store.clone(), ws.clone(), writer);

        let (ev_tx, mut ev_rx) = mpsc::channel(64);

        // Turn 1 -> queues TitleGenerationJob using configured `title_model`.
        agent
            .run_submission(
                PromptSubmission::plain("Can you take a look at this?"),
                CancellationToken::new(),
                &ev_tx,
            )
            .await;
        let job1 = agent
            .take_pending_title_job()
            .expect("Turn 1 must queue auto-title job");
        assert_eq!(job1.session_id, sid);
        assert_eq!(job1.model, "fast-title-model");
        assert_eq!(job1.max_tokens, Some(512));
        let t1 = generate_session_title(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            job1,
            CancellationToken::new(),
        )
        .await
        .expect("Turn 1 title must sanitize cleanly");
        assert_eq!(t1, "Debug Auth Token Refresh");
        agent
            .set_session_title(&t1, false, Some(&sid), &ev_tx)
            .await;
        assert_eq!(
            store.list_sessions(&ws).unwrap()[0].title,
            "Debug Auth Token Refresh"
        );

        // Turn 2 -> must NOT queue an auto-title job.
        agent
            .run_submission(
                PromptSubmission::plain("Check jwt.rs next"),
                CancellationToken::new(),
                &ev_tx,
            )
            .await;
        assert!(agent.take_pending_title_job().is_none());

        // Turn 3 -> queues refinement job.
        agent
            .run_submission(
                PromptSubmission::plain("Fix the expiry check and run tests"),
                CancellationToken::new(),
                &ev_tx,
            )
            .await;
        let job3 = agent
            .take_pending_title_job()
            .expect("Turn 3 must queue auto-title refinement");
        let t3 = generate_session_title(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            job3,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(t3, "Fix JWT Refresh Expiry");
        agent
            .set_session_title(&t3, false, Some(&sid), &ev_tx)
            .await;
        assert_eq!(
            store.list_sessions(&ws).unwrap()[0].title,
            "Fix JWT Refresh Expiry"
        );

        // Compaction -> queues post-compaction title refresh.
        agent.compact_now(CancellationToken::new(), &ev_tx).await;
        let job_compact = agent
            .take_pending_title_job()
            .expect("compaction must queue auto-title refresh");
        let t_compact = generate_session_title(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            job_compact,
            CancellationToken::new(),
        )
        .await
        .unwrap();
        assert_eq!(t_compact, "JWT Refresh Fix and Tests");
        agent
            .set_session_title(&t_compact, false, Some(&sid), &ev_tx)
            .await;
        assert_eq!(
            store.list_sessions(&ws).unwrap()[0].title,
            "JWT Refresh Fix and Tests"
        );

        // Manual rename via /title locks out any subsequent auto-title updates.
        agent
            .set_session_title("Pinned Release Audit", true, None, &ev_tx)
            .await;
        agent
            .set_session_title("Should Be Ignored", false, Some(&sid), &ev_tx)
            .await;
        assert_eq!(
            store.list_sessions(&ws).unwrap()[0].title,
            "Pinned Release Audit"
        );

        // Verify emitted TitleChanged events include both auto and manual updates.
        let mut titles = Vec::new();
        while let Ok(ev) = ev_rx.try_recv() {
            if let AgentEvent::TitleChanged { title, manual } = ev {
                titles.push((title, manual));
            }
        }
        assert_eq!(
            titles,
            vec![
                ("Debug Auth Token Refresh".into(), false),
                ("Fix JWT Refresh Expiry".into(), false),
                ("JWT Refresh Fix and Tests".into(), false),
                ("Pinned Release Audit".into(), true),
            ]
        );
    }

    #[tokio::test]
    async fn learn_mode_exposes_only_save_lesson_question_and_skill_and_blocks_bash() {
        let dir = tempfile::tempdir().unwrap();
        let lessons_dir = dir.path().join("lessons");
        let writer = Arc::new(LessonWriter::new(
            lessons_dir.clone(),
            "20261227-120000-abcdef".into(),
            dir.path().to_path_buf(),
        ));

        struct DummyPrompter;
        #[async_trait]
        impl QuestionPrompter for DummyPrompter {
            async fn ask(
                &self,
                _call_id: String,
                _questions: Vec<crate::question::QuestionItem>,
                _cancel: CancellationToken,
            ) -> QuestionResponse {
                QuestionResponse::Dismissed
            }
        }

        let skill = crate::skills::Skill {
            id: "rust-tui".into(),
            name: "Rust TUI".into(),
            description: "Ratatui conventions".into(),
            body: "Use TestBackend.".into(),
            host_dir: PathBuf::from("/tmp/rust-tui"),
            files: vec![],
        };

        // Model first tries a disallowed `bash` call, then a malformed `save_lesson` missing `slug`,
        // then a valid `save_lesson`, then replies.
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("tc_bash".into()),
                name: Some("bash".into()),
                arguments: Some(r#"{"command":"ls"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("tc_bad_lesson".into()),
                name: Some("save_lesson".into()),
                arguments: Some(r#"{"kind":"new_skill"}"#.into()),
            })],
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("tc_lesson".into()),
                name: Some("save_lesson".into()),
                arguments: Some(
                    serde_json::json!({
                        "slug": "xterm-mouse-modes",
                        "kind": "update_skill",
                        "target_skill": "rust-tui",
                        "suggested_scope": "global",
                        "name": "XTerm Mouse Modes",
                        "description": "Use when configuring ratatui/crossterm mouse tracking.",
                        "obstacles": "Sending ?1003l cleared ?1002h.",
                        "content": "Enable ?1000h?1002h?1015h?1006h directly."
                    })
                    .to_string(),
                ),
            })],
            vec![Ok(StreamDelta::Content("Saved the lesson draft.".into()))],
        ]));

        let mut opts = AgentOptions::basic(
            "test-model".into(),
            "Learn mode system prompt".into(),
            None,
            None,
            None,
            false,
        );
        opts.learn_mode = true;

        let mut agent = Agent::with_toolbox(
            llm,
            AgentToolbox {
                bash: Arc::new(MockExecutor {
                    cancel_during_run: false,
                }),
                ro_bash: None,
                fs_tools: None,
                webfetch: None,
                prompter: Some(Arc::new(DummyPrompter)),
                skills: Arc::new(SkillRegistry::from_skills(vec![skill])),
            },
            opts,
        );
        agent.attach_lesson_writer(writer);

        let tool_names: Vec<&str> = agent
            .tool_definitions()
            .iter()
            .map(|t| t.function.name.as_str())
            .collect();
        assert_eq!(tool_names, vec!["save_lesson", "question", "skill"]);

        let (ev_tx, mut ev_rx) = mpsc::channel(64);
        agent
            .run_submission(
                PromptSubmission::plain("Save the mouse lesson"),
                CancellationToken::new(),
                &ev_tx,
            )
            .await;

        assert!(lessons_dir.join("xterm-mouse-modes.md").is_file());
        let mut saw_bash_error = false;
        let mut saw_missing_slug_error = false;
        let mut saw_lesson_diff = false;
        while let Ok(ev) = ev_rx.try_recv() {
            if let AgentEvent::ToolActivity {
                tool_name,
                summary,
                diff_preview,
                is_error,
                ..
            } = ev
            {
                if tool_name == "bash" && is_error {
                    saw_bash_error = true;
                }
                if tool_name == "save_lesson" && is_error && summary.contains("invalid arguments") {
                    saw_missing_slug_error = true;
                }
                if tool_name == "save_lesson" && !is_error && diff_preview.is_some() {
                    saw_lesson_diff = true;
                }
            }
        }
        assert!(saw_bash_error, "disallowed bash call must be rejected in learn mode");
        assert!(
            saw_missing_slug_error,
            "malformed save_lesson call must surface a visible error ToolActivity in TUI"
        );
        assert!(saw_lesson_diff, "save_lesson must emit diff_preview ToolActivity");
    }

    #[tokio::test]
    async fn compaction_reminds_agent_of_loaded_skills_and_ages_out_unreloaded_skills() {
        let grill = crate::skills::Skill {
            id: "grill-me".into(),
            name: "Grill Me".into(),
            description: "Pressure test ideas".into(),
            body: "# Grill Me\nBe direct and sharp.".into(),
            host_dir: std::path::PathBuf::from("/tmp/grill-me"),
            files: vec![],
        };
        let debug = crate::skills::Skill {
            id: "debug".into(),
            name: "Debug".into(),
            description: "Root-cause debugging".into(),
            body: "# Debug\nIsolate causes.".into(),
            host_dir: std::path::PathBuf::from("/tmp/debug"),
            files: vec![],
        };
        let registry = Arc::new(SkillRegistry::from_skills(vec![
            grill.clone(),
            debug.clone(),
        ]));

        // Scripted sequence:
        // 1. Turn 1 (preloaded /grill-me): model also calls skill("debug") and a failing skill("missing")
        // 2. Turn 1 answer
        // 3. Manual /compact #1 -> reminds agent of both `grill-me` and `debug` (not `missing`)
        // 4. Turn 2 without reloading any skill
        // 5. Manual /compact #2 -> reminder ages out since no skill was reloaded after compact #1
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("call_sk_ok".into()),
                    name: Some("skill".into()),
                    arguments: Some(r#"{"id":"debug"}"#.into()),
                }),
                Ok(StreamDelta::ToolCallDelta {
                    index: 1,
                    id: Some("call_sk_bad".into()),
                    name: Some("skill".into()),
                    arguments: Some(r#"{"id":"missing"}"#.into()),
                }),
            ],
            vec![Ok(StreamDelta::Content("Done analyzing.".into()))],
            vec![Ok(StreamDelta::Content("Compact #1 summary.".into()))],
            vec![Ok(StreamDelta::Content("Follow-up done.".into()))],
            vec![Ok(StreamDelta::Content("Compact #2 summary.".into()))],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: false,
        });
        let prompter = Arc::new(MockPrompter {
            response: QuestionResponse::Dismissed,
        });

        let mut agent =
            Agent::with_interactive_skills(llm, tools, prompter, registry, test_opts(5));
        let (tx, _rx) = mpsc::channel(64);

        let sub = PromptSubmission {
            display_text: "/grill-me check architecture".into(),
            llm_prompt: format!(
                "{}\n\ncheck architecture",
                format_skill_content(&grill)
            ),
            preloaded_skill: Some(("grill-me".into(), "Grill Me".into())),
        };
        agent
            .run_submission(sub, CancellationToken::new(), &tx)
            .await;

        agent.compact_now(CancellationToken::new(), &tx).await;
        assert_eq!(agent.messages().len(), 2);
        let handoff1 = agent.messages()[1].content_text().unwrap().to_string();
        assert!(handoff1.contains("Compact #1 summary."));
        assert!(handoff1.contains("## Previously Loaded Skills"));
        assert!(handoff1.contains("- `grill-me` (Grill Me)"));
        assert!(handoff1.contains("- `debug` (Debug)"));
        assert!(!handoff1.contains("missing"));
        assert!(!handoff1.contains("<skill_content"));

        // Follow-up turn without reloading skills, then a second compaction.
        agent
            .run_turn("move to next task".into(), CancellationToken::new(), &tx)
            .await;
        agent.compact_now(CancellationToken::new(), &tx).await;
        let handoff2 = agent.messages()[1].content_text().unwrap().to_string();
        assert!(handoff2.contains("Compact #2 summary."));
        assert!(
            !handoff2.contains("## Previously Loaded Skills"),
            "skills not reloaded since the prior compaction should age out"
        );
    }

    #[tokio::test]
    async fn continue_turn_auto_compaction_strips_skill_content_from_active_request_and_keeps_reminder()
    {
        let debug = crate::skills::Skill {
            id: "debug".into(),
            name: "Debug".into(),
            description: "Root-cause debugging".into(),
            body: "# Debug\nVery detailed debugging protocol.".into(),
            host_dir: std::path::PathBuf::from("/tmp/debug"),
            files: vec![],
        };
        let registry = Arc::new(SkillRegistry::from_skills(vec![debug.clone()]));

        // Scripted sequence:
        // 1. First turn: /debug prompt -> model calls bash with usage exceeding auto-compact threshold,
        //    then bash gets cancelled mid-turn (simulated via cancel_during_run = true -> interrupted history).
        // 2. /continue -> triggers step-0 auto-compaction -> summary -> final reply.
        let llm = Arc::new(RecordingLlm::new(vec![
            vec![
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 900,
                    completion_tokens: 50,
                    total_tokens: 950,
                })),
                Ok(StreamDelta::ToolCallDelta {
                    index: 0,
                    id: Some("call_b1".into()),
                    name: Some("bash".into()),
                    arguments: Some(r#"{"command":"echo hi"}"#.into()),
                }),
            ],
            vec![Ok(StreamDelta::Content("Compacted during continue.".into()))],
            vec![Ok(StreamDelta::Content("Resumed cleanly.".into()))],
        ]));
        let tools = Arc::new(MockExecutor {
            cancel_during_run: true,
        });
        let prompter = Arc::new(MockPrompter {
            response: QuestionResponse::Dismissed,
        });

        let mut opts = test_opts(5);
        opts.max_context_tokens = Some(1000);
        opts.compact_threshold_ratio = 0.75;

        let mut agent =
            Agent::with_interactive_skills(llm.clone(), tools, prompter, registry, opts);
        let (tx, _rx) = mpsc::channel(64);

        let sub = PromptSubmission {
            display_text: "/debug fix the panic".into(),
            llm_prompt: format!("{}\n\nfix the panic", format_skill_content(&debug)),
            preloaded_skill: Some(("debug".into(), "Debug".into())),
        };
        agent
            .run_submission(sub, CancellationToken::new(), &tx)
            .await;
        assert!(agent.can_continue());

        agent.continue_turn(CancellationToken::new(), &tx).await;

        let reqs = llm.requests.lock().unwrap();
        // Request 0: initial turn, Request 1: compaction, Request 2: post-compaction resume.
        assert_eq!(reqs.len(), 3);
        let resumed_handoff = reqs[2].messages[1].content_text().unwrap();
        assert!(resumed_handoff.contains("## Previously Loaded Skills"));
        assert!(resumed_handoff.contains("- `debug` (Debug)"));
        assert!(resumed_handoff.contains("## Active Request\n\nfix the panic"));
        assert!(
            !resumed_handoff.contains("<skill_content"),
            "active_goal on /continue must not re-embed raw <skill_content>"
        );
    }

    #[tokio::test]
    async fn agent_retries_transient_mid_stream_error_without_corrupting_history() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            vec![
                Ok(StreamDelta::Content("partial broken output".into())),
                Err(LlmError::ApiStatus {
                    status: 503,
                    body: "upstream hiccup".into(),
                }),
            ],
            vec![
                Ok(StreamDelta::Content("Recovered final answer.".into())),
                Ok(StreamDelta::Usage(Usage {
                    prompt_tokens: 40,
                    completion_tokens: 10,
                    total_tokens: 50,
                })),
            ],
        ]));
        let mut opts = test_opts(4);
        opts.retry_policy = RetryPolicy {
            max_retries: 2,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(4),
        };
        let mut agent = Agent::new(
            llm,
            Arc::new(MockExecutor {
                cancel_during_run: false,
            }),
            opts,
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("hello".into(), CancellationToken::new(), &tx)
            .await;
        drop(tx);

        let mut saw_retry_warning = false;
        let mut saw_turn_error = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::SessionWarning(w) if w.contains("retrying (1/2)") => {
                    saw_retry_warning = true;
                }
                AgentEvent::TurnError(_) => saw_turn_error = true,
                _ => {}
            }
        }

        assert!(saw_retry_warning, "expected transient retry warning event");
        assert!(!saw_turn_error, "transient error should recover without TurnError");
        let last_assistant = agent
            .messages()
            .last()
            .and_then(|m| m.content_text())
            .unwrap_or_default();
        assert_eq!(last_assistant, "Recovered final answer.");
        assert!(
            !agent
                .messages()
                .iter()
                .any(|m| m.content_text().is_some_and(|t| t.contains("partial broken output"))),
            "failed attempt partial content must not be committed to history"
        );
    }

    #[tokio::test]
    async fn agent_compaction_retries_transient_stream_error() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            // Turn 1: establishes conversation history
            vec![Ok(StreamDelta::Content("Initial reply.".into()))],
            // Compaction attempt 1: fails with transient 503
            vec![Err(LlmError::ApiStatus {
                status: 503,
                body: "busy".into(),
            })],
            // Compaction attempt 2: succeeds
            vec![Ok(StreamDelta::Content(
                "## Summary\nRecovered compacted summary.".into(),
            ))],
        ]));
        let mut opts = test_opts(4);
        opts.retry_policy = RetryPolicy {
            max_retries: 2,
            initial_backoff: Duration::from_millis(1),
            max_backoff: Duration::from_millis(4),
        };
        let mut agent = Agent::new(
            llm,
            Arc::new(MockExecutor {
                cancel_during_run: false,
            }),
            opts,
        );

        let (tx, mut rx) = mpsc::channel(64);
        agent
            .run_turn("first prompt".into(), CancellationToken::new(), &tx)
            .await;
        agent
            .compact_now(CancellationToken::new(), &tx)
            .await;
        drop(tx);

        let mut saw_retry_warning = false;
        let mut saw_compacted = false;
        while let Some(ev) = rx.recv().await {
            match ev {
                AgentEvent::SessionWarning(w)
                    if w.contains("Transient compaction") && w.contains("retrying (1/2)") =>
                {
                    saw_retry_warning = true;
                }
                AgentEvent::ContextCompacted { .. } => saw_compacted = true,
                _ => {}
            }
        }

        assert!(saw_retry_warning, "expected compaction retry warning");
        assert!(saw_compacted, "compaction should succeed on retry");
    }
}
