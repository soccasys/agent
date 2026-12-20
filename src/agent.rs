use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::compaction::{
    COMPACTION_SYSTEM_INSTRUCTION, ToolLoopDetector, build_compacted_history,
    deduplicate_read_only_tool_outputs, detect_streaming_repetition,
};
use crate::config::DEFAULT_COMPACT_THRESHOLD_RATIO;
use crate::explore::{ExploreArgs, ExploreOptions, ExploreRunner, explore_tool_definition};
use crate::fs_tools::{
    EditFileArgs, GlobArgs, GrepArgs, ReadFileArgs, WorkspaceFsTools, WriteFileArgs,
    edit_file_tool_definition, glob_tool_definition, grep_tool_definition,
    read_file_tool_definition, write_file_tool_definition,
};
use crate::llm::{
    ChatMessage, ChatRequest, LlmClient, LlmError, Role, StreamDelta, ToolCall, ToolCallAssembler,
    ToolDefinition, Usage,
};
use crate::question::{
    QuestionAnswer, QuestionArgs, QuestionPrompter, QuestionResponse, format_answers_for_llm,
    question_tool_definition, validate_question_args,
};
use crate::sandbox::{BashToolArgs, ToolExecutor, ToolRunStatus, bash_tool_definition};
use crate::skills::{SkillRegistry, SkillToolArgs, format_skill_content};
use crate::webfetch::{WebFetchArgs, WebFetcher, webfetch_tool_definition};

#[derive(Debug, Clone)]
pub enum UiCommand {
    SubmitPrompt(String),
    Compact,
    ClearHistory,
    Shutdown,
}

#[derive(Debug, Clone)]
pub enum AgentEvent {
    TurnStarted,
    AssistantStepStarted,
    ReasoningDelta(String),
    ContentDelta(String),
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
    ExploreFinished {
        call_id: String,
        steps: usize,
        duration: Duration,
        is_error: bool,
        preview: String,
    },
    QuestionAnswered {
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
    },
    SkillLoaded {
        id: String,
        name: String,
    },
    ContextCompacted {
        before_messages: usize,
        summary_chars: usize,
        automatic: bool,
    },
    LoopGuardWarning(String),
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
}

#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub model: String,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub max_turns: usize,
    pub allow_network: bool,
    pub max_context_tokens: Option<u64>,
    pub compact_threshold_ratio: f64,
    pub subagent_max_turns: Option<usize>,
}

impl AgentOptions {
    pub fn basic(
        model: String,
        system_prompt: String,
        temperature: Option<f32>,
        max_tokens: Option<u32>,
        max_turns: usize,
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
    effective_system_prompt: String,
    tool_defs: Vec<ToolDefinition>,
    messages: Vec<ChatMessage>,
    last_prompt_tokens: u64,
    loop_detector: ToolLoopDetector,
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
        let mut tool_defs = Vec::new();
        if toolbox.fs_tools.is_some() {
            tool_defs.push(read_file_tool_definition());
            tool_defs.push(edit_file_tool_definition());
            tool_defs.push(write_file_tool_definition());
            tool_defs.push(glob_tool_definition());
            tool_defs.push(grep_tool_definition());
        }
        tool_defs.push(bash_tool_definition(options.allow_network));
        if toolbox.webfetch.is_some() {
            tool_defs.push(webfetch_tool_definition());
        }
        if toolbox.fs_tools.is_some() && toolbox.ro_bash.is_some() {
            tool_defs.push(explore_tool_definition());
        }
        if toolbox.prompter.is_some() {
            tool_defs.push(question_tool_definition());
        }

        let mut effective_system_prompt = options.system_prompt.clone();
        if !toolbox.skills.is_empty() {
            tool_defs.push(toolbox.skills.skill_tool_definition());
            effective_system_prompt.push_str(&toolbox.skills.format_catalog_for_system_prompt());
        }

        let messages = vec![ChatMessage::system(effective_system_prompt.clone())];
        Self {
            llm,
            toolbox,
            options,
            effective_system_prompt,
            tool_defs,
            messages,
            last_prompt_tokens: 0,
            loop_detector: ToolLoopDetector::new(3),
        }
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn clear_history(&mut self) {
        self.messages.clear();
        self.messages
            .push(ChatMessage::system(self.effective_system_prompt.clone()));
        self.last_prompt_tokens = 0;
        self.loop_detector.reset();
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
        let before = self.messages.len();
        let mut req_msgs = self.messages.clone();
        req_msgs.push(ChatMessage::user(COMPACTION_SYSTEM_INSTRUCTION));

        let req = ChatRequest {
            model: self.options.model.clone(),
            messages: req_msgs,
            tools: Vec::new(), // Strictly tool-free deterministic summarization
            temperature: Some(0.0),
            max_tokens: Some(2048),
        };

        let mut stream = self.llm.chat_stream(req, cancel).await?;
        let mut summary = String::new();
        while let Some(item) = stream.next().await {
            if let StreamDelta::Content(c) = item? {
                summary.push_str(&c);
            }
        }

        if summary.trim().is_empty() {
            return Err(LlmError::Decode(
                "model returned an empty compaction summary".into(),
            ));
        }

        let summary_chars = summary.chars().count();
        self.messages =
            build_compacted_history(&self.effective_system_prompt, &summary, active_goal);
        self.last_prompt_tokens = 0;
        self.loop_detector.reset();

        let _ = events
            .send(AgentEvent::ContextCompacted {
                before_messages: before,
                summary_chars,
                automatic,
            })
            .await;
        Ok(())
    }

    /// Execute one full user prompt (potentially spanning multiple autonomous tool calls).
    pub async fn run_turn(
        &mut self,
        user_prompt: String,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        let _ = events.send(AgentEvent::TurnStarted).await;
        self.messages.push(ChatMessage::user(user_prompt.clone()));
        self.loop_detector.reset();

        let turn_started = Instant::now();
        let mut total_prompt_tokens: u64 = 0;
        let mut total_completion_tokens: u64 = 0;
        let mut total_stream_time = Duration::ZERO;

        for iteration in 0..self.options.max_turns {
            if cancel.is_cancelled() {
                let _ = events.send(AgentEvent::TurnCancelled).await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            // 1. Deduplicate superseded identical read-only tool outputs before sending context.
            deduplicate_read_only_tool_outputs(&mut self.messages);

            // 2. Auto-compact context if usage crossed configured threshold.
            if self.should_auto_compact()
                && let Err(err) = self
                    .compact_history(cancel.clone(), events, true, Some(&user_prompt))
                    .await
            {
                if matches!(err, LlmError::Cancelled) {
                    let _ = events.send(AgentEvent::TurnCancelled).await;
                    let _ = events.send(AgentEvent::TurnFinished).await;
                    return;
                }
                let _ = events
                    .send(AgentEvent::LoopGuardWarning(format!(
                        "Auto-compaction failed ({err}); continuing with existing context."
                    )))
                    .await;
            }

            let _ = events.send(AgentEvent::AssistantStepStarted).await;
            let req = ChatRequest {
                model: self.options.model.clone(),
                messages: self.messages.clone(),
                tools: self.tool_defs.clone(),
                temperature: self.options.temperature,
                max_tokens: self.options.max_tokens,
            };

            let stream_started = Instant::now();
            let mut first_token_at: Option<Instant> = None;

            let mut stream = match self.llm.chat_stream(req, cancel.clone()).await {
                Ok(s) => s,
                Err(LlmError::Cancelled) => {
                    let _ = events.send(AgentEvent::TurnCancelled).await;
                    let _ = events.send(AgentEvent::TurnFinished).await;
                    return;
                }
                Err(err) => {
                    let _ = events.send(AgentEvent::TurnError(err.to_string())).await;
                    let _ = events.send(AgentEvent::TurnFinished).await;
                    return;
                }
            };

            let mut reasoning = String::new();
            let mut content = String::new();
            let mut tool_asm = ToolCallAssembler::default();
            let mut step_usage: Option<Usage> = None;
            let mut stream_err: Option<LlmError> = None;
            let mut repetition_detected = false;

            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamDelta::Reasoning(chunk)) => {
                        first_token_at.get_or_insert_with(Instant::now);
                        reasoning.push_str(&chunk);
                        let _ = events.send(AgentEvent::ReasoningDelta(chunk)).await;
                        if detect_streaming_repetition(&reasoning) {
                            repetition_detected = true;
                            break;
                        }
                    }
                    Ok(StreamDelta::Content(chunk)) => {
                        first_token_at.get_or_insert_with(Instant::now);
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
                        tool_asm.push(index, id, name, arguments);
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

            let step_elapsed = first_token_at
                .map(|t| t.elapsed())
                .filter(|d| !d.is_zero())
                .unwrap_or_else(|| stream_started.elapsed());
            total_stream_time += step_elapsed;

            if let Some(u) = step_usage {
                self.last_prompt_tokens = u.prompt_tokens;
                total_prompt_tokens = u.prompt_tokens;
                total_completion_tokens += u.completion_tokens;
            }

            if repetition_detected {
                let _ = events
                    .send(AgentEvent::LoopGuardWarning(
                        "Streaming repetition detected; interrupting and prompting model to recover."
                            .into(),
                    ))
                    .await;
                self.messages.push(ChatMessage::user(
                    "SYSTEM WARNING: Your previous stream entered a repetition loop and was aborted. \
                     Step back, avoid repeating yourself, and try a concise, different approach.",
                ));
                continue;
            }

            if let Some(err) = stream_err {
                match err {
                    LlmError::Cancelled => {
                        let _ = events.send(AgentEvent::TurnCancelled).await;
                    }
                    other => {
                        let _ = events.send(AgentEvent::TurnError(other.to_string())).await;
                    }
                }
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            if cancel.is_cancelled() {
                let _ = events.send(AgentEvent::TurnCancelled).await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            let tool_calls = tool_asm.finish();
            if tool_calls.is_empty() {
                self.messages
                    .push(ChatMessage::assistant(Some(content), None));
                emit_usage(
                    events,
                    total_prompt_tokens,
                    total_completion_tokens,
                    turn_started.elapsed(),
                    total_stream_time,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }

            // Detect 3 consecutive identical tool-call batches and break the loop cleanly.
            if self.loop_detector.observe(&tool_calls) {
                let _ = events
                    .send(AgentEvent::LoopGuardWarning(
                        "Repeated identical tool call detected (3x); nudging model to change approach."
                            .into(),
                    ))
                    .await;
                self.messages.push(ChatMessage::user(
                    "SYSTEM WARNING: You requested the exact same tool call(s) 3 times in a row. \
                     This is a loop. Analyze the previous output and try a different approach or summarize what is blocking you.",
                ));
                continue;
            }

            let assistant_msg = ChatMessage::assistant(
                if content.is_empty() {
                    None
                } else {
                    Some(content)
                },
                Some(tool_calls.clone()),
            );

            let mut staged_results = Vec::with_capacity(tool_calls.len());
            for tc in tool_calls {
                if cancel.is_cancelled() {
                    let _ = events.send(AgentEvent::TurnCancelled).await;
                    let _ = events.send(AgentEvent::TurnFinished).await;
                    return;
                }

                match self.execute_single_tool(&tc, cancel.clone(), events).await {
                    ToolStepOutcome::Completed(result_msg) => staged_results.push(result_msg),
                    ToolStepOutcome::Cancelled => {
                        let _ = events.send(AgentEvent::TurnCancelled).await;
                        let _ = events.send(AgentEvent::TurnFinished).await;
                        return;
                    }
                }
            }

            // Atomic commit preserves Core Invariant #6 under cancellation.
            self.messages.push(assistant_msg);
            self.messages.extend(staged_results);

            if iteration + 1 >= self.options.max_turns {
                let _ = events
                    .send(AgentEvent::MaxTurnsReached(self.options.max_turns))
                    .await;
                emit_usage(
                    events,
                    total_prompt_tokens,
                    total_completion_tokens,
                    turn_started.elapsed(),
                    total_stream_time,
                )
                .await;
                let _ = events.send(AgentEvent::TurnFinished).await;
                return;
            }
        }

        let _ = events.send(AgentEvent::TurnFinished).await;
    }

    async fn execute_single_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        match tc.function.name.as_str() {
            "bash" => self.execute_bash_tool(tc, cancel, events).await,
            "read_file" => self.execute_fs_read(tc, events).await,
            "edit_file" => self.execute_fs_edit(tc, events).await,
            "write_file" => self.execute_fs_write(tc, events).await,
            "glob" => self.execute_fs_glob(tc, events).await,
            "grep" => self.execute_fs_grep(tc, events).await,
            "webfetch" => self.execute_webfetch(tc, cancel, events).await,
            "explore" => self.execute_explore(tc, cancel, events).await,
            "question" => self.execute_question_tool(tc, cancel, events).await,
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
                let _ = events
                    .send(AgentEvent::ToolActivity {
                        call_id: tc.id.clone(),
                        tool_name: other.to_string(),
                        summary: format!("unknown tool '{other}'"),
                        diff_preview: None,
                        is_error: true,
                    })
                    .await;
                ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg))
            }
        }
    }

    async fn execute_fs_read(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: read_file is disabled.",
            ));
        };
        let args: ReadFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for read_file: {e}"),
                ));
            }
        };
        let out = fs_tools.read_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "read_file".into(),
                summary: out.summary,
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_fs_edit(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: edit_file is disabled.",
            ));
        };
        let args: EditFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for edit_file: {e}"),
                ));
            }
        };
        let out = fs_tools.edit_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "edit_file".into(),
                summary: out.summary,
                diff_preview: out.diff_preview,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_fs_write(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: write_file is disabled.",
            ));
        };
        let args: WriteFileArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for write_file: {e}"),
                ));
            }
        };
        let out = fs_tools.write_file(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "write_file".into(),
                summary: out.summary,
                diff_preview: out.diff_preview,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_fs_glob(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: glob is disabled.",
            ));
        };
        let args: GlobArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for glob: {e}"),
                ));
            }
        };
        let out = fs_tools.glob(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "glob".into(),
                summary: out.summary,
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_fs_grep(
        &self,
        tc: &ToolCall,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fs_tools) = &self.toolbox.fs_tools else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: grep is disabled.",
            ));
        };
        let args: GrepArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for grep: {e}"),
                ));
            }
        };
        let out = fs_tools.grep(args);
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "grep".into(),
                summary: out.summary,
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_webfetch(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(fetcher) = &self.toolbox.webfetch else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: webfetch is disabled in configuration.",
            ));
        };
        let args: WebFetchArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for webfetch: {e}"),
                ));
            }
        };
        let out = fetcher.fetch(args, cancel.clone()).await;
        if cancel.is_cancelled() {
            return ToolStepOutcome::Cancelled;
        }
        let _ = events
            .send(AgentEvent::ToolActivity {
                call_id: tc.id.clone(),
                tool_name: "webfetch".into(),
                summary: out.summary,
                diff_preview: None,
                is_error: out.is_error,
            })
            .await;
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), out.llm_output))
    }

    async fn execute_explore(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let (Some(fs_tools), Some(ro_bash)) = (&self.toolbox.fs_tools, &self.toolbox.ro_bash)
        else {
            return ToolStepOutcome::Completed(ChatMessage::tool_result(
                tc.id.clone(),
                "Error: explore subagent is not configured.",
            ));
        };
        let args: ExploreArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(a) => a,
            Err(e) => {
                return ToolStepOutcome::Completed(ChatMessage::tool_result(
                    tc.id.clone(),
                    format!("Error: invalid JSON for explore: {e}"),
                ));
            }
        };

        let _ = events
            .send(AgentEvent::ExploreStarted {
                call_id: tc.id.clone(),
                mission: args.mission.clone(),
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
            },
        );

        let call_id_for_cb = tc.id.clone();
        let events_for_cb = events.clone();
        let outcome = runner
            .run(args, cancel, move |status| {
                let _ = events_for_cb.try_send(AgentEvent::ExploreProgress {
                    call_id: call_id_for_cb.clone(),
                    status,
                });
            })
            .await;

        if outcome.cancelled {
            return ToolStepOutcome::Cancelled;
        }

        let preview: String = outcome.findings.lines().take(6).collect::<Vec<_>>().join("\n");
        let _ = events
            .send(AgentEvent::ExploreFinished {
                call_id: tc.id.clone(),
                steps: outcome.steps_taken,
                duration: outcome.duration,
                is_error: outcome.is_error,
                preview,
            })
            .await;

        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), outcome.findings))
    }

    async fn execute_question_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(prompter) = &self.toolbox.prompter else {
            let msg = "Error: 'question' tool is not available in non-interactive mode.".to_string();
            return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
        };

        let parsed: QuestionArgs = match serde_json::from_str(&tc.function.arguments) {
            Ok(args) => args,
            Err(err) => {
                let msg = format!(
                    "Error: invalid JSON arguments for 'question' tool: {err}. Raw arguments: {}",
                    tc.function.arguments
                );
                return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
            }
        };

        if let Err(err) = validate_question_args(&parsed) {
            let msg = format!("Error: invalid 'question' tool parameters: {err}");
            return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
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
                ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), formatted))
            }
            QuestionResponse::Dismissed => {
                let _ = events
                    .send(AgentEvent::QuestionAnswered {
                        answers: Vec::new(),
                        dismissed: true,
                    })
                    .await;
                let formatted = format_answers_for_llm(&response);
                ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), formatted))
            }
            QuestionResponse::Cancelled => ToolStepOutcome::Cancelled,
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
                let msg = format!(
                    "Error: invalid JSON arguments for 'skill' tool: {err}. Expected {{\"id\": \"<skill-id>\"}}."
                );
                return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
            }
        };

        let Some(skill) = self.toolbox.skills.get(&parsed.id) else {
            let valid: Vec<&str> = self.toolbox.skills.iter().map(|s| s.id.as_str()).collect();
            let msg = format!(
                "Error: unknown skill '{}'. Available skills: {}",
                parsed.id,
                if valid.is_empty() {
                    "(none)".to_string()
                } else {
                    valid.join(", ")
                }
            );
            return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
        };

        let _ = events
            .send(AgentEvent::SkillLoaded {
                id: skill.id.clone(),
                name: skill.name.clone(),
            })
            .await;

        let payload = format_skill_content(skill);
        ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), payload))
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
                return ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg));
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
                        command: out.command,
                        status: out.status,
                        exit_code: out.exit_code,
                        duration: out.duration,
                        output_preview: out.display_output,
                        truncated: out.truncated,
                    })
                    .await;
                if was_cancelled {
                    ToolStepOutcome::Cancelled
                } else {
                    ToolStepOutcome::Completed(ChatMessage::tool_result(
                        tc.id.clone(),
                        out.llm_output,
                    ))
                }
            }
            Err(err) => {
                let msg = format!("Error executing sandboxed bash tool: {err}");
                let _ = events
                    .send(AgentEvent::ToolFinished {
                        call_id: tc.id.clone(),
                        command: parsed.command,
                        status: ToolRunStatus::ExitCode(126),
                        exit_code: Some(126),
                        duration: Duration::ZERO,
                        output_preview: msg.clone(),
                        truncated: false,
                    })
                    .await;
                ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg))
            }
        }
    }
}

enum ToolStepOutcome {
    Completed(ChatMessage),
    Cancelled,
}

async fn emit_usage(
    events: &mpsc::Sender<AgentEvent>,
    prompt_tokens: u64,
    completion_tokens: u64,
    elapsed: Duration,
    stream_time: Duration,
) {
    let tokens_per_sec = if completion_tokens > 0 && stream_time.as_secs_f64() > 0.001 {
        Some(completion_tokens as f64 / stream_time.as_secs_f64())
    } else {
        None
    };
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
        AgentOptions::basic("test-model".into(), "sys".into(), None, None, max_turns, false)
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
        assert_eq!(agent.messages().len(), 2);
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
        let (tx, _rx) = mpsc::channel(64);
        agent
            .run_turn("test".into(), CancellationToken::new(), &tx)
            .await;

        assert!(is_history_structurally_valid(agent.messages()));
        let tool_msg = &agent.messages()[3];
        assert_eq!(tool_msg.role, Role::Tool);
        assert!(
            tool_msg
                .content
                .as_deref()
                .unwrap()
                .contains("invalid JSON arguments")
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
        assert!(tool_msg.content.as_deref().unwrap().contains("SQLite"));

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
                .content
                .as_deref()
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
        let body = tool_msg.content.as_deref().unwrap();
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
}
