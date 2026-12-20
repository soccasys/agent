use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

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

#[derive(Debug, Clone)]
pub enum UiCommand {
    SubmitPrompt(String),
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
    QuestionAnswered {
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
    },
    SkillLoaded {
        id: String,
        name: String,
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
}

#[derive(Debug, Clone)]
pub struct AgentOptions {
    pub model: String,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub max_turns: usize,
    pub allow_network: bool,
}

pub struct Agent {
    llm: Arc<dyn LlmClient>,
    tools: Arc<dyn ToolExecutor>,
    prompter: Option<Arc<dyn QuestionPrompter>>,
    skills: Arc<SkillRegistry>,
    options: AgentOptions,
    effective_system_prompt: String,
    tool_defs: Vec<ToolDefinition>,
    messages: Vec<ChatMessage>,
}

impl Agent {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        options: AgentOptions,
    ) -> Self {
        Self::build(llm, tools, None, Arc::new(SkillRegistry::empty()), options)
    }

    /// Construct an interactive `Agent` with `bash`, `question`, and optional discovered `skills`.
    pub fn with_question_prompter(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        prompter: Arc<dyn QuestionPrompter>,
        options: AgentOptions,
    ) -> Self {
        Self::build(
            llm,
            tools,
            Some(prompter),
            Arc::new(SkillRegistry::empty()),
            options,
        )
    }

    /// Construct an interactive `Agent` with `bash`, `question`, and a `SkillRegistry`.
    pub fn with_interactive_skills(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        prompter: Arc<dyn QuestionPrompter>,
        skills: Arc<SkillRegistry>,
        options: AgentOptions,
    ) -> Self {
        Self::build(llm, tools, Some(prompter), skills, options)
    }

    fn build(
        llm: Arc<dyn LlmClient>,
        tools: Arc<dyn ToolExecutor>,
        prompter: Option<Arc<dyn QuestionPrompter>>,
        skills: Arc<SkillRegistry>,
        options: AgentOptions,
    ) -> Self {
        let mut tool_defs = vec![bash_tool_definition(options.allow_network)];
        if prompter.is_some() {
            tool_defs.push(question_tool_definition());
        }
        let mut effective_system_prompt = options.system_prompt.clone();
        if !skills.is_empty() {
            tool_defs.push(skills.skill_tool_definition());
            effective_system_prompt.push_str(&skills.format_catalog_for_system_prompt());
        }
        let messages = vec![ChatMessage::system(effective_system_prompt.clone())];
        Self {
            llm,
            tools,
            prompter,
            skills,
            options,
            effective_system_prompt,
            tool_defs,
            messages,
        }
    }

    pub fn messages(&self) -> &[ChatMessage] {
        &self.messages
    }

    pub fn clear_history(&mut self) {
        self.messages.clear();
        self.messages
            .push(ChatMessage::system(self.effective_system_prompt.clone()));
    }

    /// Execute one full user prompt (potentially spanning multiple autonomous bash tool calls).
    pub async fn run_turn(
        &mut self,
        user_prompt: String,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) {
        let _ = events.send(AgentEvent::TurnStarted).await;
        self.messages.push(ChatMessage::user(user_prompt));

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

            let mut content = String::new();
            let mut tool_asm = ToolCallAssembler::default();
            let mut step_usage: Option<Usage> = None;
            let mut stream_err: Option<LlmError> = None;

            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamDelta::Reasoning(chunk)) => {
                        first_token_at.get_or_insert_with(Instant::now);
                        let _ = events.send(AgentEvent::ReasoningDelta(chunk)).await;
                    }
                    Ok(StreamDelta::Content(chunk)) => {
                        first_token_at.get_or_insert_with(Instant::now);
                        content.push_str(&chunk);
                        let _ = events.send(AgentEvent::ContentDelta(chunk)).await;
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
                total_prompt_tokens = u.prompt_tokens;
                total_completion_tokens += u.completion_tokens;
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
                // Final assistant response for this user turn.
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

            // Stage assistant tool-call turn and execute every tool call sequentially.
            // Only commit to `self.messages` once all tool results are ready so history
            // never contains dangling assistant `tool_calls` without matching `tool` results.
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

            // Atomic commit of the assistant tool_calls message and all matching tool results.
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
            "question" => self.execute_question_tool(tc, cancel, events).await,
            "skill" => self.execute_skill_tool(tc, events).await,
            other => {
                let mut available = vec!["bash"];
                if self.prompter.is_some() {
                    available.push("question");
                }
                if !self.skills.is_empty() {
                    available.push("skill");
                }
                let msg = format!(
                    "Error: unknown tool '{other}'. Available tools: {}.",
                    available.join(", ")
                );
                let _ = events
                    .send(AgentEvent::ToolStarted {
                        call_id: tc.id.clone(),
                        command: format!("<unknown tool: {other}>"),
                    })
                    .await;
                let _ = events
                    .send(AgentEvent::ToolFinished {
                        call_id: tc.id.clone(),
                        command: format!("<unknown tool: {other}>"),
                        status: ToolRunStatus::ExitCode(1),
                        exit_code: Some(1),
                        duration: Duration::ZERO,
                        output_preview: msg.clone(),
                        truncated: false,
                    })
                    .await;
                ToolStepOutcome::Completed(ChatMessage::tool_result(tc.id.clone(), msg))
            }
        }
    }

    async fn execute_question_tool(
        &self,
        tc: &ToolCall,
        cancel: CancellationToken,
        events: &mpsc::Sender<AgentEvent>,
    ) -> ToolStepOutcome {
        let Some(prompter) = &self.prompter else {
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

        let Some(skill) = self.skills.get(&parsed.id) else {
            let valid: Vec<&str> = self.skills.iter().map(|s| s.id.as_str()).collect();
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

        match self.tools.execute_bash(parsed.clone(), cancel).await {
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
            // Unmatched stray tool message without preceding assistant tool_calls.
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
        AgentOptions {
            model: "test-model".into(),
            system_prompt: "sys".into(),
            temperature: None,
            max_tokens: None,
            max_turns,
            allow_network: false,
        }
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
        assert_eq!(agent.messages().len(), 5); // sys, user, asst(tool), tool, asst(final)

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
        // Only system + user; uncommitted tool_calls were not leaked into history.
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
        let make_tool_turn = || {
            vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("call_loop".into()),
                name: Some("bash".into()),
                arguments: Some(r#"{"command":"echo loop"}"#.into()),
            })]
        };
        let llm = Arc::new(ScriptedLlm::new(vec![
            make_tool_turn(),
            make_tool_turn(),
            make_tool_turn(),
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
}
