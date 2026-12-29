use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use serde::Deserialize;
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::agent::{compute_step_tokens_per_sec, compute_tokens_per_sec};
use crate::compaction::{
    COMPACTION_SYSTEM_INSTRUCTION, ToolLoopDetector, append_compaction_instruction,
    build_compacted_history, deduplicate_read_only_tool_outputs, detect_streaming_repetition,
    diagnose_empty_compaction_summary, prune_images_in_history, strip_images_for_compaction,
};
use crate::fs_tools::{
    GlobArgs, GrepArgs, ReadFileArgs, WorkspaceFsTools, glob_tool_definition, grep_tool_definition,
    read_file_tool_definition,
};
use crate::images::{ImageAttachment, ImageLimits, ReadImageArgs, read_image_tool_definition};
use crate::llm::{
    ChatMessage, ChatRequest, LlmClient, LlmError, RetryPolicy, StreamDelta, ToolCall,
    ToolCallAssembler, ToolDefinition, ToolFunctionDef, Usage, format_backoff,
    format_exhausted_error, sleep_with_cancel,
};
use crate::sandbox::{BashToolArgs, ToolExecutor, ToolRunStatus, bash_tool_definition_with_mode};

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ExploreArgs {
    pub mission: String,
    #[serde(default)]
    pub files: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct ReportFindingsArgs {
    findings: String,
}

#[derive(Debug, Clone)]
pub enum ExploreUpdate {
    Status(String),
    Usage {
        /// Subagent context occupancy (`prompt_tokens + completion_tokens`), or `None` after subagent compaction.
        context_tokens: Option<u64>,
        /// Latest guarded subagent step decode speed, or `None` when the step was too small to measure reliably.
        tokens_per_sec: Option<f64>,
    },
}

#[derive(Debug, Clone)]
pub struct ExploreOutcome {
    pub findings: String,
    pub steps_taken: usize,
    pub duration: Duration,
    pub context_tokens: Option<u64>,
    pub tokens_per_sec: Option<f64>,
    pub cancelled: bool,
    pub is_error: bool,
}

#[derive(Debug, Clone)]
pub struct ExploreOptions {
    pub model: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Optional turn ceiling; `None` runs until `report_findings`, plain text completion, or cancellation.
    pub max_turns: Option<usize>,
    pub allow_network: bool,
    pub max_context_tokens: Option<u64>,
    pub compact_threshold_ratio: f64,
    pub vision_enabled: bool,
    pub image_limits: ImageLimits,
    pub max_images_in_context: usize,
    pub retry_policy: RetryPolicy,
}

pub struct ExploreRunner {
    llm: Arc<dyn LlmClient>,
    fs_tools: Arc<WorkspaceFsTools>,
    ro_bash: Arc<dyn ToolExecutor>,
    options: ExploreOptions,
}

impl ExploreRunner {
    pub fn new(
        llm: Arc<dyn LlmClient>,
        fs_tools: Arc<WorkspaceFsTools>,
        ro_bash: Arc<dyn ToolExecutor>,
        options: ExploreOptions,
    ) -> Self {
        Self {
            llm,
            fs_tools,
            ro_bash,
            options,
        }
    }

    pub async fn run<F>(
        &self,
        args: ExploreArgs,
        cancel: CancellationToken,
        mut on_update: F,
    ) -> ExploreOutcome
    where
        F: FnMut(ExploreUpdate) + Send,
    {
        let started = Instant::now();
        let system_prompt = build_explorer_system_prompt(&args, self.options.vision_enabled);
        let mut tool_defs = vec![
            read_file_tool_definition(),
            glob_tool_definition(),
            grep_tool_definition(),
            bash_tool_definition_with_mode(self.options.allow_network, true),
            report_findings_tool_definition(),
        ];
        if self.options.vision_enabled {
            tool_defs.insert(1, read_image_tool_definition());
        }

        let mut messages = vec![
            ChatMessage::system(system_prompt.clone()),
            ChatMessage::user("Begin your read-only codebase research mission."),
        ];

        let mut loop_detector = ToolLoopDetector::new(3);
        let mut last_prompt_tokens: u64 = 0;
        let mut last_context_tokens: Option<u64> = None;
        let mut last_step_tps: Option<f64> = None;
        let mut total_completion_tokens: u64 = 0;
        let mut total_stream_time = Duration::ZERO;
        let mut last_assistant_text = String::new();
        let mut steps_taken = 0usize;

        let final_tps = |last_step: Option<f64>, total_comp: u64, stream_time: Duration| {
            last_step.or_else(|| compute_tokens_per_sec(total_comp, stream_time))
        };

        let compact_trigger = self
            .options
            .max_context_tokens
            .map(|limit| ((limit as f64) * self.options.compact_threshold_ratio) as u64);

        let mut step = 0usize;
        let mut auto_compact_failed = false;
        loop {
            if let Some(limit) = self.options.max_turns
                && step >= limit
            {
                break;
            }
            if cancel.is_cancelled() {
                return ExploreOutcome {
                    findings: "Exploration cancelled by user.".into(),
                    steps_taken,
                    duration: started.elapsed(),
                    context_tokens: last_context_tokens,
                    tokens_per_sec: final_tps(
                        last_step_tps,
                        total_completion_tokens,
                        total_stream_time,
                    ),
                    cancelled: true,
                    is_error: true,
                };
            }
            steps_taken = step + 1;
            let step_tag = self.format_step_tag(steps_taken);

            // 1. Deduplicate superseded read-only tool outputs and enforce rolling image cap.
            deduplicate_read_only_tool_outputs(&mut messages);
            prune_images_in_history(&mut messages, self.options.max_images_in_context);

            // 2. Auto-compact subagent context if threshold reached.
            if !auto_compact_failed
                && let Some(trigger) = compact_trigger
                && last_prompt_tokens >= trigger
                && messages.len() > 3
            {
                on_update(ExploreUpdate::Status(format!(
                    "{step_tag}: compacting subagent context..."
                )));
                match self
                    .summarize_for_compaction(&messages, cancel.clone(), &step_tag, &mut on_update)
                    .await
                {
                    Ok(summary) => {
                        messages = build_compacted_history(
                            &system_prompt,
                            &summary,
                            Some(&args.mission),
                            &[],
                        );
                        last_prompt_tokens = 0;
                        last_context_tokens = None;
                        last_step_tps = None;
                        loop_detector.reset();
                        on_update(ExploreUpdate::Usage {
                            context_tokens: None,
                            tokens_per_sec: None,
                        });
                    }
                    Err(LlmError::Cancelled) => {
                        return ExploreOutcome {
                            findings: "Exploration cancelled by user.".into(),
                            steps_taken,
                            duration: started.elapsed(),
                            context_tokens: last_context_tokens,
                            tokens_per_sec: final_tps(
                                last_step_tps,
                                total_completion_tokens,
                                total_stream_time,
                            ),
                            cancelled: true,
                            is_error: true,
                        };
                    }
                    Err(_) => {
                        auto_compact_failed = true;
                    }
                }
            }

            let req = ChatRequest {
                model: self.options.model.clone(),
                messages: messages.clone(),
                tools: tool_defs.clone(),
                temperature: self.options.temperature,
                max_tokens: self.options.max_tokens,
            };

            let mut retry_attempt = 0usize;
            let (content, tool_asm, step_usage, step_elapsed, repetition_hit) = loop {
                let stream_started = Instant::now();
                let mut first_token_at: Option<Instant> = None;

                let mut stream = match self.llm.chat_stream(req.clone(), cancel.clone()).await {
                    Ok(s) => s,
                    Err(LlmError::Cancelled) => {
                        return ExploreOutcome {
                            findings: "Exploration cancelled by user.".into(),
                            steps_taken,
                            duration: started.elapsed(),
                            context_tokens: last_context_tokens,
                            tokens_per_sec: final_tps(
                                last_step_tps,
                                total_completion_tokens,
                                total_stream_time,
                            ),
                            cancelled: true,
                            is_error: true,
                        };
                    }
                    Err(err) => {
                        if err.is_transient()
                            && let Some(delay) =
                                self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                        {
                            retry_attempt += 1;
                            on_update(ExploreUpdate::Status(format!(
                                "{step_tag}: transient error, retrying ({retry_attempt}/{}) in {}...",
                                self.options.retry_policy.max_retries,
                                format_backoff(delay),
                            )));
                            if !sleep_with_cancel(delay, &cancel).await {
                                return ExploreOutcome {
                                    findings: "Exploration cancelled by user.".into(),
                                    steps_taken,
                                    duration: started.elapsed(),
                                    context_tokens: last_context_tokens,
                                    tokens_per_sec: final_tps(
                                        last_step_tps,
                                        total_completion_tokens,
                                        total_stream_time,
                                    ),
                                    cancelled: true,
                                    is_error: true,
                                };
                            }
                            continue;
                        }
                        return ExploreOutcome {
                            findings: format!(
                                "Explore subagent LLM error: {}",
                                format_exhausted_error(&err, retry_attempt)
                            ),
                            steps_taken,
                            duration: started.elapsed(),
                            context_tokens: last_context_tokens,
                            tokens_per_sec: final_tps(
                                last_step_tps,
                                total_completion_tokens,
                                total_stream_time,
                            ),
                            cancelled: false,
                            is_error: true,
                        };
                    }
                };

                let mut reasoning = String::new();
                let mut content = String::new();
                let mut tool_asm = ToolCallAssembler::default();
                let mut step_usage: Option<Usage> = None;
                let mut repetition_hit = false;
                let mut stream_err: Option<LlmError> = None;

                while let Some(item) = stream.next().await {
                    match item {
                        Ok(StreamDelta::Reasoning(chunk)) => {
                            first_token_at.get_or_insert_with(Instant::now);
                            reasoning.push_str(&chunk);
                            if detect_streaming_repetition(&reasoning) {
                                repetition_hit = true;
                                break;
                            }
                        }
                        Ok(StreamDelta::Content(chunk)) => {
                            first_token_at.get_or_insert_with(Instant::now);
                            content.push_str(&chunk);
                            if detect_streaming_repetition(&content) {
                                repetition_hit = true;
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
                        Err(err) => {
                            stream_err = Some(err);
                            break;
                        }
                    }
                }

                if let Some(err) = stream_err {
                    if matches!(err, LlmError::Cancelled) {
                        return ExploreOutcome {
                            findings: "Exploration cancelled by user.".into(),
                            steps_taken,
                            duration: started.elapsed(),
                            context_tokens: last_context_tokens,
                            tokens_per_sec: final_tps(
                                last_step_tps,
                                total_completion_tokens,
                                total_stream_time,
                            ),
                            cancelled: true,
                            is_error: true,
                        };
                    }
                    if err.is_transient()
                        && let Some(delay) =
                            self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                    {
                        retry_attempt += 1;
                        on_update(ExploreUpdate::Status(format!(
                            "{step_tag}: transient stream error, retrying ({retry_attempt}/{}) in {}...",
                            self.options.retry_policy.max_retries,
                            format_backoff(delay),
                        )));
                        if !sleep_with_cancel(delay, &cancel).await {
                            return ExploreOutcome {
                                findings: "Exploration cancelled by user.".into(),
                                steps_taken,
                                duration: started.elapsed(),
                                context_tokens: last_context_tokens,
                                tokens_per_sec: final_tps(
                                    last_step_tps,
                                    total_completion_tokens,
                                    total_stream_time,
                                ),
                                cancelled: true,
                                is_error: true,
                            };
                        }
                        continue;
                    }
                    return ExploreOutcome {
                        findings: format!(
                            "Explore subagent stream error: {}",
                            format_exhausted_error(&err, retry_attempt)
                        ),
                        steps_taken,
                        duration: started.elapsed(),
                        context_tokens: last_context_tokens,
                        tokens_per_sec: final_tps(
                            last_step_tps,
                            total_completion_tokens,
                            total_stream_time,
                        ),
                        cancelled: false,
                        is_error: true,
                    };
                }

                let step_elapsed = first_token_at
                    .map(|t| t.elapsed())
                    .filter(|d| !d.is_zero())
                    .unwrap_or_else(|| stream_started.elapsed());
                break (content, tool_asm, step_usage, step_elapsed, repetition_hit);
            };
            total_stream_time += step_elapsed;

            if let Some(u) = step_usage {
                last_prompt_tokens = u.prompt_tokens;
                last_context_tokens = Some(u.prompt_tokens + u.completion_tokens);
                total_completion_tokens += u.completion_tokens;
                let step_tps = compute_step_tokens_per_sec(u.completion_tokens, step_elapsed);
                if step_tps.is_some() {
                    last_step_tps = step_tps;
                }
                on_update(ExploreUpdate::Usage {
                    context_tokens: last_context_tokens,
                    tokens_per_sec: step_tps,
                });
            }

            if repetition_hit {
                on_update(ExploreUpdate::Status(format!(
                    "{step_tag}: repetition detected, nudging subagent..."
                )));
                messages.push(ChatMessage::user(
                    "SYSTEM WARNING: Streaming repetition detected. Stop repeating yourself and either inspect a different file or call `report_findings` with what you know.",
                ));
                step += 1;
                continue;
            }

            if !content.trim().is_empty() {
                last_assistant_text = content.clone();
            }

            let tool_calls = tool_asm.finish();
            if tool_calls.is_empty() {
                // Model concluded with direct text instead of calling `report_findings`.
                let findings = if last_assistant_text.trim().is_empty() {
                    "Explore subagent finished without reporting findings.".to_string()
                } else {
                    last_assistant_text
                };
                return ExploreOutcome {
                    findings,
                    steps_taken,
                    duration: started.elapsed(),
                    context_tokens: last_context_tokens,
                    tokens_per_sec: final_tps(
                        last_step_tps,
                        total_completion_tokens,
                        total_stream_time,
                    ),
                    cancelled: false,
                    is_error: false,
                };
            }

            if loop_detector.observe(&tool_calls) {
                on_update(ExploreUpdate::Status(format!(
                    "{step_tag}: repeated tool loop detected, breaking..."
                )));
                messages.push(ChatMessage::user(
                    "SYSTEM WARNING: You requested the exact same tool call 3 times in a row. Stop looping and either try a different query or call `report_findings` now.",
                ));
                step += 1;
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
            let mut staged_images: Vec<ImageAttachment> = Vec::new();
            let mut reported_findings: Option<String> = None;

            for tc in &tool_calls {
                if cancel.is_cancelled() {
                    return ExploreOutcome {
                        findings: "Exploration cancelled by user.".into(),
                        steps_taken,
                        duration: started.elapsed(),
                        context_tokens: last_context_tokens,
                        tokens_per_sec: final_tps(
                            last_step_tps,
                            total_completion_tokens,
                            total_stream_time,
                        ),
                        cancelled: true,
                        is_error: true,
                    };
                }

                let mut status_cb = |s: String| on_update(ExploreUpdate::Status(s));
                match self
                    .execute_subagent_tool(tc, steps_taken, cancel.clone(), &mut status_cb)
                    .await
                {
                    SubToolOutcome::Result(msg, img) => {
                        staged_results.push(msg);
                        if let Some(att) = img {
                            staged_images.push(*att);
                        }
                    }
                    SubToolOutcome::Reported(findings) => {
                        reported_findings = Some(findings);
                        staged_results.push(ChatMessage::tool_result(
                            tc.id.clone(),
                            "Findings received. Research complete.",
                        ));
                    }
                    SubToolOutcome::Cancelled => {
                        return ExploreOutcome {
                            findings: "Exploration cancelled by user.".into(),
                            steps_taken,
                            duration: started.elapsed(),
                            context_tokens: last_context_tokens,
                            tokens_per_sec: final_tps(
                                last_step_tps,
                                total_completion_tokens,
                                total_stream_time,
                            ),
                            cancelled: true,
                            is_error: true,
                        };
                    }
                }
            }

            messages.push(assistant_msg);
            messages.extend(staged_results);
            if !staged_images.is_empty() {
                messages.push(ChatMessage::user_with_images(&staged_images));
            }

            if let Some(findings) = reported_findings {
                return ExploreOutcome {
                    findings,
                    steps_taken,
                    duration: started.elapsed(),
                    context_tokens: last_context_tokens,
                    tokens_per_sec: final_tps(
                        last_step_tps,
                        total_completion_tokens,
                        total_stream_time,
                    ),
                    cancelled: false,
                    is_error: false,
                };
            }
            step += 1;
        }

        // Hit optional turn budget: return best available summary rather than dropping everything.
        let limit_label = self
            .options
            .max_turns
            .map(|n| format!("{n}-turn"))
            .unwrap_or_else(|| "turn".to_string());
        let fallback = if last_assistant_text.trim().is_empty() {
            format!(
                "Explore subagent reached its {limit_label} limit without calling `report_findings`."
            )
        } else {
            format!(
                "[Reached {limit_label} explore limit; returning latest partial findings]\n\n{}",
                last_assistant_text
            )
        };
        ExploreOutcome {
            findings: fallback,
            steps_taken,
            duration: started.elapsed(),
            context_tokens: last_context_tokens,
            tokens_per_sec: final_tps(last_step_tps, total_completion_tokens, total_stream_time),
            cancelled: false,
            is_error: false,
        }
    }

    fn format_step_tag(&self, step: usize) -> String {
        match self.options.max_turns {
            Some(limit) => format!("step {step}/{limit}"),
            None => format!("step {step}"),
        }
    }

    async fn execute_subagent_tool<F>(
        &self,
        tc: &ToolCall,
        step: usize,
        cancel: CancellationToken,
        on_progress: &mut F,
    ) -> SubToolOutcome
    where
        F: FnMut(String),
    {
        let step_tag = self.format_step_tag(step);
        match tc.function.name.as_str() {
            "report_findings" => match serde_json::from_str::<ReportFindingsArgs>(&tc.function.arguments)
            {
                Ok(args) if !args.findings.trim().is_empty() => {
                    on_progress(format!("{step_tag}: reporting findings"));
                    SubToolOutcome::Reported(args.findings)
                }
                Ok(_) => SubToolOutcome::Result(
                    ChatMessage::tool_result(tc.id.clone(), "Error: `findings` must not be empty."),
                    None,
                ),
                Err(e) => SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!("Error: invalid JSON for report_findings: {e}"),
                    ),
                    None,
                ),
            },
            "read_file" => match serde_json::from_str::<ReadFileArgs>(&tc.function.arguments) {
                Ok(args) => {
                    on_progress(format!("{step_tag}: read {}", args.path));
                    let out = self.fs_tools.read_file(args);
                    SubToolOutcome::Result(
                        ChatMessage::tool_result(tc.id.clone(), out.llm_output),
                        None,
                    )
                }
                Err(e) => SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!("Error: invalid read_file args: {e}"),
                    ),
                    None,
                ),
            },
            "read_image" => {
                if !self.options.vision_enabled {
                    return SubToolOutcome::Result(
                        ChatMessage::tool_result(
                            tc.id.clone(),
                            "Error: read_image is not available because vision is disabled.",
                        ),
                        None,
                    );
                }
                match serde_json::from_str::<ReadImageArgs>(&tc.function.arguments) {
                    Ok(args) => {
                        on_progress(format!("{step_tag}: read_image {}", args.path));
                        let fs_tools = Arc::clone(&self.fs_tools);
                        let limits = self.options.image_limits;
                        let out = match tokio::task::spawn_blocking(move || {
                            fs_tools.read_image(args, limits)
                        })
                        .await
                        {
                            Ok(out) => out,
                            Err(err) => crate::fs_tools::ImageToolOutput {
                                llm_output: format!(
                                    "Error reading image: background task failed ({err})"
                                ),
                                summary: "read_image (error)".into(),
                                attachment: None,
                                is_error: true,
                            },
                        };
                        SubToolOutcome::Result(
                            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
                            out.attachment.map(Box::new),
                        )
                    }
                    Err(e) => SubToolOutcome::Result(
                        ChatMessage::tool_result(
                            tc.id.clone(),
                            format!("Error: invalid read_image args: {e}"),
                        ),
                        None,
                    ),
                }
            }
            "glob" => match serde_json::from_str::<GlobArgs>(&tc.function.arguments) {
                Ok(args) => {
                    on_progress(format!("{step_tag}: glob {}", args.pattern));
                    let out = self.fs_tools.glob(args);
                    SubToolOutcome::Result(
                        ChatMessage::tool_result(tc.id.clone(), out.llm_output),
                        None,
                    )
                }
                Err(e) => SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!("Error: invalid glob args: {e}"),
                    ),
                    None,
                ),
            },
            "grep" => match serde_json::from_str::<GrepArgs>(&tc.function.arguments) {
                Ok(args) => {
                    on_progress(format!("{step_tag}: grep '{}'", args.pattern));
                    let out = self.fs_tools.grep(args);
                    SubToolOutcome::Result(
                        ChatMessage::tool_result(tc.id.clone(), out.llm_output),
                        None,
                    )
                }
                Err(e) => SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!("Error: invalid grep args: {e}"),
                    ),
                    None,
                ),
            },
            "bash" => match serde_json::from_str::<BashToolArgs>(&tc.function.arguments) {
                Ok(args) => {
                    let short: String = args.command.chars().take(48).collect();
                    on_progress(format!("{step_tag}: ro-bash `{short}`"));
                    match self.ro_bash.execute_bash(args, cancel).await {
                        Ok(out) if out.status == ToolRunStatus::Cancelled => {
                            SubToolOutcome::Cancelled
                        }
                        Ok(out) => SubToolOutcome::Result(
                            ChatMessage::tool_result(tc.id.clone(), out.llm_output),
                            None,
                        ),
                        Err(e) => SubToolOutcome::Result(
                            ChatMessage::tool_result(
                                tc.id.clone(),
                                format!("Error executing read-only bash: {e}"),
                            ),
                            None,
                        ),
                    }
                }
                Err(e) => SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!("Error: invalid bash args: {e}"),
                    ),
                    None,
                ),
            },
            other => {
                let avail = if self.options.vision_enabled {
                    "read_file, read_image, glob, grep, bash (read-only), report_findings"
                } else {
                    "read_file, glob, grep, bash (read-only), report_findings"
                };
                SubToolOutcome::Result(
                    ChatMessage::tool_result(
                        tc.id.clone(),
                        format!(
                            "Error: tool '{other}' is not available in read-only explore mode. Available tools: {avail}."
                        ),
                    ),
                    None,
                )
            }
        }
    }

    async fn summarize_for_compaction<F>(
        &self,
        messages: &[ChatMessage],
        cancel: CancellationToken,
        step_tag: &str,
        on_update: &mut F,
    ) -> Result<String, LlmError>
    where
        F: FnMut(ExploreUpdate),
    {
        let mut req_msgs = messages.to_vec();
        strip_images_for_compaction(&mut req_msgs);
        append_compaction_instruction(&mut req_msgs, COMPACTION_SYSTEM_INSTRUCTION);
        let req = ChatRequest {
            model: self.options.model.clone(),
            messages: req_msgs,
            tools: Vec::new(), // Tool-free summarization
            temperature: self.options.temperature,
            max_tokens: self.options.max_tokens,
        };
        let mut retry_attempt = 0usize;
        loop {
            let mut stream = match self.llm.chat_stream(req.clone(), cancel.clone()).await {
                Ok(s) => s,
                Err(err) => {
                    if err.is_transient()
                        && let Some(delay) =
                            self.options.retry_policy.delay_for_retry(retry_attempt + 1)
                    {
                        retry_attempt += 1;
                        on_update(ExploreUpdate::Status(format!(
                            "{step_tag}: compaction transient error, retrying ({retry_attempt}/{}) in {}...",
                            self.options.retry_policy.max_retries,
                            format_backoff(delay),
                        )));
                        if !sleep_with_cancel(delay, &cancel).await {
                            return Err(LlmError::Cancelled);
                        }
                        continue;
                    }
                    return Err(err);
                }
            };

            let mut out = String::new();
            let mut reasoning = String::new();
            let mut tool_asm = ToolCallAssembler::default();
            let mut finish_reason: Option<String> = None;
            let mut completion_tokens: Option<u64> = None;
            let mut stream_err: Option<LlmError> = None;

            while let Some(item) = stream.next().await {
                match item {
                    Ok(StreamDelta::Content(c)) => {
                        out.push_str(&c);
                        if detect_streaming_repetition(&out) {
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
                    on_update(ExploreUpdate::Status(format!(
                        "{step_tag}: compaction transient stream error, retrying ({retry_attempt}/{}) in {}...",
                        self.options.retry_policy.max_retries,
                        format_backoff(delay),
                    )));
                    if !sleep_with_cancel(delay, &cancel).await {
                        return Err(LlmError::Cancelled);
                    }
                    continue;
                }
                return Err(err);
            }

            if out.trim().is_empty() {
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
            return Ok(out);
        }
    }
}

enum SubToolOutcome {
    Result(ChatMessage, Option<Box<ImageAttachment>>),
    Reported(String),
    Cancelled,
}

fn build_explorer_system_prompt(args: &ExploreArgs, vision_enabled: bool) -> String {
    let mut prompt = format!(
        "You are a focused, READ-ONLY codebase exploration subagent.\n\
         Your mission is to investigate the workspace thoroughly and return a concise, factual report.\n\n\
         MISSION: {}\n\n",
        args.mission
    );
    if !args.files.is_empty() {
        prompt.push_str(&format!(
            "Likely relevant files to start with: {}\n\n",
            args.files.join(", ")
        ));
    }
    let read_tools = if vision_enabled {
        "`glob`, `grep`, `read_file`, `read_image`, and read-only `bash`"
    } else {
        "`glob`, `grep`, `read_file`, and read-only `bash`"
    };
    prompt.push_str(&format!(
        "RULES:\n\
         1. Use {read_tools} (e.g. `git log`, `git diff`) to gather verified facts.\n\
         2. Do NOT attempt to modify files—`/work` is strictly read-only.\n\
         3. Cite exact file paths and line numbers/symbols you verified.\n\
         4. As soon as you have a complete answer, call `report_findings` with your structured report to finish."
    ));
    prompt
}

pub fn explore_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "explore".into(),
            description: "Spawn a read-only subagent with its own context window to search, inspect, and summarize multi-file questions across the codebase without bloating your main conversation.".into(),
            parameters: json!({
                "type": "object",
                "required": ["mission"],
                "properties": {
                    "mission": {
                        "type": "string",
                        "description": "Concrete research question or analysis task for the read-only explorer subagent."
                    },
                    "files": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional starting file paths or directories to focus the search."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

fn report_findings_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".into(),
        function: ToolFunctionDef {
            name: "report_findings".into(),
            description: "Conclude exploration and return your concise, verified report to the parent agent.".into(),
            parameters: json!({
                "type": "object",
                "required": ["findings"],
                "properties": {
                    "findings": {
                        "type": "string",
                        "description": "Comprehensive, concise report answering the research mission with verified file paths and facts."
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
    use std::collections::VecDeque;
    use std::sync::Mutex;

    use async_trait::async_trait;

    use crate::llm::DeltaStream;
    use crate::sandbox::{SandboxError, ToolExecutionOutput};
    use crate::skills::SkillRegistry;

    struct NoopExecutor;

    #[async_trait]
    impl ToolExecutor for NoopExecutor {
        async fn execute_bash(
            &self,
            args: BashToolArgs,
            _cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput, SandboxError> {
            Ok(ToolExecutionOutput {
                command: args.command,
                status: ToolRunStatus::Success,
                exit_code: Some(0),
                duration: Duration::from_millis(1),
                llm_output: "ok".into(),
                display_output: "ok".into(),
                truncated: false,
            })
        }
    }

    enum ScriptedCall {
        ImmediateErr(LlmError),
        Stream(Vec<Result<StreamDelta, LlmError>>),
    }

    struct ScriptedLlm {
        calls: Mutex<VecDeque<ScriptedCall>>,
        seen_calls: Mutex<usize>,
    }

    impl ScriptedLlm {
        fn new(calls: Vec<ScriptedCall>) -> Self {
            Self {
                calls: Mutex::new(calls.into()),
                seen_calls: Mutex::new(0),
            }
        }

        fn call_count(&self) -> usize {
            *self.seen_calls.lock().unwrap()
        }
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn list_models(&self) -> Result<Vec<String>, LlmError> {
            Ok(vec!["test-model".into()])
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            _cancel: CancellationToken,
        ) -> Result<DeltaStream, LlmError> {
            *self.seen_calls.lock().unwrap() += 1;
            let next = self
                .calls
                .lock()
                .unwrap()
                .pop_front()
                .expect("unexpected extra chat_stream call");
            match next {
                ScriptedCall::ImmediateErr(err) => Err(err),
                ScriptedCall::Stream(items) => Ok(Box::pin(futures_util::stream::iter(items))),
            }
        }
    }

    fn fast_explore_options(retry_policy: RetryPolicy) -> ExploreOptions {
        ExploreOptions {
            model: "test-model".into(),
            temperature: None,
            max_tokens: None,
            max_turns: Some(5),
            allow_network: false,
            max_context_tokens: None,
            compact_threshold_ratio: 0.75,
            vision_enabled: false,
            image_limits: ImageLimits::default(),
            max_images_in_context: 4,
            retry_policy,
        }
    }

    #[tokio::test]
    async fn explore_retries_transient_stream_error_and_preserves_prior_steps() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("hello.txt"), "world\n").unwrap();

        let llm = Arc::new(ScriptedLlm::new(vec![
            // Step 1: read hello.txt
            ScriptedCall::Stream(vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("tc_1".into()),
                name: Some("read_file".into()),
                arguments: Some(r#"{"path":"hello.txt"}"#.into()),
            })]),
            // Step 2, attempt 1: partial reasoning then transient mid-stream 503
            ScriptedCall::Stream(vec![
                Ok(StreamDelta::Reasoning("halfway thinking...".into())),
                Err(LlmError::ApiStatus {
                    status: 503,
                    body: "temporarily unavailable".into(),
                }),
            ]),
            // Step 2, attempt 2: succeeds cleanly with report_findings
            ScriptedCall::Stream(vec![Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some("tc_2".into()),
                name: Some("report_findings".into()),
                arguments: Some(r#"{"findings":"hello.txt contains world"}"#.into()),
            })]),
        ]));

        let runner = ExploreRunner::new(
            llm.clone(),
            Arc::new(WorkspaceFsTools::new(
                dir.path().to_path_buf(),
                Arc::new(SkillRegistry::default()),
            )),
            Arc::new(NoopExecutor),
            fast_explore_options(RetryPolicy {
                max_retries: 2,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(4),
            }),
        );

        let mut statuses = Vec::new();
        let outcome = runner
            .run(
                ExploreArgs {
                    mission: "Inspect hello.txt".into(),
                    files: vec![],
                },
                CancellationToken::new(),
                |u| {
                    if let ExploreUpdate::Status(s) = u {
                        statuses.push(s);
                    }
                },
            )
            .await;

        assert!(!outcome.is_error, "expected recovery, got: {}", outcome.findings);
        assert_eq!(outcome.findings, "hello.txt contains world");
        assert_eq!(
            outcome.steps_taken, 2,
            "retrying a transient error must not consume an extra step"
        );
        assert_eq!(llm.call_count(), 3);
        assert!(
            statuses.iter().any(|s| s.contains("retrying (1/2)")),
            "expected retry status update, got: {statuses:?}"
        );
    }

    #[tokio::test]
    async fn explore_does_not_retry_non_transient_error() {
        let dir = tempfile::tempdir().unwrap();
        let llm = Arc::new(ScriptedLlm::new(vec![ScriptedCall::ImmediateErr(
            LlmError::ApiStatus {
                status: 400,
                body: "bad request".into(),
            },
        )]));

        let runner = ExploreRunner::new(
            llm.clone(),
            Arc::new(WorkspaceFsTools::new(
                dir.path().to_path_buf(),
                Arc::new(SkillRegistry::default()),
            )),
            Arc::new(NoopExecutor),
            fast_explore_options(RetryPolicy {
                max_retries: 3,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(4),
            }),
        );

        let outcome = runner
            .run(
                ExploreArgs {
                    mission: "Check".into(),
                    files: vec![],
                },
                CancellationToken::new(),
                |_| {},
            )
            .await;

        assert!(outcome.is_error);
        assert_eq!(llm.call_count(), 1, "HTTP 400 must fail immediately without retries");
        assert!(outcome.findings.contains("HTTP 400"));
        assert!(!outcome.findings.contains("after "));
    }

    #[tokio::test]
    async fn explore_reports_retry_count_when_transient_errors_exhaust_budget() {
        let dir = tempfile::tempdir().unwrap();
        let llm = Arc::new(ScriptedLlm::new(vec![
            ScriptedCall::Stream(vec![Err(LlmError::ApiStatus {
                status: 503,
                body: "overloaded".into(),
            })]),
            ScriptedCall::Stream(vec![Err(LlmError::ApiStatus {
                status: 503,
                body: "overloaded".into(),
            })]),
            ScriptedCall::Stream(vec![Err(LlmError::ApiStatus {
                status: 503,
                body: "overloaded".into(),
            })]),
        ]));

        let runner = ExploreRunner::new(
            llm.clone(),
            Arc::new(WorkspaceFsTools::new(
                dir.path().to_path_buf(),
                Arc::new(SkillRegistry::default()),
            )),
            Arc::new(NoopExecutor),
            fast_explore_options(RetryPolicy {
                max_retries: 2,
                initial_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(4),
            }),
        );

        let outcome = runner
            .run(
                ExploreArgs {
                    mission: "Check".into(),
                    files: vec![],
                },
                CancellationToken::new(),
                |_| {},
            )
            .await;

        assert!(outcome.is_error);
        assert_eq!(llm.call_count(), 3);
        assert!(
            outcome.findings.contains("(after 2 retries)"),
            "expected retry count in findings: {}",
            outcome.findings
        );
    }

    #[tokio::test]
    async fn explore_cancels_immediately_during_retry_backoff() {
        let dir = tempfile::tempdir().unwrap();
        let llm = Arc::new(ScriptedLlm::new(vec![ScriptedCall::ImmediateErr(
            LlmError::ApiStatus {
                status: 503,
                body: "overloaded".into(),
            },
        )]));

        let runner = ExploreRunner::new(
            llm.clone(),
            Arc::new(WorkspaceFsTools::new(
                dir.path().to_path_buf(),
                Arc::new(SkillRegistry::default()),
            )),
            Arc::new(NoopExecutor),
            fast_explore_options(RetryPolicy {
                max_retries: 2,
                initial_backoff: Duration::from_secs(30),
                max_backoff: Duration::from_secs(30),
            }),
        );

        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(25)).await;
            cancel_clone.cancel();
        });

        let started = Instant::now();
        let outcome = runner
            .run(
                ExploreArgs {
                    mission: "Check".into(),
                    files: vec![],
                },
                cancel,
                |_| {},
            )
            .await;

        assert!(outcome.cancelled);
        assert!(outcome.is_error);
        assert_eq!(llm.call_count(), 1);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "cancellation during backoff should abort immediately"
        );
    }
}
