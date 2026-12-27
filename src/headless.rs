//! Non-interactive (headless) agent runner for one-shot CLI invocations and persistent
//! control-plane broker workers.
//!
//! Deliberately decoupled from `ratatui` / `crossterm` so headless execution requires no TTY
//! and stays cleanly testable with in-memory or local Unix-socket brokers.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::agent::{
    Agent, AgentEvent, AgentOptions, AgentToolbox, PromptSubmission, UiCommand,
    generate_session_title,
};
use crate::broker::control::{
    BrokerCommand, CommandErrorCode, ControlBrokerClient, ControlBrokerSender, WorkerState,
};
use crate::broker::{
    AgentBroker, BrokerAgentState, BrokerHandle, BrokerSessionInfo, BrokerSnapshot,
    DEFAULT_BROKER_SHUTDOWN_TIMEOUT, ResumeCommandSpec,
};
use crate::fs_tools::WorkspaceFsTools;
use crate::llm::LlmClient;
use crate::question::{QuestionItem, QuestionPrompter, QuestionResponse};
use crate::sandbox::ToolExecutor;
use crate::session::{LoadedSession, SessionStore, SessionWriter};
use crate::skills::SkillRegistry;
use crate::status::StatusUpdate;
use crate::webfetch::WebFetcher;

/// Exit summary returned by [`run_headless`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HeadlessOutcome {
    /// Process exit code (`0` on completed one-shot or broker `shutdown`, non-zero on error/blocked/failed/signal).
    pub exit_code: i32,
    /// Final `status_update.message` in one-shot mode (printed to `stdout` by `main.rs`).
    pub final_output: Option<String>,
    /// Persisted session ID if at least one turn was flushed to disk.
    pub saved_session_id: Option<String>,
}

/// Launch configuration for [`run_headless`].
pub struct HeadlessLaunchConfig {
    pub llm: Arc<dyn LlmClient>,
    pub bash: Arc<dyn ToolExecutor>,
    pub ro_bash: Option<Arc<dyn ToolExecutor>>,
    pub fs_tools: Option<Arc<WorkspaceFsTools>>,
    pub webfetch: Option<Arc<dyn WebFetcher>>,
    pub skills: Arc<SkillRegistry>,
    pub agent_opts: AgentOptions,
    pub workspace: PathBuf,
    pub session_store: Arc<dyn SessionStore>,
    pub resumed_session: Option<(LoadedSession, Box<dyn SessionWriter>)>,
    pub initial_prompt: Option<String>,
    pub control_broker: Option<ControlBrokerClient>,
    /// Optional passive observer broker (e.g. Herdr) — strictly read-only lifecycle notifications.
    pub passive_broker: Option<Arc<dyn AgentBroker>>,
    pub resume_spec: ResumeCommandSpec,
    /// When true, emit concise lifecycle/error diagnostics to stderr (disable in unit tests).
    pub log_to_stderr: bool,
    /// External cancellation token (wired to OS signals in `main.rs` or test cancellation).
    pub shutdown_signal: CancellationToken,
}

struct PendingQuestionRequest {
    call_id: String,
    questions: Vec<QuestionItem>,
    reply_tx: oneshot::Sender<QuestionResponse>,
}

struct BrokerQuestionPrompter {
    tx: mpsc::UnboundedSender<PendingQuestionRequest>,
}

#[async_trait]
impl QuestionPrompter for BrokerQuestionPrompter {
    async fn ask(
        &self,
        call_id: String,
        questions: Vec<QuestionItem>,
        cancel: CancellationToken,
    ) -> QuestionResponse {
        let (reply_tx, reply_rx) = oneshot::channel();
        if self
            .tx
            .send(PendingQuestionRequest {
                call_id,
                questions,
                reply_tx,
            })
            .is_err()
        {
            return QuestionResponse::Cancelled;
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => QuestionResponse::Cancelled,
            res = reply_rx => res.unwrap_or(QuestionResponse::Cancelled),
        }
    }
}

struct ActiveQuestion {
    call_id: String,
    summary_hint: Option<String>,
    reply_tx: oneshot::Sender<QuestionResponse>,
}

/// Run the agent in non-interactive mode (either one-shot or persistent control-plane broker worker).
pub async fn run_headless(mut cfg: HeadlessLaunchConfig) -> anyhow::Result<HeadlessOutcome> {
    let has_control_broker = cfg.control_broker.is_some();
    if !has_control_broker && cfg.initial_prompt.is_none() {
        anyhow::bail!(
            "non-interactive mode without a control broker requires an initial prompt (--prompt, positional PROMPT, or piped stdin)"
        );
    }

    cfg.agent_opts.non_interactive = true;

    let (q_tx, mut q_rx) = mpsc::unbounded_channel::<PendingQuestionRequest>();
    let prompter: Option<Arc<dyn QuestionPrompter>> = if has_control_broker {
        Some(Arc::new(BrokerQuestionPrompter { tx: q_tx }))
    } else {
        None
    };

    let mut agent = Agent::with_toolbox(
        Arc::clone(&cfg.llm),
        AgentToolbox {
            bash: Arc::clone(&cfg.bash),
            ro_bash: cfg.ro_bash.clone(),
            fs_tools: cfg.fs_tools.clone(),
            webfetch: cfg.webfetch.clone(),
            prompter,
            skills: Arc::clone(&cfg.skills),
        },
        cfg.agent_opts.clone(),
    );

    let mut current_session_id: Option<String> = None;
    let mut session_persisted = false;
    if let Some((loaded, writer)) = cfg.resumed_session.take() {
        current_session_id = Some(loaded.id.clone());
        session_persisted = true;
        agent.restore_session(&loaded, Arc::clone(&cfg.session_store), cfg.workspace.clone(), writer);
    } else {
        match cfg
            .session_store
            .create_session(&cfg.workspace, &cfg.agent_opts.model)
        {
            Ok(writer) => {
                current_session_id = writer.session_id().map(String::from);
                session_persisted = writer.has_persisted_turns();
                agent.attach_session(Arc::clone(&cfg.session_store), cfg.workspace.clone(), writer);
            }
            Err(err) => {
                if cfg.log_to_stderr {
                    eprintln!("[agent] Warning: failed to initialize session store: {err}");
                }
            }
        }
    }

    let (control_tx, mut control_rx, control_guard) = match cfg.control_broker.take() {
        Some(client) => {
            let (tx, rx, guard) = client.split();
            (Some(tx), Some(rx), Some(guard))
        }
        None => (None, None, None),
    };

    let mut passive_broker = cfg
        .passive_broker
        .map(BrokerHandle::spawn)
        .unwrap_or_else(BrokerHandle::noop);

    let active_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::new(Mutex::new(None));
    let (ui_cmd_tx, mut ui_cmd_rx) = mpsc::channel::<UiCommand>(16);
    let (ev_tx, mut ev_rx) = mpsc::channel::<AgentEvent>(128);

    let worker_cancel_slot = Arc::clone(&active_cancel);
    let llm_for_title = Arc::clone(&cfg.llm);
    let allow_bg_title = has_control_broker;
    let worker_handle = tokio::spawn(async move {
        let (title_tx, mut title_rx) = mpsc::unbounded_channel::<(String, String)>();
        let mut title_cancel: Option<CancellationToken> = None;

        loop {
            tokio::select! {
                biased;
                maybe_cmd = ui_cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        if let Some(tok) = title_cancel.take() {
                            tok.cancel();
                        }
                        break;
                    };
                    match cmd {
                        UiCommand::SubmitPrompt(sub) => {
                            if let Some(tok) = title_cancel.take() {
                                tok.cancel();
                            }
                            let cancel = {
                                let mut guard = worker_cancel_slot.lock().unwrap();
                                let tok = CancellationToken::new();
                                *guard = Some(tok.clone());
                                tok
                            };
                            agent.run_submission(sub, cancel, &ev_tx).await;
                            *worker_cancel_slot.lock().unwrap() = None;
                            if allow_bg_title && let Some(job) = agent.take_pending_title_job() {
                                let tok = CancellationToken::new();
                                title_cancel = Some(tok.clone());
                                let sid = job.session_id.clone();
                                let llm_bg = Arc::clone(&llm_for_title);
                                let tx_bg = title_tx.clone();
                                tokio::spawn(async move {
                                    if let Some(title) = generate_session_title(llm_bg, job, tok).await {
                                        let _ = tx_bg.send((sid, title));
                                    }
                                });
                            }
                        }
                        UiCommand::Shutdown => {
                            if let Some(tok) = title_cancel.take() {
                                tok.cancel();
                            }
                            break;
                        }
                        _ => {}
                    }
                }
                Some((expected_sid, title)) = title_rx.recv() => {
                    agent
                        .set_session_title(&title, false, Some(&expected_sid), &ev_tx)
                        .await;
                }
            }
        }
        agent.persisted_session_id()
    });

    let mut worker_state = WorkerState::Idle;
    let mut active_prompt_id: Option<String> = None;
    let mut active_question: Option<ActiveQuestion> = None;
    let mut last_status: Option<StatusUpdate> = None;
    let mut last_turn_error: Option<String> = None;
    let mut turn_was_cancelled = false;
    let mut err_seq: u64 = 0;
    let mut cancel_seq: u64 = 0;
    let exit_code: i32;
    let mut release_passive = true;

    let publish_passive = |passive: &mut BrokerHandle,
                           state: WorkerState,
                           msg: Option<String>,
                           session_id: Option<&str>,
                           persisted: bool| {
        let broker_state = match state {
            WorkerState::Idle => BrokerAgentState::Idle,
            WorkerState::Working => BrokerAgentState::Working,
            WorkerState::Blocked => BrokerAgentState::Blocked,
        };
        let session = if persisted {
            session_id.map(|id| BrokerSessionInfo {
                session_id: id.to_string(),
                resume_argv: cfg
                    .resume_spec
                    .build_resume_argv(id, Some(&cfg.agent_opts.model)),
            })
        } else {
            None
        };
        passive.publish(BrokerSnapshot {
            state: broker_state,
            message: msg,
            session,
            relaunch_argv: cfg
                .resume_spec
                .build_relaunch_argv(Some(&cfg.agent_opts.model)),
        });
    };

    // Submit optional initial prompt immediately.
    if let Some(prompt) = cfg.initial_prompt.take() {
        worker_state = WorkerState::Working;
        if let Some(tx) = &control_tx {
            tx.set_state(
                WorkerState::Working,
                if session_persisted {
                    current_session_id.clone()
                } else {
                    None
                },
            );
        }
        publish_passive(
            &mut passive_broker,
            worker_state,
            None,
            current_session_id.as_deref(),
            session_persisted,
        );
        let _ = ui_cmd_tx
            .send(UiCommand::SubmitPrompt(PromptSubmission::plain(prompt)))
            .await;
    } else {
        publish_passive(
            &mut passive_broker,
            worker_state,
            None,
            current_session_id.as_deref(),
            session_persisted,
        );
    }

    loop {
        tokio::select! {
            biased;
            _ = cfg.shutdown_signal.cancelled() => {
                release_passive = false;
                if let Some(q) = active_question.take() {
                    if let Some(tx) = &control_tx {
                        tx.clear_question(q.call_id);
                    }
                    let _ = q.reply_tx.send(QuestionResponse::Cancelled);
                }
                cancel_active_turn(&active_cancel);
                exit_code = 130;
                break;
            }
            Some(ev) = ev_rx.recv() => {
                match ev {
                    AgentEvent::TurnStarted => {
                        last_status = None;
                        last_turn_error = None;
                        turn_was_cancelled = false;
                        if active_question.is_none() {
                            worker_state = WorkerState::Working;
                            if let Some(tx) = &control_tx {
                                tx.set_state(
                                    WorkerState::Working,
                                    if session_persisted {
                                        current_session_id.clone()
                                    } else {
                                        None
                                    },
                                );
                            }
                            publish_passive(
                                &mut passive_broker,
                                worker_state,
                                None,
                                current_session_id.as_deref(),
                                session_persisted,
                            );
                        }
                    }
                    AgentEvent::SessionChanged { session_id, persisted } => {
                        current_session_id = session_id;
                        session_persisted = persisted;
                        if persisted && let Some(tx) = &control_tx {
                            tx.set_session(current_session_id.clone());
                        }
                        publish_passive(
                            &mut passive_broker,
                            worker_state,
                            active_question.as_ref().and_then(|q| q.summary_hint.clone()),
                            current_session_id.as_deref(),
                            session_persisted,
                        );
                    }
                    AgentEvent::StatusUpdated(update) => {
                        last_status = Some(update.clone());
                        if let Some(tx) = &control_tx {
                            tx.report_status(
                                update,
                                active_prompt_id.clone(),
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                    }
                    AgentEvent::TurnError(err) => {
                        if cfg.log_to_stderr {
                            eprintln!("[agent] Turn error: {err}");
                        }
                        last_turn_error = Some(err.clone());
                        if let Some(tx) = &control_tx {
                            err_seq += 1;
                            tx.report_turn_error(
                                format!("err-{err_seq}"),
                                active_prompt_id.clone(),
                                err,
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                    }
                    AgentEvent::MaxTurnsReached(limit) => {
                        let msg = format!(
                            "Reached max agentic tool turns ({limit}) without calling `status_update`."
                        );
                        if cfg.log_to_stderr {
                            eprintln!("[agent] {msg}");
                        }
                        last_turn_error = Some(msg.clone());
                        if let Some(tx) = &control_tx {
                            err_seq += 1;
                            tx.report_turn_error(
                                format!("err-{err_seq}"),
                                active_prompt_id.clone(),
                                msg,
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                    }
                    AgentEvent::TurnCancelled => {
                        turn_was_cancelled = true;
                        if cfg.log_to_stderr {
                            eprintln!("[agent] Turn cancelled.");
                        }
                        if let Some(tx) = &control_tx {
                            cancel_seq += 1;
                            tx.report_turn_cancelled(
                                format!("cancel-{cancel_seq}"),
                                active_prompt_id.clone(),
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                    }
                    AgentEvent::SessionWarning(warn) => {
                        if cfg.log_to_stderr {
                            eprintln!("[agent] Session warning: {warn}");
                        }
                    }
                    AgentEvent::TurnFinished => {
                        if let Some(q) = active_question.take()
                            && let Some(tx) = &control_tx
                        {
                            tx.clear_question(q.call_id);
                        }
                        active_prompt_id = None;
                        worker_state = WorkerState::Idle;
                        if let Some(tx) = &control_tx {
                            tx.set_state(
                                WorkerState::Idle,
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                        publish_passive(
                            &mut passive_broker,
                            worker_state,
                            None,
                            current_session_id.as_deref(),
                            session_persisted,
                        );

                        if !has_control_broker {
                            exit_code = if let Some(status) = &last_status {
                                if status.status.is_success() { 0 } else { 1 }
                            } else if turn_was_cancelled {
                                130
                            } else {
                                1
                            };
                            break;
                        }
                    }
                    _ => {}
                }
            }
            Some(req) = q_rx.recv() => {
                let summary_hint = req
                    .questions
                    .first()
                    .map(|q| format!("{}: {}", q.header, q.question));
                worker_state = WorkerState::Blocked;
                if let Some(tx) = &control_tx {
                    tx.set_state(
                        WorkerState::Blocked,
                        if session_persisted {
                            current_session_id.clone()
                        } else {
                            None
                        },
                    );
                    tx.ask_question(req.call_id.clone(), active_prompt_id.clone(), req.questions);
                }
                publish_passive(
                    &mut passive_broker,
                    worker_state,
                    summary_hint.clone(),
                    current_session_id.as_deref(),
                    session_persisted,
                );
                active_question = Some(ActiveQuestion {
                    call_id: req.call_id,
                    summary_hint,
                    reply_tx: req.reply_tx,
                });
            }
            Some(cmd) = recv_broker_cmd(&mut control_rx) => {
                match cmd {
                    BrokerCommand::Prompt { id, prompt } => {
                        if worker_state != WorkerState::Idle {
                            if let Some(tx) = &control_tx {
                                tx.send_command_error(
                                    id,
                                    CommandErrorCode::Busy,
                                    "worker is busy; send cancel first or wait for idle",
                                );
                            }
                            continue;
                        }
                        let trimmed = prompt.trim();
                        if trimmed.is_empty() {
                            if let Some(tx) = &control_tx {
                                tx.send_command_error(
                                    id,
                                    CommandErrorCode::InvalidCommand,
                                    "prompt must not be empty",
                                );
                            }
                            continue;
                        }
                        if let Some(tx) = &control_tx {
                            if let Some(req_id) = id.clone() {
                                tx.send_command_ack(req_id);
                            }
                            tx.clear_unacked_outcome();
                            tx.set_state(
                                WorkerState::Working,
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                        active_prompt_id = id;
                        worker_state = WorkerState::Working;
                        publish_passive(
                            &mut passive_broker,
                            worker_state,
                            None,
                            current_session_id.as_deref(),
                            session_persisted,
                        );
                        if ui_cmd_tx
                            .send(UiCommand::SubmitPrompt(PromptSubmission::plain(trimmed)))
                            .await
                            .is_err()
                        {
                            exit_code = 1;
                            break;
                        }
                    }
                    BrokerCommand::QuestionAnswer {
                        id,
                        answers,
                        dismissed,
                    } => {
                        let matches_active = active_question
                            .as_ref()
                            .is_some_and(|q| q.call_id == id);
                        if !matches_active {
                            if let Some(tx) = &control_tx {
                                tx.send_command_error(
                                    Some(id),
                                    CommandErrorCode::NoActiveQuestion,
                                    "no active question matches the provided id",
                                );
                            }
                            continue;
                        }
                        let q = active_question.take().unwrap();
                        if let Some(tx) = &control_tx {
                            tx.send_command_ack(q.call_id.clone());
                            tx.clear_question(q.call_id);
                            tx.set_state(
                                WorkerState::Working,
                                if session_persisted {
                                    current_session_id.clone()
                                } else {
                                    None
                                },
                            );
                        }
                        worker_state = WorkerState::Working;
                        publish_passive(
                            &mut passive_broker,
                            worker_state,
                            None,
                            current_session_id.as_deref(),
                            session_persisted,
                        );
                        let resp = if dismissed {
                            QuestionResponse::Dismissed
                        } else {
                            QuestionResponse::Answered(answers)
                        };
                        let _ = q.reply_tx.send(resp);
                    }
                    BrokerCommand::Cancel { id } => {
                        if let Some(tx) = &control_tx
                            && let Some(req_id) = id
                        {
                            tx.send_command_ack(req_id);
                        }
                        if let Some(q) = active_question.take() {
                            if let Some(tx) = &control_tx {
                                tx.clear_question(q.call_id);
                            }
                            let _ = q.reply_tx.send(QuestionResponse::Cancelled);
                        }
                        cancel_active_turn(&active_cancel);
                    }
                    BrokerCommand::Shutdown { id } => {
                        if let Some(tx) = &control_tx
                            && let Some(req_id) = id
                        {
                            tx.send_command_ack(req_id);
                        }
                        if let Some(q) = active_question.take() {
                            if let Some(tx) = &control_tx {
                                tx.clear_question(q.call_id);
                            }
                            let _ = q.reply_tx.send(QuestionResponse::Cancelled);
                        }
                        cancel_active_turn(&active_cancel);
                        exit_code = 0;
                        break;
                    }
                    BrokerCommand::Ack { .. } => {
                        // Handled inside the control broker client task; ignore if sent directly in tests.
                    }
                }
            }
        }
    }

    // Drain cleanly: stop agent worker so any in-progress turn commits/flushes its JSONL log.
    let _ = ui_cmd_tx.send(UiCommand::Shutdown).await;
    drop(ui_cmd_tx);
    let saved_session_id = match tokio::time::timeout(Duration::from_secs(3), worker_handle).await {
        Ok(Ok(id)) => id,
        _ => {
            if session_persisted {
                current_session_id
            } else {
                None
            }
        }
    };

    if let Some(guard) = control_guard {
        guard.close(Duration::from_millis(400)).await;
    }
    passive_broker
        .shutdown(release_passive, DEFAULT_BROKER_SHUTDOWN_TIMEOUT)
        .await;

    let final_output = if !has_control_broker {
        last_status.map(|u| u.message)
    } else {
        None
    };

    // Suppress unused warning on last_turn_error while keeping diagnostics clear.
    let _ = last_turn_error;

    Ok(HeadlessOutcome {
        exit_code,
        final_output,
        saved_session_id,
    })
}

async fn recv_broker_cmd(
    rx: &mut Option<mpsc::UnboundedReceiver<BrokerCommand>>,
) -> Option<BrokerCommand> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

fn cancel_active_turn(slot: &Mutex<Option<CancellationToken>>) {
    if let Some(tok) = slot.lock().unwrap().as_ref() {
        tok.cancel();
    }
}

/// Ensure [`ControlBrokerSender`] stays referenced in unit tests and downstream callers.
#[allow(dead_code)]
fn _assert_sender_send(_s: &ControlBrokerSender) {}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::broker::control::ControlOutbound;
    use crate::llm::{ChatRequest, DeltaStream, LlmError, StreamDelta};
    use crate::question::QuestionAnswer;
    use crate::sandbox::{BashToolArgs, SandboxError, ToolExecutionOutput, ToolRunStatus};
    use crate::session::NoopSessionStore;
    use crate::status::StatusKind;
    use std::sync::Mutex as StdMutex;

    struct ScriptedLlm {
        responses: StdMutex<Vec<Vec<Result<StreamDelta, LlmError>>>>,
        seen_tools: StdMutex<Vec<Vec<String>>>,
    }

    impl ScriptedLlm {
        fn new(responses: Vec<Vec<Result<StreamDelta, LlmError>>>) -> Self {
            Self {
                responses: StdMutex::new(responses),
                seen_tools: StdMutex::new(Vec::new()),
            }
        }

        fn seen_tool_names(&self) -> Vec<Vec<String>> {
            self.seen_tools.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl LlmClient for ScriptedLlm {
        async fn list_models(&self) -> Result<Vec<String>, LlmError> {
            Ok(vec!["test-model".into()])
        }

        async fn chat_stream(
            &self,
            request: ChatRequest,
            _cancel: CancellationToken,
        ) -> Result<DeltaStream, LlmError> {
            let names = request
                .tools
                .iter()
                .map(|t| t.function.name.clone())
                .collect();
            self.seen_tools.lock().unwrap().push(names);
            let mut guard = self.responses.lock().unwrap();
            let batch = if guard.is_empty() {
                vec![]
            } else {
                guard.remove(0)
            };
            Ok(Box::pin(futures_util::stream::iter(batch)))
        }
    }

    struct DummyBash;

    #[async_trait]
    impl ToolExecutor for DummyBash {
        async fn execute_bash(
            &self,
            args: BashToolArgs,
            _cancel: CancellationToken,
        ) -> Result<ToolExecutionOutput, SandboxError> {
            Ok(ToolExecutionOutput {
                command: args.command,
                status: ToolRunStatus::Success,
                exit_code: Some(0),
                duration: Duration::from_millis(5),
                display_output: "ok".into(),
                llm_output: "ok".into(),
                truncated: false,
            })
        }
    }

    fn tool_call_stream(id: &str, name: &str, args: &str) -> Vec<Result<StreamDelta, LlmError>> {
        vec![
            Ok(StreamDelta::ToolCallDelta {
                index: 0,
                id: Some(id.into()),
                name: Some(name.into()),
                arguments: Some(args.into()),
            }),
            Ok(StreamDelta::FinishReason("tool_calls".into())),
        ]
    }

    fn text_stream(text: &str) -> Vec<Result<StreamDelta, LlmError>> {
        vec![
            Ok(StreamDelta::Content(text.into())),
            Ok(StreamDelta::FinishReason("stop".into())),
        ]
    }

    fn base_cfg(
        llm: Arc<dyn LlmClient>,
        initial_prompt: Option<String>,
        control_broker: Option<ControlBrokerClient>,
    ) -> HeadlessLaunchConfig {
        let mut opts = AgentOptions::basic(
            "test-model".into(),
            "sys".into(),
            None,
            None,
            None,
            false,
        );
        opts.non_interactive = true;
        opts.idle_nudge_limit = 3;
        HeadlessLaunchConfig {
            llm,
            bash: Arc::new(DummyBash),
            ro_bash: None,
            fs_tools: None,
            webfetch: None,
            skills: Arc::new(SkillRegistry::empty()),
            agent_opts: opts,
            workspace: PathBuf::from("/tmp"),
            session_store: Arc::new(NoopSessionStore),
            resumed_session: None,
            initial_prompt,
            control_broker,
            passive_broker: None,
            resume_spec: ResumeCommandSpec::default(),
            log_to_stderr: false,
            shutdown_signal: CancellationToken::new(),
        }
    }

    #[tokio::test]
    async fn one_shot_without_prompt_fails_fast() {
        let llm = Arc::new(ScriptedLlm::new(vec![]));
        let res = run_headless(base_cfg(llm, None, None)).await;
        assert!(res.is_err());
    }

    #[tokio::test]
    async fn one_shot_nudges_plain_text_omits_question_and_exits_zero_on_completed() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            text_stream("I think I am done"),
            tool_call_stream(
                "su-1",
                "status_update",
                r#"{"status":"completed","message":"All checks passed."}"#,
            ),
        ]));
        let outcome = run_headless(base_cfg(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            Some("Check tests".into()),
            None,
        ))
        .await
        .unwrap();

        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.final_output.as_deref(), Some("All checks passed."));
        let tools = llm.seen_tool_names();
        assert_eq!(tools.len(), 2);
        assert!(tools[0].contains(&"status_update".to_string()));
        assert!(!tools[0].contains(&"question".to_string()));
    }

    #[tokio::test]
    async fn one_shot_fails_after_nudge_exhaustion_and_on_blocked_status() {
        // 1. Nudge exhaustion (limit = 3 -> 4 plain-text replies triggers TurnError).
        let llm_exhaust = Arc::new(ScriptedLlm::new(vec![
            text_stream("plain 1"),
            text_stream("plain 2"),
            text_stream("plain 3"),
            text_stream("plain 4"),
        ]));
        let out_exhaust = run_headless(base_cfg(llm_exhaust, Some("Do work".into()), None))
            .await
            .unwrap();
        assert_eq!(out_exhaust.exit_code, 1);
        assert_eq!(out_exhaust.final_output, None);

        // 2. Blocked status returns message on stdout with exit code 1.
        let llm_blocked = Arc::new(ScriptedLlm::new(vec![tool_call_stream(
            "su-2",
            "status_update",
            r#"{"status":"blocked","message":"Missing credentials."}"#,
        )]));
        let out_blocked = run_headless(base_cfg(llm_blocked, Some("Deploy".into()), None))
            .await
            .unwrap();
        assert_eq!(out_blocked.exit_code, 1);
        assert_eq!(
            out_blocked.final_output.as_deref(),
            Some("Missing credentials.")
        );
    }

    #[tokio::test]
    async fn broker_worker_handles_question_busy_rejection_status_update_and_shutdown() {
        let llm = Arc::new(ScriptedLlm::new(vec![
            tool_call_stream(
                "q-call-1",
                "question",
                r#"{"questions":[{"header":"Env","question":"Which env?","options":[]}]}"#,
            ),
            tool_call_stream(
                "su-call-1",
                "status_update",
                r#"{"status":"completed","message":"Deployed to staging."}"#,
            ),
        ]));
        let (client, broker_tx, mut broker_out_rx) = ControlBrokerClient::in_memory();

        let runner = tokio::spawn(run_headless(base_cfg(
            Arc::clone(&llm) as Arc<dyn LlmClient>,
            None,
            Some(client),
        )));

        // Submit prompt while idle.
        broker_tx
            .send(BrokerCommand::Prompt {
                id: Some("p-1".into()),
                prompt: "Deploy app".into(),
            })
            .unwrap();

        // Expect CommandAck -> Working -> Blocked -> AskQuestion (correlated to p-1).
        let mut saw_prompt_ack = false;
        let mut saw_question = false;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), broker_out_rx.recv())
            .await
            .expect("timeout waiting for question")
        {
            match ev {
                ControlOutbound::CommandAck { request_id } if request_id == "p-1" => {
                    saw_prompt_ack = true;
                }
                ControlOutbound::AskQuestion {
                    id,
                    prompt_id,
                    questions,
                } => {
                    assert_eq!(id, "q-call-1");
                    assert_eq!(prompt_id.as_deref(), Some("p-1"));
                    assert_eq!(questions.len(), 1);
                    saw_question = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_prompt_ack && saw_question);

        // Sending a second prompt while Blocked must be rejected with Busy.
        broker_tx
            .send(BrokerCommand::Prompt {
                id: Some("p-busy".into()),
                prompt: "Second prompt".into(),
            })
            .unwrap();
        let busy_ev = tokio::time::timeout(Duration::from_secs(2), broker_out_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert!(matches!(
            busy_ev,
            ControlOutbound::CommandError {
                request_id: Some(ref rid),
                code: CommandErrorCode::Busy,
                ..
            } if rid == "p-busy"
        ));

        // Answer question -> CommandAck -> model calls status_update -> worker yields to Idle.
        broker_tx
            .send(BrokerCommand::QuestionAnswer {
                id: "q-call-1".into(),
                answers: vec![QuestionAnswer {
                    header: "Env".into(),
                    context: None,
                    question: "Which env?".into(),
                    selected: vec!["staging".into()],
                }],
                dismissed: false,
            })
            .unwrap();

        let mut saw_answer_ack = false;
        let mut saw_status = false;
        let mut saw_idle_after_status = false;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), broker_out_rx.recv())
            .await
            .expect("timeout waiting for status_update + idle")
        {
            match ev {
                ControlOutbound::CommandAck { request_id } if request_id == "q-call-1" => {
                    saw_answer_ack = true;
                }
                ControlOutbound::ReportStatus {
                    update, prompt_id, ..
                } => {
                    assert_eq!(update.id, "su-call-1");
                    assert_eq!(prompt_id.as_deref(), Some("p-1"));
                    assert_eq!(update.status, StatusKind::Completed);
                    assert_eq!(update.message, "Deployed to staging.");
                    saw_status = true;
                }
                ControlOutbound::UpdateState {
                    state: WorkerState::Idle,
                    ..
                } if saw_status => {
                    saw_idle_after_status = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_answer_ack && saw_status && saw_idle_after_status);

        // Both `question` and `status_update` must have been exposed to the LLM.
        let tools = llm.seen_tool_names();
        assert!(tools[0].contains(&"question".to_string()));
        assert!(tools[0].contains(&"status_update".to_string()));

        // Clean broker shutdown exits 0.
        broker_tx
            .send(BrokerCommand::Shutdown {
                id: Some("bye".into()),
            })
            .unwrap();
        let outcome = tokio::time::timeout(Duration::from_secs(2), runner)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(outcome.exit_code, 0);
        assert_eq!(outcome.final_output, None);
    }

    #[tokio::test]
    async fn broker_cancel_aborts_blocked_question_and_returns_idle() {
        let llm = Arc::new(ScriptedLlm::new(vec![tool_call_stream(
            "q-cancel",
            "question",
            r#"{"questions":[{"header":"Wait","question":"Continue?","options":[]}]}"#,
        )]));
        let (client, broker_tx, mut broker_out_rx) = ControlBrokerClient::in_memory();

        let runner = tokio::spawn(run_headless(base_cfg(llm, Some("Start".into()), Some(client))));

        // Wait until blocked on question.
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), broker_out_rx.recv())
            .await
            .unwrap()
        {
            if matches!(ev, ControlOutbound::AskQuestion { .. }) {
                break;
            }
        }

        // Send Cancel -> worker ACKs cancel, emits ReportTurnCancelled, and returns to Idle cleanly.
        broker_tx
            .send(BrokerCommand::Cancel {
                id: Some("c-1".into()),
            })
            .unwrap();
        let mut saw_cancel_ack = false;
        let mut saw_turn_cancelled = false;
        let mut back_to_idle = false;
        while let Some(ev) = tokio::time::timeout(Duration::from_secs(2), broker_out_rx.recv())
            .await
            .unwrap()
        {
            match ev {
                ControlOutbound::CommandAck { request_id } if request_id == "c-1" => {
                    saw_cancel_ack = true;
                }
                ControlOutbound::ReportTurnCancelled { .. } => {
                    saw_turn_cancelled = true;
                }
                ControlOutbound::UpdateState {
                    state: WorkerState::Idle,
                    ..
                } => {
                    back_to_idle = true;
                    break;
                }
                _ => {}
            }
        }
        assert!(saw_cancel_ack && saw_turn_cancelled && back_to_idle);

        broker_tx
            .send(BrokerCommand::Shutdown { id: None })
            .unwrap();
        let outcome = runner.await.unwrap().unwrap();
        assert_eq!(outcome.exit_code, 0);
    }
}
