pub mod app;
pub mod layout;
pub mod render;
pub mod sessions;

use std::io::{self, Write};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine;
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
    EnableFocusChange, EnableMouseCapture, Event, EventStream,
};
use crossterm::execute;
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures_util::StreamExt;
use ratatui::Terminal;
use ratatui::backend::CrosstermBackend;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::agent::{
    Agent, AgentEvent, AgentOptions, AgentToolbox, PromptSubmission, UiCommand,
};
use crate::config::ResumeTarget;
use crate::fs_tools::WorkspaceFsTools;
use crate::llm::{LlmClient, ModelInfo};
use crate::question::{QuestionItem, QuestionPrompter, QuestionResponse};
use crate::sandbox::ToolExecutor;
use crate::session::{LoadedSession, SessionStore, SessionWriter};
use crate::skills::SkillRegistry;
use crate::tui::app::{AppAction, AppState};
use crate::webfetch::WebFetcher;

/// XTWINOPS sequences to save and restore the terminal window/icon title stack.
const PUSH_TERMINAL_TITLE: &[u8] = b"\x1b[22;0t";
const POP_TERMINAL_TITLE: &[u8] = b"\x1b[23;0t";

static TITLE_PUSHED: AtomicBool = AtomicBool::new(false);

/// Encode a window/tab title as an OSC 0 escape sequence, stripping any control characters
/// to prevent terminal escape-sequence injection.
pub fn encode_osc0_title(title: &str) -> String {
    let sanitized: String = title.chars().filter(|c| !c.is_control()).collect();
    format!("\x1b]0;{sanitized}\x07")
}

/// Write a terminal window/tab title update via OSC 0.
pub fn write_terminal_title(title: &str) -> io::Result<()> {
    let seq = encode_osc0_title(title);
    let mut stdout = io::stdout();
    stdout.write_all(seq.as_bytes())?;
    stdout.flush()
}

fn sync_terminal_title(state: &AppState, last_title: &mut Option<String>) {
    let title = state.terminal_title();
    if last_title.as_deref() != Some(title.as_str()) {
        let _ = write_terminal_title(&title);
        *last_title = Some(title);
    }
}

/// Encode text as a standard OSC 52 terminal clipboard escape sequence.
pub fn encode_osc52(text: &str) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(text.as_bytes());
    format!("\x1b]52;c;{encoded}\x07")
}

/// Write text to the clipboard via OSC 52 (for SSH / modern terminals) and best-effort
/// local Linux clipboard utilities (`wl-copy`, `xclip`, `xsel`) on desktop sessions.
pub fn write_osc52_clipboard(text: &str) -> io::Result<()> {
    let seq = encode_osc52(text);
    let mut stdout = io::stdout();
    stdout.write_all(seq.as_bytes())?;
    stdout.flush()?;

    // Also populate desktop clipboard asynchronously (best-effort) so terminals that ignore
    // OSC 52 (such as VTE/GNOME Terminal) still receive copied selections immediately.
    let owned = text.to_string();
    std::thread::spawn(move || {
        copy_via_desktop_clipboard_cmd(&owned);
    });
    Ok(())
}

fn copy_via_desktop_clipboard_cmd(text: &str) {
    let candidates: &[(&str, &[&str], &str)] = &[
        ("wl-copy", &[], "WAYLAND_DISPLAY"),
        ("xclip", &["-selection", "clipboard"], "DISPLAY"),
        ("xsel", &["--clipboard", "--input"], "DISPLAY"),
    ];
    for &(bin, args, required_env) in candidates {
        if std::env::var_os(required_env).is_none() {
            continue;
        }
        // Close stdout/stderr so background clipboard holders (notably `xclip`) never block.
        let Ok(mut child) = Command::new(bin)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        else {
            continue;
        };
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(text.as_bytes());
        }
        let _ = child.wait();
        return;
    }
}

/// Restore terminal modes unconditionally. Safe to invoke multiple times (including from panic hook).
pub fn restore_terminal() {
    let _ = disable_raw_mode();
    let mut stdout = io::stdout();
    let _ = execute!(
        stdout,
        LeaveAlternateScreen,
        DisableBracketedPaste,
        DisableMouseCapture,
        DisableFocusChange
    );
    if TITLE_PUSHED.swap(false, Ordering::SeqCst) {
        let _ = stdout.write_all(POP_TERMINAL_TITLE);
        let _ = stdout.flush();
    }
}

pub(crate) struct TerminalGuard {
    pub(crate) terminal: Terminal<CrosstermBackend<io::Stdout>>,
}

impl TerminalGuard {
    pub(crate) fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(
            stdout,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableMouseCapture,
            EnableFocusChange
        )?;
        let _ = stdout.write_all(PUSH_TERMINAL_TITLE);
        let _ = stdout.flush();
        TITLE_PUSHED.store(true, Ordering::SeqCst);
        let backend = CrosstermBackend::new(stdout);
        let terminal = Terminal::new(backend)?;
        Ok(Self { terminal })
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = self.terminal.show_cursor();
        restore_terminal();
    }
}

pub fn install_panic_hook() {
    static INSTALLED: std::sync::Once = std::sync::Once::new();
    INSTALLED.call_once(|| {
        let prev = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            restore_terminal();
            prev(info);
        }));
    });
}

struct PendingQuestion {
    call_id: String,
    questions: Vec<QuestionItem>,
    responder: oneshot::Sender<QuestionResponse>,
}

struct TuiQuestionPrompter {
    tx: mpsc::Sender<PendingQuestion>,
}

#[async_trait]
impl QuestionPrompter for TuiQuestionPrompter {
    async fn ask(
        &self,
        call_id: String,
        questions: Vec<QuestionItem>,
        cancel: CancellationToken,
    ) -> QuestionResponse {
        let (resp_tx, resp_rx) = oneshot::channel();
        let req = PendingQuestion {
            call_id,
            questions,
            responder: resp_tx,
        };
        if self.tx.send(req).await.is_err() {
            return QuestionResponse::Cancelled;
        }
        tokio::select! {
            biased;
            _ = cancel.cancelled() => QuestionResponse::Cancelled,
            res = resp_rx => res.unwrap_or(QuestionResponse::Cancelled),
        }
    }
}

pub struct TuiLaunchConfig {
    pub llm: Arc<dyn LlmClient>,
    pub bash: Arc<dyn ToolExecutor>,
    pub ro_bash: Arc<dyn ToolExecutor>,
    pub fs_tools: Arc<WorkspaceFsTools>,
    pub webfetch: Option<Arc<dyn WebFetcher>>,
    pub skills: Arc<SkillRegistry>,
    pub agent_opts: AgentOptions,
    pub vision_override: Option<bool>,
    pub max_context_override: Option<u64>,
    pub initial_models: Option<Vec<ModelInfo>>,
    pub pending_resume: Option<ResumeTarget>,
    pub base_url: String,
    pub workspace: PathBuf,
    pub workspace_display: String,
    pub reasoning_expanded: bool,
    pub session_store: Arc<dyn SessionStore>,
    pub resumed_session: Option<(LoadedSession, Box<dyn SessionWriter>)>,
}

#[derive(Debug, Clone, Default)]
pub struct TuiExitSummary {
    /// Non-`None` when the active session durably persisted at least one turn before exit.
    pub saved_session_id: Option<String>,
}

pub async fn run_tui(launch: TuiLaunchConfig) -> anyhow::Result<TuiExitSummary> {
    install_panic_hook();
    let mut guard = TerminalGuard::enter()?;

    let mut state = AppState::with_skills(
        launch.agent_opts.model.clone(),
        launch.base_url,
        launch.agent_opts.allow_network,
        launch.workspace_display,
        launch.reasoning_expanded,
        Arc::clone(&launch.skills),
    );
    state.max_context_tokens = launch.agent_opts.max_context_tokens;
    state.vision_enabled = launch.agent_opts.vision_enabled;
    state.session_persistence_enabled = launch.session_store.enabled();

    let mut awaiting_initial_model = false;
    if let Some(models) = launch.initial_models {
        awaiting_initial_model = true;
        state.open_models_modal(models, true, false);
    }

    let llm_for_models = Arc::clone(&launch.llm);
    let session_store_ui = Arc::clone(&launch.session_store);
    let workspace_ui = launch.workspace.clone();

    let mut resumed_for_agent: Option<(LoadedSession, Box<dyn SessionWriter>)> = None;
    let mut fresh_writer_for_agent: Option<Box<dyn SessionWriter>> = None;

    if let Some((loaded, writer)) = launch.resumed_session {
        state.restore_session(&loaded);
        resumed_for_agent = Some((loaded, writer));
    } else {
        match launch
            .session_store
            .create_session(&launch.workspace, &launch.agent_opts.model)
        {
            Ok(writer) => {
                state.current_session_id = writer.session_id().map(String::from);
                fresh_writer_for_agent = Some(writer);
            }
            Err(err) => {
                state.push_notice(
                    crate::tui::app::NoticeKind::Warning,
                    format!("Session persistence unavailable (continuing in memory): {err}"),
                );
            }
        }
    }

    let (cmd_tx, mut cmd_rx) = mpsc::channel::<UiCommand>(16);
    let (ev_tx, mut ev_rx) = mpsc::channel::<AgentEvent>(256);
    let (q_tx, mut q_rx) = mpsc::channel::<PendingQuestion>(4);
    let (models_tx, mut models_rx) = mpsc::channel::<Result<Vec<ModelInfo>, String>>(4);
    let prompter = Arc::new(TuiQuestionPrompter { tx: q_tx });

    // Shared active turn cancellation slot so Esc / Ctrl+C cancels immediately without queuing.
    let cancel_slot = Arc::new(std::sync::Mutex::new(Option::<CancellationToken>::None));
    let worker_cancel_slot = Arc::clone(&cancel_slot);
    let session_store_agent = Arc::clone(&launch.session_store);
    let workspace_agent = launch.workspace;
    let vision_override = launch.vision_override;
    let max_context_override = launch.max_context_override;
    let mut pending_resume = launch.pending_resume;

    let agent_handle = tokio::spawn(async move {
        let mut agent = Agent::with_toolbox(
            launch.llm,
            AgentToolbox {
                bash: launch.bash,
                ro_bash: Some(launch.ro_bash),
                fs_tools: Some(launch.fs_tools),
                webfetch: launch.webfetch,
                prompter: Some(prompter),
                skills: launch.skills,
            },
            launch.agent_opts,
        );
        agent.set_capability_overrides(vision_override, max_context_override);
        if let Some((loaded, writer)) = resumed_for_agent {
            agent.restore_session(&loaded, session_store_agent, workspace_agent, writer);
        } else if let Some(writer) = fresh_writer_for_agent {
            agent.attach_session(session_store_agent, workspace_agent, writer);
        }

        while let Some(cmd) = cmd_rx.recv().await {
            match cmd {
                UiCommand::SubmitPrompt(submission) => {
                    let token = CancellationToken::new();
                    *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                    agent.run_submission(submission, token, &ev_tx).await;
                    *worker_cancel_slot.lock().unwrap() = None;
                }
                UiCommand::RunShellCommand(command) => {
                    let token = CancellationToken::new();
                    *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                    agent.run_shell_command(command, token, &ev_tx).await;
                    *worker_cancel_slot.lock().unwrap() = None;
                }
                UiCommand::ContinueTurn => {
                    let token = CancellationToken::new();
                    *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                    agent.continue_turn(token, &ev_tx).await;
                    *worker_cancel_slot.lock().unwrap() = None;
                }
                UiCommand::Compact => {
                    let token = CancellationToken::new();
                    *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                    agent.compact_now(token, &ev_tx).await;
                    *worker_cancel_slot.lock().unwrap() = None;
                }
                UiCommand::ClearHistory => {
                    agent.clear_history();
                    let _ = ev_tx
                        .send(AgentEvent::SessionChanged {
                            session_id: agent.session_id().map(String::from),
                        })
                        .await;
                }
                UiCommand::SwitchSession(id) => {
                    agent.switch_session(&id, &ev_tx).await;
                }
                UiCommand::SwitchModel {
                    model,
                    lookup_metadata,
                    initial,
                } => {
                    agent
                        .switch_model(model, lookup_metadata, initial, &ev_tx)
                        .await;
                    if initial && let Some(target) = pending_resume.take() {
                        agent.resume_pending(target, &ev_tx).await;
                    }
                }
                UiCommand::Shutdown => break,
            }
        }
        agent.persisted_session_id()
    });

    let mut pending_question_responder: Option<oneshot::Sender<QuestionResponse>> = None;
    let mut term_events = EventStream::new();
    let mut render_tick = tokio::time::interval(Duration::from_millis(33)); // ~30 FPS coalescing
    render_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut last_terminal_title: Option<String> = None;

    // Initial draw & terminal title
    guard.terminal.draw(|f| render::draw(f, &mut state))?;
    state.dirty = false;
    sync_terminal_title(&state, &mut last_terminal_title);

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    let mut sighup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok();

    loop {
        tokio::select! {
            _ = async {
                match &mut sigterm {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {
                if let Some(resp_tx) = pending_question_responder.take() {
                    let _ = resp_tx.send(QuestionResponse::Cancelled);
                }
                if let Some(tok) = cancel_slot.lock().unwrap().as_ref() {
                    tok.cancel();
                }
                let _ = cmd_tx.send(UiCommand::Shutdown).await;
                break;
            }
            _ = async {
                match &mut sighup {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {
                if let Some(resp_tx) = pending_question_responder.take() {
                    let _ = resp_tx.send(QuestionResponse::Cancelled);
                }
                if let Some(tok) = cancel_slot.lock().unwrap().as_ref() {
                    tok.cancel();
                }
                let _ = cmd_tx.send(UiCommand::Shutdown).await;
                break;
            }
            maybe_models = models_rx.recv() => {
                if let Some(res) = maybe_models {
                    match res {
                        Ok(items) => state.set_models_modal_items(items),
                        Err(err) => state.set_models_modal_error(err),
                    }
                    guard.terminal.draw(|f| render::draw(f, &mut state))?;
                    state.dirty = false;
                }
            }
            maybe_q = q_rx.recv() => {
                if let Some(pending) = maybe_q {
                    pending_question_responder = Some(pending.responder);
                    state.open_question(pending.call_id, pending.questions);
                    guard.terminal.draw(|f| render::draw(f, &mut state))?;
                    state.dirty = false;
                }
            }
            maybe_ev = ev_rx.recv() => {
                match maybe_ev {
                    Some(ev) => {
                        state.apply_agent_event(ev);
                        // Drain burst of queued deltas before waiting for next render tick.
                        while let Ok(next_ev) = ev_rx.try_recv() {
                            state.apply_agent_event(next_ev);
                        }
                    }
                    None => break,
                }
            }
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        match state.handle_key_event(key) {
                            AppAction::None => {}
                            AppAction::SubmitPrompt(prompt) => {
                                let submission = state
                                    .take_prompt_submission()
                                    .unwrap_or_else(|| PromptSubmission::plain(prompt));
                                let _ = cmd_tx.send(UiCommand::SubmitPrompt(submission)).await;
                            }
                            AppAction::RunShellCommand(command) => {
                                let _ = cmd_tx.send(UiCommand::RunShellCommand(command)).await;
                            }
                            AppAction::ContinueTurn => {
                                let _ = cmd_tx.send(UiCommand::ContinueTurn).await;
                            }
                            AppAction::SubmitQuestion(resp) => {
                                if let Some(resp_tx) = pending_question_responder.take() {
                                    let _ = resp_tx.send(resp);
                                }
                            }
                            AppAction::Compact => {
                                let _ = cmd_tx.send(UiCommand::Compact).await;
                            }
                            AppAction::CancelTurn => {
                                if let Some(resp_tx) = pending_question_responder.take() {
                                    let _ = resp_tx.send(QuestionResponse::Cancelled);
                                }
                                if let Some(tok) = cancel_slot.lock().unwrap().as_ref() {
                                    tok.cancel();
                                }
                            }
                            AppAction::ClearHistory => {
                                let _ = cmd_tx.send(UiCommand::ClearHistory).await;
                            }
                            AppAction::OpenSessionsModal => {
                                match session_store_ui.list_sessions(&workspace_ui) {
                                    Ok(items) => state.open_sessions_modal(items),
                                    Err(err) => {
                                        state.set_toast(format!("Failed to list sessions: {err}"));
                                    }
                                }
                            }
                            AppAction::SwitchSession(id) => {
                                let _ = cmd_tx.send(UiCommand::SwitchSession(id)).await;
                            }
                            AppAction::DeleteSession(id) => {
                                match session_store_ui.delete_session(&workspace_ui, &id) {
                                    Ok(()) => {
                                        state.set_toast(format!("Deleted session {id}"));
                                        if let Ok(items) =
                                            session_store_ui.list_sessions(&workspace_ui)
                                        {
                                            state.refresh_sessions_modal(items);
                                        }
                                    }
                                    Err(err) => {
                                        state.set_toast(format!("Delete failed: {err}"));
                                    }
                                }
                            }
                            AppAction::RefreshModels => {
                                let client = Arc::clone(&llm_for_models);
                                let tx = models_tx.clone();
                                tokio::spawn(async move {
                                    let res = client
                                        .list_model_infos()
                                        .await
                                        .map_err(|e| e.to_string());
                                    let _ = tx.send(res).await;
                                });
                            }
                            AppAction::SwitchModel {
                                model,
                                lookup_metadata,
                            } => {
                                let initial = awaiting_initial_model;
                                awaiting_initial_model = false;
                                let _ = cmd_tx
                                    .send(UiCommand::SwitchModel {
                                        model,
                                        lookup_metadata,
                                        initial,
                                    })
                                    .await;
                            }
                            AppAction::CopyClipboard(text) => {
                                let _ = write_osc52_clipboard(&text);
                            }
                            AppAction::Quit => {
                                if let Some(resp_tx) = pending_question_responder.take() {
                                    let _ = resp_tx.send(QuestionResponse::Cancelled);
                                }
                                if let Some(tok) = cancel_slot.lock().unwrap().as_ref() {
                                    tok.cancel();
                                }
                                let _ = cmd_tx.send(UiCommand::Shutdown).await;
                                break;
                            }
                        }
                        // Draw immediately on user input for crisp <50ms responsiveness.
                        guard.terminal.draw(|f| render::draw(f, &mut state))?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::Paste(text))) => {
                        state.handle_paste(&text);
                        guard.terminal.draw(|f| render::draw(f, &mut state))?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        if let AppAction::CopyClipboard(text) = state.handle_mouse_event(mouse) {
                            let _ = write_osc52_clipboard(&text);
                        }
                        guard.terminal.draw(|f| render::draw(f, &mut state))?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        state.dirty = true;
                        guard.terminal.draw(|f| render::draw(f, &mut state))?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::FocusGained)) => {
                        state.handle_focus_gained();
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
            _ = render_tick.tick() => {
                state.expire_toast();
                if state.dirty {
                    guard.terminal.draw(|f| render::draw(f, &mut state))?;
                    state.dirty = false;
                }
            }
        }
        sync_terminal_title(&state, &mut last_terminal_title);
    }

    drop(guard);
    let saved_session_id = match tokio::time::timeout(Duration::from_secs(2), agent_handle).await {
        Ok(Ok(id)) => id,
        _ => None,
    };
    Ok(TuiExitSummary { saved_session_id })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osc52_encodes_utf8_payload_correctly() {
        let seq = encode_osc52("hello **md**");
        assert_eq!(seq, "\x1b]52;c;aGVsbG8gKiptZCoq\x07");
    }

    #[test]
    fn osc0_title_encodes_utf8_and_strips_control_chars() {
        assert_eq!(
            encode_osc0_title("⟳ my-repo · agent"),
            "\x1b]0;⟳ my-repo · agent\x07"
        );
        assert_eq!(
            encode_osc0_title("safe\x07\x1b]52;c;bad\n\rtitle"),
            "\x1b]0;safe]52;c;badtitle\x07"
        );
    }
}
