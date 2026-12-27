pub mod app;
pub mod follow;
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
use crossterm::cursor::MoveTo;
use crossterm::event::{
    DisableBracketedPaste, DisableFocusChange, DisableMouseCapture, EnableBracketedPaste,
    EnableFocusChange, Event, EventStream,
};
use crossterm::style::{
    Attribute as CAttribute, Color as CColor, Colors, Print, SetAttribute, SetBackgroundColor,
    SetColors, SetForegroundColor,
};
use crossterm::{execute, queue};
use crossterm::terminal::{
    EnterAlternateScreen, LeaveAlternateScreen, disable_raw_mode, enable_raw_mode,
};
use futures_util::{FutureExt, StreamExt};
use ratatui::Terminal;
use ratatui::backend::{Backend, ClearType, CrosstermBackend, WindowSize};
use ratatui::buffer::Cell;
use ratatui::layout::{Position, Rect, Size};
use ratatui::style::{Color, Modifier};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::agent::{
    Agent, AgentEvent, AgentOptions, AgentToolbox, PromptSubmission, UiCommand,
    generate_session_title,
};
use crate::broker::{
    AgentBroker, BrokerHandle, DEFAULT_BROKER_SHUTDOWN_TIMEOUT, ResumeCommandSpec,
};
use crate::config::ResumeTarget;
use crate::fs_tools::WorkspaceFsTools;
use crate::learn::LessonWriter;
use crate::llm::{LlmClient, ModelInfo};
use crate::question::{QuestionItem, QuestionPrompter, QuestionResponse};
use crate::sandbox::ToolExecutor;
use crate::session::{LoadedSession, SessionStore, SessionWriter};
use crate::skills::SkillRegistry;
use crate::theme;
use crate::tui::app::{AppAction, AppState};
use crate::webfetch::WebFetcher;

/// DEC Mode 2026 Synchronized Output markers (atomic frame updates on supporting terminals;
/// safely ignored by terminals that do not implement Mode 2026).
const BEGIN_SYNC_UPDATE: &[u8] = b"\x1b[?2026h";
const END_SYNC_UPDATE: &[u8] = b"\x1b[?2026l";

/// Enable button-event mouse tracking (`?1000h` click/wheel, `?1002h` drag while button held,
/// `?1015h` URXVT & `?1006h` SGR extended coordinates) WITHOUT `?1003h` all-motion hover tracking.
/// Note: `?1000`/`?1002`/`?1003` are mutually exclusive in xterm-compatible terminals, so sending
/// `?1003l` after `EnableMouseCapture` would disable mouse tracking completely.
const ENABLE_BUTTON_MOUSE_CAPTURE: &[u8] = b"\x1b[?1000h\x1b[?1002h\x1b[?1015h\x1b[?1006h";

/// XTWINOPS sequences to save and restore the terminal window/icon title stack.
const PUSH_TERMINAL_TITLE: &[u8] = b"\x1b[22;0t";
const POP_TERMINAL_TITLE: &[u8] = b"\x1b[23;0t";

static TITLE_PUSHED: AtomicBool = AtomicBool::new(false);

/// Right outer-margin band scrubbed back to `bg` on any row that prints a non-ASCII cell,
/// ensuring terminal Unicode-width disagreements can never leave un-diffed background artifacts
/// frozen in the right margin across scrolls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RightMarginGuard {
    pub x_start: u16,
    pub width: u16,
    pub y_start: u16,
    pub y_end: u16,
    pub bg: Color,
}

/// Hardened `CrosstermBackend` wrapper that:
/// 1. Wraps each frame draw in DEC Mode 2026 synchronized output markers.
/// 2. Forces an explicit cursor `MoveTo` after every non-ASCII cell so any width disagreement
///    between `unicode-width` and the host terminal emulator (e.g. VTE/GNOME Terminal with
///    multi-codepoint emoji, variation selectors, or ambiguous-width glyphs) cannot shift
///    subsequent cells or trailing `BG_SURFACE` padding spaces into the right outer margin.
/// 3. Optionally scrubs the right outer margin back to `BG_CANVAS` on any row that printed a
///    non-ASCII cell inside the content column.
pub struct HardenedBackend<W: Write> {
    inner: CrosstermBackend<W>,
    right_margin_guard: Option<RightMarginGuard>,
    frame_buf: Vec<u8>,
}

impl<W: Write> HardenedBackend<W> {
    pub fn new(writer: W) -> Self {
        Self {
            inner: CrosstermBackend::new(writer),
            right_margin_guard: None,
            frame_buf: Vec::with_capacity(64 * 1024),
        }
    }

    pub fn set_right_margin_guard(&mut self, guard: Option<RightMarginGuard>) {
        self.right_margin_guard = guard;
    }

    pub fn write_raw_and_flush(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.inner.write_all(bytes)?;
        Backend::flush(&mut self.inner)
    }
}

fn is_single_printable_ascii(sym: &str) -> bool {
    sym.len() == 1 && (0x20..=0x7E).contains(&sym.as_bytes()[0])
}

fn queue_modifier_diff<W: Write>(mut w: W, from: Modifier, to: Modifier) -> io::Result<()> {
    let removed = from - to;
    if removed.contains(Modifier::REVERSED) {
        queue!(w, SetAttribute(CAttribute::NoReverse))?;
    }
    if removed.contains(Modifier::BOLD) {
        queue!(w, SetAttribute(CAttribute::NormalIntensity))?;
        if to.contains(Modifier::DIM) {
            queue!(w, SetAttribute(CAttribute::Dim))?;
        }
    }
    if removed.contains(Modifier::ITALIC) {
        queue!(w, SetAttribute(CAttribute::NoItalic))?;
    }
    if removed.contains(Modifier::UNDERLINED) {
        queue!(w, SetAttribute(CAttribute::NoUnderline))?;
    }
    if removed.contains(Modifier::DIM) {
        queue!(w, SetAttribute(CAttribute::NormalIntensity))?;
    }
    if removed.contains(Modifier::CROSSED_OUT) {
        queue!(w, SetAttribute(CAttribute::NotCrossedOut))?;
    }
    if removed.contains(Modifier::SLOW_BLINK) || removed.contains(Modifier::RAPID_BLINK) {
        queue!(w, SetAttribute(CAttribute::NoBlink))?;
    }

    let added = to - from;
    if added.contains(Modifier::REVERSED) {
        queue!(w, SetAttribute(CAttribute::Reverse))?;
    }
    if added.contains(Modifier::BOLD) {
        queue!(w, SetAttribute(CAttribute::Bold))?;
    }
    if added.contains(Modifier::ITALIC) {
        queue!(w, SetAttribute(CAttribute::Italic))?;
    }
    if added.contains(Modifier::UNDERLINED) {
        queue!(w, SetAttribute(CAttribute::Underlined))?;
    }
    if added.contains(Modifier::DIM) {
        queue!(w, SetAttribute(CAttribute::Dim))?;
    }
    if added.contains(Modifier::CROSSED_OUT) {
        queue!(w, SetAttribute(CAttribute::CrossedOut))?;
    }
    if added.contains(Modifier::SLOW_BLINK) {
        queue!(w, SetAttribute(CAttribute::SlowBlink))?;
    }
    if added.contains(Modifier::RAPID_BLINK) {
        queue!(w, SetAttribute(CAttribute::RapidBlink))?;
    }
    Ok(())
}

impl<W: Write> Backend for HardenedBackend<W> {
    fn draw<'a, I>(&mut self, content: I) -> io::Result<()>
    where
        I: Iterator<Item = (u16, u16, &'a Cell)>,
    {
        self.frame_buf.clear();
        self.frame_buf.extend_from_slice(BEGIN_SYNC_UPDATE);

        let mut fg = Color::Reset;
        let mut bg = Color::Reset;
        let mut modifier = Modifier::empty();
        let mut last_pos: Option<Position> = None;
        let mut dirty_non_ascii_rows: Vec<u16> = Vec::new();
        let guard = self.right_margin_guard;

        for (x, y, cell) in content {
            if !matches!(last_pos, Some(p) if x == p.x + 1 && y == p.y) {
                queue!(&mut self.frame_buf, MoveTo(x, y))?;
            }
            if cell.modifier != modifier {
                queue_modifier_diff(&mut self.frame_buf, modifier, cell.modifier)?;
                modifier = cell.modifier;
            }
            if cell.fg != fg || cell.bg != bg {
                queue!(
                    &mut self.frame_buf,
                    SetColors(Colors::new(cell.fg.into(), cell.bg.into()))
                )?;
                fg = cell.fg;
                bg = cell.bg;
            }

            let sym = cell.symbol();
            queue!(&mut self.frame_buf, Print(sym))?;

            if is_single_printable_ascii(sym) {
                last_pos = Some(Position { x, y });
            } else {
                // Force an explicit `MoveTo` before the next cell so any terminal width
                // disagreement on this glyph cannot drift subsequent cells on the same row.
                last_pos = None;
                if let Some(g) = guard
                    && y >= g.y_start
                    && y < g.y_end
                    && x < g.x_start
                    && dirty_non_ascii_rows.last() != Some(&y)
                {
                    dirty_non_ascii_rows.push(y);
                }
            }
        }

        if let Some(g) = guard
            && !dirty_non_ascii_rows.is_empty()
            && g.width > 0
        {
            if modifier != Modifier::empty() {
                queue_modifier_diff(&mut self.frame_buf, modifier, Modifier::empty())?;
            }
            queue!(
                &mut self.frame_buf,
                SetColors(Colors::new(CColor::Reset, g.bg.into()))
            )?;
            let blank = " ".repeat(g.width as usize);
            for y in dirty_non_ascii_rows {
                queue!(&mut self.frame_buf, MoveTo(g.x_start, y), Print(&blank))?;
            }
        }

        queue!(
            &mut self.frame_buf,
            SetForegroundColor(CColor::Reset),
            SetBackgroundColor(CColor::Reset),
            SetAttribute(CAttribute::Reset),
        )?;
        self.frame_buf.extend_from_slice(END_SYNC_UPDATE);
        self.inner.write_all(&self.frame_buf)?;
        Ok(())
    }

    fn hide_cursor(&mut self) -> io::Result<()> {
        self.inner.hide_cursor()
    }

    fn show_cursor(&mut self) -> io::Result<()> {
        self.inner.show_cursor()
    }

    fn get_cursor_position(&mut self) -> io::Result<Position> {
        self.inner.get_cursor_position()
    }

    fn set_cursor_position<P: Into<Position>>(&mut self, position: P) -> io::Result<()> {
        self.inner.set_cursor_position(position)
    }

    fn clear(&mut self) -> io::Result<()> {
        self.inner.clear()
    }

    fn clear_region(&mut self, clear_type: ClearType) -> io::Result<()> {
        self.inner.clear_region(clear_type)
    }

    fn append_lines(&mut self, n: u16) -> io::Result<()> {
        self.inner.append_lines(n)
    }

    fn size(&self) -> io::Result<Size> {
        self.inner.size()
    }

    fn window_size(&mut self) -> io::Result<WindowSize> {
        self.inner.window_size()
    }

    fn flush(&mut self) -> io::Result<()> {
        Backend::flush(&mut self.inner)
    }
}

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

fn sync_terminal_title(
    guard: &mut TerminalGuard,
    state: &AppState,
    last_title: &mut Option<String>,
) {
    let title = state.terminal_title();
    if last_title.as_deref() != Some(title.as_str()) {
        let seq = encode_osc0_title(&title);
        let _ = guard.terminal.backend_mut().write_raw_and_flush(seq.as_bytes());
        *last_title = Some(title);
    }
}

fn write_clipboard_via_guard(guard: &mut TerminalGuard, text: &str) {
    let seq = encode_osc52(text);
    let _ = guard.terminal.backend_mut().write_raw_and_flush(seq.as_bytes());

    let owned = text.to_string();
    std::thread::spawn(move || {
        copy_via_desktop_clipboard_cmd(&owned);
    });
}

pub(crate) fn draw_frame(
    guard: &mut TerminalGuard,
    state: &mut AppState,
    last_drawn_size: &mut Option<Size>,
) -> io::Result<()> {
    let margin_guard = if state.active_modal.is_none() {
        guard.terminal.size().ok().and_then(|size| {
            let area = Rect::new(0, 0, size.width, size.height);
            if area.width < render::MIN_TERMINAL_WIDTH
                || area.height < render::MIN_TERMINAL_HEIGHT
            {
                return None;
            }
            let grid = layout::PageGrid::compute(area);
            let x_start = grid.content_x + grid.content_width;
            let width = grid.scrollbar_x.saturating_sub(x_start);
            if width == 0 || area.height <= 1 {
                None
            } else {
                Some(RightMarginGuard {
                    x_start,
                    width,
                    y_start: 0,
                    y_end: area.height.saturating_sub(1),
                    bg: theme::BG_CANVAS,
                })
            }
        })
    } else {
        None
    };
    guard
        .terminal
        .backend_mut()
        .set_right_margin_guard(margin_guard);
    let completed = guard.terminal.draw(|f| render::draw(f, state))?;
    *last_drawn_size = Some(completed.area.as_size());
    Ok(())
}

pub(crate) fn terminal_size_changed(
    guard: &TerminalGuard,
    last_drawn_size: Option<Size>,
) -> bool {
    guard
        .terminal
        .size()
        .ok()
        .is_some_and(|sz| last_drawn_size != Some(sz))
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

pub struct TerminalGuard {
    pub(crate) terminal: Terminal<HardenedBackend<io::Stdout>>,
}

impl TerminalGuard {
    pub(crate) fn enter() -> io::Result<Self> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        // Wrap alternate-screen entry in Mode 2026 synchronized output and leave it buffered
        // until the first `draw()` flushes so terminals never paint a blank flash frame.
        let _ = stdout.write_all(BEGIN_SYNC_UPDATE);
        queue!(
            stdout,
            EnterAlternateScreen,
            EnableBracketedPaste,
            EnableFocusChange
        )?;
        stdout.write_all(ENABLE_BUTTON_MOUSE_CAPTURE)?;
        let _ = stdout.write_all(PUSH_TERMINAL_TITLE);
        TITLE_PUSHED.store(true, Ordering::SeqCst);
        let backend = HardenedBackend::new(stdout);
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
    pub ro_bash: Option<Arc<dyn ToolExecutor>>,
    pub fs_tools: Option<Arc<WorkspaceFsTools>>,
    pub webfetch: Option<Arc<dyn WebFetcher>>,
    pub skills: Arc<SkillRegistry>,
    pub lesson_writer: Option<Arc<LessonWriter>>,
    pub initial_submission: Option<PromptSubmission>,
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
    pub broker: Option<Arc<dyn AgentBroker>>,
    pub resume_spec: ResumeCommandSpec,
    /// Optional already-entered terminal guard handed off from `agent sessions` so resuming
    /// transitions directly without leaving and re-entering the alternate screen.
    pub terminal_guard: Option<TerminalGuard>,
}

#[derive(Debug, Clone, Default)]
pub struct TuiExitSummary {
    /// Non-`None` when the active session durably persisted at least one turn before exit.
    pub saved_session_id: Option<String>,
}

pub async fn run_tui(launch: TuiLaunchConfig) -> anyhow::Result<TuiExitSummary> {
    install_panic_hook();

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
                state.session_persisted = writer.has_persisted_turns();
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

    let mut guard = match launch.terminal_guard {
        Some(existing) => existing,
        None => TerminalGuard::enter()?,
    };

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
    let lesson_writer = launch.lesson_writer;
    let mut initial_submission = launch.initial_submission;

    let agent_handle = tokio::spawn(async move {
        let llm_for_title = Arc::clone(&launch.llm);
        let mut agent = Agent::with_toolbox(
            launch.llm,
            AgentToolbox {
                bash: launch.bash,
                ro_bash: launch.ro_bash,
                fs_tools: launch.fs_tools,
                webfetch: launch.webfetch,
                prompter: Some(prompter),
                skills: launch.skills,
            },
            launch.agent_opts,
        );
        agent.set_capability_overrides(vision_override, max_context_override);
        if let Some(lw) = lesson_writer {
            agent.attach_lesson_writer(lw);
        }
        if let Some((loaded, writer)) = resumed_for_agent {
            agent.restore_session(&loaded, session_store_agent, workspace_agent, writer);
        } else if let Some(writer) = fresh_writer_for_agent {
            agent.attach_session(session_store_agent, workspace_agent, writer);
        }

        let (title_tx, mut title_rx) = mpsc::unbounded_channel::<(String, String)>();
        let mut title_cancel: Option<CancellationToken> = None;

        let cancel_inflight_title = |slot: &mut Option<CancellationToken>| {
            if let Some(tok) = slot.take() {
                tok.cancel();
            }
        };
        let maybe_spawn_title = |agent: &mut Agent,
                                 llm: &Arc<dyn LlmClient>,
                                 tx: &mpsc::UnboundedSender<(String, String)>,
                                 slot: &mut Option<CancellationToken>| {
            if let Some(job) = agent.take_pending_title_job() {
                if let Some(prev) = slot.take() {
                    prev.cancel();
                }
                let tok = CancellationToken::new();
                *slot = Some(tok.clone());
                let sid = job.session_id.clone();
                let llm_bg = Arc::clone(llm);
                let tx_bg = tx.clone();
                tokio::spawn(async move {
                    if let Some(title) = generate_session_title(llm_bg, job, tok).await {
                        let _ = tx_bg.send((sid, title));
                    }
                });
            }
        };

        loop {
            tokio::select! {
                biased;
                maybe_cmd = cmd_rx.recv() => {
                    let Some(cmd) = maybe_cmd else {
                        cancel_inflight_title(&mut title_cancel);
                        break;
                    };
                    match cmd {
                        UiCommand::SubmitPrompt(submission) => {
                            cancel_inflight_title(&mut title_cancel);
                            let token = CancellationToken::new();
                            *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                            agent.run_submission(submission, token, &ev_tx).await;
                            *worker_cancel_slot.lock().unwrap() = None;
                            maybe_spawn_title(&mut agent, &llm_for_title, &title_tx, &mut title_cancel);
                        }
                        UiCommand::RunShellCommand(command) => {
                            let token = CancellationToken::new();
                            *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                            agent.run_shell_command(command, token, &ev_tx).await;
                            *worker_cancel_slot.lock().unwrap() = None;
                        }
                        UiCommand::ContinueTurn => {
                            cancel_inflight_title(&mut title_cancel);
                            let token = CancellationToken::new();
                            *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                            agent.continue_turn(token, &ev_tx).await;
                            *worker_cancel_slot.lock().unwrap() = None;
                            maybe_spawn_title(&mut agent, &llm_for_title, &title_tx, &mut title_cancel);
                        }
                        UiCommand::Compact => {
                            cancel_inflight_title(&mut title_cancel);
                            let token = CancellationToken::new();
                            *worker_cancel_slot.lock().unwrap() = Some(token.clone());
                            agent.compact_now(token, &ev_tx).await;
                            *worker_cancel_slot.lock().unwrap() = None;
                            maybe_spawn_title(&mut agent, &llm_for_title, &title_tx, &mut title_cancel);
                        }
                        UiCommand::ClearHistory => {
                            cancel_inflight_title(&mut title_cancel);
                            agent.clear_history();
                            let _ = ev_tx
                                .send(AgentEvent::SessionChanged {
                                    session_id: agent.session_id().map(String::from),
                                    persisted: agent.persisted_session_id().is_some(),
                                })
                                .await;
                        }
                        UiCommand::SwitchSession(id) => {
                            cancel_inflight_title(&mut title_cancel);
                            agent.switch_session(&id, &ev_tx).await;
                        }
                        UiCommand::SetSessionTitle(raw_title) => {
                            cancel_inflight_title(&mut title_cancel);
                            agent.set_session_title(&raw_title, true, None, &ev_tx).await;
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
                        UiCommand::Shutdown => {
                            cancel_inflight_title(&mut title_cancel);
                            break;
                        }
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

    let mut pending_question_responder: Option<oneshot::Sender<QuestionResponse>> = None;
    let mut term_events = EventStream::new();
    let mut render_tick = tokio::time::interval(Duration::from_millis(33)); // ~30 FPS coalescing
    render_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut last_terminal_title: Option<String> = None;
    let mut last_drawn_size: Option<Size> = None;
    let resume_spec = launch.resume_spec;
    let mut broker = launch
        .broker
        .map(BrokerHandle::spawn)
        .unwrap_or_else(BrokerHandle::noop);
    let mut should_release_broker = false;

    // Auto-submit initial submission (e.g. `agent learn` retrospective analysis) immediately
    // when the model is already resolved; otherwise defer until startup model selection finishes.
    if !awaiting_initial_model
        && let Some(sub) = initial_submission.take()
    {
        state.enqueue_initial_submission(&sub);
        let _ = cmd_tx.send(UiCommand::SubmitPrompt(sub)).await;
    }

    // Initial draw, terminal title & host broker state report
    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
    state.dirty = false;
    sync_terminal_title(&mut guard, &state, &mut last_terminal_title);
    broker.publish(state.broker_snapshot(&resume_spec));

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
                    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                    state.dirty = false;
                }
            }
            maybe_q = q_rx.recv() => {
                if let Some(pending) = maybe_q {
                    pending_question_responder = Some(pending.responder);
                    state.open_question(pending.call_id, pending.questions);
                    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                    state.dirty = false;
                }
            }
            maybe_ev = ev_rx.recv() => {
                match maybe_ev {
                    Some(ev) => {
                        let mut draw_immediately = matches!(ev, AgentEvent::SessionRestored(_));
                        state.apply_agent_event(ev);
                        // Drain burst of queued deltas before waiting for next render tick.
                        while let Ok(next_ev) = ev_rx.try_recv() {
                            if matches!(next_ev, AgentEvent::SessionRestored(_)) {
                                draw_immediately = true;
                            }
                            state.apply_agent_event(next_ev);
                        }
                        if draw_immediately {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    None => break,
                }
            }
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        let mut defer_draw = false;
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
                                // Avoid flashing the previous/empty screen before SessionRestored arrives.
                                defer_draw = true;
                            }
                            AppAction::SetSessionTitle(title) => {
                                let _ = cmd_tx.send(UiCommand::SetSessionTitle(title)).await;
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
                                if initial && let Some(sub) = initial_submission.take() {
                                    state.enqueue_initial_submission(&sub);
                                    let _ = cmd_tx.send(UiCommand::SubmitPrompt(sub)).await;
                                }
                            }
                            AppAction::CopyClipboard(text) => {
                                write_clipboard_via_guard(&mut guard, &text);
                            }
                            AppAction::Redraw => {
                                guard.terminal.clear()?;
                            }
                            AppAction::Quit => {
                                should_release_broker = true;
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
                        if !defer_draw {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    Some(Ok(Event::Paste(text))) => {
                        state.handle_paste(&text);
                        draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        if let AppAction::CopyClipboard(text) = state.handle_mouse_event(mouse) {
                            write_clipboard_via_guard(&mut guard, &text);
                        }
                        // Coalesce burst mouse events (wheel scrolls, drags, hover moves) before
                        // drawing so rapid scrolling never builds up a frame backlog.
                        let mut deferred_event: Option<Event> = None;
                        for _ in 0..64 {
                            match term_events.next().now_or_never() {
                                Some(Some(Ok(Event::Mouse(next_mouse)))) => {
                                    if let AppAction::CopyClipboard(text) =
                                        state.handle_mouse_event(next_mouse)
                                    {
                                        write_clipboard_via_guard(&mut guard, &text);
                                    }
                                }
                                Some(Some(Ok(other))) => {
                                    deferred_event = Some(other);
                                    break;
                                }
                                _ => break,
                            }
                        }
                        if let Some(Event::Resize(_, _)) = deferred_event {
                            state.dirty = true;
                        } else if let Some(Event::FocusGained) = deferred_event {
                            state.handle_focus_gained();
                        } else if let Some(Event::Paste(text)) = deferred_event {
                            state.handle_paste(&text);
                        } else if let Some(Event::Key(key)) = deferred_event {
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
                                AppAction::SetSessionTitle(title) => {
                                    let _ = cmd_tx.send(UiCommand::SetSessionTitle(title)).await;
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
                                    if initial && let Some(sub) = initial_submission.take() {
                                        state.enqueue_initial_submission(&sub);
                                        let _ = cmd_tx.send(UiCommand::SubmitPrompt(sub)).await;
                                    }
                                }
                                AppAction::CopyClipboard(text) => {
                                    write_clipboard_via_guard(&mut guard, &text);
                                }
                                AppAction::Redraw => {
                                    guard.terminal.clear()?;
                                    state.dirty = true;
                                }
                                AppAction::Quit => {
                                    should_release_broker = true;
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
                        }
                        if state.dirty {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        state.dirty = true;
                        draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                        state.dirty = false;
                    }
                    Some(Ok(Event::FocusGained)) => {
                        state.handle_focus_gained();
                        if terminal_size_changed(&guard, last_drawn_size) {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
            _ = render_tick.tick() => {
                state.expire_toast();
                if state.dirty || terminal_size_changed(&guard, last_drawn_size) {
                    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                    state.dirty = false;
                }
            }
        }
        sync_terminal_title(&mut guard, &state, &mut last_terminal_title);
        if broker.is_active() {
            broker.publish(state.broker_snapshot(&resume_spec));
        }
    }

    drop(guard);
    let saved_session_id = match tokio::time::timeout(Duration::from_secs(2), agent_handle).await {
        Ok(Ok(id)) => id,
        _ => None,
    };
    broker
        .shutdown(should_release_broker, DEFAULT_BROKER_SHUTDOWN_TIMEOUT)
        .await;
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

    #[test]
    fn hardened_backend_resyncs_cursor_after_non_ascii_and_scrubs_right_margin() {
        let mut out = Vec::<u8>::new();
        {
            let mut backend = HardenedBackend::new(&mut out);
            backend.set_right_margin_guard(Some(RightMarginGuard {
                x_start: 20,
                width: 2,
                y_start: 0,
                y_end: 10,
                bg: theme::BG_CANVAS,
            }));

            let mut c_bar = Cell::new("▎");
            c_bar.set_bg(theme::BG_SURFACE);
            let mut c_a = Cell::new("a");
            c_a.set_bg(theme::BG_SURFACE);
            let mut c_b = Cell::new("b");
            c_b.set_bg(theme::BG_SURFACE);
            let mut c_c = Cell::new("c");
            c_c.set_bg(theme::BG_SURFACE);

            // Row 1 starts with non-ASCII "▎" followed by ASCII "abc".
            // Row 2 has only printable ASCII "abc".
            let updates = [
                (3u16, 1u16, &c_bar),
                (4, 1, &c_a),
                (5, 1, &c_b),
                (6, 1, &c_c),
                (3, 2, &c_a),
                (4, 2, &c_b),
                (5, 2, &c_c),
            ];
            backend.draw(updates.into_iter()).unwrap();
            backend.flush().unwrap();
        }

        let stream = String::from_utf8(out).expect("valid utf-8 ANSI output");
        assert!(stream.starts_with("\x1b[?2026h"), "missing sync begin: {stream:?}");
        assert!(stream.ends_with("\x1b[?2026l"), "missing sync end: {stream:?}");

        // After non-ASCII "▎" at (3, 1) -> 1-based MoveTo(2;5H) must appear before 'a',
        // while subsequent ASCII cells 'b' and 'c' stream directly without MoveTo.
        assert!(
            stream.contains("▎\x1b[2;5Habc"),
            "expected explicit MoveTo after non-ASCII glyph and streaming ASCII after: {stream:?}"
        );

        // Row 2 is pure ASCII so no mid-run MoveTo between 'a', 'b', 'c'.
        assert!(
            stream.contains("\x1b[3;4H") && stream.contains("abc"),
            "expected row 2 ASCII run: {stream:?}"
        );

        // Right-margin scrub at x=20 (1-based col 21) should run for row 1 (1-based row 2),
        // and NOT for pure-ASCII row 2 (1-based row 3).
        assert!(
            stream.contains("\x1b[2;21H  "),
            "expected right-margin scrub for non-ASCII row 1: {stream:?}"
        );
        assert!(
            !stream.contains("\x1b[3;21H"),
            "did not expect right-margin scrub for pure-ASCII row 2: {stream:?}"
        );
    }
}
