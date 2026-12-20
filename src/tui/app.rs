use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseEvent, MouseEventKind};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use crate::agent::AgentEvent;
use crate::markdown::{BlockRenderCache, render_markdown, wrap_plain_text};
use crate::sandbox::ToolRunStatus;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentUiStatus {
    Idle,
    Thinking,
    Streaming,
    RunningBash(String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoticeKind {
    Info,
    Warning,
    Error,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AppAction {
    None,
    SubmitPrompt(String),
    CancelTurn,
    ClearHistory,
    CopyClipboard(String),
    Quit,
}

#[derive(Debug, Clone)]
pub struct TurnTelemetry {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub elapsed: Duration,
    pub tokens_per_sec: Option<f64>,
}

#[derive(Debug, Clone)]
pub enum TranscriptBlock {
    User {
        text: String,
        version: u64,
        cache: BlockRenderCache,
    },
    Reasoning {
        text: String,
        started_at: Instant,
        elapsed: Option<Duration>,
        collapsed: bool,
        active: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    AssistantMarkdown {
        text: String,
        streaming: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    ToolCall {
        call_id: String,
        command: String,
        status: Option<ToolRunStatus>,
        exit_code: Option<i32>,
        duration: Option<Duration>,
        output: String,
        truncated: bool,
        collapsed: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    Notice {
        kind: NoticeKind,
        text: String,
        version: u64,
        cache: BlockRenderCache,
    },
}

impl TranscriptBlock {
    pub fn render_lines(&mut self, width: u16) -> &[Line<'static>] {
        let w = width.max(10);
        match self {
            TranscriptBlock::User {
                text,
                version,
                cache,
            } => cache.get_or_render(w, false, *version, |width, _| {
                let mut lines = vec![Line::from(Span::styled(
                    "▶ You",
                    Style::default()
                        .fg(Color::Green)
                        .add_modifier(Modifier::BOLD),
                ))];
                lines.extend(wrap_plain_text(
                    text,
                    width as usize,
                    "  ",
                    Style::default(),
                    Style::default().fg(Color::White),
                ));
                lines
            }),
            TranscriptBlock::Reasoning {
                text,
                started_at,
                elapsed,
                collapsed,
                active,
                version,
                cache,
            } => {
                let dur = elapsed.unwrap_or_else(|| started_at.elapsed());
                let line_count = text.lines().count();
                cache.get_or_render(w, *collapsed, *version, |width, is_collapsed| {
                    let arrow = if is_collapsed { "▸" } else { "▾" };
                    let state_label = if *active { "Thinking…" } else { "Thought" };
                    let header = format!(
                        "{arrow} {state_label} ({:.1}s, {line_count} lines) [Ctrl+T to {}]",
                        dur.as_secs_f64(),
                        if is_collapsed { "expand" } else { "collapse" }
                    );
                    let header_style = Style::default()
                        .fg(Color::DarkGray)
                        .add_modifier(Modifier::ITALIC);
                    let mut lines = vec![Line::from(Span::styled(header, header_style))];
                    if !is_collapsed && !text.is_empty() {
                        lines.extend(wrap_plain_text(
                            text,
                            width as usize,
                            "▎ ",
                            Style::default().fg(Color::DarkGray),
                            Style::default()
                                .fg(Color::Gray)
                                .add_modifier(Modifier::DIM | Modifier::ITALIC),
                        ));
                    }
                    lines
                })
            }
            TranscriptBlock::AssistantMarkdown {
                text,
                streaming,
                version,
                cache,
            } => cache.get_or_render(w, *streaming, *version, |width, is_streaming| {
                let mut lines = vec![Line::from(Span::styled(
                    "◆ Assistant",
                    Style::default()
                        .fg(Color::Cyan)
                        .add_modifier(Modifier::BOLD),
                ))];
                if text.is_empty() && is_streaming {
                    lines.push(Line::from(Span::styled(
                        "  …",
                        Style::default().fg(Color::DarkGray),
                    )));
                } else {
                    lines.extend(render_markdown(text, width, is_streaming));
                }
                lines
            }),
            TranscriptBlock::ToolCall {
                command,
                status,
                exit_code,
                duration,
                output,
                truncated,
                collapsed,
                version,
                cache,
                ..
            } => cache.get_or_render(w, *collapsed, *version, |width, is_collapsed| {
                let (badge, badge_color) = match status {
                    None => ("RUNNING".to_string(), Color::Yellow),
                    Some(ToolRunStatus::Success) => ("OK".to_string(), Color::Green),
                    Some(ToolRunStatus::ExitCode(c)) => (format!("EXIT {c}"), Color::Red),
                    Some(ToolRunStatus::TimedOut) => ("TIMEOUT".to_string(), Color::Red),
                    Some(ToolRunStatus::OutputLimitExceeded) => {
                        ("OUTPUT CAP".to_string(), Color::Red)
                    }
                    Some(ToolRunStatus::Cancelled) => ("CANCELLED".to_string(), Color::Yellow),
                };
                let dur_str = duration
                    .map(|d| format!(" {:.2}s", d.as_secs_f64()))
                    .unwrap_or_default();
                let trunc_str = if *truncated { " (truncated)" } else { "" };
                let _ = exit_code;
                let arrow = if is_collapsed { "▸" } else { "▾" };

                let mut lines = vec![Line::from(vec![
                    Span::styled(
                        format!("{arrow} bash "),
                        Style::default()
                            .fg(Color::Magenta)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("[{badge}]"),
                        Style::default()
                            .fg(badge_color)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        format!("{dur_str}{trunc_str}  [Ctrl+O to toggle output]"),
                        Style::default().fg(Color::DarkGray),
                    ),
                ])];

                lines.extend(wrap_plain_text(
                    command,
                    width as usize,
                    "  $ ",
                    Style::default().fg(Color::Magenta),
                    Style::default()
                        .fg(Color::White)
                        .add_modifier(Modifier::BOLD),
                ));

                if !is_collapsed && !output.is_empty() {
                    let preview_lines: Vec<&str> = output.lines().take(24).collect();
                    let preview_text = if output.lines().count() > 24 {
                        format!(
                            "{}\n… ({} total lines)",
                            preview_lines.join("\n"),
                            output.lines().count()
                        )
                    } else {
                        preview_lines.join("\n")
                    };
                    lines.extend(wrap_plain_text(
                        &preview_text,
                        width as usize,
                        "  │ ",
                        Style::default().fg(Color::DarkGray),
                        Style::default().fg(Color::Gray),
                    ));
                }
                lines
            }),
            TranscriptBlock::Notice {
                kind,
                text,
                version,
                cache,
            } => cache.get_or_render(w, false, *version, |width, _| {
                let (prefix, color) = match kind {
                    NoticeKind::Info => ("ℹ ", Color::Blue),
                    NoticeKind::Warning => ("⚠ ", Color::Yellow),
                    NoticeKind::Error => ("✖ ", Color::Red),
                };
                wrap_plain_text(
                    text,
                    width as usize,
                    prefix,
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                    Style::default().fg(color),
                )
            }),
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct ComposerState {
    text: String,
    /// Cursor position as a UTF-8 byte offset (always a char boundary).
    cursor: usize,
}

impl ComposerState {
    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn insert_str(&mut self, s: &str) {
        let normalized = s.replace("\r\n", "\n").replace('\r', "\n");
        self.text.insert_str(self.cursor, &normalized);
        self.cursor += normalized.len();
    }

    pub fn backspace(&mut self) {
        if self.cursor == 0 {
            return;
        }
        let prev = prev_char_boundary(&self.text, self.cursor);
        self.text.drain(prev..self.cursor);
        self.cursor = prev;
    }

    pub fn delete(&mut self) {
        if self.cursor >= self.text.len() {
            return;
        }
        let next = next_char_boundary(&self.text, self.cursor);
        self.text.drain(self.cursor..next);
    }

    pub fn move_left(&mut self) {
        if self.cursor > 0 {
            self.cursor = prev_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_right(&mut self) {
        if self.cursor < self.text.len() {
            self.cursor = next_char_boundary(&self.text, self.cursor);
        }
    }

    pub fn move_home(&mut self) {
        let before = &self.text[..self.cursor];
        self.cursor = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
    }

    pub fn move_end(&mut self) {
        let after = &self.text[self.cursor..];
        self.cursor = after
            .find('\n')
            .map(|i| self.cursor + i)
            .unwrap_or(self.text.len());
    }

    pub fn clear(&mut self) {
        self.text.clear();
        self.cursor = 0;
    }

    pub fn take(&mut self) -> String {
        self.cursor = 0;
        std::mem::take(&mut self.text)
    }

    /// Return `(line_index, column_display_width)` of the cursor within the composer text.
    pub fn cursor_line_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let line_idx = before.bytes().filter(|&b| b == b'\n').count();
        let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (line_idx, col)
    }

    pub fn line_count(&self) -> usize {
        self.text.split('\n').count().max(1)
    }
}

fn prev_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx.saturating_sub(1);
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn next_char_boundary(s: &str, idx: usize) -> usize {
    let mut i = idx + 1;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i.min(s.len())
}

pub struct AppState {
    pub model: String,
    pub base_url: String,
    pub allow_network: bool,
    pub workspace_display: String,
    pub status: AgentUiStatus,
    pub blocks: Vec<TranscriptBlock>,
    pub composer: ComposerState,
    pub scroll_offset: usize,
    pub follow_bottom: bool,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    pub reasoning_expanded_default: bool,
    pub tool_output_expanded_default: bool,
    pub telemetry: Option<TurnTelemetry>,
    pub toast: Option<(String, Instant)>,
    pub dirty: bool,
}

impl AppState {
    pub fn new(
        model: String,
        base_url: String,
        allow_network: bool,
        workspace_display: String,
        reasoning_expanded_default: bool,
    ) -> Self {
        let mut state = Self {
            model,
            base_url,
            allow_network,
            workspace_display,
            status: AgentUiStatus::Idle,
            blocks: Vec::new(),
            composer: ComposerState::default(),
            scroll_offset: 0,
            follow_bottom: true,
            last_total_lines: 0,
            last_viewport_height: 1,
            reasoning_expanded_default,
            tool_output_expanded_default: true,
            telemetry: None,
            toast: None,
            dirty: true,
        };
        state.push_notice(
            NoticeKind::Info,
            format!(
                "Connected to {} ({}). Workspace: {} [sandbox: {}]. Type /help for commands.",
                state.base_url,
                state.model,
                state.workspace_display,
                if state.allow_network {
                    "network enabled"
                } else {
                    "offline"
                }
            ),
        );
        state
    }

    pub fn is_busy(&self) -> bool {
        self.status != AgentUiStatus::Idle
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
        self.dirty = true;
    }

    pub fn expire_toast(&mut self) {
        if let Some((_, at)) = &self.toast
            && at.elapsed() > Duration::from_secs(3)
        {
            self.toast = None;
            self.dirty = true;
        }
    }

    pub fn push_notice(&mut self, kind: NoticeKind, text: impl Into<String>) {
        self.blocks.push(TranscriptBlock::Notice {
            kind,
            text: text.into(),
            version: 1,
            cache: BlockRenderCache::default(),
        });
        self.dirty = true;
    }

    pub fn latest_assistant_markdown(&self) -> Option<&str> {
        self.blocks.iter().rev().find_map(|b| match b {
            TranscriptBlock::AssistantMarkdown { text, .. } if !text.is_empty() => {
                Some(text.as_str())
            }
            _ => None,
        })
    }

    pub fn toggle_reasoning_blocks(&mut self) {
        self.reasoning_expanded_default = !self.reasoning_expanded_default;
        let collapsed = !self.reasoning_expanded_default;
        for block in &mut self.blocks {
            if let TranscriptBlock::Reasoning {
                collapsed: c,
                version,
                ..
            } = block
            {
                *c = collapsed;
                *version += 1;
            }
        }
        self.set_toast(if collapsed {
            "Reasoning blocks collapsed"
        } else {
            "Reasoning blocks expanded"
        });
    }

    pub fn toggle_tool_blocks(&mut self) {
        self.tool_output_expanded_default = !self.tool_output_expanded_default;
        let collapsed = !self.tool_output_expanded_default;
        for block in &mut self.blocks {
            if let TranscriptBlock::ToolCall {
                collapsed: c,
                version,
                ..
            } = block
            {
                *c = collapsed;
                *version += 1;
            }
        }
        self.set_toast(if collapsed {
            "Tool outputs collapsed"
        } else {
            "Tool outputs expanded"
        });
    }

    pub fn scroll_up(&mut self, lines: usize) {
        if self.scroll_offset > 0 {
            self.scroll_offset = self.scroll_offset.saturating_sub(lines);
            self.follow_bottom = false;
            self.dirty = true;
        } else {
            self.follow_bottom = false;
        }
    }

    pub fn scroll_down(&mut self, lines: usize) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        self.scroll_offset = (self.scroll_offset + lines).min(max_scroll);
        if self.scroll_offset >= max_scroll {
            self.follow_bottom = true;
        }
        self.dirty = true;
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll_offset = 0;
        self.follow_bottom = false;
        self.dirty = true;
    }

    pub fn scroll_to_bottom(&mut self) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        self.scroll_offset = max_scroll;
        self.follow_bottom = true;
        self.dirty = true;
    }

    pub fn handle_key_event(&mut self, key: KeyEvent) -> AppAction {
        match (key.code, key.modifiers) {
            // Instant cancellation when busy, quit when idle.
            (KeyCode::Char('c'), KeyModifiers::CONTROL) => {
                if self.is_busy() {
                    return AppAction::CancelTurn;
                }
                return AppAction::Quit;
            }
            (KeyCode::Esc, _) => {
                if self.is_busy() {
                    return AppAction::CancelTurn;
                }
                if !self.composer.is_empty() {
                    self.composer.clear();
                    self.dirty = true;
                }
                return AppAction::None;
            }
            (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                if !self.is_busy() && self.composer.is_empty() {
                    return AppAction::Quit;
                }
                return AppAction::None;
            }
            // Reasoning & tool collapse toggles
            (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
                self.toggle_reasoning_blocks();
                return AppAction::None;
            }
            (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
                self.toggle_tool_blocks();
                return AppAction::None;
            }
            // Clipboard copy latest assistant Markdown
            (KeyCode::Char('y'), KeyModifiers::CONTROL) => {
                return self.copy_latest_action();
            }
            // Viewport scrolling
            (KeyCode::PageUp, _) => {
                let step = self.last_viewport_height.saturating_sub(2).max(5);
                self.scroll_up(step);
                return AppAction::None;
            }
            (KeyCode::PageDown, _) => {
                let step = self.last_viewport_height.saturating_sub(2).max(5);
                self.scroll_down(step);
                return AppAction::None;
            }
            (KeyCode::Up, m) if m.contains(KeyModifiers::SHIFT) || m.contains(KeyModifiers::CONTROL) => {
                self.scroll_up(3);
                return AppAction::None;
            }
            (KeyCode::Down, m) if m.contains(KeyModifiers::SHIFT) || m.contains(KeyModifiers::CONTROL) => {
                self.scroll_down(3);
                return AppAction::None;
            }
            (KeyCode::Up, KeyModifiers::NONE) if self.composer.is_empty() => {
                self.scroll_up(1);
                return AppAction::None;
            }
            (KeyCode::Down, KeyModifiers::NONE) if self.composer.is_empty() => {
                self.scroll_down(1);
                return AppAction::None;
            }
            (KeyCode::Home, KeyModifiers::CONTROL) => {
                self.scroll_to_top();
                return AppAction::None;
            }
            (KeyCode::End, KeyModifiers::CONTROL) => {
                self.scroll_to_bottom();
                return AppAction::None;
            }
            (KeyCode::Home, KeyModifiers::NONE) if self.composer.is_empty() => {
                self.scroll_to_top();
                return AppAction::None;
            }
            (KeyCode::End, KeyModifiers::NONE) if self.composer.is_empty() => {
                self.scroll_to_bottom();
                return AppAction::None;
            }
            // Composer multiline editing
            (KeyCode::Enter, m) if m.contains(KeyModifiers::SHIFT) || m.contains(KeyModifiers::ALT) => {
                self.composer.insert_char('\n');
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
                self.composer.insert_char('\n');
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Enter, KeyModifiers::NONE) => {
                return self.submit_composer();
            }
            (KeyCode::Backspace, _) => {
                self.composer.backspace();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Delete, _) => {
                self.composer.delete();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Left, _) => {
                self.composer.move_left();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Right, _) => {
                self.composer.move_right();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Home, KeyModifiers::NONE) => {
                self.composer.move_home();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::End, KeyModifiers::NONE) => {
                self.composer.move_end();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                self.composer.insert_char(c);
                self.dirty = true;
                return AppAction::None;
            }
            _ => {}
        }
        AppAction::None
    }

    pub fn handle_paste(&mut self, text: &str) {
        self.composer.insert_str(text);
        self.dirty = true;
    }

    pub fn handle_mouse_event(&mut self, mouse: MouseEvent) {
        match mouse.kind {
            MouseEventKind::ScrollUp => self.scroll_up(3),
            MouseEventKind::ScrollDown => self.scroll_down(3),
            _ => {}
        }
    }

    fn submit_composer(&mut self) -> AppAction {
        let raw = self.composer.text().trim();
        if raw.is_empty() {
            return AppAction::None;
        }

        // Slash commands are handled even before sending to the LLM.
        if raw.starts_with('/') {
            let cmd = raw.split_whitespace().next().unwrap_or("");
            match cmd {
                "/quit" | "/exit" => {
                    self.composer.clear();
                    return AppAction::Quit;
                }
                "/help" => {
                    self.composer.clear();
                    self.push_notice(
                        NoticeKind::Info,
                        "Commands: /help, /clear, /copy, /quit\n\
                         Keys: Enter=send | Shift+Enter / Alt+Enter / Ctrl+J=newline | \
                         Esc / Ctrl+C=cancel turn (Ctrl+C idle=quit) | Ctrl+T=toggle thinking | \
                         Ctrl+O=toggle tool output | Ctrl+Y=copy last response | \
                         PgUp/PgDn / Mouse Wheel=scroll | Ctrl+End=jump bottom",
                    );
                    self.scroll_to_bottom();
                    return AppAction::None;
                }
                "/clear" => {
                    if self.is_busy() {
                        self.set_toast("Cancel active turn first (Esc) before /clear");
                        return AppAction::None;
                    }
                    self.composer.clear();
                    self.blocks.clear();
                    self.telemetry = None;
                    self.scroll_offset = 0;
                    self.follow_bottom = true;
                    self.push_notice(NoticeKind::Info, "Conversation cleared.");
                    return AppAction::ClearHistory;
                }
                "/copy" => {
                    self.composer.clear();
                    return self.copy_latest_action();
                }
                _ => {
                    self.set_toast(format!("Unknown command: {cmd} (try /help)"));
                    return AppAction::None;
                }
            }
        }

        if self.is_busy() {
            self.set_toast("Agent is busy — press Esc or Ctrl+C to cancel first");
            return AppAction::None;
        }

        let prompt = self.composer.take();
        let trimmed = prompt.trim().to_string();
        self.blocks.push(TranscriptBlock::User {
            text: trimmed.clone(),
            version: 1,
            cache: BlockRenderCache::default(),
        });
        self.follow_bottom = true;
        self.dirty = true;
        AppAction::SubmitPrompt(trimmed)
    }

    fn copy_latest_action(&mut self) -> AppAction {
        if let Some(md) = self.latest_assistant_markdown() {
            let owned = md.to_string();
            self.set_toast("Copied latest assistant response to clipboard (OSC 52)");
            AppAction::CopyClipboard(owned)
        } else {
            self.set_toast("No assistant response to copy yet");
            AppAction::None
        }
    }

    pub fn apply_agent_event(&mut self, event: AgentEvent) {
        self.dirty = true;
        match event {
            AgentEvent::TurnStarted => {
                self.status = AgentUiStatus::Thinking;
            }
            AgentEvent::AssistantStepStarted => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::Thinking;
            }
            AgentEvent::ReasoningDelta(chunk) => {
                self.status = AgentUiStatus::Thinking;
                match self.blocks.last_mut() {
                    Some(TranscriptBlock::Reasoning {
                        text,
                        active,
                        version,
                        ..
                    }) if *active => {
                        text.push_str(&chunk);
                        *version += 1;
                    }
                    _ => {
                        self.blocks.push(TranscriptBlock::Reasoning {
                            text: chunk,
                            started_at: Instant::now(),
                            elapsed: None,
                            collapsed: !self.reasoning_expanded_default,
                            active: true,
                            version: 1,
                            cache: BlockRenderCache::default(),
                        });
                    }
                }
            }
            AgentEvent::ContentDelta(chunk) => {
                self.status = AgentUiStatus::Streaming;
                self.finalize_active_reasoning();
                match self.blocks.last_mut() {
                    Some(TranscriptBlock::AssistantMarkdown {
                        text,
                        streaming,
                        version,
                        ..
                    }) if *streaming => {
                        text.push_str(&chunk);
                        *version += 1;
                    }
                    _ => {
                        self.blocks.push(TranscriptBlock::AssistantMarkdown {
                            text: chunk,
                            streaming: true,
                            version: 1,
                            cache: BlockRenderCache::default(),
                        });
                    }
                }
            }
            AgentEvent::ToolStarted { call_id, command } => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::RunningBash(command.clone());
                self.blocks.push(TranscriptBlock::ToolCall {
                    call_id,
                    command,
                    status: None,
                    exit_code: None,
                    duration: None,
                    output: String::new(),
                    truncated: false,
                    collapsed: !self.tool_output_expanded_default,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::ToolFinished {
                call_id,
                command,
                status,
                exit_code,
                duration,
                output_preview,
                truncated,
            } => {
                if let Some(TranscriptBlock::ToolCall {
                    status: st,
                    exit_code: ec,
                    duration: dur,
                    output,
                    truncated: tr,
                    version,
                    ..
                }) = self.blocks.iter_mut().rev().find(
                    |b| matches!(b, TranscriptBlock::ToolCall { call_id: id, .. } if id == &call_id),
                ) {
                    *st = Some(status);
                    *ec = exit_code;
                    *dur = Some(duration);
                    *output = output_preview;
                    *tr = truncated;
                    *version += 1;
                } else {
                    self.blocks.push(TranscriptBlock::ToolCall {
                        call_id,
                        command,
                        status: Some(status),
                        exit_code,
                        duration: Some(duration),
                        output: output_preview,
                        truncated,
                        collapsed: !self.tool_output_expanded_default,
                        version: 1,
                        cache: BlockRenderCache::default(),
                    });
                }
            }
            AgentEvent::TurnUsage {
                prompt_tokens,
                completion_tokens,
                elapsed,
                tokens_per_sec,
            } => {
                self.telemetry = Some(TurnTelemetry {
                    prompt_tokens,
                    completion_tokens,
                    elapsed,
                    tokens_per_sec,
                });
            }
            AgentEvent::MaxTurnsReached(limit) => {
                self.finalize_active_streaming_blocks();
                self.push_notice(
                    NoticeKind::Warning,
                    format!(
                        "Reached max agentic tool turns ({limit}). Inspect progress or send a follow-up prompt."
                    ),
                );
            }
            AgentEvent::TurnCancelled => {
                self.finalize_active_streaming_blocks();
                self.push_notice(NoticeKind::Warning, "Turn cancelled by user.");
            }
            AgentEvent::TurnError(err) => {
                self.finalize_active_streaming_blocks();
                self.push_notice(NoticeKind::Error, err);
            }
            AgentEvent::TurnFinished => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::Idle;
            }
        }
    }

    fn finalize_active_reasoning(&mut self) {
        if let Some(TranscriptBlock::Reasoning {
            started_at,
            elapsed,
            active,
            version,
            ..
        }) = self.blocks.last_mut()
            && *active
        {
            *active = false;
            *elapsed = Some(started_at.elapsed());
            *version += 1;
        }
    }

    fn finalize_active_streaming_blocks(&mut self) {
        for block in self.blocks.iter_mut().rev().take(3) {
            match block {
                TranscriptBlock::Reasoning {
                    started_at,
                    elapsed,
                    active,
                    version,
                    ..
                } if *active => {
                    *active = false;
                    *elapsed = Some(started_at.elapsed());
                    *version += 1;
                }
                TranscriptBlock::AssistantMarkdown {
                    streaming, version, ..
                } if *streaming => {
                    *streaming = false;
                    *version += 1;
                }
                _ => {}
            }
        }
    }
}
