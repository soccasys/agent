use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::layout::Rect;
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::agent::{AgentEvent, PromptSubmission};
use crate::broker::{BrokerAgentState, BrokerSessionInfo, BrokerSnapshot, ResumeCommandSpec};
use crate::compaction::extract_compacted_message;
use crate::llm::ModelInfo;
use crate::markdown::{
    BlockRenderCache, pad_surface_line, render_markdown_on_surface_opts,
    render_markdown_with_rail_opts, wrap_plain_text_padded,
};
use crate::question::{QuestionAnswer, QuestionItem, QuestionResponse};
use crate::sandbox::ToolRunStatus;
use crate::session::{
    LoadedSession, SessionNoticeKind, SessionRecord, SessionSummary, TranscriptSnapshot,
};
use crate::skills::{SkillRegistry, format_skill_content};
use crate::status::StatusKind;
use crate::theme;
use crate::tui::layout::{
    self, CARD_PAD_RIGHT, RAIL_INDENT, TEXT_RAIL_OFFSET,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentUiStatus {
    Idle,
    Thinking,
    Streaming,
    PreparingTool(Option<String>),
    RunningBash(String),
    FetchingWeb(String),
    Exploring(String),
    Compacting,
    SwitchingModel(String),
    AwaitingQuestion,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TerminalTitleState {
    Idle,
    Working,
    AwaitingQuestion,
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdleTitleMarker {
    None,
    Done,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PendingTurnOutcome {
    Completed,
    Cancelled,
    Error,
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
    RunShellCommand(String),
    ContinueTurn,
    SubmitQuestion(QuestionResponse),
    Compact,
    CancelTurn,
    ClearHistory,
    OpenSessionsModal,
    SwitchSession(String),
    SetSessionTitle(String),
    DeleteSession(String),
    RefreshModels,
    SwitchModel {
        model: ModelInfo,
        lookup_metadata: bool,
    },
    CopyClipboard(String),
    Redraw,
    Quit,
}

#[derive(Debug, Clone)]
pub struct TurnTelemetry {
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub elapsed: Duration,
    pub tokens_per_sec: Option<f64>,
}

/// Default preview line caps before a card offers click-to-expand.
pub const BASH_PREVIEW_LINES: usize = 16;
pub const DIFF_PREVIEW_LINES: usize = 20;
pub const EXPLORE_PREVIEW_LINES: usize = 6;

/// Display mode for transcript cards with collapsible or truncated multi-line bodies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CardDisplayMode {
    /// Body hidden; only the compact header is displayed.
    Collapsed,
    /// Default bounded preview (click to expand full body if truncated, or collapse if short).
    #[default]
    Preview,
    /// Full body displayed without preview truncation.
    Expanded,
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
        footer: Option<String>,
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
        expanded: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    QuestionSummary {
        answers: Vec<QuestionAnswer>,
        dismissed: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    SkillLoaded {
        id: String,
        name: String,
        version: u64,
        cache: BlockRenderCache,
    },
    ToolActivity {
        tool_name: String,
        summary: String,
        diff_preview: Option<String>,
        is_error: bool,
        diff_mode: CardDisplayMode,
        version: u64,
        cache: BlockRenderCache,
    },
    ExploreCard {
        call_id: String,
        mission: String,
        live_status: Option<String>,
        steps: Option<usize>,
        duration: Option<Duration>,
        context_tokens: Option<u64>,
        max_context_tokens: Option<u64>,
        tokens_per_sec: Option<f64>,
        is_error: bool,
        preview: String,
        display_mode: CardDisplayMode,
        version: u64,
        cache: BlockRenderCache,
    },
    Notice {
        kind: NoticeKind,
        text: String,
        version: u64,
        cache: BlockRenderCache,
    },
    Compacted {
        before_messages: usize,
        summary_chars: usize,
        automatic: bool,
        message: String,
        collapsed: bool,
        version: u64,
        cache: BlockRenderCache,
    },
    StatusUpdate {
        status: StatusKind,
        message: String,
        version: u64,
        cache: BlockRenderCache,
    },
}

impl TranscriptBlock {
    /// Render full syntax-highlighted lines for this block (used for blocks visible in the viewport).
    pub fn render_lines(&mut self, width: u16) -> &[Line<'static>] {
        self.render_lines_internal(width, true)
    }

    /// Render fast layout-only lines for off-screen height/hit-test measurement, skipping `syntect`
    /// highlighting on uncached blocks while preserving exact line counts and text (and never
    /// downgrading an already-highlighted cache entry).
    pub fn render_lines_measured(&mut self, width: u16) -> &[Line<'static>] {
        self.render_lines_internal(width, false)
    }

    /// Whether this block currently holds a syntax-highlighted render cache entry.
    pub fn is_cache_highlighted(&self) -> bool {
        self.cache_ref().is_highlighted()
    }

    /// Whether this block currently has materialized `Vec<Line<'static>>` allocated in its cache.
    pub fn has_materialized_cache(&self) -> bool {
        self.cache_ref().has_materialized_lines()
    }

    /// Record the frame epoch in which this block's rendered lines were last used (for LRU eviction).
    pub fn touch_cache(&mut self, epoch: u64) {
        self.cache_mut().touch(epoch);
    }

    /// Last frame epoch in which this block's rendered lines were used.
    pub fn cache_last_used_epoch(&self) -> u64 {
        self.cache_ref().last_used_epoch()
    }

    /// Evict materialized `Line` allocations while retaining `measured_height` for scrollbar accuracy.
    pub fn evict_cache_lines(&mut self) -> bool {
        self.cache_mut().evict_lines()
    }

    /// Exact cached height for `width` if this block has been rendered/measured at the current state
    /// (retained even after LRU eviction of materialized lines).
    pub fn measured_height(&self, width: u16) -> Option<usize> {
        let w = width.max(10);
        let collapsed = self.cache_key_collapsed();
        let version = self.cache_version();
        self.cache_ref().measured_height(w, collapsed, version)
    }

    /// Exact cached height when known, otherwise a strictly O(1) heuristic estimate (never scanning
    /// full text buffers) so total height / scrollbar calculations stay sub-millisecond even across
    /// 20,000+ transcript blocks.
    pub fn height_or_estimate(&self, width: u16) -> usize {
        if let Some(exact) = self.measured_height(width) {
            return exact;
        }
        let w = width.max(10) as usize;
        let inner_w = w.saturating_sub(TEXT_RAIL_OFFSET + CARD_PAD_RIGHT).max(4);
        match self {
            TranscriptBlock::User { text, .. } => 2 + (text.len() / inner_w).max(1),
            TranscriptBlock::Reasoning {
                text, collapsed, ..
            } => {
                if *collapsed || text.is_empty() {
                    1
                } else {
                    1 + (text.len() / inner_w).max(1)
                }
            }
            TranscriptBlock::AssistantMarkdown { text, footer, .. } => {
                let base = (text.len() / inner_w).max(1);
                base + if footer.is_some() { 2 } else { 0 }
            }
            TranscriptBlock::ToolCall {
                command,
                output,
                collapsed,
                expanded,
                ..
            } => {
                let hdr = 3 + (command.len() / inner_w);
                if *collapsed || output.is_empty() {
                    hdr
                } else if *expanded {
                    hdr + 1 + (output.len() / inner_w).max(1)
                } else {
                    hdr + 1 + (output.len() / inner_w).clamp(1, BASH_PREVIEW_LINES + 1)
                }
            }
            TranscriptBlock::QuestionSummary {
                answers, dismissed, ..
            } => {
                if *dismissed {
                    3
                } else {
                    2 + answers.len().max(1) * 3
                }
            }
            TranscriptBlock::SkillLoaded { .. } => 1,
            TranscriptBlock::ToolActivity {
                diff_preview,
                diff_mode,
                ..
            } => match diff_preview {
                None => 1,
                Some(_) if *diff_mode == CardDisplayMode::Collapsed => 3,
                Some(diff) if *diff_mode == CardDisplayMode::Expanded => {
                    4 + (diff.len() / inner_w).max(1)
                }
                Some(diff) => 4 + (diff.len() / inner_w).clamp(1, DIFF_PREVIEW_LINES + 1),
            },
            TranscriptBlock::ExploreCard {
                preview,
                display_mode,
                ..
            } => {
                if *display_mode == CardDisplayMode::Collapsed || preview.is_empty() {
                    3
                } else if *display_mode == CardDisplayMode::Expanded {
                    4 + (preview.len() / inner_w).max(1)
                } else {
                    4 + (preview.len() / inner_w).clamp(1, EXPLORE_PREVIEW_LINES + 1)
                }
            }
            TranscriptBlock::Notice { text, .. } => (text.len() / inner_w).max(1),
            TranscriptBlock::Compacted {
                message, collapsed, ..
            } => {
                if *collapsed || message.is_empty() {
                    1
                } else {
                    6 + (message.len() / inner_w).max(1)
                }
            }
            TranscriptBlock::StatusUpdate { message, .. } => 3 + (message.len() / inner_w).max(1),
        }
    }

    fn cache_key_collapsed(&self) -> bool {
        match self {
            TranscriptBlock::User { .. }
            | TranscriptBlock::QuestionSummary { .. }
            | TranscriptBlock::SkillLoaded { .. }
            | TranscriptBlock::Notice { .. }
            | TranscriptBlock::StatusUpdate { .. } => false,
            TranscriptBlock::Reasoning { collapsed, .. }
            | TranscriptBlock::ToolCall { collapsed, .. }
            | TranscriptBlock::Compacted { collapsed, .. } => *collapsed,
            TranscriptBlock::AssistantMarkdown { streaming, .. } => *streaming,
            TranscriptBlock::ToolActivity { diff_mode, .. } => {
                *diff_mode == CardDisplayMode::Collapsed
            }
            TranscriptBlock::ExploreCard { display_mode, .. } => {
                *display_mode == CardDisplayMode::Collapsed
            }
        }
    }

    fn cache_version(&self) -> u64 {
        match self {
            TranscriptBlock::User { version, .. }
            | TranscriptBlock::Reasoning { version, .. }
            | TranscriptBlock::AssistantMarkdown { version, .. }
            | TranscriptBlock::ToolCall { version, .. }
            | TranscriptBlock::QuestionSummary { version, .. }
            | TranscriptBlock::SkillLoaded { version, .. }
            | TranscriptBlock::ToolActivity { version, .. }
            | TranscriptBlock::ExploreCard { version, .. }
            | TranscriptBlock::Notice { version, .. }
            | TranscriptBlock::Compacted { version, .. }
            | TranscriptBlock::StatusUpdate { version, .. } => *version,
        }
    }

    fn cache_ref(&self) -> &BlockRenderCache {
        match self {
            TranscriptBlock::User { cache, .. }
            | TranscriptBlock::Reasoning { cache, .. }
            | TranscriptBlock::AssistantMarkdown { cache, .. }
            | TranscriptBlock::ToolCall { cache, .. }
            | TranscriptBlock::QuestionSummary { cache, .. }
            | TranscriptBlock::SkillLoaded { cache, .. }
            | TranscriptBlock::ToolActivity { cache, .. }
            | TranscriptBlock::ExploreCard { cache, .. }
            | TranscriptBlock::Notice { cache, .. }
            | TranscriptBlock::Compacted { cache, .. }
            | TranscriptBlock::StatusUpdate { cache, .. } => cache,
        }
    }

    fn cache_mut(&mut self) -> &mut BlockRenderCache {
        match self {
            TranscriptBlock::User { cache, .. }
            | TranscriptBlock::Reasoning { cache, .. }
            | TranscriptBlock::AssistantMarkdown { cache, .. }
            | TranscriptBlock::ToolCall { cache, .. }
            | TranscriptBlock::QuestionSummary { cache, .. }
            | TranscriptBlock::SkillLoaded { cache, .. }
            | TranscriptBlock::ToolActivity { cache, .. }
            | TranscriptBlock::ExploreCard { cache, .. }
            | TranscriptBlock::Notice { cache, .. }
            | TranscriptBlock::Compacted { cache, .. }
            | TranscriptBlock::StatusUpdate { cache, .. } => cache,
        }
    }

    fn render_lines_internal(&mut self, width: u16, highlight_code: bool) -> &[Line<'static>] {
        let w = width.max(10);
        match self {
            TranscriptBlock::User {
                text,
                version,
                cache,
            } => cache.get_or_render(w, false, *version, |width, _| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let bar = Style::default().fg(theme::ACCENT_BLUE).bg(bg);
                let mut lines = vec![pad_surface_line(
                    vec![Span::styled("┃", bar)],
                    width,
                    bg,
                )];
                lines.extend(wrap_plain_text_padded(
                    text,
                    width,
                    CARD_PAD_RIGHT,
                    "┃ ",
                    bar,
                    Style::default().fg(theme::FG_BRIGHT).bg(bg),
                ));
                lines.push(pad_surface_line(
                    vec![Span::styled("┃", bar)],
                    width,
                    bg,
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
            } => cache.get_or_render(w, *collapsed, *version, |width, is_collapsed| {
                let dur = elapsed.unwrap_or_else(|| started_at.elapsed());
                let line_count = text.lines().count();
                let arrow = if is_collapsed { "▸" } else { "▾" };
                let state_label = if *active { "Thinking…" } else { "Thought" };
                let header = format!(
                    "{arrow} {state_label} · {:.1}s · {line_count} lines  (Ctrl+T)",
                    dur.as_secs_f64(),
                );
                let header_style = Style::default()
                    .fg(theme::FG_DIM)
                    .add_modifier(Modifier::ITALIC);
                let mut lines = vec![Line::from(vec![
                    Span::raw(RAIL_INDENT),
                    Span::styled(header, header_style),
                ])];
                if !is_collapsed && !text.is_empty() {
                    lines.extend(wrap_plain_text_padded(
                        text,
                        width as usize,
                        CARD_PAD_RIGHT,
                        "▎ ",
                        Style::default().fg(theme::FG_DIM),
                        Style::default()
                            .fg(theme::FG_MUTED)
                            .add_modifier(Modifier::ITALIC),
                    ));
                }
                lines
            }),
            TranscriptBlock::AssistantMarkdown {
                text,
                streaming,
                footer,
                version,
                cache,
            } => cache.get_or_render_with_highlight(
                w,
                *streaming,
                *version,
                highlight_code,
                |width, is_streaming, hl| {
                    let mut lines = if text.is_empty() && is_streaming {
                        vec![Line::from(vec![
                            Span::raw(RAIL_INDENT),
                            Span::styled("…", Style::default().fg(theme::FG_DIM)),
                        ])]
                    } else {
                        render_markdown_with_rail_opts(text, width, TEXT_RAIL_OFFSET, is_streaming, hl)
                    };
                    if !is_streaming && let Some(meta) = footer.as_deref() {
                        lines.push(Line::default());
                        lines.push(Line::from(vec![
                            Span::raw(RAIL_INDENT),
                            Span::styled("agent", Style::default().fg(theme::ACCENT_BLUE)),
                            Span::styled(format!(" · {meta}"), Style::default().fg(theme::FG_MUTED)),
                        ]));
                    }
                    lines
                },
            ),
            TranscriptBlock::ToolCall {
                command,
                status,
                exit_code,
                duration,
                output,
                truncated,
                collapsed,
                expanded,
                version,
                cache,
                ..
            } => cache.get_or_render(w, *collapsed, *version, |width, is_collapsed| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let _ = exit_code;
                let (status_label, accent_color) = match status {
                    None => ("running…".to_string(), theme::ACCENT_YELLOW),
                    Some(ToolRunStatus::Success) => (String::new(), theme::FG_DIM),
                    Some(ToolRunStatus::ExitCode(c)) => (format!("exit {c}"), theme::ACCENT_RED),
                    Some(ToolRunStatus::TimedOut) => ("timeout".to_string(), theme::ACCENT_RED),
                    Some(ToolRunStatus::OutputLimitExceeded) => {
                        ("output cap".to_string(), theme::ACCENT_YELLOW)
                    }
                    Some(ToolRunStatus::Cancelled) => {
                        ("cancelled".to_string(), theme::ACCENT_YELLOW)
                    }
                };

                let bar = Style::default().fg(accent_color).bg(bg);
                let mut lines = vec![pad_surface_line(
                    vec![Span::styled("▎", bar)],
                    width,
                    bg,
                )];

                // Build compact metadata badges (status, timing, truncation, collapse count).
                let mut meta_parts: Vec<String> = Vec::new();
                if !status_label.is_empty() {
                    meta_parts.push(format!("[{status_label}]"));
                }
                if let Some(d) = duration {
                    meta_parts.push(format!("{:.2}s", d.as_secs_f64()));
                }
                if *truncated {
                    meta_parts.push("truncated".to_string());
                }
                if is_collapsed && !output.trim_end_matches('\n').is_empty() {
                    meta_parts.push(format!(
                        "▸ {} lines · click / Ctrl+O",
                        output.trim_end_matches('\n').lines().count()
                    ));
                }
                let meta_text = meta_parts.join(" · ");
                let meta_style = Style::default()
                    .fg(if status_label.is_empty() {
                        theme::FG_DIM
                    } else {
                        accent_color
                    })
                    .bg(bg);

                // Flex-like header row: right-align short metadata on the `$ cmd` line when it
                // fits cleanly with symmetric right padding; otherwise wrap and stack below.
                let prefix = "▎ $ ";
                let prefix_w = UnicodeWidthStr::width(prefix);
                let cmd_w = UnicodeWidthStr::width(command.as_str());
                let meta_w = UnicodeWidthStr::width(meta_text.as_str());
                let fits_inline = !command.contains('\n')
                    && !meta_text.is_empty()
                    && prefix_w + cmd_w + 2 + meta_w + CARD_PAD_RIGHT <= width;

                if fits_inline {
                    let spacer = width - (prefix_w + cmd_w + meta_w + CARD_PAD_RIGHT);
                    lines.push(pad_surface_line(
                        vec![
                            Span::styled(prefix, Style::default().fg(theme::FG_MUTED).bg(bg)),
                            Span::styled(
                                command.clone(),
                                Style::default().fg(theme::FG_BRIGHT).bg(bg),
                            ),
                            Span::styled(" ".repeat(spacer), Style::default().bg(bg)),
                            Span::styled(meta_text, meta_style),
                        ],
                        width,
                        bg,
                    ));
                } else {
                    let cmd_wrapped = wrap_plain_text_padded(
                        command,
                        width,
                        CARD_PAD_RIGHT,
                        prefix,
                        Style::default().fg(theme::FG_MUTED).bg(bg),
                        Style::default().fg(theme::FG_BRIGHT).bg(bg),
                    );
                    lines.extend(cmd_wrapped);

                    if !meta_text.is_empty() {
                        lines.push(pad_surface_line(
                            vec![Span::styled("▎ ", bar), Span::styled(meta_text, meta_style)],
                            width,
                            bg,
                        ));
                    }
                }

                let trimmed_output = output.trim_end_matches('\n');
                if !is_collapsed && !trimmed_output.is_empty() {
                    lines.push(pad_surface_line(
                        vec![Span::styled("▎", bar)],
                        width,
                        bg,
                    ));
                    let all_lines: Vec<&str> = trimmed_output.lines().collect();
                    let hint_style = Style::default()
                        .fg(theme::FG_DIM)
                        .bg(bg)
                        .add_modifier(Modifier::ITALIC);
                    if all_lines.len() > BASH_PREVIEW_LINES && !*expanded {
                        let hidden = all_lines.len() - BASH_PREVIEW_LINES;
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled(
                                    format!("▸ ({hidden} earlier lines — click to expand)"),
                                    hint_style,
                                ),
                            ],
                            width,
                            bg,
                        ));
                        let tail = all_lines[all_lines.len() - BASH_PREVIEW_LINES..].join("\n");
                        lines.extend(wrap_plain_text_padded(
                            &tail,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                    } else if all_lines.len() > BASH_PREVIEW_LINES && *expanded {
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled(
                                    format!(
                                        "▾ showing all {} lines — click to collapse",
                                        all_lines.len()
                                    ),
                                    hint_style,
                                ),
                            ],
                            width,
                            bg,
                        ));
                        lines.extend(wrap_plain_text_padded(
                            trimmed_output,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled("▾ click to collapse", hint_style),
                            ],
                            width,
                            bg,
                        ));
                    } else {
                        lines.extend(wrap_plain_text_padded(
                            trimmed_output,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                    }
                }

                lines.push(pad_surface_line(
                    vec![Span::styled("▎", bar)],
                    width,
                    bg,
                ));
                lines
            }),
            TranscriptBlock::QuestionSummary {
                answers,
                dismissed,
                version,
                cache,
            } => cache.get_or_render_with_highlight(w, false, *version, highlight_code, |width, _, hl| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let bar = Style::default().fg(theme::ACCENT_HEADING).bg(bg);
                let mut lines = vec![pad_surface_line(
                    vec![Span::styled("▎", bar)],
                    width,
                    bg,
                )];
                if *dismissed {
                    lines.push(pad_surface_line(
                        vec![
                            Span::styled("▎ ", bar),
                            Span::styled(
                                "Question dismissed",
                                Style::default()
                                    .fg(theme::FG_MUTED)
                                    .bg(bg)
                                    .add_modifier(Modifier::ITALIC),
                            ),
                        ],
                        width,
                        bg,
                    ));
                } else {
                    for (i, ans) in answers.iter().enumerate() {
                        if i > 0 {
                            lines.push(pad_surface_line(
                                vec![Span::styled("▎", bar)],
                                width,
                                bg,
                            ));
                        }
                        if let Some(ctx) = ans.context.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                            let inner_w = width.saturating_sub(2 + CARD_PAD_RIGHT).max(10);
                            for md_line in render_markdown_on_surface_opts(ctx, inner_w, bg, hl) {
                                let mut row = Vec::with_capacity(md_line.spans.len() + 1);
                                row.push(Span::styled("▎ ", bar));
                                row.extend(md_line.spans);
                                lines.push(pad_surface_line(row, width, bg));
                            }
                            lines.push(pad_surface_line(
                                vec![Span::styled("▎", bar)],
                                width,
                                bg,
                            ));
                        }
                        let header = format!("[{}] {}", ans.header, ans.question);
                        lines.extend(wrap_plain_text_padded(
                            &header,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                        let answer_str = if ans.selected.is_empty() {
                            "(no selection)".to_string()
                        } else {
                            ans.selected.join(", ")
                        };
                        lines.extend(wrap_plain_text_padded(
                            &answer_str,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ → ",
                            Style::default().fg(theme::ACCENT_CODE).bg(bg),
                            Style::default()
                                .fg(theme::FG_BRIGHT)
                                .bg(bg)
                                .add_modifier(Modifier::BOLD),
                        ));
                    }
                }
                lines.push(pad_surface_line(
                    vec![Span::styled("▎", bar)],
                    width,
                    bg,
                ));
                lines
            }),
            TranscriptBlock::SkillLoaded {
                id,
                name,
                version,
                cache,
            } => cache.get_or_render(w, false, *version, |_, _| {
                vec![Line::from(vec![
                    Span::raw(RAIL_INDENT),
                    Span::styled(
                        "✦ skill ",
                        Style::default()
                            .fg(theme::ACCENT_HEADING)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        id.clone(),
                        Style::default()
                            .fg(theme::ACCENT_CODE)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(format!(" ({name})"), Style::default().fg(theme::FG_MUTED)),
                ])]
            }),
            TranscriptBlock::ToolActivity {
                tool_name,
                summary,
                diff_preview,
                is_error,
                diff_mode,
                version,
                cache,
            } => cache.get_or_render(w, *diff_mode == CardDisplayMode::Collapsed, *version, |width, _| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let mut parsed = parse_tool_activity(tool_name, summary, *is_error);
                let bar = Style::default().fg(parsed.bar_color).bg(bg);

                if let Some(diff) = diff_preview {
                    let trimmed_diff = diff.trim_end_matches('\n');
                    let all_lines: Vec<&str> = if trimmed_diff.trim().is_empty() {
                        Vec::new()
                    } else {
                        trimmed_diff.lines().collect()
                    };
                    let total_diff_lines = all_lines.len();
                    let is_truncated = total_diff_lines > DIFF_PREVIEW_LINES;
                    if *diff_mode == CardDisplayMode::Collapsed && !all_lines.is_empty() {
                        let badge = format!("▸ {total_diff_lines} lines");
                        if parsed.meta.is_empty() {
                            parsed.meta = badge;
                        } else {
                            parsed.meta = format!("{}, {badge}", parsed.meta);
                        }
                    }

                    let mut lines = vec![pad_surface_line(
                        vec![Span::styled("▎", bar)],
                        width,
                        bg,
                    )];
                    lines.extend(render_tool_activity_header(&parsed, width, bg, true));
                    if *diff_mode != CardDisplayMode::Collapsed && !all_lines.is_empty() {
                        lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                        let visible_count = if *diff_mode == CardDisplayMode::Expanded {
                            total_diff_lines
                        } else {
                            total_diff_lines.min(DIFF_PREVIEW_LINES)
                        };
                        for dline in all_lines.iter().take(visible_count) {
                            let (fg, row_bg) = if dline.starts_with('+') {
                                (theme::DIFF_ADD_FG, theme::DIFF_ADD_BG)
                            } else if dline.starts_with('-') {
                                (theme::DIFF_DEL_FG, theme::DIFF_DEL_BG)
                            } else if dline.starts_with("@@") {
                                (theme::DIFF_HUNK_FG, bg)
                            } else {
                                (theme::FG_MUTED, bg)
                            };
                            lines.extend(wrap_plain_text_padded(
                                dline,
                                width,
                                CARD_PAD_RIGHT,
                                "▎ ",
                                Style::default().fg(parsed.bar_color).bg(row_bg),
                                Style::default().fg(fg).bg(row_bg),
                            ));
                        }
                        if is_truncated {
                            let hint_style = Style::default()
                                .fg(theme::FG_DIM)
                                .bg(bg)
                                .add_modifier(Modifier::ITALIC);
                            let hint = if *diff_mode == CardDisplayMode::Expanded {
                                format!("▾ click to collapse ({total_diff_lines} diff lines)")
                            } else {
                                let hidden = total_diff_lines - visible_count;
                                format!("▸ … ({hidden} more diff lines — click to expand)")
                            };
                            lines.push(pad_surface_line(
                                vec![Span::styled("▎ ", bar), Span::styled(hint, hint_style)],
                                width,
                                bg,
                            ));
                        }
                    }
                    lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                    lines
                } else {
                    // Compact 1-row elevated surface strip matching the bash card language
                    // (color-coded left bar, aligned verb column, crisp target, right-aligned meta).
                    render_tool_activity_header(&parsed, width, bg, false)
                }
            }),
            TranscriptBlock::ExploreCard {
                mission,
                live_status,
                steps,
                duration,
                context_tokens,
                max_context_tokens,
                tokens_per_sec,
                is_error,
                preview,
                display_mode,
                version,
                cache,
                ..
            } => cache.get_or_render(w, *display_mode == CardDisplayMode::Collapsed, *version, |width, _| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let accent = if live_status.is_some() {
                    theme::ACCENT_YELLOW
                } else if *is_error {
                    theme::ACCENT_RED
                } else {
                    theme::ACCENT_BLUE
                };
                let bar = Style::default().fg(accent).bg(bg);
                let mut lines = vec![pad_surface_line(vec![Span::styled("▎", bar)], width, bg)];

                let trimmed_preview = preview.trim_end_matches('\n');
                let preview_lines: Vec<&str> = if trimmed_preview.trim().is_empty() {
                    Vec::new()
                } else {
                    trimmed_preview.lines().collect()
                };
                let is_truncated = preview_lines.len() > EXPLORE_PREVIEW_LINES;

                let tel = format_explore_telemetry(
                    *context_tokens,
                    *max_context_tokens,
                    *tokens_per_sec,
                );
                let meta = if let Some(live) = live_status {
                    if tel.is_empty() {
                        live.clone()
                    } else {
                        format!("{live} · {tel}")
                    }
                } else {
                    let st = steps.unwrap_or(0);
                    let mut parts = vec![format!("{st} steps")];
                    if let Some(d) = duration {
                        parts.push(format!("{:.1}s", d.as_secs_f64()));
                    }
                    if !tel.is_empty() {
                        parts.push(tel);
                    }
                    if *display_mode == CardDisplayMode::Collapsed && !preview_lines.is_empty() {
                        parts.push(format!("▸ {} lines", preview_lines.len()));
                    }
                    format!("done ({})", parts.join(" · "))
                };
                let verb = "explore  ";
                let prefix_w = 2 + UnicodeWidthStr::width(verb);
                let mission_w = UnicodeWidthStr::width(mission.as_str());
                let meta_w = UnicodeWidthStr::width(meta.as_str());
                let verb_style = Style::default()
                    .fg(accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD);
                let meta_style = Style::default().fg(theme::FG_MUTED).bg(bg);

                if !mission.contains('\n')
                    && prefix_w + mission_w + 2 + meta_w + CARD_PAD_RIGHT <= width
                {
                    let spacer = width - (prefix_w + mission_w + meta_w + CARD_PAD_RIGHT);
                    lines.push(pad_surface_line(
                        vec![
                            Span::styled("▎ ", bar),
                            Span::styled(verb, verb_style),
                            Span::styled(
                                mission.clone(),
                                Style::default().fg(theme::FG_BRIGHT).bg(bg),
                            ),
                            Span::styled(" ".repeat(spacer), Style::default().bg(bg)),
                            Span::styled(meta, meta_style),
                        ],
                        width,
                        bg,
                    ));
                } else {
                    if prefix_w + meta_w + CARD_PAD_RIGHT <= width {
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled(verb, verb_style),
                                Span::styled(meta, meta_style),
                            ],
                            width,
                            bg,
                        ));
                    } else {
                        lines.push(pad_surface_line(
                            vec![Span::styled("▎ ", bar), Span::styled(verb, verb_style)],
                            width,
                            bg,
                        ));
                        lines.extend(wrap_plain_text_padded(
                            &meta,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            meta_style,
                        ));
                    }
                    lines.extend(wrap_plain_text_padded(
                        mission,
                        width,
                        CARD_PAD_RIGHT,
                        "▎ ",
                        bar,
                        Style::default().fg(theme::FG_BRIGHT).bg(bg),
                    ));
                }
                if live_status.is_none()
                    && *display_mode != CardDisplayMode::Collapsed
                    && !preview_lines.is_empty()
                {
                    lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                    if is_truncated && *display_mode == CardDisplayMode::Preview {
                        let shown = preview_lines[..EXPLORE_PREVIEW_LINES].join("\n");
                        lines.extend(wrap_plain_text_padded(
                            &shown,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                        let hidden = preview_lines.len() - EXPLORE_PREVIEW_LINES;
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled(
                                    format!("▸ … ({hidden} more lines — click to expand)"),
                                    Style::default()
                                        .fg(theme::FG_DIM)
                                        .bg(bg)
                                        .add_modifier(Modifier::ITALIC),
                                ),
                            ],
                            width,
                            bg,
                        ));
                    } else {
                        lines.extend(wrap_plain_text_padded(
                            trimmed_preview,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            Style::default().fg(theme::FG_MUTED).bg(bg),
                        ));
                        if is_truncated {
                            lines.push(pad_surface_line(
                                vec![
                                    Span::styled("▎ ", bar),
                                    Span::styled(
                                        format!(
                                            "▾ click to collapse ({} lines)",
                                            preview_lines.len()
                                        ),
                                        Style::default()
                                            .fg(theme::FG_DIM)
                                            .bg(bg)
                                            .add_modifier(Modifier::ITALIC),
                                    ),
                                ],
                                width,
                                bg,
                            ));
                        }
                    }
                }
                lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                lines
            }),
            TranscriptBlock::Notice {
                kind,
                text,
                version,
                cache,
            } => cache.get_or_render(w, false, *version, |width, _| {
                let color = match kind {
                    NoticeKind::Info => theme::FG_MUTED,
                    NoticeKind::Warning => theme::ACCENT_YELLOW,
                    NoticeKind::Error => theme::ACCENT_RED,
                };
                let prefix = match kind {
                    NoticeKind::Info => RAIL_INDENT,
                    NoticeKind::Warning => "  ⚠ ",
                    NoticeKind::Error => "  ✖ ",
                };
                wrap_plain_text_padded(
                    text,
                    width as usize,
                    CARD_PAD_RIGHT,
                    prefix,
                    Style::default().fg(color),
                    Style::default().fg(color),
                )
            }),
            TranscriptBlock::Compacted {
                before_messages,
                summary_chars,
                automatic,
                message,
                collapsed,
                version,
                cache,
            } => cache.get_or_render_with_highlight(
                w,
                *collapsed,
                *version,
                highlight_code,
                |width, is_collapsed, hl| {
                    let width = width as usize;
                    let kind_label = if *automatic {
                        "Auto-compacted"
                    } else {
                        "Compacted"
                    };
                    let summary_line = format!(
                        "{kind_label} conversation context ({before_messages} messages -> {summary_chars} char summary)."
                    );
                    let trimmed = message.trim();
                    let has_body = !trimmed.is_empty();

                    if is_collapsed || !has_body {
                        let base_style = Style::default().fg(theme::FG_MUTED);
                        if !has_body {
                            return wrap_plain_text_padded(
                                &summary_line,
                                width,
                                CARD_PAD_RIGHT,
                                RAIL_INDENT,
                                base_style,
                                base_style,
                            );
                        }
                        let header = format!("▸ {summary_line}");
                        let hint = "  · click to view";
                        let single_line_w =
                            TEXT_RAIL_OFFSET + header.width() + hint.width() + CARD_PAD_RIGHT;
                        if single_line_w <= width {
                            return vec![Line::from(vec![
                                Span::raw(RAIL_INDENT),
                                Span::styled(header, base_style),
                                Span::styled(
                                    hint,
                                    Style::default()
                                        .fg(theme::FG_DIM)
                                        .add_modifier(Modifier::ITALIC),
                                ),
                            ])];
                        }
                        return wrap_plain_text_padded(
                            &format!("{header} · click to view"),
                            width,
                            CARD_PAD_RIGHT,
                            RAIL_INDENT,
                            base_style,
                            base_style,
                        );
                    }

                    let bg = theme::BG_SURFACE;
                    let bar = Style::default().fg(theme::ACCENT_BLUE).bg(bg);
                    let header_style = Style::default()
                        .fg(theme::ACCENT_BLUE)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD);
                    let hint_style = Style::default()
                        .fg(theme::FG_DIM)
                        .bg(bg)
                        .add_modifier(Modifier::ITALIC);
                    let mut lines = vec![pad_surface_line(
                        vec![Span::styled("▎", bar)],
                        width,
                        bg,
                    )];
                    let header = format!("▾ {summary_line}");
                    let header_hint = "  · click to collapse";
                    let header_single_w =
                        TEXT_RAIL_OFFSET + header.width() + header_hint.width() + CARD_PAD_RIGHT;
                    if header_single_w <= width {
                        lines.push(pad_surface_line(
                            vec![
                                Span::styled("▎ ", bar),
                                Span::styled(header, header_style),
                                Span::styled(header_hint, hint_style),
                            ],
                            width,
                            bg,
                        ));
                    } else {
                        lines.extend(wrap_plain_text_padded(
                            &header,
                            width,
                            CARD_PAD_RIGHT,
                            "▎ ",
                            bar,
                            header_style,
                        ));
                    }
                    lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                    let md_width = width.saturating_sub(TEXT_RAIL_OFFSET + CARD_PAD_RIGHT).max(4);
                    let rendered = render_markdown_on_surface_opts(trimmed, md_width, bg, hl);
                    for mut line in rendered {
                        let mut spans = vec![Span::styled("▎ ", bar)];
                        spans.append(&mut line.spans);
                        lines.push(pad_surface_line(spans, width, bg));
                    }
                    lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                    lines.push(pad_surface_line(
                        vec![
                            Span::styled("▎ ", bar),
                            Span::styled("▾ click to collapse", hint_style),
                        ],
                        width,
                        bg,
                    ));
                    lines.push(pad_surface_line(vec![Span::styled("▎", bar)], width, bg));
                    lines
                },
            ),
            TranscriptBlock::StatusUpdate {
                status,
                message,
                version,
                cache,
            } => cache.get_or_render_with_highlight(w, false, *version, highlight_code, |width, _, hl| {
                let width = width as usize;
                let bg = theme::BG_SURFACE;
                let (accent, badge) = match status {
                    StatusKind::Completed => (theme::ACCENT_GREEN, "● status_update · completed"),
                    StatusKind::Blocked => (theme::ACCENT_YELLOW, "● status_update · blocked"),
                    StatusKind::Failed => (theme::ACCENT_RED, "● status_update · failed"),
                };
                let bar = Style::default().fg(accent).bg(bg);
                let mut lines = vec![
                    pad_surface_line(vec![Span::styled("┃", bar)], width, bg),
                    pad_surface_line(
                        vec![
                            Span::styled("┃ ", bar),
                            Span::styled(
                                badge,
                                Style::default()
                                    .fg(accent)
                                    .bg(bg)
                                    .add_modifier(Modifier::BOLD),
                            ),
                        ],
                        width,
                        bg,
                    ),
                ];
                let md_width = width.saturating_sub(TEXT_RAIL_OFFSET + CARD_PAD_RIGHT).max(4);
                let rendered = render_markdown_on_surface_opts(message, md_width, bg, hl);
                for mut line in rendered {
                    let mut spans = vec![Span::styled("┃ ", bar)];
                    spans.append(&mut line.spans);
                    lines.push(pad_surface_line(spans, width, bg));
                }
                lines.push(pad_surface_line(vec![Span::styled("┃", bar)], width, bg));
                lines
            }),
        }
    }

    /// Attempt to expand/collapse this block in response to a single mouse click at `local_row`
    /// (0-based row offset within the block's rendered lines at `width`).
    ///
    /// Clicking anywhere inside a collapsible/expandable card toggles its state; drag-selecting
    /// text across the card is handled before this method and never triggers a toggle.
    /// Returns `true` when the block state changed.
    pub fn toggle_at_local_row(&mut self, width: u16, local_row: usize) -> bool {
        let len = self.render_lines_measured(width).len();
        if local_row >= len {
            return false;
        }

        match self {
            TranscriptBlock::Reasoning {
                collapsed, version, ..
            } => {
                *collapsed = !*collapsed;
                *version += 1;
                true
            }
            TranscriptBlock::ToolCall {
                output,
                collapsed,
                expanded,
                version,
                ..
            } => {
                let trimmed = output.trim_end_matches('\n');
                if trimmed.is_empty() {
                    return false;
                }
                let is_truncated = trimmed.lines().count() > BASH_PREVIEW_LINES;
                if *collapsed {
                    *collapsed = false;
                    *expanded = false;
                } else if is_truncated && !*expanded {
                    *expanded = true;
                } else {
                    *collapsed = true;
                    *expanded = false;
                }
                *version += 1;
                true
            }
            TranscriptBlock::ToolActivity {
                diff_preview: Some(diff),
                diff_mode,
                version,
                ..
            } => {
                let trimmed = diff.trim_end_matches('\n');
                if trimmed.trim().is_empty() {
                    return false;
                }
                let is_truncated = trimmed.lines().count() > DIFF_PREVIEW_LINES;
                *diff_mode = match *diff_mode {
                    CardDisplayMode::Collapsed => CardDisplayMode::Preview,
                    CardDisplayMode::Preview => {
                        if is_truncated {
                            CardDisplayMode::Expanded
                        } else {
                            CardDisplayMode::Collapsed
                        }
                    }
                    CardDisplayMode::Expanded => CardDisplayMode::Collapsed,
                };
                *version += 1;
                true
            }
            TranscriptBlock::ExploreCard {
                live_status: None,
                preview,
                display_mode,
                version,
                ..
            } => {
                let trimmed = preview.trim_end_matches('\n');
                if trimmed.trim().is_empty() {
                    return false;
                }
                let is_truncated = trimmed.lines().count() > EXPLORE_PREVIEW_LINES;
                *display_mode = match *display_mode {
                    CardDisplayMode::Collapsed => CardDisplayMode::Preview,
                    CardDisplayMode::Preview => {
                        if is_truncated {
                            CardDisplayMode::Expanded
                        } else {
                            CardDisplayMode::Collapsed
                        }
                    }
                    CardDisplayMode::Expanded => CardDisplayMode::Collapsed,
                };
                *version += 1;
                true
            }
            TranscriptBlock::Compacted {
                message,
                collapsed,
                version,
                ..
            } => {
                if message.trim().is_empty() {
                    return false;
                }
                *collapsed = !*collapsed;
                *version += 1;
                true
            }
            _ => false,
        }
    }
}

/// Minimum display width for the tool verb column inside elevated `ToolActivity` strips so
/// file paths, patterns, and URLs align on a consistent secondary vertical rail.
const TOOL_VERB_COL_WIDTH: usize = 6;

struct ParsedToolActivity {
    tool_name: String,
    verb: String,
    target: String,
    meta: String,
    verb_color: ratatui::style::Color,
    bar_color: ratatui::style::Color,
    bold_verb: bool,
    is_error: bool,
}

fn parse_tool_activity(tool_name: &str, summary: &str, is_error: bool) -> ParsedToolActivity {
    let (canonical_verb, default_verb_color, default_bar_color, default_bold, strip_prefixes): (
        &str,
        ratatui::style::Color,
        ratatui::style::Color,
        bool,
        &[&str],
    ) = match tool_name {
        "read_file" => (
            "read",
            theme::ACCENT_BLUE,
            theme::FG_DIM,
            false,
            &["read ", "read_file "],
        ),
        "read_image" => (
            "image",
            theme::ACCENT_CODE,
            theme::FG_DIM,
            false,
            &["read_image ", "image "],
        ),
        "glob" => ("glob", theme::ACCENT_BLUE, theme::FG_DIM, false, &["glob "]),
        "grep" => ("grep", theme::ACCENT_BLUE, theme::FG_DIM, false, &["grep "]),
        "webfetch" => (
            "fetch",
            theme::ACCENT_LINK,
            theme::FG_DIM,
            false,
            &["webfetch ", "fetch "],
        ),
        "edit_file" => (
            "edit",
            theme::ACCENT_GREEN,
            theme::ACCENT_GREEN,
            true,
            &["edit ", "edit_file "],
        ),
        "write_file" => (
            "write",
            theme::ACCENT_GREEN,
            theme::ACCENT_GREEN,
            true,
            &["write ", "write_file "],
        ),
        "save_lesson" => (
            "lesson",
            theme::ACCENT_GREEN,
            theme::ACCENT_GREEN,
            true,
            &["save_lesson ", "lesson "],
        ),
        other => (other, theme::FG_MUTED, theme::FG_DIM, false, &[]),
    };

    let (verb_color, bar_color, bold_verb) = if is_error {
        (theme::ACCENT_RED, theme::ACCENT_RED, true)
    } else {
        (default_verb_color, default_bar_color, default_bold)
    };

    let mut body = summary.trim();
    for pfx in strip_prefixes {
        if let Some(rest) = body.strip_prefix(pfx) {
            body = rest.trim_start();
            break;
        }
    }

    let (mut target, mut meta) = split_trailing_parens(body);
    if target.is_empty() && !meta.is_empty() {
        target = std::mem::take(&mut meta);
    }

    ParsedToolActivity {
        tool_name: tool_name.to_string(),
        verb: canonical_verb.to_string(),
        target,
        meta,
        verb_color,
        bar_color,
        bold_verb,
        is_error,
    }
}

/// Split `"path/to/file (meta)"` into `("path/to/file", "meta")` using balanced parenthesis
/// matching from the end, preserving any parentheses inside the target path itself.
fn split_trailing_parens(s: &str) -> (String, String) {
    let trimmed = s.trim();
    if !trimmed.ends_with(')') {
        return (trimmed.to_string(), String::new());
    }
    let mut depth = 0usize;
    let mut open_idx = None;
    for (idx, ch) in trimmed.char_indices().rev() {
        match ch {
            ')' => depth += 1,
            '(' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    open_idx = Some(idx);
                    break;
                }
            }
            _ => {}
        }
    }
    let Some(start) = open_idx else {
        return (trimmed.to_string(), String::new());
    };
    let head = trimmed[..start].trim_end();
    let inner = trimmed[start + 1..trimmed.len() - 1].trim();
    (head.to_string(), inner.to_string())
}

fn style_tool_meta_spans(
    tool_name: &str,
    meta: &str,
    is_error: bool,
    bg: ratatui::style::Color,
) -> (Vec<Span<'static>>, usize) {
    if meta.is_empty() {
        return (Vec::new(), 0);
    }
    if is_error {
        let w = UnicodeWidthStr::width(meta);
        return (
            vec![Span::styled(
                meta.to_string(),
                Style::default().fg(theme::ACCENT_RED).bg(bg),
            )],
            w,
        );
    }
    if matches!(tool_name, "edit_file" | "write_file" | "save_lesson")
        && (meta.contains('+') || meta.contains('-'))
    {
        let mut spans: Vec<Span<'static>> = Vec::new();
        let mut width = 0usize;
        let tokens: Vec<&str> = meta.split_whitespace().collect();
        for (idx, raw) in tokens.iter().enumerate() {
            let (tok, had_comma) = match raw.strip_suffix(',') {
                Some(stripped) => (stripped, true),
                None => (*raw, false),
            };
            if idx > 0 {
                let sep = if tokens[idx - 1].ends_with(',') {
                    " · "
                } else {
                    " "
                };
                width += UnicodeWidthStr::width(sep);
                spans.push(Span::styled(sep, Style::default().fg(theme::FG_DIM).bg(bg)));
            }
            let style = if tok.starts_with('+') && tok[1..].chars().all(|c| c.is_ascii_digit()) {
                Style::default().fg(theme::DIFF_ADD_FG).bg(bg)
            } else if tok.starts_with('-') && tok[1..].chars().all(|c| c.is_ascii_digit()) {
                if tok == "-0" {
                    Style::default().fg(theme::FG_DIM).bg(bg)
                } else {
                    Style::default().fg(theme::DIFF_DEL_FG).bg(bg)
                }
            } else {
                Style::default().fg(theme::FG_DIM).bg(bg)
            };
            let _ = had_comma;
            width += UnicodeWidthStr::width(tok);
            spans.push(Span::styled(tok.to_string(), style));
        }
        return (spans, width);
    }

    let w = UnicodeWidthStr::width(meta);
    (
        vec![Span::styled(
            meta.to_string(),
            Style::default().fg(theme::FG_DIM).bg(bg),
        )],
        w,
    )
}

fn render_tool_activity_header(
    parsed: &ParsedToolActivity,
    width: usize,
    bg: ratatui::style::Color,
    emphasize_target: bool,
) -> Vec<Line<'static>> {
    let bar = Style::default().fg(parsed.bar_color).bg(bg);
    let mut verb_style = Style::default().fg(parsed.verb_color).bg(bg);
    if parsed.bold_verb {
        verb_style = verb_style.add_modifier(Modifier::BOLD);
    }

    let verb_label = if parsed.is_error {
        format!("✖ {}", parsed.verb)
    } else {
        parsed.verb.clone()
    };
    let verb_w = UnicodeWidthStr::width(verb_label.as_str());
    let pad_cols = TOOL_VERB_COL_WIDTH.saturating_sub(verb_w) + 1;
    let verb_padded = format!("{verb_label}{}", " ".repeat(pad_cols));
    let verb_col_w = UnicodeWidthStr::width(verb_padded.as_str());

    let mut target_style = Style::default()
        .fg(if parsed.is_error {
            theme::ACCENT_RED
        } else if emphasize_target {
            theme::FG_BRIGHT
        } else {
            theme::FG_PRIMARY
        })
        .bg(bg);
    if emphasize_target && !parsed.is_error {
        target_style = target_style.add_modifier(Modifier::BOLD);
    }

    let (meta_spans, meta_w) =
        style_tool_meta_spans(&parsed.tool_name, &parsed.meta, parsed.is_error, bg);
    let prefix_w = 2 + verb_col_w; // "▎ " + padded verb column
    let target_w = UnicodeWidthStr::width(parsed.target.as_str());

    let fits_single_row = !parsed.target.contains('\n')
        && if meta_w > 0 {
            prefix_w + target_w + 2 + meta_w + CARD_PAD_RIGHT <= width
        } else {
            prefix_w + target_w + CARD_PAD_RIGHT <= width
        };

    if fits_single_row {
        let mut row = vec![
            Span::styled("▎ ", bar),
            Span::styled(verb_padded, verb_style),
            Span::styled(parsed.target.clone(), target_style),
        ];
        if meta_w > 0 {
            let spacer = width - (prefix_w + target_w + meta_w + CARD_PAD_RIGHT);
            row.push(Span::styled(" ".repeat(spacer), Style::default().bg(bg)));
            row.extend(meta_spans);
        }
        return vec![pad_surface_line(row, width, bg)];
    }

    // Wrapped fallback when target + metadata exceed available width.
    let mut lines = Vec::new();
    if parsed.target.is_empty() {
        let mut row = vec![Span::styled("▎ ", bar), Span::styled(verb_padded, verb_style)];
        row.extend(meta_spans);
        lines.push(pad_surface_line(row, width, bg));
        return lines;
    }

    let full_prefix = format!("▎ {verb_padded}");
    let cont_prefix = format!("▎ {}", " ".repeat(verb_col_w));
    let wrapped = wrap_plain_text_padded(
        &parsed.target,
        width,
        CARD_PAD_RIGHT,
        &full_prefix,
        verb_style,
        target_style,
    );
    // Replace the leading `"▎ "` span styling on wrapped lines so the bar uses `bar` style and
    // continuation rows indent cleanly under the target column.
    let mut meta_rendered = false;
    for (idx, line) in wrapped.into_iter().enumerate() {
        let raw_text = line.to_string();
        let content_part = raw_text
            .strip_prefix(&full_prefix)
            .unwrap_or(raw_text.as_str())
            .trim_end();
        if idx == 0 {
            let content_w = UnicodeWidthStr::width(content_part);
            let mut row = vec![
                Span::styled("▎ ", bar),
                Span::styled(verb_padded.clone(), verb_style),
                Span::styled(content_part.to_string(), target_style),
            ];
            if meta_w > 0 && prefix_w + content_w + 2 + meta_w + CARD_PAD_RIGHT <= width {
                let spacer = width - (prefix_w + content_w + meta_w + CARD_PAD_RIGHT);
                row.push(Span::styled(" ".repeat(spacer), Style::default().bg(bg)));
                row.extend(meta_spans.clone());
                meta_rendered = true;
            }
            lines.push(pad_surface_line(row, width, bg));
        } else if let Some(rest) = content_part.strip_prefix("→ ") {
            lines.push(pad_surface_line(
                vec![
                    Span::styled(cont_prefix.clone(), bar),
                    Span::styled("→ ", Style::default().fg(theme::FG_DIM).bg(bg)),
                    Span::styled(rest.to_string(), target_style),
                ],
                width,
                bg,
            ));
        } else {
            lines.push(pad_surface_line(
                vec![
                    Span::styled(cont_prefix.clone(), bar),
                    Span::styled(content_part.to_string(), target_style),
                ],
                width,
                bg,
            ));
        }
    }
    if meta_w > 0 && !meta_rendered {
        let mut meta_row = vec![Span::styled(cont_prefix, bar)];
        meta_row.extend(meta_spans);
        lines.push(pad_surface_line(meta_row, width, bg));
    }
    lines
}

/// A single soft-wrapped visual row of an editable text buffer with exact UTF-8 byte bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappedEditLine {
    /// Text slice for this visual row (never contains `\n`).
    pub text: String,
    /// Starting UTF-8 byte offset within the source text.
    pub byte_start: usize,
    /// Ending UTF-8 byte offset within the source text (exclusive).
    pub byte_end: usize,
    /// Display width of `text` in terminal columns.
    pub display_width: usize,
    /// Maximum terminal columns available for this visual row.
    pub max_width: usize,
}

/// Complete soft-wrapped layout of an editable text buffer paired with exact visual cursor coordinates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrappedEditLayout {
    pub lines: Vec<WrappedEditLine>,
    /// 0-based visual row index of the cursor (`0..lines.len()`).
    pub cursor_row: usize,
    /// 0-based terminal column of the cursor within `lines[cursor_row]`.
    pub cursor_col: usize,
}

/// Soft-wrap editable text into visual lines while preserving exact 1-to-1 cursor coordinates.
///
/// Uses word-aware breaks (breaking after whitespace when possible, falling back to character
/// boundaries for long unbroken tokens) and supports distinct `first_width` and `cont_width`
/// so prefixed single-field inputs (such as the question custom answer field) align cleanly.
pub fn wrap_editable_text(
    text: &str,
    cursor_byte: usize,
    first_width: usize,
    cont_width: usize,
) -> WrappedEditLayout {
    let first_w = first_width.max(1);
    let cont_w = cont_width.max(1);
    let mut cursor = cursor_byte.min(text.len());
    while cursor > 0 && !text.is_char_boundary(cursor) {
        cursor -= 1;
    }

    let mut lines: Vec<WrappedEditLine> = Vec::new();
    let mut cursor_pos: Option<(usize, usize)> = None;
    let mut para_start = 0usize;

    for raw_para in text.split('\n') {
        let para_end = para_start + raw_para.len();
        let para_first_row = lines.len();

        if raw_para.is_empty() {
            let max_w = if lines.is_empty() { first_w } else { cont_w };
            lines.push(WrappedEditLine {
                text: String::new(),
                byte_start: para_start,
                byte_end: para_start,
                display_width: 0,
                max_width: max_w,
            });
        } else {
            let mut pos = 0usize;
            while pos < raw_para.len() {
                let max_w = if lines.is_empty() { first_w } else { cont_w };
                let mut acc_w = 0usize;
                let mut fit_end = pos;
                let mut fit_w = 0usize;
                let mut last_ws_break: Option<(usize, usize, bool)> = None;
                let mut seen_non_ws = false;
                let mut overflowed = false;

                for (rel_idx, ch) in raw_para[pos..].char_indices() {
                    let abs_local = pos + rel_idx;
                    let next_local = abs_local + ch.len_utf8();
                    let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
                    if acc_w + ch_w > max_w && abs_local > pos {
                        overflowed = true;
                        break;
                    }
                    acc_w += ch_w;
                    fit_end = next_local;
                    fit_w = acc_w;
                    if ch.is_whitespace() {
                        last_ws_break = Some((next_local, acc_w, seen_non_ws));
                    } else {
                        seen_non_ws = true;
                    }
                }

                let (slice_end, slice_w) = if !overflowed {
                    (fit_end, fit_w)
                } else if let Some((ws_end, ws_w, had_non_ws)) = last_ws_break
                    && ws_end > pos
                {
                    if had_non_ws {
                        (ws_end, ws_w)
                    } else {
                        let next_word = raw_para[ws_end..]
                            .split(char::is_whitespace)
                            .next()
                            .unwrap_or("");
                        if UnicodeWidthStr::width(next_word) <= cont_w {
                            (ws_end, ws_w)
                        } else {
                            (fit_end, fit_w)
                        }
                    }
                } else {
                    (fit_end, fit_w)
                };

                lines.push(WrappedEditLine {
                    text: raw_para[pos..slice_end].to_string(),
                    byte_start: para_start + pos,
                    byte_end: para_start + slice_end,
                    display_width: slice_w,
                    max_width: max_w,
                });
                pos = slice_end;
            }
        }

        if cursor >= para_start && cursor <= para_end && cursor_pos.is_none() {
            if let Some((offset, line)) = lines[para_first_row..]
                .iter()
                .enumerate()
                .find(|(_, l)| cursor >= l.byte_start && cursor < l.byte_end)
            {
                let col = UnicodeWidthStr::width(&text[line.byte_start..cursor]);
                cursor_pos = Some((para_first_row + offset, col));
            } else {
                let last_row = lines.len() - 1;
                let last = &lines[last_row];
                if last.display_width < last.max_width {
                    cursor_pos = Some((last_row, last.display_width));
                } else {
                    // Cursor sits right past a completely full visual line: show a fresh
                    // continuation row so the user always sees the cursor cleanly.
                    lines.push(WrappedEditLine {
                        text: String::new(),
                        byte_start: para_end,
                        byte_end: para_end,
                        display_width: 0,
                        max_width: cont_w,
                    });
                    cursor_pos = Some((lines.len() - 1, 0));
                }
            }
        }

        para_start = para_end + 1;
    }

    let (cursor_row, cursor_col) = cursor_pos.unwrap_or((0, 0));
    WrappedEditLayout {
        lines,
        cursor_row,
        cursor_col,
    }
}

/// Move a byte cursor vertically by `delta_rows` (`-1` for Up, `+1` for Down) across soft-wrapped
/// visual lines while preserving the visual display column as closely as possible.
pub fn move_cursor_vertical_wrapped(
    text: &str,
    cursor_byte: usize,
    first_width: usize,
    cont_width: usize,
    delta_rows: isize,
) -> usize {
    let layout = wrap_editable_text(text, cursor_byte, first_width, cont_width);
    let target_row = if delta_rows < 0 {
        let step = delta_rows.unsigned_abs();
        if layout.cursor_row < step {
            return cursor_byte.min(text.len());
        }
        layout.cursor_row - step
    } else {
        let next = layout.cursor_row + delta_rows as usize;
        if next >= layout.lines.len() {
            return cursor_byte.min(text.len());
        }
        next
    };

    let line = &layout.lines[target_row];
    let target_col = layout.cursor_col;

    // A soft-wrapped line shares `byte_end` with the next visual line's `byte_start`. Landing on
    // `byte_end` would immediately map back onto `target_row + 1`, so stop on the last character
    // of `target_row` instead.
    let is_soft_wrapped = target_row + 1 < layout.lines.len()
        && line.byte_end == layout.lines[target_row + 1].byte_start
        && line.byte_end > line.byte_start;
    let max_byte = if is_soft_wrapped {
        prev_char_boundary(text, line.byte_end)
    } else {
        line.byte_end
    };

    let mut col = 0usize;
    let mut best = line.byte_start;
    for (rel_idx, ch) in text[line.byte_start..max_byte].char_indices() {
        let abs = line.byte_start + rel_idx;
        let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
        if col + ch_w > target_col {
            return abs;
        }
        col += ch_w;
        best = abs + ch.len_utf8();
    }
    best.min(max_byte)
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

    pub fn cursor(&self) -> usize {
        self.cursor
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn insert_char(&mut self, ch: char) {
        self.text.insert(self.cursor, ch);
        self.cursor += ch.len_utf8();
    }

    pub fn insert_str(&mut self, s: &str) {
        let normalized = s
            .replace("\r\n", "\n")
            .replace('\r', "\n")
            .replace('\t', "    ");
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

    pub fn move_up(&mut self, width: usize) {
        self.cursor = move_cursor_vertical_wrapped(&self.text, self.cursor, width, width, -1);
    }

    pub fn move_down(&mut self, width: usize) {
        self.cursor = move_cursor_vertical_wrapped(&self.text, self.cursor, width, width, 1);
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

    /// Return `(line_index, column_display_width)` of the cursor within the logical composer text.
    pub fn cursor_line_col(&self) -> (usize, usize) {
        let before = &self.text[..self.cursor];
        let line_idx = before.bytes().filter(|&b| b == b'\n').count();
        let line_start = before.rfind('\n').map(|i| i + 1).unwrap_or(0);
        let col = unicode_width::UnicodeWidthStr::width(&before[line_start..]);
        (line_idx, col)
    }

    /// Compute the soft-wrapped visual layout and exact cursor position for `width` columns.
    pub fn wrapped_layout(&self, width: usize) -> WrappedEditLayout {
        wrap_editable_text(&self.text, self.cursor, width, width)
    }

    /// Total number of soft-wrapped visual rows at `width` columns (at least 1).
    pub fn visual_line_count(&self, width: usize) -> usize {
        self.wrapped_layout(width).lines.len().max(1)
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

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct TranscriptPos {
    /// 0-based global visual line index across the rendered transcript.
    pub line: usize,
    /// 0-based display cell column within the transcript viewport.
    pub col: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextSelection {
    pub anchor: TranscriptPos,
    pub focus: TranscriptPos,
    pub dragging: bool,
}

impl TextSelection {
    pub fn ordered(&self) -> (TranscriptPos, TranscriptPos) {
        if self.anchor <= self.focus {
            (self.anchor, self.focus)
        } else {
            (self.focus, self.anchor)
        }
    }

    pub fn is_non_empty(&self) -> bool {
        self.anchor != self.focus
    }
}

/// Interactive state for an active `question` tool prompt rendered in the TUI.
#[derive(Debug, Clone)]
pub struct QuestionPromptState {
    pub call_id: String,
    pub questions: Vec<QuestionItem>,
    pub current: usize,
    /// Highlighted option index per question (`options.len()` is the built-in "Type your own answer" row).
    pub cursors: Vec<usize>,
    /// Selected option indices per question.
    pub selected: Vec<Vec<usize>>,
    /// Free-form custom answer text per question.
    pub custom_text: Vec<String>,
    /// UTF-8 byte cursor offset within each question's `custom_text`.
    pub custom_cursors: Vec<usize>,
    /// Last rendered `(first_line_width, cont_line_width)` for wrapped custom answer navigation.
    pub last_custom_widths: (usize, usize),
    /// Sticky vertical scroll offset for the question panel body when capped at max height.
    pub body_scroll: usize,
    /// When true, preserve `body_scroll` while reading long Markdown context instead of snapping to cursor.
    pub manual_scroll: bool,
    /// Last rendered outer panel rectangle (used for mouse-wheel hit testing).
    pub panel_rect: Rect,
    /// Last rendered inner scrollable body height in terminal rows.
    pub last_body_height: usize,
    /// Last rendered total scrollable body lines.
    pub last_total_lines: usize,
    /// Whether the user has completed/answered each question in the batch.
    pub answered: Vec<bool>,
    /// Whether keyboard focus is currently inside the free-form / custom answer text field.
    pub typing_custom: bool,
}

impl QuestionPromptState {
    pub fn new(call_id: String, questions: Vec<QuestionItem>) -> Self {
        let n = questions.len();
        let mut state = Self {
            call_id,
            questions,
            current: 0,
            cursors: vec![0; n],
            selected: vec![Vec::new(); n],
            custom_text: vec![String::new(); n],
            custom_cursors: vec![0; n],
            last_custom_widths: (60, 68),
            body_scroll: 0,
            manual_scroll: false,
            panel_rect: Rect::default(),
            last_body_height: 1,
            last_total_lines: 1,
            answered: vec![false; n],
            typing_custom: false,
        };
        state.sync_focus_for_current();
        state
    }

    pub fn current_item(&self) -> &QuestionItem {
        &self.questions[self.current]
    }

    /// True when the active question has no preset choices and opens directly for free-text input.
    pub fn is_open_ended(&self) -> bool {
        self.questions
            .get(self.current)
            .is_some_and(|q| q.options.is_empty())
    }

    fn sync_focus_for_current(&mut self) {
        self.body_scroll = 0;
        self.manual_scroll = self
            .questions
            .get(self.current)
            .and_then(|q| q.context.as_deref())
            .is_some_and(|c| !c.trim().is_empty());
        if self.is_open_ended() {
            self.typing_custom = true;
            self.custom_cursors[self.current] = self.custom_text[self.current].len();
        } else {
            self.typing_custom = false;
        }
    }

    pub fn has_overflow(&self) -> bool {
        self.last_total_lines > self.last_body_height
    }

    pub fn scroll_body(&mut self, delta: isize) {
        let max_scroll = self.last_total_lines.saturating_sub(self.last_body_height);
        if delta < 0 {
            self.body_scroll = self.body_scroll.saturating_sub(delta.unsigned_abs());
        } else {
            self.body_scroll = (self.body_scroll.saturating_add(delta as usize)).min(max_scroll);
        }
        self.manual_scroll = true;
    }

    /// Return the current custom answer cursor byte offset, safely clamped to a char boundary.
    pub fn custom_cursor(&self) -> usize {
        let text = &self.custom_text[self.current];
        let mut c = self.custom_cursors[self.current].min(text.len());
        while c > 0 && !text.is_char_boundary(c) {
            c -= 1;
        }
        c
    }

    fn enter_typing_custom(&mut self) {
        self.typing_custom = true;
        self.manual_scroll = false;
        self.custom_cursors[self.current] = self.custom_text[self.current].len();
    }

    /// Index of the automatically appended "Type your own answer" row for the current question.
    pub fn custom_row_index(&self) -> usize {
        self.questions[self.current].options.len()
    }

    pub fn total_rows(&self) -> usize {
        self.questions[self.current].options.len() + 1
    }

    pub fn handle_paste(&mut self, text: &str) {
        if self.typing_custom {
            let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
            let cleaned: String = normalized
                .chars()
                .filter_map(|c| match c {
                    '\n' => Some('\n'),
                    '\t' => Some(' '),
                    c if c.is_control() => None,
                    c => Some(c),
                })
                .collect();
            let pos = self.custom_cursor();
            self.custom_text[self.current].insert_str(pos, &cleaned);
            self.custom_cursors[self.current] = pos + cleaned.len();
            self.manual_scroll = false;
        }
    }

    pub fn handle_key(&mut self, key: KeyEvent) -> Option<QuestionResponse> {
        if self.typing_custom {
            let open_ended = self.is_open_ended();
            match (key.code, key.modifiers) {
                (KeyCode::Esc, _) => {
                    if open_ended {
                        return Some(QuestionResponse::Dismissed);
                    }
                    self.typing_custom = false;
                    self.manual_scroll = false;
                }
                (KeyCode::Tab, KeyModifiers::NONE) if self.questions.len() > 1 => {
                    self.current = (self.current + 1) % self.questions.len();
                    self.sync_focus_for_current();
                }
                (KeyCode::BackTab, _) if self.questions.len() > 1 => {
                    self.current = if self.current == 0 {
                        self.questions.len() - 1
                    } else {
                        self.current - 1
                    };
                    self.sync_focus_for_current();
                }
                (KeyCode::Enter, mods)
                    if mods.contains(KeyModifiers::SHIFT) || mods.contains(KeyModifiers::ALT) =>
                {
                    let pos = self.custom_cursor();
                    self.custom_text[self.current].insert(pos, '\n');
                    self.custom_cursors[self.current] = pos + 1;
                    self.manual_scroll = false;
                }
                (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
                    let pos = self.custom_cursor();
                    self.custom_text[self.current].insert(pos, '\n');
                    self.custom_cursors[self.current] = pos + 1;
                    self.manual_scroll = false;
                }
                (KeyCode::Enter, _) => {
                    let typed = self.custom_text[self.current].trim().to_string();
                    self.manual_scroll = false;
                    if !typed.is_empty() {
                        self.typing_custom = false;
                        let custom_idx = self.custom_row_index();
                        if self.current_item().multiple && !open_ended {
                            if !self.selected[self.current].contains(&custom_idx) {
                                self.selected[self.current].push(custom_idx);
                            }
                            self.answered[self.current] = true;
                            return self.advance_or_submit();
                        } else {
                            self.selected[self.current] = vec![custom_idx];
                            self.answered[self.current] = true;
                            return self.advance_or_submit();
                        }
                    } else if !open_ended {
                        self.typing_custom = false;
                    }
                }
                (KeyCode::Backspace, _) => {
                    let pos = self.custom_cursor();
                    if pos > 0 {
                        let text = &mut self.custom_text[self.current];
                        let prev = prev_char_boundary(text, pos);
                        text.drain(prev..pos);
                        self.custom_cursors[self.current] = prev;
                    }
                    self.manual_scroll = false;
                }
                (KeyCode::Delete, _) => {
                    let pos = self.custom_cursor();
                    let text = &mut self.custom_text[self.current];
                    if pos < text.len() {
                        let next = next_char_boundary(text, pos);
                        text.drain(pos..next);
                        self.custom_cursors[self.current] = pos;
                    }
                    self.manual_scroll = false;
                }
                (KeyCode::Left, _) => {
                    let pos = self.custom_cursor();
                    if pos > 0 {
                        self.custom_cursors[self.current] =
                            prev_char_boundary(&self.custom_text[self.current], pos);
                    }
                    self.manual_scroll = false;
                }
                (KeyCode::Right, _) => {
                    let pos = self.custom_cursor();
                    let text = &self.custom_text[self.current];
                    if pos < text.len() {
                        self.custom_cursors[self.current] = next_char_boundary(text, pos);
                    }
                    self.manual_scroll = false;
                }
                (KeyCode::Home, _) => {
                    self.custom_cursors[self.current] = 0;
                    self.manual_scroll = false;
                }
                (KeyCode::End, _) => {
                    self.custom_cursors[self.current] = self.custom_text[self.current].len();
                    self.manual_scroll = false;
                }
                (KeyCode::Up, _) => {
                    let pos = self.custom_cursor();
                    let (first_w, cont_w) = self.last_custom_widths;
                    self.custom_cursors[self.current] = move_cursor_vertical_wrapped(
                        &self.custom_text[self.current],
                        pos,
                        first_w,
                        cont_w,
                        -1,
                    );
                    self.manual_scroll = false;
                }
                (KeyCode::Down, _) => {
                    let pos = self.custom_cursor();
                    let (first_w, cont_w) = self.last_custom_widths;
                    self.custom_cursors[self.current] = move_cursor_vertical_wrapped(
                        &self.custom_text[self.current],
                        pos,
                        first_w,
                        cont_w,
                        1,
                    );
                    self.manual_scroll = false;
                }
                (KeyCode::Char(c), KeyModifiers::NONE | KeyModifiers::SHIFT) => {
                    let pos = self.custom_cursor();
                    self.custom_text[self.current].insert(pos, c);
                    self.custom_cursors[self.current] = pos + c.len_utf8();
                    self.manual_scroll = false;
                }
                _ => {}
            }
            return None;
        }

        let total = self.total_rows();
        let custom_idx = self.custom_row_index();
        let is_multi = self.current_item().multiple;

        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => return Some(QuestionResponse::Dismissed),
            (KeyCode::Up, _) | (KeyCode::Char('k'), KeyModifiers::NONE) => {
                let c = &mut self.cursors[self.current];
                *c = if *c == 0 { total - 1 } else { *c - 1 };
                self.manual_scroll = false;
            }
            (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::NONE) => {
                let c = &mut self.cursors[self.current];
                *c = (*c + 1) % total;
                self.manual_scroll = false;
            }
            (KeyCode::Tab, KeyModifiers::NONE) | (KeyCode::Right, _) if self.questions.len() > 1 => {
                self.current = (self.current + 1) % self.questions.len();
                self.sync_focus_for_current();
            }
            (KeyCode::BackTab, _) | (KeyCode::Left, _) if self.questions.len() > 1 => {
                self.current = if self.current == 0 {
                    self.questions.len() - 1
                } else {
                    self.current - 1
                };
                self.sync_focus_for_current();
            }
            (KeyCode::Char(ch @ '1'..='9'), KeyModifiers::NONE) => {
                let idx = (ch as usize) - ('1' as usize);
                if idx < total {
                    self.cursors[self.current] = idx;
                    self.manual_scroll = false;
                    if idx == custom_idx {
                        self.enter_typing_custom();
                    } else if is_multi {
                        toggle_index(&mut self.selected[self.current], idx);
                    } else {
                        self.selected[self.current] = vec![idx];
                        self.answered[self.current] = true;
                        return self.advance_or_submit();
                    }
                }
            }
            (KeyCode::Char(' '), KeyModifiers::NONE) => {
                let cursor = self.cursors[self.current];
                self.manual_scroll = false;
                if cursor == custom_idx {
                    self.enter_typing_custom();
                } else if is_multi {
                    toggle_index(&mut self.selected[self.current], cursor);
                }
            }
            (KeyCode::Enter, _) => {
                let cursor = self.cursors[self.current];
                self.manual_scroll = false;
                if cursor == custom_idx {
                    self.enter_typing_custom();
                    return None;
                }
                if is_multi {
                    if self.selected[self.current].is_empty() {
                        self.selected[self.current].push(cursor);
                    }
                    self.answered[self.current] = true;
                    return self.advance_or_submit();
                } else {
                    self.selected[self.current] = vec![cursor];
                    self.answered[self.current] = true;
                    return self.advance_or_submit();
                }
            }
            _ => {}
        }
        None
    }

    fn advance_or_submit(&mut self) -> Option<QuestionResponse> {
        // Move to the next unanswered question if any remain.
        if let Some(next) = (0..self.questions.len())
            .map(|offset| (self.current + 1 + offset) % self.questions.len())
            .find(|&idx| !self.answered[idx])
        {
            self.current = next;
            self.sync_focus_for_current();
            return None;
        }
        Some(QuestionResponse::Answered(self.build_answers()))
    }

    fn build_answers(&self) -> Vec<QuestionAnswer> {
        self.questions
            .iter()
            .enumerate()
            .map(|(qi, item)| {
                let custom_idx = item.options.len();
                let mut labels = Vec::new();
                for &sel_idx in &self.selected[qi] {
                    if sel_idx < item.options.len() {
                        labels.push(item.options[sel_idx].label.clone());
                    } else if sel_idx == custom_idx {
                        let typed = self.custom_text[qi].trim();
                        if !typed.is_empty() {
                            labels.push(typed.to_string());
                        }
                    }
                }
                QuestionAnswer {
                    header: item.header.clone(),
                    context: item
                        .context
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(String::from),
                    question: item.question.clone(),
                    selected: labels,
                }
            })
            .collect()
    }
}

fn toggle_index(vec: &mut Vec<usize>, idx: usize) {
    if let Some(pos) = vec.iter().position(|&v| v == idx) {
        vec.remove(pos);
    } else {
        vec.push(idx);
    }
}

/// A single entry displayed in the composer `/` autocomplete popup.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlashSuggestion {
    /// Canonical command string including leading `/` (e.g. `"/model"` or `"/debug"`).
    pub command: String,
    /// Concise description shown alongside the command.
    pub description: String,
    /// Optional alias matched during filtering (e.g. `"/resume"`, `"/exit"`).
    pub alias: Option<&'static str>,
    /// True when this item comes from a discovered `<id>/SKILL.md` skill.
    pub is_skill: bool,
    /// True when Tab completion appends a trailing space for optional arguments.
    pub takes_args: bool,
}

/// Ephemeral UI state for the composer `/` completion popup.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlashPopupState {
    pub selected: usize,
    pub dismissed: bool,
}

const BUILTIN_SLASH_COMMANDS: &[(&str, &str, Option<&str>, bool)] = &[
    ("/help", "Open commands & shortcuts help", None, false),
    ("/model", "Browse or switch active LLM model", None, true),
    ("/skills", "Browse and insert discovered skills", None, false),
    (
        "/sessions",
        "Browse, switch, or delete saved sessions",
        Some("/resume"),
        false,
    ),
    ("/title", "Show or rename the current session title", None, true),
    ("/continue", "Resume an interrupted turn directly", None, false),
    ("/compact", "Summarize and compact conversation history", None, false),
    ("/clear", "Start a fresh session (keeps prior saved)", None, false),
    ("/copy", "Copy latest assistant response to clipboard", None, false),
    ("/quit", "Exit agent", Some("/exit"), false),
];

/// Floating modal dialog rendered over the dimmed TUI frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ActiveModal {
    /// Structured slash-command, keybinding, and selection reference (`/help`).
    Help { scroll: usize },
    /// Interactive skill picker or empty-state discovery reference (`/skills`).
    Skills {
        selected: usize,
        scroll: usize,
        follow_selected: bool,
    },
    /// Interactive saved-session browser/switcher (`/sessions`).
    Sessions {
        items: Vec<SessionSummary>,
        selected: usize,
        scroll: usize,
        follow_selected: bool,
        confirm_delete: Option<String>,
    },
    /// Interactive model picker/switcher (startup when >1 models, or `/model`).
    Models {
        items: Vec<ModelInfo>,
        filter: String,
        selected: usize,
        scroll: usize,
        follow_selected: bool,
        required: bool,
        loading: bool,
        error: Option<String>,
    },
}

/// Filter `items` by case-insensitive substring on `id`, ranking prefix matches ahead of
/// non-prefix substring matches while preserving server order within each tier.
pub fn filtered_model_indices(items: &[ModelInfo], filter: &str) -> Vec<usize> {
    let q = filter.trim().to_ascii_lowercase();
    if q.is_empty() {
        return (0..items.len()).collect();
    }
    let mut prefix = Vec::new();
    let mut substring = Vec::new();
    for (idx, item) in items.iter().enumerate() {
        let lower = item.id.to_ascii_lowercase();
        if lower.starts_with(&q) {
            prefix.push(idx);
        } else if lower.contains(&q) {
            substring.push(idx);
        }
    }
    prefix.extend(substring);
    prefix
}

/// Maximum block count at which `draw_transcript` still eagerly measures off-screen blocks
/// (layout-only, skipping `syntect`) so small/medium sessions report 100% exact `last_total_lines`.
/// Above this threshold, off-screen blocks use O(1) cached heights or estimates so drawing,
/// resizing, and global `t`/`o` folding stay strictly O(viewport_height).
pub const EXACT_MEASURE_BLOCK_THRESHOLD: usize = 256;

/// Upper cap on the number of transcript blocks holding materialized `Vec<Line<'static>>` in RAM.
/// When exceeded, the least-recently-used blocks evict their rendered lines while preserving exact
/// `measured_height` entries.
pub const MAX_CACHED_RENDER_BLOCKS: usize = 256;

/// Target number of materialized render-cache blocks retained after an LRU eviction sweep.
pub const TARGET_CACHED_RENDER_BLOCKS: usize = 192;

/// Number of leading blocks within which upward scrolling in follow mode prefetches the previous
/// older history chunk seamlessly.
pub const FOLLOW_PREFETCH_TOP_BLOCKS: usize = 4;

/// Viewport anchor locating the top rendered terminal row inside the transcript without requiring
/// global line measurement of off-screen blocks.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TranscriptAnchor {
    /// Row `row` (`0..banner_lines`) of the top "earlier history" banner in read-only follow mode.
    Banner(usize),
    /// Block `block_idx`, row `row_in_block` (`0..block_len` inside the block, or
    /// `block_len..block_len + gap` inside the semantic blank gap immediately after `block_idx`).
    Block { block_idx: usize, row_in_block: usize },
}

/// Source mapping for a single currently visible transcript row (populated by `draw_transcript`
/// for O(1) mouse click hit-testing and text selection without rescanning off-screen blocks).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisibleRowTarget {
    Block { block_idx: usize, local_row: usize },
    Gap,
    LoadEarlierBanner,
}

/// Requested follow-mode backward pagination action triggered by scrolling up, pressing `g`/`Home`
/// at row 0, or clicking the top "earlier history" banner.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadEarlierRequest {
    /// Seamless scroll-up prefetch: prepend older blocks and keep current screen content anchored.
    PrefetchKeepPosition,
    /// Explicit second `g`/`Home` at row 0: prepend older blocks and jump to the top of the new window.
    JumpToLoadedTop,
    /// User clicked the top banner: prepend older blocks and scroll up half a page into them.
    ClickBanner,
}

/// Read-only live session log follower metadata displayed in the status bar when `AppState`
/// runs in follow mode (hiding the composer and question panels).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FollowHeaderState {
    pub active: bool,
    /// Unloaded earlier bytes remaining before the earliest loaded record (`0` = at start of log).
    pub earlier_bytes: u64,
}

pub struct AppState {
    pub model: String,
    pub base_url: String,
    pub allow_network: bool,
    pub vision_enabled: bool,
    pub workspace_display: String,
    pub current_session_id: Option<String>,
    pub current_session_title: Option<String>,
    /// True once the active session is durably persisted on disk and safely resumable via `--resume`.
    pub session_persisted: bool,
    pub session_persistence_enabled: bool,
    last_prompt_submission: Option<PromptSubmission>,
    pub status: AgentUiStatus,
    idle_title_marker: IdleTitleMarker,
    pending_turn_outcome: PendingTurnOutcome,
    pub blocks: Vec<TranscriptBlock>,
    pub composer: ComposerState,
    /// Sticky vertical scroll offset (in wrapped visual rows) for the composer viewport.
    pub composer_scroll: usize,
    /// Last rendered inner column width of the composer input area (used for Up/Down navigation).
    pub last_composer_width: usize,
    pub slash_popup: SlashPopupState,
    pub active_question: Option<QuestionPromptState>,
    pub active_modal: Option<ActiveModal>,
    pub last_modal_viewport_height: usize,
    pub last_modal_total_lines: usize,
    pub skills: Arc<SkillRegistry>,
    pub scroll_offset: usize,
    pub follow_bottom: bool,
    /// Block-anchored top visible row for O(viewport) rendering, stable resizing, and zero-jump
    /// history prepending.
    pub viewport_anchor: Option<TranscriptAnchor>,
    /// Global line index corresponding to `visible_rows[0]` from the most recent frame draw.
    pub visible_start_line: usize,
    /// Per-screen-row target mapping from the most recent `draw_transcript` for O(1) hit-testing.
    pub visible_rows: Vec<VisibleRowTarget>,
    /// Monotonic frame draw counter used for LRU eviction of `BlockRenderCache` line buffers.
    pub render_epoch: u64,
    /// Pending backward history load request in read-only follow mode.
    pub pending_load_earlier: Option<LoadEarlierRequest>,
    pub last_total_lines: usize,
    pub last_viewport_height: usize,
    pub last_content_width: u16,
    pub transcript_rect: Rect,
    pub selection: Option<TextSelection>,
    last_click: Option<(Instant, TranscriptPos)>,
    pub reasoning_expanded_default: bool,
    pub tool_output_expanded_default: bool,
    pub max_context_tokens: Option<u64>,
    pub telemetry: Option<TurnTelemetry>,
    step_tps_updated_this_turn: bool,
    pub toast: Option<(String, Instant)>,
    pub read_only_follow: Option<FollowHeaderState>,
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
        Self::with_skills(
            model,
            base_url,
            allow_network,
            workspace_display,
            reasoning_expanded_default,
            Arc::new(SkillRegistry::empty()),
        )
    }

    pub fn with_skills(
        model: String,
        base_url: String,
        allow_network: bool,
        workspace_display: String,
        reasoning_expanded_default: bool,
        skills: Arc<SkillRegistry>,
    ) -> Self {
        let mut state = Self {
            model,
            base_url,
            allow_network,
            vision_enabled: false,
            workspace_display,
            current_session_id: None,
            current_session_title: None,
            session_persisted: false,
            session_persistence_enabled: false,
            last_prompt_submission: None,
            status: AgentUiStatus::Idle,
            idle_title_marker: IdleTitleMarker::None,
            pending_turn_outcome: PendingTurnOutcome::Completed,
            blocks: Vec::new(),
            composer: ComposerState::default(),
            composer_scroll: 0,
            last_composer_width: 72,
            slash_popup: SlashPopupState::default(),
            active_question: None,
            active_modal: None,
            last_modal_viewport_height: 1,
            last_modal_total_lines: 0,
            skills: Arc::clone(&skills),
            scroll_offset: 0,
            follow_bottom: true,
            viewport_anchor: None,
            visible_start_line: 0,
            visible_rows: Vec::new(),
            render_epoch: 0,
            pending_load_earlier: None,
            last_total_lines: 0,
            last_viewport_height: 1,
            last_content_width: 80,
            transcript_rect: Rect::default(),
            selection: None,
            last_click: None,
            reasoning_expanded_default,
            tool_output_expanded_default: true,
            max_context_tokens: None,
            telemetry: None,
            step_tps_updated_this_turn: false,
            toast: None,
            read_only_follow: None,
            dirty: true,
        };
        for warning in skills.warnings() {
            state.push_notice(NoticeKind::Warning, warning.clone());
        }
        state
    }

    pub fn is_busy(&self) -> bool {
        self.status != AgentUiStatus::Idle
    }

    /// True when the composer currently starts with `!` (single-command sandbox shell mode).
    pub fn is_shell_mode(&self) -> bool {
        !self.is_busy()
            && self.active_modal.is_none()
            && self.active_question.is_none()
            && self.composer.text().starts_with('!')
    }

    /// Return the active `/` prefix token when the composer should show the slash completion popup.
    pub fn slash_completion_query(&self) -> Option<&str> {
        if self.active_modal.is_some()
            || self.active_question.is_some()
            || self.slash_popup.dismissed
        {
            return None;
        }
        let text = self.composer.text();
        if text.starts_with('/') && !text.chars().any(char::is_whitespace) {
            Some(text)
        } else {
            None
        }
    }

    /// Compute ranked built-in command and skill suggestions for the current `/` composer prefix.
    pub fn slash_suggestions(&self) -> Vec<SlashSuggestion> {
        let Some(query) = self.slash_completion_query() else {
            return Vec::new();
        };

        let mut all: Vec<SlashSuggestion> = BUILTIN_SLASH_COMMANDS
            .iter()
            .map(|&(cmd, desc, alias, takes_args)| SlashSuggestion {
                command: cmd.to_string(),
                description: desc.to_string(),
                alias,
                is_skill: false,
                takes_args,
            })
            .collect();

        for skill in self.skills.iter() {
            all.push(SlashSuggestion {
                command: format!("/{}", skill.id),
                description: skill.description.clone(),
                alias: None,
                is_skill: true,
                takes_args: true,
            });
        }

        let needle = query[1..].to_ascii_lowercase();
        if needle.is_empty() {
            return all;
        }

        let mut prefix_matches = Vec::new();
        let mut substring_matches = Vec::new();
        for item in all {
            let cmd_name = item.command[1..].to_ascii_lowercase();
            let alias_name = item.alias.map(|a| a[1..].to_ascii_lowercase());
            let is_prefix = cmd_name.starts_with(&needle)
                || alias_name
                    .as_deref()
                    .is_some_and(|a| a.starts_with(&needle));
            if is_prefix {
                prefix_matches.push(item);
            } else {
                let is_sub = cmd_name.contains(&needle)
                    || alias_name.as_deref().is_some_and(|a| a.contains(&needle))
                    || item.description.to_ascii_lowercase().contains(&needle);
                if is_sub {
                    substring_matches.push(item);
                }
            }
        }
        prefix_matches.extend(substring_matches);
        prefix_matches
    }

    fn reset_slash_popup(&mut self) {
        self.slash_popup.selected = 0;
        self.slash_popup.dismissed = false;
    }

    /// Take the structured submission (display text + expanded LLM prompt + optional skill badge)
    /// captured during the most recent `AppAction::SubmitPrompt`.
    pub fn take_prompt_submission(&mut self) -> Option<PromptSubmission> {
        self.last_prompt_submission.take()
    }

    pub fn open_models_modal(&mut self, items: Vec<ModelInfo>, required: bool, loading: bool) {
        self.selection = None;
        self.last_modal_total_lines = 0;
        let selected = items
            .iter()
            .position(|m| !self.model.is_empty() && m.id == self.model)
            .unwrap_or(0);
        let follow = !items.is_empty();
        self.active_modal = Some(ActiveModal::Models {
            items,
            filter: String::new(),
            selected,
            scroll: 0,
            follow_selected: follow,
            required,
            loading,
            error: None,
        });
        self.dirty = true;
    }

    pub fn set_models_modal_items(&mut self, items: Vec<ModelInfo>) {
        if let Some(ActiveModal::Models {
            items: existing,
            filter,
            selected,
            scroll,
            follow_selected,
            loading,
            error,
            ..
        }) = &mut self.active_modal
        {
            let prev_id = filtered_model_indices(existing, filter)
                .get(*selected)
                .and_then(|&idx| existing.get(idx))
                .map(|m| m.id.clone());
            *existing = items;
            *loading = false;
            *error = None;
            let filtered = filtered_model_indices(existing, filter);
            if filtered.is_empty() {
                *selected = 0;
                *scroll = 0;
                *follow_selected = false;
            } else if let Some(target_id) = prev_id.as_deref()
                && let Some(pos) = filtered.iter().position(|&idx| existing[idx].id == target_id)
            {
                *selected = pos;
                *follow_selected = true;
            } else if !self.model.is_empty()
                && let Some(pos) = filtered
                    .iter()
                    .position(|&idx| existing[idx].id == self.model)
            {
                *selected = pos;
                *follow_selected = true;
            } else {
                *selected = (*selected).min(filtered.len() - 1);
                *follow_selected = true;
            }
            self.dirty = true;
        }
    }

    pub fn set_models_modal_error(&mut self, err: String) {
        if let Some(ActiveModal::Models {
            items,
            required,
            loading,
            error,
            ..
        }) = &mut self.active_modal
        {
            *loading = false;
            if !*required && items.is_empty() {
                self.active_modal = None;
                self.set_toast(format!("Failed to list models: {err}"));
            } else {
                *error = Some(err);
                self.dirty = true;
            }
        }
    }

    pub fn open_sessions_modal(&mut self, items: Vec<SessionSummary>) {
        self.selection = None;
        self.last_modal_total_lines = 0;
        let follow = !items.is_empty();
        self.active_modal = Some(ActiveModal::Sessions {
            items,
            selected: 0,
            scroll: 0,
            follow_selected: follow,
            confirm_delete: None,
        });
        self.dirty = true;
    }

    pub fn refresh_sessions_modal(&mut self, items: Vec<SessionSummary>) {
        if let Some(ActiveModal::Sessions {
            items: existing,
            selected,
            follow_selected,
            confirm_delete,
            ..
        }) = &mut self.active_modal
        {
            *existing = items;
            if existing.is_empty() {
                *selected = 0;
                *follow_selected = false;
            } else {
                *selected = (*selected).min(existing.len() - 1);
                *follow_selected = true;
            }
            *confirm_delete = None;
            self.dirty = true;
        }
    }

    /// Push an auto-submitted initial prompt (such as `agent learn`'s analysis prompt) onto the
    /// visual transcript and enter `Thinking` state immediately on startup.
    pub fn enqueue_initial_submission(&mut self, submission: &PromptSubmission) {
        self.blocks.push(TranscriptBlock::User {
            text: submission.display_text.clone(),
            version: 1,
            cache: BlockRenderCache::default(),
        });
        self.status = AgentUiStatus::Thinking;
        self.idle_title_marker = IdleTitleMarker::None;
        self.pending_turn_outcome = PendingTurnOutcome::Completed;
        self.follow_bottom = true;
        self.dirty = true;
    }

    /// Reconstruct full-fidelity visual transcript blocks, telemetry, and resume notices from a
    /// loaded persisted session.
    pub fn restore_session(&mut self, loaded: &LoadedSession) {
        self.blocks.clear();
        self.selection = None;
        self.active_question = None;
        self.active_modal = None;
        self.status = AgentUiStatus::Idle;
        self.idle_title_marker = IdleTitleMarker::None;
        self.pending_turn_outcome = PendingTurnOutcome::Completed;
        self.current_session_id = Some(loaded.id.clone());
        self.current_session_title = loaded.title.clone();
        self.session_persisted = true;
        self.scroll_offset = 0;
        self.follow_bottom = true;
        self.viewport_anchor = None;
        self.visible_start_line = 0;
        self.visible_rows.clear();

        let reasoning_collapsed = !self.reasoning_expanded_default;
        let tool_collapsed = !self.tool_output_expanded_default;

        for snap in &loaded.transcript {
            let block = match snap {
                TranscriptSnapshot::User { text } => TranscriptBlock::User {
                    text: text.clone(),
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::Reasoning { text, elapsed_ms } => TranscriptBlock::Reasoning {
                    text: text.clone(),
                    started_at: Instant::now(),
                    elapsed: Some(Duration::from_millis(*elapsed_ms)),
                    collapsed: reasoning_collapsed,
                    active: false,
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::AssistantMarkdown { text, footer } => {
                    TranscriptBlock::AssistantMarkdown {
                        text: text.clone(),
                        streaming: false,
                        footer: footer.clone(),
                        version: 1,
                        cache: BlockRenderCache::default(),
                    }
                }
                TranscriptSnapshot::ToolCall {
                    call_id,
                    command,
                    status,
                    exit_code,
                    duration_ms,
                    output,
                    truncated,
                } => TranscriptBlock::ToolCall {
                    call_id: call_id.clone(),
                    command: command.clone(),
                    status: Some(status.clone()),
                    exit_code: *exit_code,
                    duration: Some(Duration::from_millis(*duration_ms)),
                    output: output.clone(),
                    truncated: *truncated,
                    collapsed: tool_collapsed,
                    expanded: false,
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::QuestionSummary { answers, dismissed } => {
                    TranscriptBlock::QuestionSummary {
                        answers: answers.clone(),
                        dismissed: *dismissed,
                        version: 1,
                        cache: BlockRenderCache::default(),
                    }
                }
                TranscriptSnapshot::SkillLoaded { id, name } => TranscriptBlock::SkillLoaded {
                    id: id.clone(),
                    name: name.clone(),
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::ToolActivity {
                    tool_name,
                    summary,
                    diff_preview,
                    is_error,
                } => TranscriptBlock::ToolActivity {
                    tool_name: tool_name.clone(),
                    summary: summary.clone(),
                    diff_preview: diff_preview.clone(),
                    is_error: *is_error,
                    diff_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::ExploreCard {
                    call_id,
                    mission,
                    steps,
                    duration_ms,
                    context_tokens,
                    tokens_per_sec,
                    is_error,
                    preview,
                } => TranscriptBlock::ExploreCard {
                    call_id: call_id.clone(),
                    mission: mission.clone(),
                    live_status: None,
                    steps: Some(*steps),
                    duration: Some(Duration::from_millis(*duration_ms)),
                    context_tokens: *context_tokens,
                    max_context_tokens: self.max_context_tokens,
                    tokens_per_sec: *tokens_per_sec,
                    is_error: *is_error,
                    preview: preview.clone(),
                    display_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::Notice { kind, text } => TranscriptBlock::Notice {
                    kind: match kind {
                        SessionNoticeKind::Info => NoticeKind::Info,
                        SessionNoticeKind::Warning => NoticeKind::Warning,
                        SessionNoticeKind::Error => NoticeKind::Error,
                    },
                    text: text.clone(),
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::Compacted {
                    before_messages,
                    summary_chars,
                    automatic,
                    message,
                } => TranscriptBlock::Compacted {
                    before_messages: *before_messages,
                    summary_chars: *summary_chars,
                    automatic: *automatic,
                    message: message.clone(),
                    collapsed: true,
                    version: 1,
                    cache: BlockRenderCache::default(),
                },
                TranscriptSnapshot::StatusUpdate { status, message } => {
                    TranscriptBlock::StatusUpdate {
                        status: *status,
                        message: message.clone(),
                        version: 1,
                        cache: BlockRenderCache::default(),
                    }
                }
            };
            self.blocks.push(block);
        }

        self.telemetry = loaded.last_usage.as_ref().map(|u| TurnTelemetry {
            prompt_tokens: u.prompt_tokens,
            completion_tokens: u.completion_tokens,
            elapsed: Duration::from_millis(u.elapsed_ms),
            tokens_per_sec: u.tokens_per_sec,
        });
        self.step_tps_updated_this_turn = false;

        for warn in &loaded.warnings {
            self.push_notice(NoticeKind::Warning, warn.clone());
        }
        if !loaded.saved_model.is_empty() && loaded.saved_model != self.model {
            self.push_notice(
                NoticeKind::Info,
                format!(
                    "Model changed on resume: {} -> {}.",
                    loaded.saved_model, self.model
                ),
            );
        }
        if loaded.stripped_images > 0 {
            self.push_notice(
                NoticeKind::Warning,
                format!(
                    "Omitted {} persisted image(s) because vision is disabled.",
                    loaded.stripped_images
                ),
            );
        }

        let summary_notice = if loaded.interrupted || loaded.can_continue {
            let repair_note = if loaded.repaired_tool_calls > 0 {
                format!(
                    " (repaired {} incomplete tool call(s))",
                    loaded.repaired_tool_calls
                )
            } else {
                String::new()
            };
            format!(
                "Resumed interrupted session {}{repair_note}. Run /continue to resume the agent loop, or send a new prompt.",
                loaded.id
            )
        } else {
            format!("Resumed session {}.", loaded.id)
        };
        self.push_notice(NoticeKind::Info, summary_notice);
        self.dirty = true;
    }

    /// Incrementally project a single persisted [`SessionRecord`] onto this visual transcript
    /// (used by the lock-free read-only session log follower without duplicating rendering logic).
    pub fn apply_session_record(&mut self, record: SessionRecord) {
        let reasoning_collapsed = !self.reasoning_expanded_default;
        let tool_collapsed = !self.tool_output_expanded_default;

        match record {
            SessionRecord::Header {
                session_id,
                workspace,
                model,
                ..
            } => {
                self.current_session_id = Some(session_id);
                if !model.is_empty() {
                    self.model = model;
                }
                if !workspace.as_os_str().is_empty() {
                    self.workspace_display = workspace.display().to_string();
                }
            }
            SessionRecord::UserPrompt {
                display_text,
                preloaded_skill,
                ..
            } => {
                self.blocks.push(TranscriptBlock::User {
                    text: display_text,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
                if let Some((id, name)) = preloaded_skill {
                    self.blocks.push(TranscriptBlock::SkillLoaded {
                        id,
                        name,
                        version: 1,
                        cache: BlockRenderCache::default(),
                    });
                }
            }
            SessionRecord::AssistantReasoning { text, elapsed_ms } => {
                self.blocks.push(TranscriptBlock::Reasoning {
                    text,
                    started_at: Instant::now(),
                    elapsed: Some(Duration::from_millis(elapsed_ms)),
                    collapsed: reasoning_collapsed,
                    active: false,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::AssistantToolBatch { content, .. } => {
                if let Some(text) = content
                    && !text.is_empty()
                {
                    self.blocks.push(TranscriptBlock::AssistantMarkdown {
                        text,
                        streaming: false,
                        footer: None,
                        version: 1,
                        cache: BlockRenderCache::default(),
                    });
                }
            }
            SessionRecord::ToolBashFinished {
                call_id,
                command,
                status,
                exit_code,
                duration_ms,
                output_preview,
                truncated,
                ..
            } => {
                self.blocks.push(TranscriptBlock::ToolCall {
                    call_id,
                    command,
                    status: Some(status),
                    exit_code,
                    duration: Some(Duration::from_millis(duration_ms)),
                    output: output_preview,
                    truncated,
                    collapsed: tool_collapsed,
                    expanded: false,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::ToolActivityFinished {
                tool_name,
                summary,
                diff_preview,
                is_error,
                ..
            } => {
                self.blocks.push(TranscriptBlock::ToolActivity {
                    tool_name,
                    summary,
                    diff_preview,
                    is_error,
                    diff_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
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
                ..
            } => {
                self.blocks.push(TranscriptBlock::ExploreCard {
                    call_id,
                    mission,
                    live_status: None,
                    steps: Some(steps),
                    duration: Some(Duration::from_millis(duration_ms)),
                    context_tokens,
                    max_context_tokens: self.max_context_tokens,
                    tokens_per_sec,
                    is_error,
                    preview,
                    display_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::ToolQuestionFinished {
                answers, dismissed, ..
            } => {
                self.blocks.push(TranscriptBlock::QuestionSummary {
                    answers,
                    dismissed,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::ToolSkillFinished { id, name, .. } => {
                self.blocks.push(TranscriptBlock::SkillLoaded {
                    id,
                    name,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::ToolStatusUpdateFinished {
                status, message, ..
            } => {
                self.blocks.push(TranscriptBlock::StatusUpdate {
                    status,
                    message,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::ToolResultSynthetic {
                tool_name, reason, ..
            } => {
                self.blocks.push(TranscriptBlock::ToolActivity {
                    tool_name: tool_name.clone(),
                    summary: format!("{tool_name} ({reason})"),
                    diff_preview: None,
                    is_error: true,
                    diff_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::TitleChanged { title, .. } => {
                if !title.trim().is_empty() {
                    self.current_session_title = Some(title);
                }
            }
            SessionRecord::ToolBatchImages { .. } | SessionRecord::TurnEnded { .. } => {}
            SessionRecord::AssistantFinal { content } => {
                self.blocks.push(TranscriptBlock::AssistantMarkdown {
                    text: content,
                    streaming: false,
                    footer: None,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::StepUsage {
                prompt_tokens,
                completion_tokens,
                tokens_per_sec,
                model,
            } => {
                if !model.is_empty() {
                    self.model = model;
                }
                let carried_tps = tokens_per_sec
                    .or_else(|| self.telemetry.as_ref().and_then(|t| t.tokens_per_sec));
                self.telemetry = Some(TurnTelemetry {
                    prompt_tokens,
                    completion_tokens,
                    elapsed: Duration::ZERO,
                    tokens_per_sec: carried_tps,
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
                if !model.is_empty() {
                    self.model = model.clone();
                }
                let tps = tokens_per_sec
                    .map(|v| format!(" · {v:.1} tok/s"))
                    .unwrap_or_default();
                let meta = format!(
                    "{model} · {:.1}s{tps}",
                    Duration::from_millis(elapsed_ms).as_secs_f64()
                );
                if let Some(TranscriptBlock::AssistantMarkdown {
                    footer, version, ..
                }) = self
                    .blocks
                    .iter_mut()
                    .rev()
                    .find(|b| matches!(b, TranscriptBlock::AssistantMarkdown { .. }))
                {
                    *footer = Some(meta);
                    *version += 1;
                }
                let bar_tps = step_tokens_per_sec
                    .or(tokens_per_sec)
                    .or_else(|| self.telemetry.as_ref().and_then(|t| t.tokens_per_sec));
                self.telemetry = Some(TurnTelemetry {
                    prompt_tokens,
                    completion_tokens,
                    elapsed: Duration::from_millis(elapsed_ms),
                    tokens_per_sec: bar_tps,
                });
            }
            SessionRecord::Compacted {
                compacted_messages,
                before_messages,
                summary_chars,
                automatic,
                ..
            } => {
                self.telemetry = None;
                let message = extract_compacted_message(&compacted_messages);
                self.blocks.push(TranscriptBlock::Compacted {
                    before_messages,
                    summary_chars,
                    automatic,
                    message,
                    collapsed: true,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            SessionRecord::LoopGuardWarning { message, .. } => {
                self.push_notice(NoticeKind::Warning, message);
            }
            SessionRecord::Notice { kind, text } => {
                let ui_kind = match kind {
                    SessionNoticeKind::Info => NoticeKind::Info,
                    SessionNoticeKind::Warning => NoticeKind::Warning,
                    SessionNoticeKind::Error => NoticeKind::Error,
                };
                self.push_notice(ui_kind, text);
            }
            SessionRecord::UserShellCommand {
                call_id,
                command,
                status,
                exit_code,
                duration_ms,
                output_preview,
                truncated,
                ..
            } => {
                self.blocks.push(TranscriptBlock::ToolCall {
                    call_id,
                    command,
                    status: Some(status),
                    exit_code,
                    duration: Some(Duration::from_millis(duration_ms)),
                    output: output_preview,
                    truncated,
                    collapsed: tool_collapsed,
                    expanded: false,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
        }
        self.dirty = true;
    }

    /// Prepend an older chunk of persisted [`SessionRecord`]s loaded backwards by
    /// [`crate::session::SessionLogFollower::load_older`] without losing newer tail metadata or
    /// jumping the active viewport.
    pub fn prepend_session_records(
        &mut self,
        records: Vec<SessionRecord>,
        earlier_bytes: u64,
        mode: LoadEarlierRequest,
    ) -> usize {
        if let Some(follow) = &mut self.read_only_follow {
            follow.earlier_bytes = earlier_bytes;
        }
        if records.is_empty() {
            if earlier_bytes == 0 && matches!(self.viewport_anchor, Some(TranscriptAnchor::Banner(_)))
            {
                self.viewport_anchor = Some(TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                });
            }
            self.dirty = true;
            return 0;
        }

        let saved_model = std::mem::take(&mut self.model);
        let saved_workspace = std::mem::take(&mut self.workspace_display);
        let saved_session_id = self.current_session_id.take();
        let saved_title = self.current_session_title.take();
        let saved_telemetry = self.telemetry.take();
        let existing_blocks = std::mem::take(&mut self.blocks);

        for rec in records {
            self.apply_session_record(rec);
        }

        let prepended = self.blocks.len();
        self.blocks.extend(existing_blocks);

        // Preserve newer tail metadata; only fall back to older chunk metadata if tail lacked it.
        if !saved_model.is_empty() {
            self.model = saved_model;
        }
        if !saved_workspace.is_empty() {
            self.workspace_display = saved_workspace;
        }
        if saved_session_id.is_some() {
            self.current_session_id = saved_session_id;
        }
        if saved_title.is_some() {
            self.current_session_title = saved_title;
        }
        if saved_telemetry.is_some() {
            self.telemetry = saved_telemetry;
        }

        self.selection = None;
        self.visible_rows.clear();

        if prepended > 0 && !self.follow_bottom {
            let width = self.last_content_width.max(10);
            match mode {
                LoadEarlierRequest::PrefetchKeepPosition => {
                    self.viewport_anchor = Some(match self.viewport_anchor {
                        Some(TranscriptAnchor::Block {
                            block_idx,
                            row_in_block,
                        }) => TranscriptAnchor::Block {
                            block_idx: block_idx + prepended,
                            row_in_block,
                        },
                        Some(TranscriptAnchor::Banner(_)) | None => TranscriptAnchor::Block {
                            block_idx: prepended.min(self.blocks.len().saturating_sub(1)),
                            row_in_block: 0,
                        },
                    });
                }
                LoadEarlierRequest::JumpToLoadedTop => {
                    self.viewport_anchor = Some(if earlier_bytes > 0 {
                        TranscriptAnchor::Banner(0)
                    } else {
                        TranscriptAnchor::Block {
                            block_idx: 0,
                            row_in_block: 0,
                        }
                    });
                    self.scroll_offset = 0;
                }
                LoadEarlierRequest::ClickBanner => {
                    let seam = TranscriptAnchor::Block {
                        block_idx: prepended.min(self.blocks.len().saturating_sub(1)),
                        row_in_block: 0,
                    };
                    let step = (self.last_viewport_height / 2).max(1);
                    self.viewport_anchor = Some(self.step_anchor_up(seam, step, width));
                }
            }
        } else if earlier_bytes == 0
            && matches!(self.viewport_anchor, Some(TranscriptAnchor::Banner(_)))
        {
            self.viewport_anchor = Some(TranscriptAnchor::Block {
                block_idx: 0,
                row_in_block: 0,
            });
        }

        self.dirty = true;
        prepended
    }

    pub fn terminal_title_state(&self) -> TerminalTitleState {
        match &self.status {
            AgentUiStatus::Idle => match self.idle_title_marker {
                IdleTitleMarker::None => TerminalTitleState::Idle,
                IdleTitleMarker::Done => TerminalTitleState::Done,
                IdleTitleMarker::Error => TerminalTitleState::Error,
            },
            AgentUiStatus::AwaitingQuestion => TerminalTitleState::AwaitingQuestion,
            AgentUiStatus::Thinking
            | AgentUiStatus::Streaming
            | AgentUiStatus::PreparingTool(_)
            | AgentUiStatus::RunningBash(_)
            | AgentUiStatus::FetchingWeb(_)
            | AgentUiStatus::Exploring(_)
            | AgentUiStatus::Compacting
            | AgentUiStatus::SwitchingModel(_) => TerminalTitleState::Working,
        }
    }

    pub fn terminal_title(&self) -> String {
        let dir = workspace_title_label(&self.workspace_display);
        match self.terminal_title_state() {
            TerminalTitleState::Idle => {
                if dir.is_empty() {
                    "agent".to_string()
                } else {
                    format!("agent · {dir}")
                }
            }
            TerminalTitleState::Working => {
                if dir.is_empty() {
                    "⟳ agent".to_string()
                } else {
                    format!("⟳ {dir} · agent")
                }
            }
            TerminalTitleState::AwaitingQuestion => {
                if dir.is_empty() {
                    "? agent".to_string()
                } else {
                    format!("? {dir} · agent")
                }
            }
            TerminalTitleState::Done => {
                if dir.is_empty() {
                    "✓ agent".to_string()
                } else {
                    format!("✓ {dir} · agent")
                }
            }
            TerminalTitleState::Error => {
                if dir.is_empty() {
                    "✗ agent".to_string()
                } else {
                    format!("✗ {dir} · agent")
                }
            }
        }
    }

    pub fn acknowledge_terminal_title(&mut self) {
        if self.status == AgentUiStatus::Idle && self.idle_title_marker != IdleTitleMarker::None {
            self.idle_title_marker = IdleTitleMarker::None;
        }
    }

    /// Derive a domain-neutral host broker lifecycle snapshot from the current TUI state.
    pub fn broker_snapshot(&self, resume_spec: &ResumeCommandSpec) -> BrokerSnapshot {
        let (state, message) = match &self.status {
            AgentUiStatus::Idle => {
                if matches!(
                    self.active_modal,
                    Some(ActiveModal::Models { required: true, .. })
                ) {
                    (BrokerAgentState::Blocked, Some("Select a model".to_string()))
                } else {
                    (BrokerAgentState::Idle, None)
                }
            }
            AgentUiStatus::AwaitingQuestion => {
                let msg = self.active_question.as_ref().map(|q| {
                    let item = q.current_item();
                    let header = item.header.trim();
                    let prompt = item.question.trim();
                    if !header.is_empty() && !prompt.is_empty() {
                        format!("{header}: {prompt}")
                    } else if !prompt.is_empty() {
                        prompt.to_string()
                    } else if !header.is_empty() {
                        header.to_string()
                    } else {
                        "Awaiting answer".to_string()
                    }
                });
                (BrokerAgentState::Blocked, msg)
            }
            AgentUiStatus::Thinking
            | AgentUiStatus::Streaming
            | AgentUiStatus::PreparingTool(_)
            | AgentUiStatus::RunningBash(_)
            | AgentUiStatus::FetchingWeb(_)
            | AgentUiStatus::Exploring(_)
            | AgentUiStatus::Compacting
            | AgentUiStatus::SwitchingModel(_) => (BrokerAgentState::Working, None),
        };

        let active_model = (!self.model.trim().is_empty()).then_some(self.model.as_str());
        let relaunch_argv = resume_spec.build_relaunch_argv(active_model);
        let session = if self.session_persisted {
            self.current_session_id.as_ref().map(|id| BrokerSessionInfo {
                session_id: id.clone(),
                resume_argv: resume_spec.build_resume_argv(id, active_model),
            })
        } else {
            None
        };

        BrokerSnapshot {
            state,
            message,
            session,
            relaunch_argv,
        }
    }

    pub fn handle_focus_gained(&mut self) {
        self.acknowledge_terminal_title();
    }

    pub fn open_question(&mut self, call_id: String, questions: Vec<QuestionItem>) {
        self.finalize_active_streaming_blocks();
        self.active_question = Some(QuestionPromptState::new(call_id, questions));
        self.status = AgentUiStatus::AwaitingQuestion;
        self.dirty = true;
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
            match block {
                TranscriptBlock::ToolCall {
                    collapsed: c,
                    expanded,
                    version,
                    ..
                } => {
                    *c = collapsed;
                    if collapsed {
                        *expanded = false;
                    }
                    *version += 1;
                }
                TranscriptBlock::ToolActivity {
                    diff_preview: Some(_),
                    diff_mode,
                    version,
                    ..
                } => {
                    *diff_mode = if collapsed {
                        CardDisplayMode::Collapsed
                    } else {
                        CardDisplayMode::Preview
                    };
                    *version += 1;
                }
                TranscriptBlock::ExploreCard {
                    live_status: None,
                    display_mode,
                    version,
                    ..
                } => {
                    *display_mode = if collapsed {
                        CardDisplayMode::Collapsed
                    } else {
                        CardDisplayMode::Preview
                    };
                    *version += 1;
                }
                _ => {}
            }
        }
        self.set_toast(if collapsed {
            "Tool outputs collapsed"
        } else {
            "Tool outputs expanded"
        });
    }

    /// Remaining unloaded bytes of earlier history in follow mode (`0` when not following or at start).
    pub fn follow_earlier_bytes(&self) -> u64 {
        self.read_only_follow
            .as_ref()
            .map(|f| f.earlier_bytes)
            .unwrap_or(0)
    }

    /// Number of virtual rows reserved at the very top of the transcript for the follow-mode
    /// "earlier history" banner (`2` = banner row + 1 blank separator row, or `0`).
    pub fn banner_line_count(&self) -> usize {
        if self.follow_earlier_bytes() > 0 { 2 } else { 0 }
    }

    /// True when the user is scrolled near the top of a tail-windowed follow session and upward
    /// scrolling should seamlessly prefetch the previous chunk.
    pub fn is_near_top_for_prefetch(&self) -> bool {
        if self.follow_earlier_bytes() == 0 || self.follow_bottom {
            return false;
        }
        match self.viewport_anchor {
            Some(TranscriptAnchor::Banner(_)) => true,
            Some(TranscriptAnchor::Block { block_idx, .. }) => {
                block_idx <= FOLLOW_PREFETCH_TOP_BLOCKS
            }
            None => self.scroll_offset <= 8,
        }
    }

    /// Consume any pending backward history load request for read-only follow mode.
    pub fn take_pending_load_earlier(&mut self) -> Option<LoadEarlierRequest> {
        self.pending_load_earlier.take()
    }

    /// Evict materialized `Vec<Line<'static>>` caches on the least-recently-used blocks whenever
    /// more than `MAX_CACHED_RENDER_BLOCKS` blocks hold rendered lines, preserving exact
    /// `measured_height` values so scrollbar and height math remain accurate in bounded RAM.
    pub fn evict_render_caches_if_needed(&mut self) {
        if self.blocks.len() <= MAX_CACHED_RENDER_BLOCKS {
            return;
        }
        let mut materialized: Vec<(u64, usize)> = Vec::new();
        for (idx, block) in self.blocks.iter().enumerate() {
            if block.has_materialized_cache() {
                materialized.push((block.cache_last_used_epoch(), idx));
            }
        }
        if materialized.len() <= MAX_CACHED_RENDER_BLOCKS {
            return;
        }
        let to_evict = materialized.len() - TARGET_CACHED_RENDER_BLOCKS;
        materialized.select_nth_unstable_by_key(to_evict, |&(epoch, _)| epoch);
        for &(_, idx) in &materialized[..to_evict] {
            self.blocks[idx].evict_cache_lines();
        }
    }

    /// Step a [`TranscriptAnchor`] backwards by `delta` visual rows, measuring only the blocks
    /// crossed along the way (O(delta)).
    pub fn step_anchor_up(
        &mut self,
        anchor: TranscriptAnchor,
        delta: usize,
        width: u16,
    ) -> TranscriptAnchor {
        let banner_lines = self.banner_line_count();
        if self.blocks.is_empty() {
            return if banner_lines > 0 {
                TranscriptAnchor::Banner(0)
            } else {
                TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                }
            };
        }

        let mut rem = delta;
        let mut block_idx = match anchor {
            TranscriptAnchor::Banner(row) => {
                return TranscriptAnchor::Banner(row.saturating_sub(rem));
            }
            TranscriptAnchor::Block {
                block_idx,
                row_in_block,
            } => {
                let clamped_idx = block_idx.min(self.blocks.len() - 1);
                if rem <= row_in_block {
                    return TranscriptAnchor::Block {
                        block_idx: clamped_idx,
                        row_in_block: row_in_block - rem,
                    };
                }
                rem -= row_in_block;
                clamped_idx
            }
        };

        while rem > 0 {
            if block_idx == 0 {
                if banner_lines > 0 {
                    return TranscriptAnchor::Banner(banner_lines.saturating_sub(rem));
                }
                return TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                };
            }
            block_idx -= 1;
            let len = self.blocks[block_idx].render_lines_measured(width).len();
            self.blocks[block_idx].touch_cache(self.render_epoch);
            let gap = layout::block_gap_lines(&self.blocks[block_idx], &self.blocks[block_idx + 1]);
            let span = len + gap;
            if rem <= span {
                return TranscriptAnchor::Block {
                    block_idx,
                    row_in_block: span - rem,
                };
            }
            rem -= span;
        }

        TranscriptAnchor::Block {
            block_idx,
            row_in_block: 0,
        }
    }

    /// Step a [`TranscriptAnchor`] forward by `delta` visual rows, measuring only the blocks
    /// crossed along the way (O(delta)).
    pub fn step_anchor_down(
        &mut self,
        anchor: TranscriptAnchor,
        delta: usize,
        width: u16,
    ) -> TranscriptAnchor {
        let banner_lines = self.banner_line_count();
        if self.blocks.is_empty() {
            return if banner_lines > 0 {
                TranscriptAnchor::Banner(0)
            } else {
                TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                }
            };
        }

        let mut rem = delta;
        let (mut block_idx, mut row_in_block) = match anchor {
            TranscriptAnchor::Banner(row) => {
                if row + rem < banner_lines {
                    return TranscriptAnchor::Banner(row + rem);
                }
                rem = rem.saturating_sub(banner_lines.saturating_sub(row));
                (0usize, 0usize)
            }
            TranscriptAnchor::Block {
                block_idx,
                row_in_block,
            } => (block_idx.min(self.blocks.len() - 1), row_in_block),
        };

        while rem > 0 {
            let len = self.blocks[block_idx].render_lines_measured(width).len();
            self.blocks[block_idx].touch_cache(self.render_epoch);
            let gap = if block_idx + 1 < self.blocks.len() {
                layout::block_gap_lines(&self.blocks[block_idx], &self.blocks[block_idx + 1])
            } else {
                0
            };
            let span = (len + gap).max(1);
            let clamped_row = row_in_block.min(span.saturating_sub(1));
            if clamped_row + rem < span {
                return TranscriptAnchor::Block {
                    block_idx,
                    row_in_block: clamped_row + rem,
                };
            }
            if block_idx + 1 >= self.blocks.len() {
                return TranscriptAnchor::Block {
                    block_idx,
                    row_in_block: len.saturating_sub(1),
                };
            }
            rem -= span.saturating_sub(clamped_row);
            block_idx += 1;
            row_in_block = 0;
        }

        TranscriptAnchor::Block {
            block_idx,
            row_in_block,
        }
    }

    /// Compute the exact top anchor needed to display the final `viewport_height` rows of the
    /// transcript, measuring only the trailing blocks needed to fill the viewport.
    pub fn compute_bottom_anchor(
        &mut self,
        width: u16,
        viewport_height: usize,
    ) -> TranscriptAnchor {
        let banner_lines = self.banner_line_count();
        if self.blocks.is_empty() {
            return if banner_lines > 0 {
                TranscriptAnchor::Banner(0)
            } else {
                TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                }
            };
        }
        let last_idx = self.blocks.len() - 1;
        let last_len = self.blocks[last_idx].render_lines_measured(width).len();
        self.blocks[last_idx].touch_cache(self.render_epoch);
        let vh = viewport_height.max(1);
        if vh <= last_len {
            TranscriptAnchor::Block {
                block_idx: last_idx,
                row_in_block: last_len - vh,
            }
        } else {
            self.step_anchor_up(
                TranscriptAnchor::Block {
                    block_idx: last_idx,
                    row_in_block: 0,
                },
                vh - last_len,
                width,
            )
        }
    }

    /// Return `true` if strictly more than `viewport_height` visual rows remain from `anchor`
    /// through the end of `self.blocks` (measuring at most ~`viewport_height` rows).
    pub fn has_more_than_viewport_after(
        &mut self,
        anchor: TranscriptAnchor,
        viewport_height: usize,
        width: u16,
    ) -> bool {
        if self.blocks.is_empty() {
            return false;
        }
        let banner_lines = self.banner_line_count();
        let mut count = 0usize;
        let (mut idx, mut start_row) = match anchor {
            TranscriptAnchor::Banner(r) => {
                count += banner_lines.saturating_sub(r);
                if count > viewport_height {
                    return true;
                }
                (0usize, 0usize)
            }
            TranscriptAnchor::Block {
                block_idx,
                row_in_block,
            } => (block_idx.min(self.blocks.len() - 1), row_in_block),
        };

        while idx < self.blocks.len() {
            let len = self.blocks[idx].render_lines_measured(width).len();
            self.blocks[idx].touch_cache(self.render_epoch);
            let gap = if idx + 1 < self.blocks.len() {
                layout::block_gap_lines(&self.blocks[idx], &self.blocks[idx + 1])
            } else {
                0
            };
            let span = len + gap;
            if start_row < span {
                count += span - start_row;
                if count > viewport_height {
                    return true;
                }
            }
            idx += 1;
            start_row = 0;
        }
        false
    }

    pub fn scroll_up(&mut self, lines: usize) {
        if lines == 0 {
            return;
        }
        if self.blocks.is_empty() {
            self.follow_bottom = false;
            return;
        }
        let width = self.last_content_width.max(10);
        let vh = self.last_viewport_height.max(1);
        let base_anchor = if self.follow_bottom {
            self.viewport_anchor
                .unwrap_or_else(|| self.compute_bottom_anchor(width, vh))
        } else {
            self.viewport_anchor
                .unwrap_or_else(|| self.compute_bottom_anchor(width, vh))
        };
        let next_anchor = self.step_anchor_up(base_anchor, lines, width);
        let moved = next_anchor != base_anchor || self.scroll_offset > 0;
        self.viewport_anchor = Some(next_anchor);
        self.scroll_offset = self.scroll_offset.saturating_sub(lines);
        self.follow_bottom = false;
        if moved {
            self.dirty = true;
        }
    }

    pub fn scroll_down(&mut self, lines: usize) {
        if lines == 0 || self.blocks.is_empty() {
            return;
        }
        let width = self.last_content_width.max(10);
        let vh = self.last_viewport_height.max(1);
        if self.follow_bottom {
            self.dirty = true;
            return;
        }
        let base_anchor = self
            .viewport_anchor
            .unwrap_or(TranscriptAnchor::Block {
                block_idx: 0,
                row_in_block: 0,
            });
        let candidate = self.step_anchor_down(base_anchor, lines, width);
        if !self.has_more_than_viewport_after(candidate, vh, width) {
            let bottom = self.compute_bottom_anchor(width, vh);
            self.viewport_anchor = Some(bottom);
            let max_scroll = self.last_total_lines.saturating_sub(vh);
            self.scroll_offset = max_scroll;
            self.follow_bottom = true;
        } else {
            self.viewport_anchor = Some(candidate);
            let max_scroll = self.last_total_lines.saturating_sub(vh);
            self.scroll_offset = (self.scroll_offset + lines).min(max_scroll);
        }
        self.dirty = true;
    }

    pub fn scroll_to_top(&mut self) {
        self.scroll_offset = 0;
        self.follow_bottom = false;
        self.viewport_anchor = Some(if self.banner_line_count() > 0 {
            TranscriptAnchor::Banner(0)
        } else {
            TranscriptAnchor::Block {
                block_idx: 0,
                row_in_block: 0,
            }
        });
        self.dirty = true;
    }

    /// Follow-mode `g`/`Home`: first press jumps to the top of the currently loaded window without
    /// loading earlier history; pressing `g`/`Home` again when already at row 0 requests the next
    /// older chunk so an accidental `g` never loads 80+ MiB at once.
    pub fn scroll_to_top_or_request_older(&mut self) {
        let already_at_top = !self.follow_bottom
            && match self.viewport_anchor {
                Some(TranscriptAnchor::Banner(0)) => true,
                Some(TranscriptAnchor::Block {
                    block_idx: 0,
                    row_in_block: 0,
                }) => self.banner_line_count() == 0,
                None => self.scroll_offset == 0,
                _ => false,
            };
        if already_at_top && self.follow_earlier_bytes() > 0 {
            self.pending_load_earlier = Some(LoadEarlierRequest::JumpToLoadedTop);
            self.dirty = true;
        } else {
            self.scroll_to_top();
        }
    }

    pub fn scroll_to_bottom(&mut self) {
        let max_scroll = self
            .last_total_lines
            .saturating_sub(self.last_viewport_height);
        self.scroll_offset = max_scroll;
        self.follow_bottom = true;
        self.viewport_anchor = None;
        self.dirty = true;
    }

    pub fn handle_key_event(&mut self, key: KeyEvent) -> AppAction {
        self.acknowledge_terminal_title();

        // Ctrl+C always cancels an active turn (including an active modal or question prompt).
        if matches!((key.code, key.modifiers), (KeyCode::Char('c'), KeyModifiers::CONTROL)) {
            self.active_modal = None;
            if self.is_busy() {
                self.active_question = None;
                return AppAction::CancelTurn;
            }
            return AppAction::Quit;
        }

        // Ctrl+L forces a full terminal screen clear & redraw (works in any mode).
        if matches!((key.code, key.modifiers), (KeyCode::Char('l'), KeyModifiers::CONTROL)) {
            self.dirty = true;
            return AppAction::Redraw;
        }

        // Route all other keyboard input into the active modal dialog when open.
        if self.active_modal.is_some() {
            return self.handle_modal_key(key);
        }

        // Route keyboard input into the interactive question prompt when active.
        if let Some(q) = &mut self.active_question {
            match (key.code, key.modifiers) {
                (KeyCode::PageUp, _) => {
                    if q.has_overflow() {
                        let step = q.last_body_height.saturating_sub(2).max(3) as isize;
                        q.scroll_body(-step);
                        self.dirty = true;
                    } else {
                        let step = self.last_viewport_height.saturating_sub(2).max(5);
                        self.scroll_up(step);
                    }
                    return AppAction::None;
                }
                (KeyCode::PageDown, _) => {
                    if q.has_overflow() {
                        let step = q.last_body_height.saturating_sub(2).max(3) as isize;
                        q.scroll_body(step);
                        self.dirty = true;
                    } else {
                        let step = self.last_viewport_height.saturating_sub(2).max(5);
                        self.scroll_down(step);
                    }
                    return AppAction::None;
                }
                _ => {
                    let maybe_resp = q.handle_key(key);
                    self.dirty = true;
                    if let Some(resp) = maybe_resp {
                        self.active_question = None;
                        self.status = AgentUiStatus::Thinking;
                        return AppAction::SubmitQuestion(resp);
                    }
                    return AppAction::None;
                }
            }
        }

        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                if self.is_busy() {
                    return AppAction::CancelTurn;
                }
                if !self.slash_suggestions().is_empty() {
                    self.slash_popup.dismissed = true;
                    self.dirty = true;
                    return AppAction::None;
                }
                if self.selection.take().is_some() {
                    self.dirty = true;
                    return AppAction::None;
                }
                if !self.composer.is_empty() {
                    self.composer.clear();
                    self.reset_slash_popup();
                    self.dirty = true;
                }
                return AppAction::None;
            }
            (KeyCode::Up, KeyModifiers::NONE) if !self.slash_suggestions().is_empty() => {
                let len = self.slash_suggestions().len();
                let cur = self.slash_popup.selected.min(len - 1);
                self.slash_popup.selected = if cur == 0 { len - 1 } else { cur - 1 };
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Down, KeyModifiers::NONE) if !self.slash_suggestions().is_empty() => {
                let len = self.slash_suggestions().len();
                let cur = self.slash_popup.selected.min(len - 1);
                self.slash_popup.selected = (cur + 1) % len;
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Tab, KeyModifiers::NONE) if !self.slash_suggestions().is_empty() => {
                let suggestions = self.slash_suggestions();
                let idx = self.slash_popup.selected.min(suggestions.len() - 1);
                let chosen = &suggestions[idx];
                let completed = if chosen.takes_args {
                    format!("{} ", chosen.command)
                } else {
                    chosen.command.clone()
                };
                self.composer.clear();
                self.composer.insert_str(&completed);
                self.slash_popup.selected = 0;
                self.slash_popup.dismissed = !chosen.takes_args;
                self.dirty = true;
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
                self.selection = None;
                self.toggle_reasoning_blocks();
                return AppAction::None;
            }
            (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
                self.selection = None;
                self.toggle_tool_blocks();
                return AppAction::None;
            }
            // Clipboard copy active selection (or latest assistant Markdown)
            (KeyCode::Char('y'), KeyModifiers::CONTROL) => {
                if let Some(selected) = self.extract_selection_text() {
                    let count = selected.chars().count();
                    self.set_toast(format!("Copied {count} chars to clipboard"));
                    return AppAction::CopyClipboard(selected);
                }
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
            (KeyCode::Up, KeyModifiers::NONE) => {
                if self.composer.is_empty() {
                    self.scroll_up(1);
                } else {
                    self.composer.move_up(self.last_composer_width);
                    self.dirty = true;
                }
                return AppAction::None;
            }
            (KeyCode::Down, KeyModifiers::NONE) => {
                if self.composer.is_empty() {
                    self.scroll_down(1);
                } else {
                    self.composer.move_down(self.last_composer_width);
                    self.dirty = true;
                }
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
                self.reset_slash_popup();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Char('j'), KeyModifiers::CONTROL) => {
                self.composer.insert_char('\n');
                self.reset_slash_popup();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Enter, KeyModifiers::NONE) => {
                let suggestions = self.slash_suggestions();
                if !suggestions.is_empty() {
                    let idx = self.slash_popup.selected.min(suggestions.len() - 1);
                    let chosen = &suggestions[idx];
                    let raw = self.composer.text().trim().to_string();
                    if chosen.is_skill && raw != chosen.command {
                        // Partial skill prefix: complete `/<skill-id> ` so user can add an optional prompt.
                        let prefill = format!("{} ", chosen.command);
                        self.composer.clear();
                        self.composer.insert_str(&prefill);
                        self.reset_slash_popup();
                        self.dirty = true;
                        return AppAction::None;
                    }
                    if raw != chosen.command {
                        self.composer.clear();
                        self.composer.insert_str(&chosen.command);
                    }
                }
                self.reset_slash_popup();
                return self.submit_composer();
            }
            (KeyCode::Backspace, _) => {
                self.composer.backspace();
                self.reset_slash_popup();
                self.dirty = true;
                return AppAction::None;
            }
            (KeyCode::Delete, _) => {
                self.composer.delete();
                self.reset_slash_popup();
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
                self.selection = None;
                self.composer.insert_char(c);
                self.reset_slash_popup();
                self.dirty = true;
                return AppAction::None;
            }
            _ => {}
        }
        AppAction::None
    }

    pub fn handle_paste(&mut self, text: &str) {
        self.acknowledge_terminal_title();
        if let Some(modal) = &mut self.active_modal {
            if let ActiveModal::Models {
                items,
                filter,
                selected,
                scroll,
                follow_selected,
                ..
            } = modal
            {
                let cleaned: String = text.chars().filter(|c| !c.is_control()).collect();
                if !cleaned.is_empty() {
                    filter.push_str(&cleaned);
                    *selected = 0;
                    *scroll = 0;
                    *follow_selected = !filtered_model_indices(items, filter).is_empty();
                    self.dirty = true;
                }
            }
            return;
        }
        if let Some(q) = &mut self.active_question {
            q.handle_paste(text);
            self.dirty = true;
            return;
        }
        self.selection = None;
        self.composer.insert_str(text);
        self.reset_slash_popup();
        self.dirty = true;
    }

    fn handle_modal_key(&mut self, key: KeyEvent) -> AppAction {
        let Some(modal) = &mut self.active_modal else {
            return AppAction::None;
        };
        let max_scroll = if self.last_modal_total_lines > 0 {
            self.last_modal_total_lines
                .saturating_sub(self.last_modal_viewport_height)
        } else {
            usize::MAX
        };
        let page_step = self.last_modal_viewport_height.saturating_sub(2).max(3);
        let skill_count = self.skills.len();

        // Handle Models modal input before generic modal dispatch because typing filters live.
        if let ActiveModal::Models {
            items,
            filter,
            selected,
            scroll,
            follow_selected,
            required,
            loading,
            error,
        } = modal
        {
            let filtered = filtered_model_indices(items, filter);
            match (key.code, key.modifiers) {
                (KeyCode::Esc, _) => {
                    if !filter.is_empty() {
                        filter.clear();
                        *selected = 0;
                        *scroll = 0;
                        *follow_selected = !items.is_empty();
                        self.dirty = true;
                        return AppAction::None;
                    }
                    if *required {
                        return AppAction::Quit;
                    }
                    self.active_modal = None;
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::Char('r'), KeyModifiers::CONTROL) => {
                    *loading = true;
                    *error = None;
                    self.dirty = true;
                    return AppAction::RefreshModels;
                }
                (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                    if !filter.is_empty() {
                        filter.clear();
                        *selected = 0;
                        *scroll = 0;
                        *follow_selected = !items.is_empty();
                        self.dirty = true;
                    }
                    return AppAction::None;
                }
                (KeyCode::Backspace, _) => {
                    if filter.pop().is_some() {
                        *selected = 0;
                        *scroll = 0;
                        *follow_selected = !filtered_model_indices(items, filter).is_empty();
                        self.dirty = true;
                    }
                    return AppAction::None;
                }
                (KeyCode::Up, _) => {
                    if !filtered.is_empty() && *selected > 0 {
                        *selected -= 1;
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(1);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::Down, _) => {
                    if !filtered.is_empty() && *selected + 1 < filtered.len() {
                        *selected += 1;
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + 1).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::PageUp, _) => {
                    if !filtered.is_empty() {
                        let item_step = (self.last_modal_viewport_height / 2).max(1);
                        *selected = selected.saturating_sub(item_step);
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(page_step);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::PageDown, _) => {
                    if !filtered.is_empty() {
                        let item_step = (self.last_modal_viewport_height / 2).max(1);
                        *selected = (*selected + item_step).min(filtered.len() - 1);
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + page_step).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::Home, _) => {
                    *selected = 0;
                    *scroll = 0;
                    *follow_selected = !filtered.is_empty();
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::End, _) => {
                    if !filtered.is_empty() {
                        *selected = filtered.len() - 1;
                        *follow_selected = true;
                    } else {
                        *scroll = max_scroll;
                        *follow_selected = false;
                    }
                    self.dirty = true;
                    return AppAction::None;
                }
                (KeyCode::Enter, _) => {
                    if let Some(&idx) = filtered.get(*selected)
                        && let Some(chosen) = items.get(idx).cloned()
                    {
                        let is_required = *required;
                        if !is_required && chosen.id == self.model {
                            self.active_modal = None;
                            self.set_toast(format!("Already using {}", chosen.id));
                            return AppAction::None;
                        }
                        self.active_modal = None;
                        self.status = AgentUiStatus::SwitchingModel(chosen.id.clone());
                        self.dirty = true;
                        return AppAction::SwitchModel {
                            model: chosen,
                            lookup_metadata: false,
                        };
                    }
                    return AppAction::None;
                }
                (KeyCode::Char(ch), m)
                    if !m.contains(KeyModifiers::CONTROL) && !m.contains(KeyModifiers::ALT) =>
                {
                    filter.push(ch);
                    *selected = 0;
                    *scroll = 0;
                    *follow_selected = !filtered_model_indices(items, filter).is_empty();
                    self.dirty = true;
                    return AppAction::None;
                }
                _ => return AppAction::None,
            }
        }

        // Intercept delete confirmation inside the Sessions modal before normal navigation.
        if let ActiveModal::Sessions { confirm_delete, .. } = modal
            && let Some(target_id) = confirm_delete.clone()
        {
            match (key.code, key.modifiers) {
                (KeyCode::Enter, _)
                | (KeyCode::Char('y'), KeyModifiers::NONE)
                | (KeyCode::Char('Y'), KeyModifiers::SHIFT) => {
                    *confirm_delete = None;
                    self.dirty = true;
                    return AppAction::DeleteSession(target_id);
                }
                (KeyCode::Esc, _)
                | (KeyCode::Char('n'), KeyModifiers::NONE)
                | (KeyCode::Char('N'), KeyModifiers::SHIFT) => {
                    *confirm_delete = None;
                    self.dirty = true;
                    return AppAction::None;
                }
                _ => return AppAction::None,
            }
        }

        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                self.active_modal = None;
                self.dirty = true;
            }
            (KeyCode::Up, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = scroll.saturating_sub(1);
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    if skill_count > 0 && *selected > 0 {
                        *selected -= 1;
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(1);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    if !items.is_empty() && *selected > 0 {
                        *selected -= 1;
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(1);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::Down, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = (*scroll + 1).min(max_scroll);
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    if skill_count > 0 && *selected + 1 < skill_count {
                        *selected += 1;
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + 1).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    if !items.is_empty() && *selected + 1 < items.len() {
                        *selected += 1;
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + 1).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::PageUp, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = scroll.saturating_sub(page_step);
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    if skill_count > 0 {
                        let item_step = (self.last_modal_viewport_height / 3).max(1);
                        *selected = selected.saturating_sub(item_step);
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(page_step);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    if !items.is_empty() {
                        let item_step = (self.last_modal_viewport_height / 3).max(1);
                        *selected = selected.saturating_sub(item_step);
                        *follow_selected = true;
                    } else {
                        *scroll = scroll.saturating_sub(page_step);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::PageDown, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = (*scroll + page_step).min(max_scroll);
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    if skill_count > 0 {
                        let item_step = (self.last_modal_viewport_height / 3).max(1);
                        *selected = (*selected + item_step).min(skill_count - 1);
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + page_step).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    if !items.is_empty() {
                        let item_step = (self.last_modal_viewport_height / 3).max(1);
                        *selected = (*selected + item_step).min(items.len() - 1);
                        *follow_selected = true;
                    } else {
                        *scroll = (*scroll + page_step).min(max_scroll);
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::Home, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = 0;
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    *selected = 0;
                    *scroll = 0;
                    *follow_selected = skill_count > 0;
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    *selected = 0;
                    *scroll = 0;
                    *follow_selected = !items.is_empty();
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::End, _) => match modal {
                ActiveModal::Help { scroll } => {
                    *scroll = max_scroll;
                    self.dirty = true;
                }
                ActiveModal::Skills {
                    selected,
                    scroll,
                    follow_selected,
                } => {
                    if skill_count > 0 {
                        *selected = skill_count - 1;
                        *follow_selected = true;
                    } else {
                        *scroll = max_scroll;
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Sessions {
                    items,
                    selected,
                    scroll,
                    follow_selected,
                    ..
                } => {
                    if !items.is_empty() {
                        *selected = items.len() - 1;
                        *follow_selected = true;
                    } else {
                        *scroll = max_scroll;
                        *follow_selected = false;
                    }
                    self.dirty = true;
                }
                ActiveModal::Models { .. } => {}
            },
            (KeyCode::Char('d'), KeyModifiers::NONE) | (KeyCode::Delete, _) => {
                if let ActiveModal::Sessions {
                    items,
                    selected,
                    confirm_delete,
                    ..
                } = modal
                    && let Some(item) = items.get(*selected)
                {
                    let is_current = self.current_session_id.as_deref() == Some(item.id.as_str());
                    if is_current {
                        self.set_toast("Cannot delete the current session (run /clear first)");
                    } else if item.active {
                        self.set_toast("Cannot delete a session open in another process");
                    } else {
                        *confirm_delete = Some(item.id.clone());
                        self.dirty = true;
                    }
                }
            }
            (KeyCode::Enter, _) => match modal {
                ActiveModal::Skills { selected, .. } => {
                    if let Some(skill) = self.skills.iter().nth(*selected) {
                        let prefill = format!("/{} ", skill.id);
                        self.composer.clear();
                        self.composer.insert_str(&prefill);
                        self.selection = None;
                        self.active_modal = None;
                        self.dirty = true;
                    }
                }
                ActiveModal::Sessions {
                    items, selected, ..
                } => {
                    if let Some(item) = items.get(*selected).cloned() {
                        let is_current =
                            self.current_session_id.as_deref() == Some(item.id.as_str());
                        if is_current {
                            self.active_modal = None;
                            self.set_toast("Already in this session");
                        } else if item.active {
                            self.set_toast("Session is active in another process");
                        } else {
                            self.active_modal = None;
                            self.dirty = true;
                            return AppAction::SwitchSession(item.id);
                        }
                    }
                }
                ActiveModal::Help { .. } | ActiveModal::Models { .. } => {}
            },
            _ => {}
        }
        AppAction::None
    }

    fn scroll_modal(&mut self, delta: isize) {
        let Some(modal) = &mut self.active_modal else {
            return;
        };
        let max_scroll = if self.last_modal_total_lines > 0 {
            self.last_modal_total_lines
                .saturating_sub(self.last_modal_viewport_height)
        } else {
            usize::MAX
        };
        match modal {
            ActiveModal::Help { scroll } => {
                if delta < 0 {
                    *scroll = scroll.saturating_sub(delta.unsigned_abs());
                } else {
                    *scroll = (*scroll + delta as usize).min(max_scroll);
                }
            }
            ActiveModal::Skills {
                scroll,
                follow_selected,
                ..
            }
            | ActiveModal::Sessions {
                scroll,
                follow_selected,
                ..
            }
            | ActiveModal::Models {
                scroll,
                follow_selected,
                ..
            } => {
                *follow_selected = false;
                if delta < 0 {
                    *scroll = scroll.saturating_sub(delta.unsigned_abs());
                } else {
                    *scroll = (*scroll + delta as usize).min(max_scroll);
                }
            }
        }
        self.dirty = true;
    }

    pub fn handle_mouse_event(&mut self, mouse: MouseEvent) -> AppAction {
        if matches!(
            mouse.kind,
            MouseEventKind::Down(_) | MouseEventKind::ScrollUp | MouseEventKind::ScrollDown
        ) {
            self.acknowledge_terminal_title();
        }
        if self.active_modal.is_some() {
            match mouse.kind {
                MouseEventKind::ScrollUp => self.scroll_modal(-3),
                MouseEventKind::ScrollDown => self.scroll_modal(3),
                _ => {}
            }
            return AppAction::None;
        }
        if let Some(q) = &mut self.active_question
            && q.has_overflow()
            && q.panel_rect.contains((mouse.column, mouse.row).into())
        {
            match mouse.kind {
                MouseEventKind::ScrollUp => {
                    q.scroll_body(-3);
                    self.dirty = true;
                    return AppAction::None;
                }
                MouseEventKind::ScrollDown => {
                    q.scroll_body(3);
                    self.dirty = true;
                    return AppAction::None;
                }
                _ => {}
            }
        }
        let rect = self.transcript_rect;
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                self.scroll_up(3);
                if self.is_near_top_for_prefetch() {
                    self.pending_load_earlier
                        .get_or_insert(LoadEarlierRequest::PrefetchKeepPosition);
                }
                if self.selection.is_some_and(|s| s.dragging) && rect.height > 0 {
                    let pos = self.screen_to_transcript_pos(mouse.column, mouse.row);
                    if let Some(sel) = &mut self.selection {
                        sel.focus = pos;
                    }
                }
                AppAction::None
            }
            MouseEventKind::ScrollDown => {
                self.scroll_down(3);
                if self.selection.is_some_and(|s| s.dragging) && rect.height > 0 {
                    let pos = self.screen_to_transcript_pos(mouse.column, mouse.row);
                    if let Some(sel) = &mut self.selection {
                        sel.focus = pos;
                    }
                }
                AppAction::None
            }
            MouseEventKind::Down(MouseButton::Left) => {
                if rect.width == 0
                    || rect.height == 0
                    || !rect.contains((mouse.column, mouse.row).into())
                {
                    if self.selection.take().is_some() {
                        self.dirty = true;
                    }
                    self.last_click = None;
                    return AppAction::None;
                }

                let pos = self.screen_to_transcript_pos(mouse.column, mouse.row);
                let now = Instant::now();
                let is_double_click = self
                    .last_click
                    .is_some_and(|(at, prev)| prev == pos && at.elapsed() <= Duration::from_millis(400));

                if is_double_click {
                    self.last_click = None;
                    if let Some((start_col, end_col)) = self.word_bounds_at(pos) {
                        self.selection = Some(TextSelection {
                            anchor: TranscriptPos {
                                line: pos.line,
                                col: start_col,
                            },
                            focus: TranscriptPos {
                                line: pos.line,
                                col: end_col,
                            },
                            dragging: false,
                        });
                        self.dirty = true;
                        if let Some(selected) = self.extract_selection_text() {
                            let count = selected.chars().count();
                            self.set_toast(format!("Copied {count} chars to clipboard"));
                            return AppAction::CopyClipboard(selected);
                        }
                    }
                    return AppAction::None;
                }

                self.last_click = Some((now, pos));
                self.selection = Some(TextSelection {
                    anchor: pos,
                    focus: pos,
                    dragging: true,
                });
                self.dirty = true;
                AppAction::None
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                let Some(sel) = self.selection else {
                    return AppAction::None;
                };
                if !sel.dragging || rect.width == 0 || rect.height == 0 {
                    return AppAction::None;
                }
                if mouse.row < rect.y {
                    self.scroll_up(1);
                } else if mouse.row >= rect.y + rect.height {
                    self.scroll_down(1);
                }
                let pos = self.screen_to_transcript_pos(mouse.column, mouse.row);
                if let Some(sel_mut) = &mut self.selection {
                    sel_mut.focus = pos;
                }
                self.dirty = true;
                AppAction::None
            }
            MouseEventKind::Up(MouseButton::Left) => {
                let Some(mut sel) = self.selection else {
                    return AppAction::None;
                };
                if !sel.dragging {
                    return AppAction::None;
                }
                sel.dragging = false;
                if rect.width > 0 && rect.height > 0 {
                    sel.focus = self.screen_to_transcript_pos(mouse.column, mouse.row);
                }
                if sel.is_non_empty() {
                    self.selection = Some(sel);
                    self.dirty = true;
                    if let Some(selected) = self.extract_selection_text() {
                        let count = selected.chars().count();
                        self.set_toast(format!("Copied {count} chars to clipboard"));
                        return AppAction::CopyClipboard(selected);
                    }
                } else {
                    self.selection = None;
                    if rect.contains((mouse.column, mouse.row).into())
                        && self.try_toggle_block_at_line(sel.anchor.line)
                    {
                        self.last_click = None;
                    }
                    self.dirty = true;
                }
                AppAction::None
            }
            _ => AppAction::None,
        }
    }

    /// Toggle an expandable/collapsible transcript block if `target_line` hits one of its clickable
    /// header or expand/collapse banner rows. Returns `true` when a block state changed.
    pub fn try_toggle_block_at_line(&mut self, target_line: usize) -> bool {
        let width = self.last_content_width.max(10);

        // O(1) fast path: resolve clicks inside the currently rendered viewport directly via
        // `visible_rows` without measuring off-screen blocks.
        if target_line >= self.visible_start_line {
            let rel = target_line - self.visible_start_line;
            if let Some(&target) = self.visible_rows.get(rel) {
                return match target {
                    VisibleRowTarget::Gap => false,
                    VisibleRowTarget::LoadEarlierBanner => {
                        if self.follow_earlier_bytes() > 0 {
                            self.pending_load_earlier = Some(LoadEarlierRequest::ClickBanner);
                            self.dirty = true;
                            true
                        } else {
                            false
                        }
                    }
                    VisibleRowTarget::Block {
                        block_idx,
                        local_row,
                    } => {
                        let block_start_global = target_line.saturating_sub(local_row);
                        self.toggle_block_at_index(block_idx, local_row, block_start_global, width)
                    }
                };
            }
        }

        // Fallback for headless tests or targets outside the last drawn viewport.
        let banner_lines = self.banner_line_count();
        if target_line < banner_lines {
            if self.follow_earlier_bytes() > 0 {
                self.pending_load_earlier = Some(LoadEarlierRequest::ClickBanner);
                self.dirty = true;
                return true;
            }
            return false;
        }
        let mut cursor = banner_lines;
        let use_exact = self.blocks.len() <= EXACT_MEASURE_BLOCK_THRESHOLD;
        for idx in 0..self.blocks.len() {
            let old_len = if use_exact {
                self.blocks[idx].render_lines_measured(width).len()
            } else {
                self.blocks[idx].height_or_estimate(width)
            };
            if target_line >= cursor && target_line < cursor + old_len {
                let local_row = target_line - cursor;
                return self.toggle_block_at_index(idx, local_row, cursor, width);
            }
            cursor += old_len;
            if idx + 1 < self.blocks.len() {
                let gap = layout::block_gap_lines(&self.blocks[idx], &self.blocks[idx + 1]);
                if target_line < cursor + gap {
                    return false;
                }
                cursor += gap;
            }
        }
        false
    }

    fn toggle_block_at_index(
        &mut self,
        idx: usize,
        local_row: usize,
        block_start_global: usize,
        width: u16,
    ) -> bool {
        if idx >= self.blocks.len() {
            return false;
        }
        let old_len = self.blocks[idx].render_lines_measured(width).len();
        let toggled = self.blocks[idx].toggle_at_local_row(width, local_row);
        if toggled {
            let new_len = self.blocks[idx].render_lines_measured(width).len();
            self.blocks[idx].touch_cache(self.render_epoch);
            let vh = self.last_viewport_height.max(1);
            if new_len > old_len && self.follow_bottom {
                let block_top = TranscriptAnchor::Block {
                    block_idx: idx,
                    row_in_block: 0,
                };
                // Keep the expanded card's header visible instead of scrolling past its top.
                if self.has_more_than_viewport_after(block_top, vh, width) {
                    let prev_anchor = self
                        .viewport_anchor
                        .unwrap_or_else(|| self.compute_bottom_anchor(width, vh));
                    let block_top_is_above = match prev_anchor {
                        TranscriptAnchor::Banner(_) => false,
                        TranscriptAnchor::Block {
                            block_idx: a_idx,
                            row_in_block: a_row,
                        } => idx < a_idx || (idx == a_idx && 0 < a_row),
                    };
                    self.follow_bottom = false;
                    self.viewport_anchor = Some(if block_top_is_above {
                        block_top
                    } else {
                        prev_anchor
                    });
                    self.scroll_offset = self.scroll_offset.min(block_start_global);
                }
            } else if new_len < old_len {
                let scrolled_inside = match self.viewport_anchor {
                    Some(TranscriptAnchor::Block {
                        block_idx: a_idx,
                        row_in_block: a_row,
                    }) => a_idx == idx && a_row > 0,
                    _ => self.scroll_offset > block_start_global,
                };
                if scrolled_inside {
                    // Bring the collapsed header back into view when collapsing from inside a tall card.
                    self.viewport_anchor = Some(TranscriptAnchor::Block {
                        block_idx: idx,
                        row_in_block: 0,
                    });
                    self.scroll_offset = block_start_global;
                }
            }
            self.dirty = true;
        }
        toggled
    }

    fn screen_to_transcript_pos(&self, screen_x: u16, screen_y: u16) -> TranscriptPos {
        let rect = self.transcript_rect;
        let clamped_x = screen_x.clamp(rect.x, rect.x + rect.width.saturating_sub(1));
        let clamped_y = screen_y.clamp(rect.y, rect.y + rect.height.saturating_sub(1));
        let col = (clamped_x - rect.x) as usize;
        let max_line = self.last_total_lines.saturating_sub(1);
        let line = (self.scroll_offset + (clamped_y - rect.y) as usize).min(max_line);
        TranscriptPos { line, col }
    }

    fn rendered_transcript_line(&mut self, target_line: usize) -> Option<String> {
        let width = self.last_content_width.max(10);

        // O(1) fast path for lines currently in the visible viewport.
        if target_line >= self.visible_start_line {
            let rel = target_line - self.visible_start_line;
            if let Some(&target) = self.visible_rows.get(rel) {
                return match target {
                    VisibleRowTarget::Gap | VisibleRowTarget::LoadEarlierBanner => {
                        Some(String::new())
                    }
                    VisibleRowTarget::Block {
                        block_idx,
                        local_row,
                    } => {
                        let block = self.blocks.get_mut(block_idx)?;
                        let lines = block.render_lines_measured(width);
                        lines.get(local_row).map(ToString::to_string)
                    }
                };
            }
        }

        let banner_lines = self.banner_line_count();
        if target_line < banner_lines {
            return Some(String::new());
        }
        let mut cursor = banner_lines;
        let use_exact = self.blocks.len() <= EXACT_MEASURE_BLOCK_THRESHOLD;
        let num_blocks = self.blocks.len();
        for idx in 0..num_blocks {
            let len = if use_exact {
                self.blocks[idx].render_lines_measured(width).len()
            } else {
                self.blocks[idx].height_or_estimate(width)
            };
            if target_line >= cursor && target_line < cursor + len {
                let lines = self.blocks[idx].render_lines_measured(width);
                return lines.get(target_line - cursor).map(ToString::to_string);
            }
            cursor += len;
            if idx + 1 < num_blocks {
                let gap = layout::block_gap_lines(&self.blocks[idx], &self.blocks[idx + 1]);
                if target_line >= cursor && target_line < cursor + gap {
                    return Some(String::new());
                }
                cursor += gap;
            }
        }
        None
    }

    fn word_bounds_at(&mut self, pos: TranscriptPos) -> Option<(usize, usize)> {
        let line_text = self.rendered_transcript_line(pos.line)?;
        let mut cells: Vec<(usize, usize, char)> = Vec::new();
        let mut col = 0usize;
        for ch in line_text.chars() {
            let w = UnicodeWidthChar::width(ch).unwrap_or(0);
            let end = col + w.saturating_sub(1);
            cells.push((col, end, ch));
            col += w;
        }
        let target_idx = cells
            .iter()
            .position(|&(s, e, _)| pos.col >= s && pos.col <= e)?;
        let is_word = |c: char| c.is_alphanumeric() || matches!(c, '_' | '-' | '.' | '/');
        let target_is_word = is_word(cells[target_idx].2);
        if cells[target_idx].2.is_whitespace() {
            return None;
        }
        let mut left = target_idx;
        while left > 0 && is_word(cells[left - 1].2) == target_is_word && !cells[left - 1].2.is_whitespace() {
            left -= 1;
        }
        let mut right = target_idx;
        while right + 1 < cells.len()
            && is_word(cells[right + 1].2) == target_is_word
            && !cells[right + 1].2.is_whitespace()
        {
            right += 1;
        }
        Some((cells[left].0, cells[right].1))
    }

    /// Extract the selected text from the rendered transcript across all selected lines.
    pub fn extract_selection_text(&mut self) -> Option<String> {
        let sel = self.selection?;
        let (start, end) = sel.ordered();
        let mut out_lines = Vec::with_capacity(end.line - start.line + 1);

        for line_idx in start.line..=end.line {
            let text = self.rendered_transcript_line(line_idx).unwrap_or_default();
            // On continuation lines of a multi-line selection, skip the shared 2-column left
            // rail/border gutter (`"  "`, `"▎ "`, `"┃ "`) so copied text stays clean.
            let col_start = if line_idx == start.line {
                start.col
            } else {
                TEXT_RAIL_OFFSET
            };
            let col_end = if line_idx == end.line {
                end.col
            } else {
                usize::MAX
            };
            let sliced = if col_start > col_end {
                String::new()
            } else {
                slice_by_display_cols(&text, col_start, col_end)
            };
            out_lines.push(sliced.trim_end().to_string());
        }

        let joined = out_lines.join("\n");
        if joined.is_empty() {
            None
        } else {
            Some(joined)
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
                    self.selection = None;
                    self.last_modal_total_lines = 0;
                    self.active_modal = Some(ActiveModal::Help { scroll: 0 });
                    self.dirty = true;
                    return AppAction::None;
                }
                "/model" => {
                    if self.is_busy() {
                        self.set_toast("Cancel active turn first (Esc) before /model");
                        return AppAction::None;
                    }
                    let arg = raw.strip_prefix("/model").unwrap_or("").trim().to_string();
                    self.composer.clear();
                    if arg.is_empty() {
                        self.open_models_modal(Vec::new(), false, true);
                        return AppAction::RefreshModels;
                    }
                    if arg == self.model {
                        self.set_toast(format!("Already using {arg}"));
                        return AppAction::None;
                    }
                    self.status = AgentUiStatus::SwitchingModel(arg.clone());
                    self.dirty = true;
                    return AppAction::SwitchModel {
                        model: ModelInfo {
                            id: arg,
                            max_model_len: None,
                            supports_vision: None,
                        },
                        lookup_metadata: true,
                    };
                }
                "/compact" => {
                    if self.is_busy() {
                        self.set_toast("Cancel active turn first (Esc) before /compact");
                        return AppAction::None;
                    }
                    self.composer.clear();
                    self.status = AgentUiStatus::Compacting;
                    self.idle_title_marker = IdleTitleMarker::None;
                    self.pending_turn_outcome = PendingTurnOutcome::Completed;
                    self.dirty = true;
                    return AppAction::Compact;
                }
                "/skills" => {
                    self.composer.clear();
                    self.selection = None;
                    self.last_modal_total_lines = 0;
                    self.active_modal = Some(ActiveModal::Skills {
                        selected: 0,
                        scroll: 0,
                        follow_selected: !self.skills.is_empty(),
                    });
                    self.dirty = true;
                    return AppAction::None;
                }
                "/sessions" | "/resume" => {
                    if self.is_busy() {
                        self.set_toast("Cancel active turn first (Esc) before /sessions");
                        return AppAction::None;
                    }
                    if !self.session_persistence_enabled {
                        self.composer.clear();
                        self.set_toast("Session persistence is disabled (--no-save)");
                        return AppAction::None;
                    }
                    self.composer.clear();
                    return AppAction::OpenSessionsModal;
                }
                "/continue" => {
                    if self.is_busy() {
                        self.set_toast("Agent is busy — press Esc or Ctrl+C to cancel first");
                        return AppAction::None;
                    }
                    self.composer.clear();
                    self.follow_bottom = true;
                    self.dirty = true;
                    return AppAction::ContinueTurn;
                }
                "/title" => {
                    let rest = raw["/title".len()..].trim().to_string();
                    self.composer.clear();
                    if rest.is_empty() {
                        let msg = match &self.current_session_title {
                            Some(t) => format!("Session title: {t}"),
                            None => "Session has no title yet. Use /title <new title> to set one."
                                .to_string(),
                        };
                        self.push_notice(NoticeKind::Info, msg);
                        self.dirty = true;
                        return AppAction::None;
                    }
                    self.dirty = true;
                    return AppAction::SetSessionTitle(rest);
                }
                "/clear" => {
                    if self.is_busy() {
                        self.set_toast("Cancel active turn first (Esc) before /clear");
                        return AppAction::None;
                    }
                    self.composer.clear();
                    self.blocks.clear();
                    self.selection = None;
                    self.telemetry = None;
                    self.step_tps_updated_this_turn = false;
                    self.idle_title_marker = IdleTitleMarker::None;
                    self.current_session_title = None;
                    self.scroll_offset = 0;
                    self.follow_bottom = true;
                    self.viewport_anchor = None;
                    self.visible_start_line = 0;
                    self.visible_rows.clear();
                    self.set_toast(if self.session_persistence_enabled {
                        "Conversation cleared (started new session)"
                    } else {
                        "Conversation cleared"
                    });
                    return AppAction::ClearHistory;
                }
                "/copy" => {
                    self.composer.clear();
                    return self.copy_latest_action();
                }
                other => {
                    let skill_id = other.trim_start_matches('/');
                    if let Some(skill) = self.skills.get(skill_id).cloned() {
                        if self.is_busy() {
                            self.set_toast("Agent is busy — press Esc or Ctrl+C to cancel first");
                            return AppAction::None;
                        }
                        let cmd_owned = other.to_string();
                        let full = self.composer.take();
                        let display_text = full.trim().to_string();
                        let rest = display_text
                            .strip_prefix(&cmd_owned)
                            .unwrap_or("")
                            .trim()
                            .to_string();
                        self.blocks.push(TranscriptBlock::User {
                            text: display_text.clone(),
                            version: 1,
                            cache: BlockRenderCache::default(),
                        });
                        self.blocks.push(TranscriptBlock::SkillLoaded {
                            id: skill.id.clone(),
                            name: skill.name.clone(),
                            version: 1,
                            cache: BlockRenderCache::default(),
                        });
                        self.follow_bottom = true;
                        self.dirty = true;
                        let injected = format_skill_content(&skill);
                        let llm_prompt = if rest.is_empty() {
                            format!("{injected}\n\nPlease apply this skill.")
                        } else {
                            format!("{injected}\n\n{rest}")
                        };
                        self.last_prompt_submission = Some(PromptSubmission {
                            display_text,
                            llm_prompt: llm_prompt.clone(),
                            preloaded_skill: Some((skill.id.clone(), skill.name.clone())),
                        });
                        return AppAction::SubmitPrompt(llm_prompt);
                    }
                    self.set_toast(format!("Unknown command: {cmd} (try /help or /skills)"));
                    return AppAction::None;
                }
            }
        }

        if let Some(rest) = raw.strip_prefix('!') {
            if self.is_busy() {
                self.set_toast("Agent is busy — press Esc or Ctrl+C to cancel first");
                return AppAction::None;
            }
            let cmd = rest.trim().to_string();
            if cmd.is_empty() {
                self.set_toast("Enter a sandbox command after !");
                return AppAction::None;
            }
            self.composer.clear();
            self.reset_slash_popup();
            self.status = AgentUiStatus::RunningBash(cmd.clone());
            self.idle_title_marker = IdleTitleMarker::None;
            self.follow_bottom = true;
            self.dirty = true;
            return AppAction::RunShellCommand(cmd);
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
        self.last_prompt_submission = Some(PromptSubmission::plain(trimmed.clone()));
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
                if !matches!(self.status, AgentUiStatus::Compacting) {
                    self.status = AgentUiStatus::Thinking;
                }
                self.idle_title_marker = IdleTitleMarker::None;
                self.pending_turn_outcome = PendingTurnOutcome::Completed;
                self.step_tps_updated_this_turn = false;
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
                            footer: None,
                            version: 1,
                            cache: BlockRenderCache::default(),
                        });
                    }
                }
            }
            AgentEvent::ToolCallPreparing { tool_name } => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::PreparingTool(tool_name);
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
                    expanded: false,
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
                        expanded: false,
                        version: 1,
                        cache: BlockRenderCache::default(),
                    });
                }
            }
            AgentEvent::QuestionAnswered { answers, dismissed } => {
                self.active_question = None;
                self.status = AgentUiStatus::Thinking;
                self.blocks.push(TranscriptBlock::QuestionSummary {
                    answers,
                    dismissed,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::SkillLoaded { id, name } => {
                self.finalize_active_streaming_blocks();
                if matches!(self.status, AgentUiStatus::PreparingTool(_)) {
                    self.status = AgentUiStatus::Thinking;
                }
                self.blocks.push(TranscriptBlock::SkillLoaded {
                    id,
                    name,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::StatusUpdated(update) => {
                self.finalize_active_streaming_blocks();
                self.blocks.push(TranscriptBlock::StatusUpdate {
                    status: update.status,
                    message: update.message,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::WebFetchStarted { url, .. } => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::FetchingWeb(url);
            }
            AgentEvent::ToolActivity {
                tool_name,
                summary,
                diff_preview,
                is_error,
                ..
            } => {
                self.finalize_active_streaming_blocks();
                if matches!(
                    self.status,
                    AgentUiStatus::FetchingWeb(_) | AgentUiStatus::PreparingTool(_)
                ) {
                    self.status = AgentUiStatus::Thinking;
                }
                self.blocks.push(TranscriptBlock::ToolActivity {
                    tool_name,
                    summary,
                    diff_preview,
                    is_error,
                    diff_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::ExploreStarted { call_id, mission } => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::Exploring(mission.clone());
                self.blocks.push(TranscriptBlock::ExploreCard {
                    call_id,
                    mission,
                    live_status: Some("starting…".into()),
                    steps: None,
                    duration: None,
                    context_tokens: None,
                    max_context_tokens: self.max_context_tokens,
                    tokens_per_sec: None,
                    is_error: false,
                    preview: String::new(),
                    display_mode: CardDisplayMode::Preview,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::ExploreProgress { call_id, status } => {
                if let Some(TranscriptBlock::ExploreCard {
                    live_status,
                    version,
                    ..
                }) = self.blocks.iter_mut().rev().find(
                    |b| matches!(b, TranscriptBlock::ExploreCard { call_id: id, .. } if id == &call_id),
                ) {
                    *live_status = Some(status);
                    *version += 1;
                }
            }
            AgentEvent::ExploreUsage {
                call_id,
                context_tokens,
                tokens_per_sec,
            } => {
                if let Some(TranscriptBlock::ExploreCard {
                    context_tokens: ctx,
                    tokens_per_sec: tps,
                    version,
                    ..
                }) = self.blocks.iter_mut().rev().find(
                    |b| matches!(b, TranscriptBlock::ExploreCard { call_id: id, .. } if id == &call_id),
                ) {
                    if context_tokens.is_none() {
                        *ctx = None;
                        *tps = None;
                    } else {
                        *ctx = context_tokens;
                        if let Some(v) = tokens_per_sec {
                            *tps = Some(v);
                        }
                    }
                    *version += 1;
                }
            }
            AgentEvent::ExploreFinished {
                call_id,
                steps,
                duration,
                context_tokens,
                tokens_per_sec,
                is_error,
                preview,
            } => {
                self.status = AgentUiStatus::Thinking;
                if let Some(TranscriptBlock::ExploreCard {
                    live_status,
                    steps: st,
                    duration: dur,
                    context_tokens: ctx,
                    tokens_per_sec: tps,
                    is_error: err,
                    preview: prev,
                    version,
                    ..
                }) = self.blocks.iter_mut().rev().find(
                    |b| matches!(b, TranscriptBlock::ExploreCard { call_id: id, .. } if id == &call_id),
                ) {
                    *live_status = None;
                    *st = Some(steps);
                    *dur = Some(duration);
                    if context_tokens.is_some() {
                        *ctx = context_tokens;
                    }
                    if let Some(v) = tokens_per_sec {
                        *tps = Some(v);
                    }
                    *err = is_error;
                    *prev = preview;
                    *version += 1;
                }
            }
            AgentEvent::CompactionStarted { .. } => {
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::Compacting;
            }
            AgentEvent::ContextCompacted {
                before_messages,
                summary_chars,
                automatic,
                message,
            } => {
                self.telemetry = None;
                self.step_tps_updated_this_turn = false;
                if automatic {
                    self.status = AgentUiStatus::Thinking;
                }
                self.blocks.push(TranscriptBlock::Compacted {
                    before_messages,
                    summary_chars,
                    automatic,
                    message,
                    collapsed: true,
                    version: 1,
                    cache: BlockRenderCache::default(),
                });
            }
            AgentEvent::LoopGuardWarning(msg) => {
                self.finalize_active_streaming_blocks();
                if matches!(self.status, AgentUiStatus::Compacting) {
                    self.status = AgentUiStatus::Thinking;
                }
                self.push_notice(NoticeKind::Warning, msg);
            }
            AgentEvent::StepUsage {
                prompt_tokens,
                completion_tokens,
                tokens_per_sec,
            } => {
                if tokens_per_sec.is_some() {
                    self.step_tps_updated_this_turn = true;
                }
                let carried_tps = tokens_per_sec
                    .or_else(|| self.telemetry.as_ref().and_then(|t| t.tokens_per_sec));
                let prev_elapsed = self
                    .telemetry
                    .as_ref()
                    .map(|t| t.elapsed)
                    .unwrap_or(Duration::ZERO);
                self.telemetry = Some(TurnTelemetry {
                    prompt_tokens,
                    completion_tokens,
                    elapsed: prev_elapsed,
                    tokens_per_sec: carried_tps,
                });
            }
            AgentEvent::TurnUsage {
                prompt_tokens,
                completion_tokens,
                elapsed,
                tokens_per_sec,
            } => {
                let tps = tokens_per_sec
                    .map(|v| format!(" · {v:.1} tok/s"))
                    .unwrap_or_default();
                let meta = format!("{} · {:.1}s{tps}", self.model, elapsed.as_secs_f64());
                if let Some(TranscriptBlock::AssistantMarkdown {
                    footer, version, ..
                }) = self
                    .blocks
                    .iter_mut()
                    .rev()
                    .find(|b| matches!(b, TranscriptBlock::AssistantMarkdown { .. }))
                {
                    *footer = Some(meta);
                    *version += 1;
                }
                let bar_tps = if self.step_tps_updated_this_turn {
                    self.telemetry
                        .as_ref()
                        .and_then(|t| t.tokens_per_sec)
                        .or(tokens_per_sec)
                } else {
                    tokens_per_sec
                        .or_else(|| self.telemetry.as_ref().and_then(|t| t.tokens_per_sec))
                };
                self.telemetry = Some(TurnTelemetry {
                    prompt_tokens,
                    completion_tokens,
                    elapsed,
                    tokens_per_sec: bar_tps,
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
                self.active_question = None;
                self.pending_turn_outcome = PendingTurnOutcome::Cancelled;
                self.finalize_active_streaming_blocks();
                self.push_notice(NoticeKind::Warning, "Turn cancelled by user.");
            }
            AgentEvent::TurnError(err) => {
                self.active_question = None;
                self.pending_turn_outcome = PendingTurnOutcome::Error;
                self.finalize_active_streaming_blocks();
                self.push_notice(NoticeKind::Error, err);
            }
            AgentEvent::TurnFinished => {
                self.active_question = None;
                self.finalize_active_streaming_blocks();
                self.status = AgentUiStatus::Idle;
                self.idle_title_marker = match self.pending_turn_outcome {
                    PendingTurnOutcome::Completed => IdleTitleMarker::Done,
                    PendingTurnOutcome::Cancelled => IdleTitleMarker::None,
                    PendingTurnOutcome::Error => IdleTitleMarker::Error,
                };
                self.pending_turn_outcome = PendingTurnOutcome::Completed;
            }
            AgentEvent::ShellCommandFinished => {
                self.status = AgentUiStatus::Idle;
            }
            AgentEvent::SessionRestored(loaded) => {
                let id = loaded.id.clone();
                self.restore_session(&loaded);
                self.set_toast(format!("Resumed session {id}"));
            }
            AgentEvent::SessionChanged {
                session_id,
                persisted,
            } => {
                self.current_session_id = session_id;
                self.session_persisted = persisted;
            }
            AgentEvent::ModelSwitched {
                model,
                max_context_tokens,
                vision_enabled,
                stripped_images,
                initial,
            } => {
                let prev_vision = self.vision_enabled;
                self.model = model.clone();
                self.max_context_tokens = max_context_tokens;
                self.vision_enabled = vision_enabled;
                if matches!(self.status, AgentUiStatus::SwitchingModel(_)) {
                    self.status = AgentUiStatus::Idle;
                }
                if !initial {
                    let mut details = Vec::new();
                    if let Some(ctx) = max_context_tokens {
                        details.push(format!("{}k ctx", ctx / 1000));
                    }
                    if vision_enabled != prev_vision {
                        details.push(if vision_enabled {
                            "vision enabled".to_string()
                        } else {
                            "vision disabled".to_string()
                        });
                    }
                    let suffix = if details.is_empty() {
                        String::new()
                    } else {
                        format!(" ({})", details.join(" · "))
                    };
                    self.push_notice(NoticeKind::Info, format!("Switched model to {model}{suffix}."));
                    if stripped_images > 0 {
                        let plural = if stripped_images == 1 { "" } else { "s" };
                        self.push_notice(
                            NoticeKind::Warning,
                            format!(
                                "Stripped {stripped_images} image{plural} from conversation history after switching to a non-vision model."
                            ),
                        );
                    }
                    self.set_toast(format!("Model: {model}"));
                }
            }
            AgentEvent::TitleChanged { title, manual } => {
                self.current_session_title = Some(title.clone());
                if manual {
                    self.set_toast(format!("Title: {title}"));
                }
            }
            AgentEvent::SessionWarning(msg) => {
                self.finalize_active_streaming_blocks();
                self.push_notice(NoticeKind::Warning, msg);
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

fn format_explore_telemetry(
    context_tokens: Option<u64>,
    max_context_tokens: Option<u64>,
    tokens_per_sec: Option<f64>,
) -> String {
    let mut parts = Vec::new();
    if let Some(tok) = context_tokens.filter(|&t| t > 0) {
        let pct = max_context_tokens
            .filter(|&m| m > 0)
            .map(|m| {
                let p = ((tok as f64 / m as f64) * 100.0).round() as u64;
                format!(" ({p}%)")
            })
            .unwrap_or_default();
        parts.push(format!(
            "{} tok{pct}",
            crate::tui::render::format_compact_tokens(tok)
        ));
    }
    if let Some(tps) = tokens_per_sec {
        parts.push(format!("{tps:.1} tok/s"));
    }
    parts.join(" · ")
}

fn workspace_title_label(workspace_display: &str) -> String {
    let trimmed = workspace_display.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let raw = Path::new(trimmed)
        .file_name()
        .and_then(|s| s.to_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(trimmed);
    let sanitized: String = raw.chars().filter(|c| !c.is_control()).collect();
    let max_cols = 40usize;
    if UnicodeWidthStr::width(sanitized.as_str()) <= max_cols {
        return sanitized;
    }
    let mut out = String::new();
    let mut cols = 0usize;
    for ch in sanitized.chars() {
        let w = UnicodeWidthChar::width(ch).unwrap_or(0);
        if cols + w + 1 > max_cols {
            break;
        }
        out.push(ch);
        cols += w;
    }
    out.push('…');
    out
}

fn slice_by_display_cols(line: &str, col_start: usize, col_end_inclusive: usize) -> String {
    if col_start > col_end_inclusive {
        return String::new();
    }
    let mut out = String::new();
    let mut col = 0usize;
    for ch in line.chars() {
        let w = UnicodeWidthChar::width(ch).unwrap_or(0);
        let char_end = col + w.saturating_sub(1);
        if w > 0 && char_end >= col_start && col <= col_end_inclusive {
            out.push(ch);
        } else if w == 0 && !out.is_empty() && col <= col_end_inclusive {
            // Preserve zero-width combining characters attached to already-included characters.
            out.push(ch);
        }
        col += w;
        if col > col_end_inclusive {
            break;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::question::QuestionOption;

    #[test]
    fn broker_snapshot_maps_states_modals_questions_and_lazy_session_persistence() {
        let spec = ResumeCommandSpec::default();
        let mut state = AppState::new(
            "qwen3".into(),
            "http://127.0.0.1:8000/v1".into(),
            false,
            "/tmp/repo".into(),
            false,
        );
        state.current_session_id = Some("20261226-120000-abcdef".into());
        state.session_persisted = false;

        // Fresh unpersisted Idle session -> Idle, no session restore info yet.
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Idle);
        assert_eq!(s.message, None);
        assert_eq!(s.session, None);
        assert_eq!(s.relaunch_argv, vec!["agent", "--model", "qwen3"]);

        // Mandatory startup model picker -> Blocked("Select a model").
        state.open_models_modal(Vec::new(), true, false);
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Blocked);
        assert_eq!(s.message.as_deref(), Some("Select a model"));

        // Optional mid-session `/model` modal -> stays Idle.
        state.open_models_modal(Vec::new(), false, false);
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Idle);
        assert_eq!(s.message, None);
        state.active_modal = None;

        // Turn starts and lazy session persists -> Working + resume_argv.
        state.apply_agent_event(AgentEvent::TurnStarted);
        state.apply_agent_event(AgentEvent::SessionChanged {
            session_id: Some("20261226-120000-abcdef".into()),
            persisted: true,
        });
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Working);
        assert_eq!(s.message, None);
        let sess = s.session.expect("persisted session should be reported");
        assert_eq!(sess.session_id, "20261226-120000-abcdef");
        assert_eq!(
            sess.resume_argv,
            vec!["agent", "--model", "qwen3", "--resume", "20261226-120000-abcdef"]
        );

        // Interactive question -> Blocked with header + prompt (concise even when Markdown context is present).
        state.open_question(
            "q1".into(),
            vec![QuestionItem {
                header: "Transport".into(),
                context: Some("Found `HERDR_SOCKET_PATH` in env.\n- Direct Unix socket\n- Subprocess CLI".into()),
                question: "Use Unix domain socket?".into(),
                placeholder: None,
                multiple: false,
                options: vec![QuestionOption {
                    label: "Yes".into(),
                    description: "Direct IPC".into(),
                }],
            }],
        );
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Blocked);
        assert_eq!(
            s.message.as_deref(),
            Some("Transport: Use Unix domain socket?")
        );

        // Return to Idle & switch model -> resume_argv updates to new model.
        state.active_question = None;
        state.apply_agent_event(AgentEvent::TurnFinished);
        state.apply_agent_event(AgentEvent::ModelSwitched {
            model: "qwen3-vl".into(),
            max_context_tokens: Some(131_072),
            vision_enabled: true,
            stripped_images: 0,
            initial: false,
        });
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Idle);
        assert_eq!(
            s.session.unwrap().resume_argv,
            vec![
                "agent",
                "--model",
                "qwen3-vl",
                "--resume",
                "20261226-120000-abcdef"
            ]
        );

        // `/clear` resets to unpersisted session -> session becomes None.
        state.apply_agent_event(AgentEvent::SessionChanged {
            session_id: Some("20261226-130000-999999".into()),
            persisted: false,
        });
        let s = state.broker_snapshot(&spec);
        assert_eq!(s.state, BrokerAgentState::Idle);
        assert_eq!(s.session, None);
        assert_eq!(s.relaunch_argv, vec!["agent", "--model", "qwen3-vl"]);
    }
}
