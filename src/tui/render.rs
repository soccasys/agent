use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};

use crate::tui::app::{AgentUiStatus, AppState};

pub const MIN_TERMINAL_WIDTH: u16 = 40;
pub const MIN_TERMINAL_HEIGHT: u16 = 10;

pub fn draw(frame: &mut Frame<'_>, state: &mut AppState) {
    let area = frame.area();
    if area.width < MIN_TERMINAL_WIDTH || area.height < MIN_TERMINAL_HEIGHT {
        draw_min_size_guard(frame, area);
        return;
    }

    let composer_lines = state.composer.line_count().clamp(1, 6) as u16;
    let composer_height = composer_lines + 2; // top + bottom border

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(3),
            Constraint::Length(composer_height),
            Constraint::Length(1),
        ])
        .split(area);

    draw_transcript(frame, chunks[0], state);
    draw_composer(frame, chunks[1], state);
    draw_status_bar(frame, chunks[2], state);
}

fn draw_min_size_guard(frame: &mut Frame<'_>, area: Rect) {
    let msg = Paragraph::new(vec![
        Line::from(Span::styled(
            "Terminal too small",
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(format!(
            "Need at least {MIN_TERMINAL_WIDTH}x{MIN_TERMINAL_HEIGHT} (current: {}x{})",
            area.width, area.height
        )),
    ])
    .alignment(Alignment::Center)
    .block(Block::default().borders(Borders::ALL));
    frame.render_widget(msg, area);
}

fn draw_transcript(frame: &mut Frame<'_>, area: Rect, state: &mut AppState) {
    let content_width = area.width.saturating_sub(2).max(10); // leave room for padding + scrollbar
    let viewport_height = area.height as usize;

    // Gather total visual line count and slice only visible rows O(H).
    let num_blocks = state.blocks.len();
    let mut total_lines = 0usize;
    let mut block_ranges: Vec<(usize, usize)> = Vec::with_capacity(num_blocks);
    for (idx, block) in state.blocks.iter_mut().enumerate() {
        let len = block.render_lines(content_width).len();
        block_ranges.push((total_lines, len));
        total_lines += len;
        if idx + 1 < num_blocks {
            total_lines += 1; // blank separator between blocks
        }
    }

    state.last_total_lines = total_lines;
    state.last_viewport_height = viewport_height.max(1);
    state.last_content_width = content_width;

    let max_scroll = total_lines.saturating_sub(viewport_height);
    if state.follow_bottom || state.scroll_offset > max_scroll {
        state.scroll_offset = max_scroll;
    }

    let start = state.scroll_offset;
    let end = (start + viewport_height).min(total_lines);
    let mut visible: Vec<Line<'static>> = Vec::with_capacity(end.saturating_sub(start));

    for (idx, (block_start, block_len)) in block_ranges.iter().enumerate() {
        let block_end = block_start + block_len;
        if block_end > start && *block_start < end {
            let lines = state.blocks[idx].render_lines(content_width);
            let local_start = start.saturating_sub(*block_start);
            let local_end = (end - *block_start).min(*block_len);
            visible.extend_from_slice(&lines[local_start..local_end]);
        }
        // Separator line between blocks
        if idx + 1 < block_ranges.len() {
            let sep_pos = block_end;
            if sep_pos >= start && sep_pos < end {
                visible.push(Line::default());
            }
        }
    }

    let text_area = Rect {
        x: area.x,
        y: area.y,
        width: area.width.saturating_sub(1),
        height: area.height,
    };
    state.transcript_rect = text_area;
    let paragraph = Paragraph::new(visible);
    frame.render_widget(paragraph, text_area);

    // Apply visual highlight overlay for any active mouse text selection.
    if let Some(sel) = state.selection
        && sel.is_non_empty()
    {
        let (sel_start, sel_end) = sel.ordered();
        let buf = frame.buffer_mut();
        let sel_style = Style::default()
            .bg(Color::Rgb(58, 95, 160))
            .fg(Color::White);
        for row_idx in 0..text_area.height as usize {
            let global_line = start + row_idx;
            if global_line < sel_start.line || global_line > sel_end.line {
                continue;
            }
            let c_start = if global_line == sel_start.line {
                sel_start.col
            } else {
                0
            };
            let c_end = if global_line == sel_end.line {
                sel_end.col.min(text_area.width.saturating_sub(1) as usize)
            } else {
                text_area.width.saturating_sub(1) as usize
            };
            let y = text_area.y + row_idx as u16;
            for c in c_start..=c_end {
                let x = text_area.x + c as u16;
                if x < text_area.x + text_area.width {
                    buf[(x, y)].set_style(sel_style);
                }
            }
        }
    }

    if total_lines > viewport_height {
        let mut sb_state = ScrollbarState::new(max_scroll.max(1)).position(state.scroll_offset);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None);
        frame.render_stateful_widget(scrollbar, area, &mut sb_state);
    }

    // Subtle indicator when scrolled up during active output.
    if !state.follow_bottom && max_scroll > 0 && area.height >= 2 {
        let pill = " ↓ Scroll paused (Ctrl+End for bottom) ";
        let pill_w = pill.len() as u16;
        if area.width > pill_w + 2 {
            let pill_area = Rect {
                x: area.x + area.width - pill_w - 2,
                y: area.y + area.height - 1,
                width: pill_w,
                height: 1,
            };
            frame.render_widget(
                Paragraph::new(Span::styled(
                    pill,
                    Style::default()
                        .fg(Color::Black)
                        .bg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                )),
                pill_area,
            );
        }
    }
}

fn draw_composer(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let (title, border_color) = if state.is_busy() {
        (" Busy — press Esc or Ctrl+C to cancel ", Color::Yellow)
    } else {
        (
            " Prompt (Enter: send · Alt+Enter: newline · /help) ",
            Color::Cyan,
        )
    };

    let block = Block::default()
        .borders(Borders::ALL)
        .border_style(Style::default().fg(border_color))
        .title(Span::styled(
            title,
            Style::default()
                .fg(border_color)
                .add_modifier(Modifier::BOLD),
        ));

    let inner = block.inner(area);
    let (cursor_line, cursor_col) = state.composer.cursor_line_col();
    let visible_rows = inner.height.max(1) as usize;
    let vertical_scroll = cursor_line.saturating_sub(visible_rows.saturating_sub(1)) as u16;

    let display_text = if state.composer.is_empty() && !state.is_busy() {
        Line::from(Span::styled(
            "Ask anything about your workspace…",
            Style::default().fg(Color::DarkGray),
        ))
        .to_string()
    } else {
        state.composer.text().to_string()
    };

    let style = if state.composer.is_empty() && !state.is_busy() {
        Style::default().fg(Color::DarkGray)
    } else {
        Style::default().fg(Color::White)
    };

    let paragraph = Paragraph::new(display_text)
        .style(style)
        .block(block)
        .scroll((vertical_scroll, 0));
    frame.render_widget(paragraph, area);

    if !state.is_busy() && inner.width > 0 && inner.height > 0 {
        let cx = inner.x + (cursor_col as u16).min(inner.width.saturating_sub(1));
        let cy = inner.y + (cursor_line as u16).saturating_sub(vertical_scroll);
        if cy < inner.y + inner.height {
            frame.set_cursor_position((cx, cy));
        }
    }
}

fn draw_status_bar(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let (badge_text, badge_bg) = match &state.status {
        AgentUiStatus::Idle => (" IDLE ", Color::DarkGray),
        AgentUiStatus::Thinking => (" THINKING ", Color::Blue),
        AgentUiStatus::Streaming => (" STREAMING ", Color::Cyan),
        AgentUiStatus::RunningBash(_) => (" BASH ", Color::Magenta),
    };

    let (net_text, net_fg) = if state.allow_network {
        (" NET ", Color::Yellow)
    } else {
        (" OFFLINE ", Color::Green)
    };

    let mut spans = vec![
        Span::styled(
            badge_text,
            Style::default()
                .fg(Color::Black)
                .bg(badge_bg)
                .add_modifier(Modifier::BOLD),
        ),
        Span::raw(" "),
        Span::styled(
            state.model.clone(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(" │ ", Style::default().fg(Color::DarkGray)),
        Span::styled(
            net_text,
            Style::default().fg(net_fg).add_modifier(Modifier::BOLD),
        ),
    ];

    if let Some(tel) = &state.telemetry {
        let tps = tel
            .tokens_per_sec
            .map(|v| format!(" {v:.1} tok/s"))
            .unwrap_or_default();
        spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        spans.push(Span::styled(
            format!(
                "in:{} out:{}{} ({:.1}s)",
                tel.prompt_tokens,
                tel.completion_tokens,
                tps,
                tel.elapsed.as_secs_f64()
            ),
            Style::default().fg(Color::Gray),
        ));
    }

    if let Some((toast, _)) = &state.toast {
        spans.push(Span::styled(" │ ", Style::default().fg(Color::DarkGray)));
        spans.push(Span::styled(
            toast.clone(),
            Style::default()
                .fg(Color::Yellow)
                .add_modifier(Modifier::BOLD),
        ));
    }

    let bar = Paragraph::new(Line::from(spans)).style(Style::default().bg(Color::Rgb(24, 26, 31)));
    frame.render_widget(bar, area);
}
