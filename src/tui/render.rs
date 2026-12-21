use ratatui::Frame;
use ratatui::layout::{Alignment, Constraint, Direction, Layout, Rect};
use ratatui::style::{Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use unicode_width::UnicodeWidthStr;

use crate::markdown::{pad_surface_line, wrap_plain_text};
use crate::theme;
use crate::tui::app::{AgentUiStatus, AppState, QuestionPromptState};

pub const MIN_TERMINAL_WIDTH: u16 = 40;
pub const MIN_TERMINAL_HEIGHT: u16 = 10;

pub fn draw(frame: &mut Frame<'_>, state: &mut AppState) {
    let area = frame.area();
    // Paint calm obsidian canvas background across the entire frame.
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_CANVAS)),
        area,
    );

    if area.width < MIN_TERMINAL_WIDTH || area.height < MIN_TERMINAL_HEIGHT {
        draw_min_size_guard(frame, area);
        return;
    }

    let bottom_panel_height = if let Some(q) = &state.active_question {
        let content_w = area.width.saturating_sub(7).max(16) as usize;
        let needed = estimate_question_panel_height(q, content_w);
        // Never starve the transcript viewport; cap panel to at most 65% of terminal height.
        let max_h = ((area.height as usize * 65) / 100).max(7);
        needed.min(max_h) as u16
    } else {
        let composer_input_lines = state.composer.line_count().clamp(1, 6) as u16;
        composer_input_lines + 3
    };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(1),                   // Subtle top breathing room
            Constraint::Min(3),                      // Transcript viewport
            Constraint::Length(1),                   // Gap above composer/question panel
            Constraint::Length(bottom_panel_height), // Borderless composer or Question panel
            Constraint::Length(1),                   // Bottom status strip
        ])
        .split(area);

    draw_transcript(frame, chunks[1], state);
    if let Some(q) = &state.active_question {
        draw_question_panel(frame, chunks[3], q);
    } else {
        draw_composer(frame, chunks[3], state);
    }
    draw_status_bar(frame, chunks[4], state);
}

fn draw_min_size_guard(frame: &mut Frame<'_>, area: Rect) {
    let msg = Paragraph::new(vec![
        Line::from(Span::styled(
            "Terminal too small",
            Style::default()
                .fg(theme::ACCENT_YELLOW)
                .add_modifier(Modifier::BOLD),
        )),
        Line::from(Span::styled(
            format!(
                "Need at least {MIN_TERMINAL_WIDTH}x{MIN_TERMINAL_HEIGHT} (current: {}x{})",
                area.width, area.height
            ),
            Style::default().fg(theme::FG_MUTED),
        )),
    ])
    .alignment(Alignment::Center)
    .style(Style::default().bg(theme::BG_CANVAS))
    .block(
        Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(theme::FG_DIM)),
    );
    frame.render_widget(msg, area);
}

fn draw_transcript(frame: &mut Frame<'_>, area: Rect, state: &mut AppState) {
    // Generous 2-column horizontal margin for calm editorial reading.
    let side_margin = 2u16;
    let text_area = Rect {
        x: area.x + side_margin,
        y: area.y,
        width: area.width.saturating_sub(side_margin * 2 + 1).max(10),
        height: area.height,
    };
    let content_width = text_area.width;
    let viewport_height = text_area.height as usize;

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
        if idx + 1 < block_ranges.len() {
            let sep_pos = block_end;
            if sep_pos >= start && sep_pos < end {
                visible.push(Line::default());
            }
        }
    }

    state.transcript_rect = text_area;
    let paragraph = Paragraph::new(visible).style(Style::default().bg(theme::BG_CANVAS));
    frame.render_widget(paragraph, text_area);

    // Apply visual highlight overlay for any active mouse text selection.
    if let Some(sel) = state.selection
        && sel.is_non_empty()
    {
        let (sel_start, sel_end) = sel.ordered();
        let buf = frame.buffer_mut();
        let sel_style = Style::default()
            .bg(theme::BG_SELECTION)
            .fg(theme::FG_BRIGHT);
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
            .thumb_style(Style::default().fg(theme::FG_DIM))
            .track_style(Style::default().fg(theme::BG_SURFACE))
            .begin_symbol(None)
            .end_symbol(None);
        frame.render_stateful_widget(scrollbar, area, &mut sb_state);
    }

    if !state.follow_bottom && max_scroll > 0 && area.height >= 2 {
        let pill = " ↓ Ctrl+End to jump to bottom ";
        let pill_w = pill.len() as u16;
        if text_area.width > pill_w + 2 {
            let pill_area = Rect {
                x: text_area.x + text_area.width - pill_w,
                y: text_area.y + text_area.height - 1,
                width: pill_w,
                height: 1,
            };
            frame.render_widget(
                Paragraph::new(Span::styled(
                    pill,
                    Style::default()
                        .fg(theme::BG_CANVAS)
                        .bg(theme::ACCENT_YELLOW)
                        .add_modifier(Modifier::BOLD),
                )),
                pill_area,
            );
        }
    }
}

/// Borderless elevated charcoal composer with a crisp colored vertical left bar
/// and subtle model/status caption underneath.
fn draw_composer(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    let side_margin = 2u16;
    let panel = Rect {
        x: area.x + side_margin,
        y: area.y,
        width: area.width.saturating_sub(side_margin * 2).max(10),
        height: area.height,
    };

    let accent = if state.is_busy() {
        theme::ACCENT_YELLOW
    } else {
        theme::ACCENT_BLUE
    };

    // Paint subtle elevated panel surface.
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_SURFACE)),
        panel,
    );

    // Draw clean vertical accent bar along the left edge of the composer panel.
    let buf = frame.buffer_mut();
    for y in panel.y..panel.y + panel.height {
        buf[(panel.x, y)]
            .set_symbol("┃")
            .set_style(Style::default().fg(accent).bg(theme::BG_SURFACE));
    }

    let inner_x = panel.x + 2;
    let inner_w = panel.width.saturating_sub(3);
    if inner_w == 0 || panel.height < 2 {
        return;
    }

    let input_h = panel.height.saturating_sub(2).max(1);
    let input_area = Rect {
        x: inner_x,
        y: panel.y + 1,
        width: inner_w,
        height: input_h,
    };

    let (cursor_line, cursor_col) = state.composer.cursor_line_col();
    let visible_rows = input_area.height as usize;
    let vertical_scroll = cursor_line.saturating_sub(visible_rows.saturating_sub(1)) as u16;

    let (display_text, text_style) = if state.composer.is_empty() && !state.is_busy() {
        (
            "Ask anything about your workspace…".to_string(),
            Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
        )
    } else {
        (
            state.composer.text().to_string(),
            Style::default().fg(theme::FG_BRIGHT).bg(theme::BG_SURFACE),
        )
    };

    frame.render_widget(
        Paragraph::new(display_text)
            .style(text_style)
            .scroll((vertical_scroll, 0)),
        input_area,
    );

    // Subtle bottom metadata line inside the composer surface (matches OpenCode footer row).
    let footer_y = panel.y + panel.height - 1;
    let footer_area = Rect {
        x: inner_x,
        y: footer_y,
        width: inner_w,
        height: 1,
    };
    let footer_spans = match &state.status {
        AgentUiStatus::Idle => {
            let mut spans = vec![
                Span::styled(
                    "agent",
                    Style::default()
                        .fg(theme::ACCENT_BLUE)
                        .bg(theme::BG_SURFACE),
                ),
                Span::styled(
                    " · ",
                    Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
                ),
                Span::styled(
                    state.model.clone(),
                    Style::default().fg(theme::FG_MUTED).bg(theme::BG_SURFACE),
                ),
                Span::styled(
                    if state.allow_network {
                        " · net"
                    } else {
                        " · offline"
                    },
                    Style::default()
                        .fg(if state.allow_network {
                            theme::ACCENT_YELLOW
                        } else {
                            theme::FG_DIM
                        })
                        .bg(theme::BG_SURFACE),
                ),
            ];
            if state.vision_enabled {
                spans.push(Span::styled(
                    " · vision",
                    Style::default()
                        .fg(theme::ACCENT_CODE)
                        .bg(theme::BG_SURFACE),
                ));
            }
            spans
        }
        AgentUiStatus::Thinking => vec![
            Span::styled(
                "Thinking…",
                Style::default()
                    .fg(theme::ACCENT_YELLOW)
                    .bg(theme::BG_SURFACE),
            ),
            Span::styled(
                " · Esc to cancel",
                Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
            ),
        ],
        AgentUiStatus::Streaming => vec![
            Span::styled(
                "Streaming…",
                Style::default()
                    .fg(theme::ACCENT_BLUE)
                    .bg(theme::BG_SURFACE),
            ),
            Span::styled(
                " · Esc to cancel",
                Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
            ),
        ],
        AgentUiStatus::RunningBash(cmd) => {
            let short = truncate_display(cmd, 36);
            vec![
                Span::styled(
                    format!("Running bash: {short}"),
                    Style::default()
                        .fg(theme::ACCENT_YELLOW)
                        .bg(theme::BG_SURFACE),
                ),
                Span::styled(
                    " · Esc to cancel",
                    Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
                ),
            ]
        }
        AgentUiStatus::Exploring(mission) => {
            let short = truncate_display(mission, 36);
            vec![
                Span::styled(
                    format!("Exploring: {short}"),
                    Style::default()
                        .fg(theme::ACCENT_BLUE)
                        .bg(theme::BG_SURFACE),
                ),
                Span::styled(
                    " · Esc to cancel",
                    Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
                ),
            ]
        }
        AgentUiStatus::Compacting => vec![
            Span::styled(
                "Compacting context…",
                Style::default()
                    .fg(theme::ACCENT_YELLOW)
                    .bg(theme::BG_SURFACE),
            ),
            Span::styled(
                " · Esc to cancel",
                Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
            ),
        ],
        AgentUiStatus::AwaitingQuestion => vec![
            Span::styled(
                "Awaiting answer…",
                Style::default()
                    .fg(theme::ACCENT_HEADING)
                    .bg(theme::BG_SURFACE),
            ),
            Span::styled(
                " · Esc dismiss · Ctrl+C cancel",
                Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
            ),
        ],
    };
    frame.render_widget(Paragraph::new(Line::from(footer_spans)), footer_area);

    if !state.is_busy() {
        let cx = input_area.x + (cursor_col as u16).min(input_area.width.saturating_sub(1));
        let cy = input_area.y + (cursor_line as u16).saturating_sub(vertical_scroll);
        if cy < input_area.y + input_area.height {
            frame.set_cursor_position((cx, cy));
        }
    }
}

fn estimate_question_panel_height(q: &QuestionPromptState, content_w: usize) -> usize {
    let item = q.current_item();
    let q_lines = wrap_plain_text(
        &item.question,
        content_w,
        "",
        Style::default(),
        Style::default(),
    )
    .len()
    .max(1);
    // Header/tabs (1) + blank (1) + question + blank (1) + 2 rows per option + custom row (1) + blank (1) + footer (1) + pad (1)
    1 + 1 + q_lines + 1 + (item.options.len() * 2) + 1 + 1 + 1 + 1
}

/// Elevated borderless question panel matching the minimalist dark aesthetic.
fn draw_question_panel(frame: &mut Frame<'_>, area: Rect, q: &QuestionPromptState) {
    let side_margin = 2u16;
    let panel = Rect {
        x: area.x + side_margin,
        y: area.y,
        width: area.width.saturating_sub(side_margin * 2).max(10),
        height: area.height,
    };

    let bg = theme::BG_SURFACE;
    let highlight_bg = ratatui::style::Color::Rgb(34, 38, 52);

    frame.render_widget(Block::default().style(Style::default().bg(bg)), panel);
    let buf = frame.buffer_mut();
    for y in panel.y..panel.y + panel.height {
        buf[(panel.x, y)]
            .set_symbol("┃")
            .set_style(Style::default().fg(theme::ACCENT_HEADING).bg(bg));
    }

    let inner_x = panel.x + 2;
    let inner_w = panel.width.saturating_sub(3);
    if inner_w < 8 || panel.height < 4 {
        return;
    }

    let item = q.current_item();
    let mut lines: Vec<Line<'static>> = Vec::new();
    let width = inner_w as usize;

    // 1. Header / batch tabs row
    let mut tab_spans: Vec<Span<'static>> = Vec::new();
    if q.questions.len() > 1 {
        tab_spans.push(Span::styled(
            format!("[{}/{}] ", q.current + 1, q.questions.len()),
            Style::default()
                .fg(theme::ACCENT_HEADING)
                .bg(bg)
                .add_modifier(Modifier::BOLD),
        ));
    }
    for (idx, qi) in q.questions.iter().enumerate() {
        if idx > 0 {
            tab_spans.push(Span::styled("  ·  ", Style::default().fg(theme::FG_DIM).bg(bg)));
        }
        let check = if q.answered[idx] { "✓ " } else { "" };
        let style = if idx == q.current {
            Style::default()
                .fg(theme::ACCENT_HEADING)
                .bg(bg)
                .add_modifier(Modifier::BOLD)
        } else if q.answered[idx] {
            Style::default().fg(theme::ACCENT_GREEN).bg(bg)
        } else {
            Style::default().fg(theme::FG_MUTED).bg(bg)
        };
        tab_spans.push(Span::styled(format!("{check}{}", qi.header), style));
    }
    if item.multiple {
        tab_spans.push(Span::styled(
            "  (multi-select)",
            Style::default().fg(theme::FG_DIM).bg(bg),
        ));
    }
    lines.push(pad_surface_line(tab_spans, width, bg));
    lines.push(pad_surface_line(vec![], width, bg));

    // 2. Question prompt text
    lines.extend(wrap_plain_text(
        &item.question,
        width,
        "",
        Style::default().bg(bg),
        Style::default()
            .fg(theme::FG_BRIGHT)
            .bg(bg)
            .add_modifier(Modifier::BOLD),
    ));
    lines.push(pad_surface_line(vec![], width, bg));

    // 3. Preset options + descriptions
    let cursor = q.cursors[q.current];
    let selected = &q.selected[q.current];

    for (idx, opt) in item.options.iter().enumerate() {
        let is_cur = idx == cursor;
        let is_sel = selected.contains(&idx);
        let row_bg = if is_cur { highlight_bg } else { bg };
        let pointer = if is_cur { "▸ " } else { "  " };
        let marker = if item.multiple {
            if is_sel { "[x] " } else { "[ ] " }
        } else if is_sel {
            "● "
        } else {
            ""
        };
        let num = format!("{}. ", idx + 1);
        let label_style = if is_cur {
            Style::default()
                .fg(theme::FG_BRIGHT)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else if is_sel {
            Style::default()
                .fg(theme::ACCENT_CODE)
                .bg(row_bg)
                .add_modifier(Modifier::BOLD)
        } else {
            Style::default().fg(theme::FG_PRIMARY).bg(row_bg)
        };
        lines.push(pad_surface_line(
            vec![
                Span::styled(
                    pointer.to_string(),
                    Style::default().fg(theme::ACCENT_HEADING).bg(row_bg),
                ),
                Span::styled(num, Style::default().fg(theme::FG_DIM).bg(row_bg)),
                Span::styled(
                    marker.to_string(),
                    Style::default()
                        .fg(if is_sel {
                            theme::ACCENT_CODE
                        } else {
                            theme::FG_DIM
                        })
                        .bg(row_bg),
                ),
                Span::styled(opt.label.clone(), label_style),
            ],
            width,
            row_bg,
        ));
        if !opt.description.trim().is_empty() {
            lines.extend(wrap_plain_text(
                &opt.description,
                width,
                "     ",
                Style::default().bg(row_bg),
                Style::default().fg(theme::FG_MUTED).bg(row_bg),
            ));
        }
    }

    // 4. Built-in "Type your own answer" row
    let custom_idx = q.custom_row_index();
    let is_custom_cur = cursor == custom_idx;
    let custom_bg = if is_custom_cur || q.typing_custom {
        highlight_bg
    } else {
        bg
    };
    let custom_line_idx = lines.len();
    let custom_prefix = format!(
        "{}{}. ",
        if is_custom_cur || q.typing_custom {
            "▸ "
        } else {
            "  "
        },
        custom_idx + 1
    );
    let custom_val = &q.custom_text[q.current];
    let mut custom_spans = vec![Span::styled(
        custom_prefix.clone(),
        Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg),
    )];
    let mut cursor_col_opt: Option<usize> = None;
    if q.typing_custom {
        custom_spans.push(Span::styled(
            "Custom: ",
            Style::default()
                .fg(theme::ACCENT_BLUE)
                .bg(custom_bg)
                .add_modifier(Modifier::BOLD),
        ));
        custom_spans.push(Span::styled(
            custom_val.clone(),
            Style::default().fg(theme::FG_BRIGHT).bg(custom_bg),
        ));
        cursor_col_opt = Some(
            UnicodeWidthStr::width(custom_prefix.as_str())
                + "Custom: ".len()
                + UnicodeWidthStr::width(custom_val.as_str()),
        );
    } else if !custom_val.trim().is_empty() {
        custom_spans.push(Span::styled(
            format!("Type your own answer: {custom_val}"),
            Style::default().fg(theme::ACCENT_CODE).bg(custom_bg),
        ));
    } else {
        custom_spans.push(Span::styled(
            "Type your own answer",
            Style::default()
                .fg(if is_custom_cur {
                    theme::FG_BRIGHT
                } else {
                    theme::FG_MUTED
                })
                .bg(custom_bg)
                .add_modifier(Modifier::ITALIC),
        ));
    }
    lines.push(pad_surface_line(custom_spans, width, custom_bg));

    let body_h = panel.height.saturating_sub(2) as usize;
    let body_area = Rect {
        x: inner_x,
        y: panel.y + 1,
        width: inner_w,
        height: body_h as u16,
    };

    // Keep the currently focused row visible if the question panel had to cap height.
    let scroll_y = if lines.len() > body_h {
        let target_row = if is_custom_cur || q.typing_custom {
            custom_line_idx
        } else {
            (4 + cursor * 2).min(lines.len().saturating_sub(1))
        };
        target_row.saturating_sub(body_h.saturating_sub(2)) as u16
    } else {
        0
    };

    frame.render_widget(
        Paragraph::new(lines)
            .style(Style::default().bg(bg))
            .scroll((scroll_y, 0)),
        body_area,
    );

    if let Some(col) = cursor_col_opt {
        let cy_rel = custom_line_idx.saturating_sub(scroll_y as usize);
        if cy_rel < body_h {
            let cx = body_area.x + (col as u16).min(body_area.width.saturating_sub(1));
            let cy = body_area.y + cy_rel as u16;
            frame.set_cursor_position((cx, cy));
        }
    }

    // 5. Keybind hint footer inside panel
    let hint = if q.typing_custom {
        "Enter submit custom answer · Esc back to choices"
    } else if item.multiple {
        "↑↓ navigate · Space toggle · Enter confirm · 1-9 jump · Tab switch · Esc dismiss"
    } else if q.questions.len() > 1 {
        "↑↓ navigate · Enter select · 1-9 select · Tab switch · Esc dismiss"
    } else {
        "↑↓ navigate · Enter select · 1-9 select · Esc dismiss"
    };
    let footer_area = Rect {
        x: inner_x,
        y: panel.y + panel.height - 1,
        width: inner_w,
        height: 1,
    };
    frame.render_widget(
        Paragraph::new(Span::styled(hint, Style::default().fg(theme::FG_DIM).bg(bg))),
        footer_area,
    );
}

fn draw_status_bar(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_STATUS)),
        area,
    );

    let left_text = shorten_home_path(&state.workspace_display);
    let mut right_spans: Vec<Span<'static>> = Vec::new();

    if let Some((toast, _)) = &state.toast {
        right_spans.push(Span::styled(
            toast.clone(),
            Style::default()
                .fg(theme::ACCENT_YELLOW)
                .bg(theme::BG_STATUS),
        ));
        right_spans.push(Span::styled(
            "  ·  ",
            Style::default().fg(theme::FG_DIM).bg(theme::BG_STATUS),
        ));
    } else if let Some(tel) = &state.telemetry {
        let total = tel.prompt_tokens + tel.completion_tokens;
        let ctx_pct = state
            .max_context_tokens
            .filter(|&m| m > 0)
            .map(|max_ctx| {
                let pct = ((tel.prompt_tokens as f64 / max_ctx as f64) * 100.0).round() as u64;
                format!(" ({pct}%)")
            })
            .unwrap_or_default();
        let tps = tel
            .tokens_per_sec
            .map(|v| format!(" · {v:.1} tok/s"))
            .unwrap_or_default();
        right_spans.push(Span::styled(
            format!("{} tok{ctx_pct}{tps}", format_compact_tokens(total)),
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_STATUS),
        ));
        right_spans.push(Span::styled(
            "  ·  ",
            Style::default().fg(theme::FG_DIM).bg(theme::BG_STATUS),
        ));
    }

    right_spans.push(Span::styled(
        "/help",
        Style::default()
            .fg(theme::FG_PRIMARY)
            .bg(theme::BG_STATUS)
            .add_modifier(Modifier::BOLD),
    ));
    right_spans.push(Span::styled(
        " commands",
        Style::default().fg(theme::FG_MUTED).bg(theme::BG_STATUS),
    ));

    let inner = Rect {
        x: area.x + 2,
        y: area.y,
        width: area.width.saturating_sub(4),
        height: 1,
    };

    let right_line = Line::from(right_spans);
    let right_w = right_line.width() as u16;
    let left_w = inner.width.saturating_sub(right_w + 2);

    if left_w > 4 {
        frame.render_widget(
            Paragraph::new(Span::styled(
                truncate_display(&left_text, left_w as usize),
                Style::default().fg(theme::FG_MUTED).bg(theme::BG_STATUS),
            )),
            Rect {
                x: inner.x,
                y: inner.y,
                width: left_w,
                height: 1,
            },
        );
    }

    if right_w <= inner.width {
        frame.render_widget(
            Paragraph::new(right_line).alignment(Alignment::Right),
            Rect {
                x: inner.x + inner.width.saturating_sub(right_w),
                y: inner.y,
                width: right_w,
                height: 1,
            },
        );
    }
}

fn shorten_home_path(path: &str) -> String {
    if let Ok(home) = std::env::var("HOME")
        && !home.is_empty()
        && let Some(rest) = path.strip_prefix(&home)
    {
        return format!("~{rest}");
    }
    path.to_string()
}

fn format_compact_tokens(n: u64) -> String {
    if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn truncate_display(s: &str, max_cols: usize) -> String {
    if UnicodeWidthStr::width(s) <= max_cols {
        return s.to_string();
    }
    let mut out = String::new();
    let mut w = 0usize;
    let limit = max_cols.saturating_sub(1);
    for ch in s.chars() {
        let cw = unicode_width::UnicodeWidthChar::width(ch).unwrap_or(0);
        if w + cw > limit {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push('…');
    out
}
