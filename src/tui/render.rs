use ratatui::Frame;
use ratatui::layout::{Alignment, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Borders, Clear, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use unicode_width::UnicodeWidthStr;

use crate::llm::ModelInfo;
use crate::markdown::{pad_surface_line, render_markdown_on_surface, wrap_plain_text};
use crate::session::{SessionSummary, format_bytes_compact, format_utc_compact};
use crate::theme;
use crate::tui::app::{
    ActiveModal, AgentUiStatus, AppState, EXACT_MEASURE_BLOCK_THRESHOLD, QuestionPromptState,
    SlashSuggestion, TranscriptAnchor, VisibleRowTarget, filtered_model_indices,
    wrap_editable_text,
};
use crate::tui::layout::{
    self, CARD_PAD_Y, FrameLayout, PageGrid, TEXT_RAIL_OFFSET,
};

pub use crate::tui::layout::{MIN_TERMINAL_HEIGHT, MIN_TERMINAL_WIDTH};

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

    let grid = PageGrid::compute(area);
    let content_w = grid.text_rail_rect(0, 1).width as usize;
    let question_panel_height = state.active_question.as_ref().map(|q| {
        let needed = estimate_question_panel_height(q, content_w);
        // Never starve the transcript viewport; cap panel to at most 65% of terminal height.
        let max_h = ((area.height as usize * 65) / 100).max(7);
        needed.min(max_h) as u16
    });

    let layout = if state.read_only_follow.is_some() {
        FrameLayout::compute_read_only(area)
    } else {
        let composer_visual_lines = if state.composer.is_empty() {
            1
        } else {
            state.composer.visual_line_count(content_w)
        };
        FrameLayout::compute(area, composer_visual_lines, question_panel_height)
    };
    let show_underlying_cursor = state.active_modal.is_none() && state.read_only_follow.is_none();

    draw_transcript(frame, layout.grid, layout.transcript_band, state);
    if let (Some(q), Some(panel)) = (&mut state.active_question, layout.question_panel) {
        draw_question_panel(frame, layout.grid, panel, q, show_underlying_cursor);
    } else if let (Some(card), Some(caption)) = (layout.composer_card, layout.composer_caption) {
        draw_composer(
            frame,
            layout.grid,
            card,
            caption,
            state,
            show_underlying_cursor,
        );
    }
    draw_status_bar(frame, layout.grid, layout.status_bar, state);

    if state.active_modal.is_some() {
        draw_modal(frame, area, state);
    } else if state.active_question.is_none()
        && let Some(card) = layout.composer_card
    {
        let suggestions = state.slash_suggestions();
        if !suggestions.is_empty() {
            draw_slash_popup(
                frame,
                area,
                layout.grid,
                card,
                &suggestions,
                state.slash_popup.selected,
            );
        }
    }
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

fn draw_transcript(frame: &mut Frame<'_>, grid: PageGrid, band: Rect, state: &mut AppState) {
    // Transcript uses the exact same horizontal content column as composer, cards, and status bar.
    let text_area = grid.content_rect(band.y, band.height);
    let content_width = text_area.width;
    let viewport_height = text_area.height as usize;

    if state.blocks.is_empty() {
        state.last_total_lines = 0;
        state.last_viewport_height = viewport_height.max(1);
        state.last_content_width = content_width;
        state.scroll_offset = 0;
        state.viewport_anchor = None;
        state.visible_start_line = 0;
        state.visible_rows.clear();
        state.transcript_rect = text_area;
        draw_empty_state(frame, text_area, state);
        return;
    }

    state.render_epoch = state.render_epoch.wrapping_add(1);
    let epoch = state.render_epoch;
    let num_blocks = state.blocks.len();
    let earlier_bytes = state.follow_earlier_bytes();
    let banner_lines = state.banner_line_count();

    state.last_viewport_height = viewport_height.max(1);
    state.last_content_width = content_width;

    // Resolve the top viewport anchor in O(viewport_height), measuring only blocks near the
    // visible window rather than wrapping the entire transcript on every resize or fold toggle.
    let anchor = if state.follow_bottom {
        state.compute_bottom_anchor(content_width, viewport_height)
    } else {
        let mut candidate = match state.viewport_anchor {
            Some(TranscriptAnchor::Banner(r)) => {
                if banner_lines > 0 {
                    TranscriptAnchor::Banner(r.min(banner_lines - 1))
                } else {
                    TranscriptAnchor::Block {
                        block_idx: 0,
                        row_in_block: 0,
                    }
                }
            }
            Some(TranscriptAnchor::Block {
                block_idx,
                row_in_block,
            }) => {
                let idx = block_idx.min(num_blocks - 1);
                let len = state.blocks[idx].render_lines_measured(content_width).len();
                state.blocks[idx].touch_cache(epoch);
                let gap = if idx + 1 < num_blocks {
                    layout::block_gap_lines(&state.blocks[idx], &state.blocks[idx + 1])
                } else {
                    0
                };
                let span = (len + gap).max(1);
                TranscriptAnchor::Block {
                    block_idx: idx,
                    row_in_block: row_in_block.min(span - 1),
                }
            }
            None => state.compute_bottom_anchor(content_width, viewport_height),
        };
        if !state.has_more_than_viewport_after(candidate, viewport_height, content_width) {
            candidate = state.compute_bottom_anchor(content_width, viewport_height);
        }
        candidate
    };

    // Materialize and syntax-highlight ONLY the blocks overlapping the visible viewport.
    let mut visible: Vec<Line<'static>> = Vec::with_capacity(viewport_height);
    let mut visible_rows: Vec<VisibleRowTarget> = Vec::with_capacity(viewport_height);

    let (mut cur_idx, mut cur_row) = match anchor {
        TranscriptAnchor::Banner(start_row) => {
            for r in start_row..banner_lines {
                if visible.len() >= viewport_height {
                    break;
                }
                if r == 0 {
                    let banner_text = format!(
                        "  ↑ {} earlier history — scroll up, press g/Home, or click to load more",
                        format_bytes_compact(earlier_bytes)
                    );
                    visible.push(Line::from(Span::styled(
                        truncate_display(&banner_text, content_width as usize),
                        Style::default()
                            .fg(theme::ACCENT_BLUE)
                            .bg(theme::BG_SURFACE)
                            .add_modifier(Modifier::ITALIC),
                    )));
                    visible_rows.push(VisibleRowTarget::LoadEarlierBanner);
                } else {
                    visible.push(Line::default());
                    visible_rows.push(VisibleRowTarget::Gap);
                }
            }
            (0usize, 0usize)
        }
        TranscriptAnchor::Block {
            block_idx,
            row_in_block,
        } => (block_idx, row_in_block),
    };

    while visible.len() < viewport_height && cur_idx < num_blocks {
        state.blocks[cur_idx].touch_cache(epoch);
        let block_len = {
            let lines = state.blocks[cur_idx].render_lines(content_width);
            let block_len = lines.len();
            if cur_row < block_len {
                let take = (viewport_height - visible.len()).min(block_len - cur_row);
                visible.extend_from_slice(&lines[cur_row..cur_row + take]);
                for local_row in cur_row..cur_row + take {
                    visible_rows.push(VisibleRowTarget::Block {
                        block_idx: cur_idx,
                        local_row,
                    });
                }
            }
            block_len
        };

        if visible.len() < viewport_height && cur_idx + 1 < num_blocks {
            let gap = layout::block_gap_lines(&state.blocks[cur_idx], &state.blocks[cur_idx + 1]);
            let gap_start = cur_row.saturating_sub(block_len);
            for _ in gap_start..gap {
                if visible.len() >= viewport_height {
                    break;
                }
                visible.push(Line::default());
                visible_rows.push(VisibleRowTarget::Gap);
            }
        }
        cur_idx += 1;
        cur_row = 0;
    }

    // For small/medium transcripts (<= 256 blocks), measure off-screen blocks layout-only (skipping
    // `syntect`) so `last_total_lines` stays 100% exact. For larger histories, sum cached heights
    // and O(1) estimates in a tight integer loop with zero allocations.
    let exact_measure_all = num_blocks <= EXACT_MEASURE_BLOCK_THRESHOLD;
    let mut total_lines = banner_lines;
    let mut anchor_global_line = match anchor {
        TranscriptAnchor::Banner(r) => r,
        TranscriptAnchor::Block { .. } => banner_lines,
    };

    for idx in 0..num_blocks {
        let block_start = total_lines;
        let len = if exact_measure_all {
            state.blocks[idx].render_lines_measured(content_width).len()
        } else {
            state.blocks[idx].height_or_estimate(content_width)
        };
        let gap = if idx + 1 < num_blocks {
            layout::block_gap_lines(&state.blocks[idx], &state.blocks[idx + 1])
        } else {
            0
        };
        if let TranscriptAnchor::Block {
            block_idx,
            row_in_block,
        } = anchor
            && idx == block_idx
        {
            anchor_global_line = block_start + row_in_block.min((len + gap).saturating_sub(1));
        }
        total_lines += len + gap;
    }

    let max_scroll = total_lines.saturating_sub(viewport_height);
    state.last_total_lines = total_lines;
    state.scroll_offset = if state.follow_bottom {
        max_scroll
    } else {
        anchor_global_line.min(max_scroll)
    };
    state.viewport_anchor = Some(anchor);
    state.visible_start_line = state.scroll_offset;
    state.visible_rows = visible_rows;

    // Keep materialized `Vec<Line<'static>>` cache memory strictly bounded across deep scrollback.
    state.evict_render_caches_if_needed();

    let start = state.scroll_offset;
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
            // Match `extract_selection_text`: continuation lines start at the shared text rail.
            let c_start = if global_line == sel_start.line {
                sel_start.col
            } else {
                TEXT_RAIL_OFFSET
            };
            let c_end = if global_line == sel_end.line {
                sel_end.col.min(text_area.width.saturating_sub(1) as usize)
            } else {
                text_area.width.saturating_sub(1) as usize
            };
            if c_start > c_end {
                continue;
            }
            let y = text_area.y + row_idx as u16;
            for c in c_start..=c_end {
                let x = text_area.x + c as u16;
                if x < text_area.x + text_area.width {
                    buf[(x, y)].set_style(sel_style);
                }
            }
        }
    }

    // Tuck vertical scrollbar into the right outer gutter so cards align with the composer.
    if total_lines > viewport_height {
        let mut sb_state = ScrollbarState::new(max_scroll.max(1)).position(state.scroll_offset);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .thumb_style(Style::default().fg(theme::FG_DIM))
            .track_style(Style::default().fg(theme::BG_SURFACE))
            .begin_symbol(None)
            .end_symbol(None);
        frame.render_stateful_widget(
            scrollbar,
            grid.scrollbar_rect(band.y, band.height),
            &mut sb_state,
        );
    }

    if !state.follow_bottom && max_scroll > 0 && band.height >= 2 {
        let pill = if state.read_only_follow.is_some() {
            " ↓ G / End to jump to bottom "
        } else {
            " ↓ Ctrl+End to jump to bottom "
        };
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

/// Calm, optically-centered empty-state card rendered when the transcript has no messages yet
/// (at startup and after `/clear`). Displays only non-redundant session facts (endpoint, context
/// window, loaded skills) and disappears automatically as soon as the user submits a prompt.
fn draw_empty_state(frame: &mut Frame<'_>, area: Rect, state: &AppState) {
    if area.width < 12 || area.height < 2 {
        return;
    }

    if let Some(follow) = &state.read_only_follow {
        let status_label = if follow.active {
            "Following active session — waiting for records…"
        } else {
            "Following idle session — no transcript records yet."
        };
        let msg = Paragraph::new(Line::from(Span::styled(
            format!("  {status_label}"),
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_CANVAS),
        )));
        frame.render_widget(msg, area);
        return;
    }

    let bg = theme::BG_SURFACE;
    let label_style = Style::default().fg(theme::FG_DIM).bg(bg);
    let value_style = Style::default().fg(theme::FG_PRIMARY).bg(bg);
    let muted_style = Style::default().fg(theme::FG_MUTED).bg(bg);

    // Build non-redundant key-value metadata rows (model, sandbox mode, workspace, and /help
    // already live permanently in the composer caption and bottom status bar).
    let endpoint = state.base_url.trim_end_matches('/').to_string();
    let mut meta_rows: Vec<(&'static str, Vec<Span<'static>>)> = vec![(
        "endpoint  ",
        vec![Span::styled(endpoint, value_style)],
    )];
    if let Some(max_ctx) = state.max_context_tokens.filter(|&m| m > 0) {
        meta_rows.push((
            "context   ",
            vec![Span::styled(
                format!("{} tokens", format_compact_tokens(max_ctx)),
                muted_style,
            )],
        ));
    }
    if !state.skills.is_empty() {
        let n = state.skills.len();
        meta_rows.push((
            "skills    ",
            vec![
                Span::styled(
                    format!("{n} loaded"),
                    Style::default().fg(theme::ACCENT_CODE).bg(bg),
                ),
                Span::styled(" · /skills", label_style),
            ],
        ));
    }

    // Measure intrinsic card width (clamped to a calm editorial max and available viewport width).
    let left_gutter = 3usize; // "┃  "
    let right_pad = 3usize;
    let max_content_w = meta_rows
        .iter()
        .map(|(label, val_spans)| {
            UnicodeWidthStr::width(*label)
                + val_spans
                    .iter()
                    .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
                    .sum::<usize>()
        })
        .max()
        .unwrap_or(10)
        .max(UnicodeWidthStr::width("agent"));

    let max_card_w = area.width.min(72);
    let min_card_w = area.width.min(36);
    let card_w = ((max_content_w + left_gutter + right_pad) as u16).clamp(min_card_w, max_card_w);
    let inner_w = (card_w as usize).saturating_sub(left_gutter + right_pad);

    // Compact fallback when terminal height is very cramped (e.g. MIN_TERMINAL_HEIGHT = 10 -> 3 rows).
    let full_card_h = (1 + 1 + 1 + meta_rows.len() + 1) as u16; // pad-top + title + gap + rows + pad-bot
    let use_compact = area.height < full_card_h;
    let card_h = if use_compact {
        (1 + meta_rows.len()).min(area.height as usize) as u16
    } else {
        full_card_h
    };

    // Horizontally centered; vertically placed at ~40% optical center so it floats calmly above
    // the composer rather than sitting heavy near the bottom chrome.
    let card_x = area.x + area.width.saturating_sub(card_w) / 2;
    let free_y = area.height.saturating_sub(card_h);
    let card_y = area.y + (free_y * 2) / 5;
    let card = Rect {
        x: card_x,
        y: card_y,
        width: card_w,
        height: card_h,
    };

    frame.render_widget(Block::default().style(Style::default().bg(bg)), card);
    let buf = frame.buffer_mut();
    for y in card.y..card.y + card.height {
        buf[(card.x, y)]
            .set_symbol("┃")
            .set_style(Style::default().fg(theme::ACCENT_BLUE).bg(bg));
    }

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(card_h as usize);
    let title_line = Line::from(vec![Span::styled(
        "agent",
        Style::default()
            .fg(theme::ACCENT_BLUE)
            .bg(bg)
            .add_modifier(Modifier::BOLD),
    )]);
    lines.push(title_line);
    if !use_compact {
        lines.push(Line::default());
    }

    for (label, val_spans) in meta_rows {
        let label_w = UnicodeWidthStr::width(label);
        let max_val_w = inner_w.saturating_sub(label_w);
        let val_w: usize = val_spans
            .iter()
            .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
            .sum();
        let mut row = vec![Span::styled(label, label_style)];
        if val_w <= max_val_w {
            row.extend(val_spans);
        } else {
            let joined: String = val_spans.iter().map(|s| s.content.as_ref()).collect();
            row.push(Span::styled(
                truncate_display(&joined, max_val_w),
                value_style,
            ));
        }
        lines.push(Line::from(row));
    }

    let body_y = if use_compact {
        card.y
    } else {
        card.y + CARD_PAD_Y
    };
    let body_h = if use_compact {
        card.height
    } else {
        card.height.saturating_sub(CARD_PAD_Y * 2)
    };
    let body_area = Rect {
        x: card.x + left_gutter as u16,
        y: body_y,
        width: inner_w as u16,
        height: body_h,
    };

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(bg)),
        body_area,
    );
}

/// Borderless elevated charcoal composer wrapping only the input with symmetric vertical/horizontal
/// padding (`padding: 1 2`) and a left accent bar, paired with a text-rail-aligned metadata
/// caption directly underneath on the canvas.
fn draw_composer(
    frame: &mut Frame<'_>,
    grid: PageGrid,
    panel: Rect,
    caption_area: Rect,
    state: &mut AppState,
    show_cursor: bool,
) {
    let accent = if state.is_busy() {
        theme::ACCENT_YELLOW
    } else if state.is_shell_mode() {
        theme::ACCENT_CODE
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

    let input_h = panel.height.saturating_sub(CARD_PAD_Y * 2).max(1);
    let input_area = grid.text_rail_rect(panel.y + CARD_PAD_Y, input_h);

    if input_area.width > 0 && panel.height > CARD_PAD_Y * 2 {
        let input_w = input_area.width as usize;
        let visible_rows = input_area.height as usize;
        state.last_composer_width = input_w;

        if state.composer.is_empty() && !state.is_busy() {
            state.composer_scroll = 0;
            let placeholder_style = Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE);
            let placeholder = truncate_display("Ask anything about your workspace…", input_w);
            frame.render_widget(
                Paragraph::new(placeholder).style(placeholder_style),
                input_area,
            );
            if show_cursor {
                frame.set_cursor_position((input_area.x, input_area.y));
            }
        } else {
            let text_style = Style::default().fg(theme::FG_BRIGHT).bg(theme::BG_SURFACE);
            let wrapped = state.composer.wrapped_layout(input_w);
            let total_rows = wrapped.lines.len();
            let max_scroll = total_rows.saturating_sub(visible_rows);
            let mut scroll = state.composer_scroll.min(max_scroll);
            if wrapped.cursor_row < scroll {
                scroll = wrapped.cursor_row;
            } else if wrapped.cursor_row >= scroll + visible_rows {
                scroll = wrapped.cursor_row + 1 - visible_rows;
            }
            state.composer_scroll = scroll;

            let end = (scroll + visible_rows).min(total_rows);
            let visible_lines: Vec<Line<'static>> = wrapped.lines[scroll..end]
                .iter()
                .map(|l| Line::from(Span::styled(l.text.clone(), text_style)))
                .collect();

            frame.render_widget(
                Paragraph::new(visible_lines).style(text_style),
                input_area,
            );

            if show_cursor && !state.is_busy() {
                let cx = input_area.x
                    + (wrapped.cursor_col as u16).min(input_area.width.saturating_sub(1));
                let cy = input_area.y + (wrapped.cursor_row - scroll) as u16;
                if cy < input_area.y + input_area.height {
                    frame.set_cursor_position((cx, cy));
                }
            }
        }
    }

    // Model/mode/activity caption on the canvas directly below the composer, aligned to text rail.
    let bg = theme::BG_CANVAS;
    let caption_spans = match &state.status {
        AgentUiStatus::Idle if state.is_shell_mode() => {
            let net_label = if state.allow_network {
                "sandbox (net)"
            } else {
                "sandbox (offline)"
            };
            vec![
                Span::styled(
                    "! bash",
                    Style::default()
                        .fg(theme::ACCENT_CODE)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                ),
                Span::styled(" · ", Style::default().fg(theme::FG_DIM).bg(bg)),
                Span::styled(
                    net_label,
                    Style::default()
                        .fg(if state.allow_network {
                            theme::ACCENT_YELLOW
                        } else {
                            theme::FG_MUTED
                        })
                        .bg(bg),
                ),
                Span::styled(
                    " · Enter run · Backspace cancel",
                    Style::default().fg(theme::FG_DIM).bg(bg),
                ),
            ]
        }
        AgentUiStatus::Idle => {
            let mut spans = vec![
                Span::styled("agent", Style::default().fg(theme::ACCENT_BLUE).bg(bg)),
                Span::styled(" · ", Style::default().fg(theme::FG_DIM).bg(bg)),
                Span::styled(
                    state.model.clone(),
                    Style::default().fg(theme::FG_MUTED).bg(bg),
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
                        .bg(bg),
                ),
            ];
            if state.vision_enabled {
                spans.push(Span::styled(
                    " · vision",
                    Style::default().fg(theme::ACCENT_CODE).bg(bg),
                ));
            }
            spans
        }
        AgentUiStatus::Thinking => vec![
            Span::styled("Thinking…", Style::default().fg(theme::ACCENT_YELLOW).bg(bg)),
            Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
        ],
        AgentUiStatus::Streaming => vec![
            Span::styled("Streaming…", Style::default().fg(theme::ACCENT_BLUE).bg(bg)),
            Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
        ],
        AgentUiStatus::PreparingTool(tool_name) => {
            let label = match tool_name.as_deref().filter(|s| !s.is_empty()) {
                Some(name) => format!("Preparing {}…", truncate_display(name, 36)),
                None => "Streaming…".to_string(),
            };
            vec![
                Span::styled(label, Style::default().fg(theme::ACCENT_BLUE).bg(bg)),
                Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
            ]
        }
        AgentUiStatus::RunningBash(cmd) => {
            let short = truncate_display(cmd, 36);
            vec![
                Span::styled(
                    format!("Running bash: {short}"),
                    Style::default().fg(theme::ACCENT_YELLOW).bg(bg),
                ),
                Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
            ]
        }
        AgentUiStatus::FetchingWeb(url) => {
            let max_url_w = (caption_area.width as usize)
                .saturating_sub("Fetching ".len() + " · Esc to cancel".len())
                .max(16);
            let short = truncate_display(url, max_url_w);
            vec![
                Span::styled(
                    format!("Fetching {short}"),
                    Style::default().fg(theme::ACCENT_LINK).bg(bg),
                ),
                Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
            ]
        }
        AgentUiStatus::Exploring(mission) => {
            let short = truncate_display(mission, 36);
            vec![
                Span::styled(
                    format!("Exploring: {short}"),
                    Style::default().fg(theme::ACCENT_BLUE).bg(bg),
                ),
                Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
            ]
        }
        AgentUiStatus::Compacting => vec![
            Span::styled(
                "Compacting context…",
                Style::default().fg(theme::ACCENT_YELLOW).bg(bg),
            ),
            Span::styled(" · Esc to cancel", Style::default().fg(theme::FG_DIM).bg(bg)),
        ],
        AgentUiStatus::SwitchingModel(model) => {
            let short = truncate_display(model, 40);
            vec![Span::styled(
                format!("Switching model to {short}…"),
                Style::default().fg(theme::ACCENT_YELLOW).bg(bg),
            )]
        }
        AgentUiStatus::AwaitingQuestion => vec![
            Span::styled(
                "Awaiting answer…",
                Style::default().fg(theme::ACCENT_HEADING).bg(bg),
            ),
            Span::styled(
                " · Esc dismiss · Ctrl+C cancel",
                Style::default().fg(theme::FG_DIM).bg(bg),
            ),
        ],
    };
    frame.render_widget(Paragraph::new(Line::from(caption_spans)), caption_area);
}

const QUESTION_CONT_INDENT: &str = "     ";

fn custom_answer_wrap_geometry(
    custom_idx: usize,
    is_active: bool,
    typing_custom: bool,
    width: usize,
) -> (String, &'static str, usize, usize, usize, usize) {
    let custom_prefix = format!(
        "{}{}. ",
        if is_active || typing_custom {
            "▸ "
        } else {
            "  "
        },
        custom_idx + 1
    );
    let label = if typing_custom {
        "Custom: "
    } else {
        "Type your own answer: "
    };
    let first_prefix_w =
        UnicodeWidthStr::width(custom_prefix.as_str()) + UnicodeWidthStr::width(label);
    let cont_prefix_w = UnicodeWidthStr::width(QUESTION_CONT_INDENT);
    let first_w = width.saturating_sub(first_prefix_w).max(1);
    let cont_w = width.saturating_sub(cont_prefix_w).max(1);
    (
        custom_prefix,
        label,
        first_prefix_w,
        cont_prefix_w,
        first_w,
        cont_w,
    )
}

fn estimate_question_panel_height(q: &QuestionPromptState, content_w: usize) -> usize {
    let item = q.current_item();
    let context_lines = item
        .context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|ctx| render_markdown_on_surface(ctx, content_w, theme::BG_SURFACE).len() + 1)
        .unwrap_or(0);

    let q_lines = wrap_plain_text(
        &item.question,
        content_w,
        "",
        Style::default(),
        Style::default(),
    )
    .len()
    .max(1);

    let mut option_lines = 0usize;
    for opt in &item.options {
        option_lines += 1;
        if !opt.description.trim().is_empty() {
            option_lines += wrap_plain_text(
                &opt.description,
                content_w,
                QUESTION_CONT_INDENT,
                Style::default(),
                Style::default(),
            )
            .len();
        }
    }

    let custom_idx = q.custom_row_index();
    let is_custom_cur = q.cursors[q.current] == custom_idx;
    let custom_val = &q.custom_text[q.current];
    let custom_lines = if item.options.is_empty() {
        let text_w = content_w.saturating_sub(2).max(1);
        if custom_val.is_empty() {
            1
        } else {
            wrap_editable_text(custom_val, q.custom_cursor(), text_w, text_w)
                .lines
                .len()
                .max(1)
        }
    } else if q.typing_custom {
        let (_, _, _, _, first_w, cont_w) =
            custom_answer_wrap_geometry(custom_idx, is_custom_cur, true, content_w);
        wrap_editable_text(custom_val, q.custom_cursor(), first_w, cont_w)
            .lines
            .len()
            .max(1)
    } else if !custom_val.trim().is_empty() {
        let (_, _, _, _, first_w, cont_w) =
            custom_answer_wrap_geometry(custom_idx, is_custom_cur, false, content_w);
        wrap_editable_text(custom_val, 0, first_w, cont_w)
            .lines
            .len()
            .max(1)
    } else {
        1
    };

    // pad-top (1) + header/tabs (1) + blank (1) + context + question + blank (1) + options
    // + custom/free-text answer rows + blank (1) + footer (1) + pad-bottom (1)
    1 + 1 + 1 + context_lines + q_lines + 1 + option_lines + custom_lines + 1 + 1 + 1
}

/// Elevated borderless question panel matching the symmetric card box model (`padding: 1 2`).
fn draw_question_panel(
    frame: &mut Frame<'_>,
    grid: PageGrid,
    panel: Rect,
    q: &mut QuestionPromptState,
    show_cursor: bool,
) {
    let bg = theme::BG_SURFACE;
    let highlight_bg = ratatui::style::Color::Rgb(34, 38, 52);
    q.panel_rect = panel;

    frame.render_widget(Block::default().style(Style::default().bg(bg)), panel);
    let buf = frame.buffer_mut();
    for y in panel.y..panel.y + panel.height {
        buf[(panel.x, y)]
            .set_symbol("┃")
            .set_style(Style::default().fg(theme::ACCENT_HEADING).bg(bg));
    }

    let inner_rail = grid.text_rail_rect(panel.y + CARD_PAD_Y, 1);
    let inner_x = inner_rail.x;
    let inner_w = inner_rail.width;
    if inner_w < 8 || panel.height < 5 {
        return;
    }

    let item_multiple = q.current_item().multiple;
    let item_context = q
        .current_item()
        .context
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let item_question = q.current_item().question.clone();
    let item_placeholder = q
        .current_item()
        .placeholder
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(String::from);
    let item_options = q.current_item().options.clone();
    let is_open_ended = item_options.is_empty();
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
            tab_spans.push(Span::styled(
                "  ·  ",
                Style::default().fg(theme::FG_DIM).bg(bg),
            ));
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
    if !is_open_ended && item_multiple {
        tab_spans.push(Span::styled(
            "  (multi-select)",
            Style::default().fg(theme::FG_DIM).bg(bg),
        ));
    } else if is_open_ended {
        tab_spans.push(Span::styled(
            "  (free text)",
            Style::default().fg(theme::FG_DIM).bg(bg),
        ));
    }
    lines.push(pad_surface_line(tab_spans, width, bg));
    lines.push(pad_surface_line(vec![], width, bg));

    // 1b. Optional self-contained Markdown context
    if let Some(ctx) = &item_context {
        lines.extend(render_markdown_on_surface(ctx, width, bg));
        lines.push(pad_surface_line(vec![], width, bg));
    }

    // 2. Question prompt text
    lines.extend(wrap_plain_text(
        &item_question,
        width,
        "",
        Style::default().bg(bg),
        Style::default()
            .fg(theme::FG_BRIGHT)
            .bg(bg)
            .add_modifier(Modifier::BOLD),
    ));
    lines.push(pad_surface_line(vec![], width, bg));

    // 3. Preset options + descriptions (skipped for open-ended questions)
    let cursor = q.cursors[q.current];
    let selected = &q.selected[q.current];
    let mut option_ranges: Vec<(usize, usize)> = Vec::with_capacity(item_options.len());

    for (idx, opt) in item_options.iter().enumerate() {
        let opt_start = lines.len();
        let is_cur = idx == cursor;
        let is_sel = selected.contains(&idx);
        let row_bg = if is_cur { highlight_bg } else { bg };
        let pointer = if is_cur { "▸ " } else { "  " };
        let marker = if item_multiple {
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
                QUESTION_CONT_INDENT,
                Style::default().bg(row_bg),
                Style::default().fg(theme::FG_MUTED).bg(row_bg),
            ));
        }
        option_ranges.push((opt_start, lines.len()));
    }

    // 4. Open-ended free-text input OR built-in "Type your own answer" row
    let custom_idx = q.custom_row_index();
    let is_custom_cur = cursor == custom_idx;
    let custom_bg = if is_open_ended || is_custom_cur || q.typing_custom {
        highlight_bg
    } else {
        bg
    };
    let custom_line_start = lines.len();
    let custom_val = q.custom_text[q.current].clone();
    let mut cursor_pos_opt: Option<(usize, usize)> = None;

    if is_open_ended {
        let prefix_w = 2usize; // "▸ " / "  "
        let text_w = width.saturating_sub(prefix_w).max(1);
        q.last_custom_widths = (text_w, text_w);
        if custom_val.is_empty() {
            let placeholder = item_placeholder
                .as_deref()
                .unwrap_or("Type your answer…");
            lines.push(pad_surface_line(
                vec![
                    Span::styled("▸ ", Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg)),
                    Span::styled(
                        truncate_display(placeholder, text_w),
                        Style::default()
                            .fg(theme::FG_DIM)
                            .bg(custom_bg)
                            .add_modifier(Modifier::ITALIC),
                    ),
                ],
                width,
                custom_bg,
            ));
            cursor_pos_opt = Some((custom_line_start, prefix_w));
        } else {
            let wrapped = wrap_editable_text(&custom_val, q.custom_cursor(), text_w, text_w);
            let text_style = Style::default().fg(theme::FG_BRIGHT).bg(custom_bg);
            for (i, wline) in wrapped.lines.iter().enumerate() {
                let prefix = if i == 0 { "▸ " } else { "  " };
                lines.push(pad_surface_line(
                    vec![
                        Span::styled(
                            prefix,
                            Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg),
                        ),
                        Span::styled(wline.text.clone(), text_style),
                    ],
                    width,
                    custom_bg,
                ));
            }
            cursor_pos_opt = Some((
                custom_line_start + wrapped.cursor_row,
                prefix_w + wrapped.cursor_col,
            ));
        }
    } else if q.typing_custom {
        let (custom_prefix, label, first_prefix_w, cont_prefix_w, first_w, cont_w) =
            custom_answer_wrap_geometry(custom_idx, is_custom_cur, true, width);
        q.last_custom_widths = (first_w, cont_w);
        let wrapped = wrap_editable_text(&custom_val, q.custom_cursor(), first_w, cont_w);
        let text_style = Style::default().fg(theme::FG_BRIGHT).bg(custom_bg);
        for (i, wline) in wrapped.lines.iter().enumerate() {
            let row_spans = if i == 0 {
                vec![
                    Span::styled(
                        custom_prefix.clone(),
                        Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg),
                    ),
                    Span::styled(
                        label,
                        Style::default()
                            .fg(theme::ACCENT_BLUE)
                            .bg(custom_bg)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(wline.text.clone(), text_style),
                ]
            } else {
                vec![
                    Span::styled(QUESTION_CONT_INDENT, Style::default().bg(custom_bg)),
                    Span::styled(wline.text.clone(), text_style),
                ]
            };
            lines.push(pad_surface_line(row_spans, width, custom_bg));
        }
        let cursor_col = if wrapped.cursor_row == 0 {
            first_prefix_w + wrapped.cursor_col
        } else {
            cont_prefix_w + wrapped.cursor_col
        };
        cursor_pos_opt = Some((custom_line_start + wrapped.cursor_row, cursor_col));
    } else if !custom_val.trim().is_empty() {
        let (custom_prefix, label, _, _, first_w, cont_w) =
            custom_answer_wrap_geometry(custom_idx, is_custom_cur, false, width);
        let wrapped = wrap_editable_text(&custom_val, 0, first_w, cont_w);
        let val_style = Style::default().fg(theme::ACCENT_CODE).bg(custom_bg);
        for (i, wline) in wrapped.lines.iter().enumerate() {
            let row_spans = if i == 0 {
                vec![
                    Span::styled(
                        custom_prefix.clone(),
                        Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg),
                    ),
                    Span::styled(label, val_style),
                    Span::styled(wline.text.clone(), val_style),
                ]
            } else {
                vec![
                    Span::styled(QUESTION_CONT_INDENT, Style::default().bg(custom_bg)),
                    Span::styled(wline.text.clone(), val_style),
                ]
            };
            lines.push(pad_surface_line(row_spans, width, custom_bg));
        }
    } else {
        let custom_prefix = format!(
            "{}{}. ",
            if is_custom_cur { "▸ " } else { "  " },
            custom_idx + 1
        );
        lines.push(pad_surface_line(
            vec![
                Span::styled(
                    custom_prefix,
                    Style::default().fg(theme::ACCENT_HEADING).bg(custom_bg),
                ),
                Span::styled(
                    "Type your own answer",
                    Style::default()
                        .fg(if is_custom_cur {
                            theme::FG_BRIGHT
                        } else {
                            theme::FG_MUTED
                        })
                        .bg(custom_bg)
                        .add_modifier(Modifier::ITALIC),
                ),
            ],
            width,
            custom_bg,
        ));
    }
    let custom_line_end = lines.len();

    // Reserve symmetric top/bottom padding (`CARD_PAD_Y`) plus 1 footer row and 1 blank gap above footer.
    let body_h = panel.height.saturating_sub(CARD_PAD_Y * 2 + 2).max(1) as usize;
    q.last_body_height = body_h;
    q.last_total_lines = lines.len();
    let body_area = Rect {
        x: inner_x,
        y: panel.y + CARD_PAD_Y,
        width: inner_w,
        height: body_h as u16,
    };

    // Keep the active cursor row or focused option visible when the panel hits its height cap,
    // unless `manual_scroll` is active so the user can read long Markdown context uninterrupted.
    let max_scroll = lines.len().saturating_sub(body_h);
    let mut scroll = q.body_scroll.min(max_scroll);
    if lines.len() > body_h {
        if !q.manual_scroll {
            if let Some((cursor_row, _)) = cursor_pos_opt {
                if cursor_row < scroll {
                    scroll = cursor_row;
                } else if cursor_row >= scroll + body_h {
                    scroll = cursor_row + 1 - body_h;
                }
            } else {
                let (focus_start, focus_end) = if is_custom_cur {
                    (custom_line_start, custom_line_end)
                } else if let Some(&range) = option_ranges.get(cursor) {
                    range
                } else {
                    (0, 1)
                };
                if focus_start < scroll {
                    scroll = focus_start;
                } else if focus_end > scroll + body_h {
                    scroll = focus_end.saturating_sub(body_h).min(focus_start);
                }
            }
        }
        scroll = scroll.min(max_scroll);
    } else {
        scroll = 0;
        q.manual_scroll = false;
    }
    q.body_scroll = scroll;
    let scroll_y = scroll as u16;

    frame.render_widget(
        Paragraph::new(lines)
            .style(Style::default().bg(bg))
            .scroll((scroll_y, 0)),
        body_area,
    );

    if show_cursor && let Some((cursor_row, col)) = cursor_pos_opt {
        let scroll_usize = scroll_y as usize;
        if cursor_row >= scroll_usize && cursor_row < scroll_usize + body_h {
            let cy_rel = cursor_row - scroll_usize;
            let cx = body_area.x + (col as u16).min(body_area.width.saturating_sub(1));
            let cy = body_area.y + cy_rel as u16;
            frame.set_cursor_position((cx, cy));
        }
    }

    // 5. Keybind hint footer inside panel (inset above bottom padding row).
    let hint = if max_scroll > 0 {
        if is_open_ended {
            if q.questions.len() > 1 {
                "PgUp/PgDn scroll · Enter submit · Shift+Enter newline · Tab · Esc"
            } else {
                "PgUp/PgDn scroll · Enter submit · Shift+Enter newline · Esc"
            }
        } else if q.typing_custom {
            "PgUp/PgDn scroll · Enter submit · Shift+Enter newline · Esc choices"
        } else if item_multiple {
            "PgUp/PgDn scroll · ↑↓ nav · Space toggle · Enter confirm · Tab · Esc"
        } else {
            "PgUp/PgDn scroll · ↑↓ nav · Enter select · 1-9 · Tab · Esc"
        }
    } else if is_open_ended {
        if q.questions.len() > 1 {
            "Enter submit · Shift+Enter newline · Tab switch · Esc dismiss"
        } else {
            "Enter submit · Shift+Enter newline · Esc dismiss"
        }
    } else if q.typing_custom {
        "Enter submit custom · Shift+Enter newline · Esc back to choices"
    } else if item_multiple {
        "↑↓ navigate · Space toggle · Enter confirm · 1-9 jump · Tab switch · Esc dismiss"
    } else {
        "↑↓ navigate · Enter select · 1-9 select · Tab switch · Esc dismiss"
    };
    let footer_area = Rect {
        x: inner_x,
        y: panel.y + panel.height.saturating_sub(1 + CARD_PAD_Y),
        width: inner_w,
        height: 1,
    };
    frame.render_widget(
        Paragraph::new(Span::styled(
            truncate_display(hint, width),
            Style::default().fg(theme::FG_DIM).bg(bg),
        )),
        footer_area,
    );
}

fn draw_status_bar(frame: &mut Frame<'_>, grid: PageGrid, area: Rect, state: &AppState) {
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_STATUS)),
        area,
    );

    let left_text = if let Some(follow) = &state.read_only_follow {
        let badge = if follow.active { "● FOLLOW [active]" } else { "○ FOLLOW [idle]" };
        let sid = state.current_session_id.as_deref().unwrap_or("");
        let model = if state.model.is_empty() {
            String::new()
        } else {
            format!(" · {}", state.model)
        };
        format!(
            "{badge} · {sid}{model} · {}",
            shorten_home_path(&state.workspace_display)
        )
    } else {
        shorten_home_path(&state.workspace_display)
    };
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
                let pct = ((total as f64 / max_ctx as f64) * 100.0).round() as u64;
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

    if state.read_only_follow.is_some() {
        right_spans.push(Span::styled(
            "t/o",
            Style::default()
                .fg(theme::FG_PRIMARY)
                .bg(theme::BG_STATUS)
                .add_modifier(Modifier::BOLD),
        ));
        right_spans.push(Span::styled(
            " fold · ",
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_STATUS),
        ));
        right_spans.push(Span::styled(
            "q",
            Style::default()
                .fg(theme::FG_PRIMARY)
                .bg(theme::BG_STATUS)
                .add_modifier(Modifier::BOLD),
        ));
        right_spans.push(Span::styled(
            " quit",
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_STATUS),
        ));
    } else {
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
    }

    // Align status bar inner content cleanly with the shared page content column.
    let inner = grid.content_rect(area.y, 1);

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

fn dim_color(color: Color, factor_num: u16, factor_den: u16, fallback: Color) -> Color {
    match color {
        Color::Rgb(r, g, b) => Color::Rgb(
            ((r as u16 * factor_num) / factor_den) as u8,
            ((g as u16 * factor_num) / factor_den) as u8,
            ((b as u16 * factor_num) / factor_den) as u8,
        ),
        _ => fallback,
    }
}

/// Apply a subtle full-frame dimmed scrim behind floating modal dialogs so the underlying
/// transcript and composer remain gently recessed without distracting from the modal card.
fn dim_backdrop_scrim(frame: &mut Frame<'_>, area: Rect) {
    let buf = frame.buffer_mut();
    for y in area.y..area.y + area.height {
        for x in area.x..area.x + area.width {
            let cell = &mut buf[(x, y)];
            let fg = dim_color(cell.fg, 38, 100, theme::FG_DIM);
            let bg = dim_color(cell.bg, 45, 100, theme::BG_CANVAS);
            let style = cell
                .style()
                .fg(fg)
                .bg(bg)
                .remove_modifier(Modifier::BOLD | Modifier::REVERSED)
                .add_modifier(Modifier::DIM);
            cell.set_style(style);
        }
    }
}

/// Render the active floating modal dialog (`/help`, `/skills`, or `/sessions`) as a borderless
/// charcoal surface card with a left `┃` accent bar centered over the dimmed frame scrim.
fn draw_modal(frame: &mut Frame<'_>, area: Rect, state: &mut AppState) {
    dim_backdrop_scrim(frame, area);

    let bg = theme::BG_SURFACE;
    let accent = match &state.active_modal {
        Some(ActiveModal::Help { .. }) => theme::ACCENT_BLUE,
        Some(ActiveModal::Skills { .. }) => theme::ACCENT_CODE,
        Some(ActiveModal::Sessions { .. }) => theme::ACCENT_HEADING,
        Some(ActiveModal::Models { .. }) => theme::ACCENT_BLUE,
        None => return,
    };

    // Responsive width: calm editorial cap of 76 cols, shrinking cleanly down to MIN_TERMINAL_WIDTH (40).
    let modal_w = area.width.saturating_sub(4).clamp(32.min(area.width), 76);
    let left_gutter = 3usize; // "┃  "
    let right_pad = if modal_w < 52 { 2usize } else { 3usize };
    let inner_w = (modal_w as usize).saturating_sub(left_gutter + right_pad).max(8);

    // Compact vertical chrome when terminal height is tight (e.g. 40x10).
    let compact_v = area.height < 14;
    let pad_y: u16 = if compact_v { 0 } else { CARD_PAD_Y };
    let section_gap: u16 = if compact_v { 0 } else { 1 };
    // pad-top + header + gap + gap + footer + pad-bottom
    let chrome_h = (pad_y * 2 + 1 + section_gap + section_gap + 1) as usize;

    let (body_lines, selected_range) = match &state.active_modal {
        Some(ActiveModal::Help { .. }) => (build_help_modal_lines(inner_w, bg), None),
        Some(ActiveModal::Skills { selected, .. }) => {
            build_skills_modal_lines(state, *selected, inner_w, bg)
        }
        Some(ActiveModal::Sessions {
            items, selected, ..
        }) => build_sessions_modal_lines(
            items,
            state.current_session_id.as_deref(),
            *selected,
            inner_w,
            bg,
        ),
        Some(ActiveModal::Models {
            items,
            filter,
            selected,
            required,
            loading,
            error,
            ..
        }) => build_models_modal_lines(
            items,
            filter,
            if *required {
                None
            } else {
                Some(state.model.as_str())
            },
            *selected,
            *loading,
            error.as_deref(),
            inner_w,
            bg,
        ),
        None => return,
    };

    let outer_pad_y: u16 = if area.height >= 16 { 2 } else { 1 };
    let max_modal_h = area
        .height
        .saturating_sub(outer_pad_y * 2)
        .max(6)
        .min(area.height);
    let ideal_h = (chrome_h + body_lines.len().max(1)).min(u16::MAX as usize) as u16;
    let modal_h = ideal_h.min(max_modal_h).max((chrome_h + 1) as u16).min(area.height);

    let modal_x = area.x + area.width.saturating_sub(modal_w) / 2;
    let modal_y = area.y + area.height.saturating_sub(modal_h) / 2;
    let modal = Rect {
        x: modal_x,
        y: modal_y,
        width: modal_w,
        height: modal_h,
    };

    // Reset scrim cells underneath the modal, then paint solid elevated surface + left ┃ bar.
    frame.render_widget(Clear, modal);
    frame.render_widget(Block::default().style(Style::default().bg(bg)), modal);
    let buf = frame.buffer_mut();
    for y in modal.y..modal.y + modal.height {
        buf[(modal.x, y)]
            .set_symbol("┃")
            .set_style(Style::default().fg(accent).bg(bg));
    }

    let inner_x = modal.x + left_gutter as u16;
    let header_y = modal.y + pad_y;
    let footer_y = modal.y + modal.height.saturating_sub(1 + pad_y);
    let body_y = header_y + 1 + section_gap;
    let body_h = footer_y
        .saturating_sub(section_gap)
        .saturating_sub(body_y)
        .max(1) as usize;

    let total_lines = body_lines.len();
    state.last_modal_total_lines = total_lines;
    state.last_modal_viewport_height = body_h;
    let max_scroll = total_lines.saturating_sub(body_h);

    let scroll = match state.active_modal.as_mut() {
        Some(ActiveModal::Help { scroll }) => {
            *scroll = (*scroll).min(max_scroll);
            *scroll
        }
        Some(ActiveModal::Skills {
            selected,
            scroll,
            follow_selected,
        }) => {
            if !state.skills.is_empty() {
                *selected = (*selected).min(state.skills.len() - 1);
            } else {
                *selected = 0;
            }
            if *follow_selected
                && let Some((sel_start, sel_end)) = selected_range
            {
                if sel_start < *scroll {
                    *scroll = sel_start;
                } else if sel_end > *scroll + body_h {
                    *scroll = sel_end.saturating_sub(body_h).min(sel_start);
                }
            }
            *scroll = (*scroll).min(max_scroll);
            *scroll
        }
        Some(ActiveModal::Sessions {
            items,
            selected,
            scroll,
            follow_selected,
            ..
        }) => {
            if !items.is_empty() {
                *selected = (*selected).min(items.len() - 1);
            } else {
                *selected = 0;
            }
            if *follow_selected
                && let Some((sel_start, sel_end)) = selected_range
            {
                if sel_start < *scroll {
                    *scroll = sel_start;
                } else if sel_end > *scroll + body_h {
                    *scroll = sel_end.saturating_sub(body_h).min(sel_start);
                }
            }
            *scroll = (*scroll).min(max_scroll);
            *scroll
        }
        Some(ActiveModal::Models {
            items,
            filter,
            selected,
            scroll,
            follow_selected,
            ..
        }) => {
            let filtered_len = filtered_model_indices(items, filter).len();
            if filtered_len > 0 {
                *selected = (*selected).min(filtered_len - 1);
            } else {
                *selected = 0;
            }
            if *follow_selected
                && let Some((sel_start, sel_end)) = selected_range
            {
                if sel_start < *scroll {
                    *scroll = sel_start;
                } else if sel_end > *scroll + body_h {
                    *scroll = sel_end.saturating_sub(body_h).min(sel_start);
                }
            }
            *scroll = (*scroll).min(max_scroll);
            *scroll
        }
        None => 0,
    };

    // 1. Fixed Header row
    let header_spans = match &state.active_modal {
        Some(ActiveModal::Help { .. }) => {
            let mut spans = vec![Span::styled(
                "Help",
                Style::default()
                    .fg(accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            )];
            if inner_w >= 32 {
                spans.push(Span::styled(
                    "  ·  Commands & shortcuts",
                    Style::default().fg(theme::FG_DIM).bg(bg),
                ));
            }
            spans
        }
        Some(ActiveModal::Skills { .. }) => {
            let mut spans = vec![Span::styled(
                "Skills",
                Style::default()
                    .fg(accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            )];
            if !state.skills.is_empty() {
                spans.push(Span::styled(
                    format!(" ({})", state.skills.len()),
                    Style::default().fg(theme::FG_MUTED).bg(bg),
                ));
            }
            spans
        }
        Some(ActiveModal::Sessions { items, .. }) => {
            let mut spans = vec![Span::styled(
                "Sessions",
                Style::default()
                    .fg(accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            )];
            if !items.is_empty() {
                spans.push(Span::styled(
                    format!(" ({})", items.len()),
                    Style::default().fg(theme::FG_MUTED).bg(bg),
                ));
            }
            if inner_w >= 36 {
                spans.push(Span::styled(
                    "  ·  This workspace",
                    Style::default().fg(theme::FG_DIM).bg(bg),
                ));
            }
            spans
        }
        Some(ActiveModal::Models {
            items,
            filter,
            required,
            loading,
            ..
        }) => {
            let title = if *required { "Select Model" } else { "Models" };
            let mut spans = vec![Span::styled(
                title,
                Style::default()
                    .fg(accent)
                    .bg(bg)
                    .add_modifier(Modifier::BOLD),
            )];
            let matched = filtered_model_indices(items, filter).len();
            if !items.is_empty() {
                let count_label = if filter.trim().is_empty() {
                    format!(" ({})", items.len())
                } else {
                    format!(" ({matched}/{})", items.len())
                };
                spans.push(Span::styled(
                    count_label,
                    Style::default().fg(theme::FG_MUTED).bg(bg),
                ));
            }
            if *loading {
                spans.push(Span::styled(
                    "  ·  Loading…",
                    Style::default().fg(theme::ACCENT_YELLOW).bg(bg),
                ));
            } else if !filter.is_empty() {
                let used: usize = spans
                    .iter()
                    .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
                    .sum();
                let avail = inner_w.saturating_sub(used + 5);
                if avail >= 4 {
                    spans.push(Span::styled(
                        "  / ",
                        Style::default().fg(theme::FG_DIM).bg(bg),
                    ));
                    spans.push(Span::styled(
                        truncate_display(filter, avail),
                        Style::default().fg(theme::FG_BRIGHT).bg(bg),
                    ));
                    spans.push(Span::styled(
                        "▎",
                        Style::default().fg(accent).bg(bg),
                    ));
                }
            } else if inner_w >= 40 {
                spans.push(Span::styled(
                    "  ·  Type to filter",
                    Style::default().fg(theme::FG_DIM).bg(bg),
                ));
            }
            spans
        }
        None => Vec::new(),
    };
    frame.render_widget(
        Paragraph::new(Line::from(header_spans)).style(Style::default().bg(bg)),
        Rect {
            x: inner_x,
            y: header_y,
            width: inner_w as u16,
            height: 1,
        },
    );

    // 2. Scrollable Body
    let body_area = Rect {
        x: inner_x,
        y: body_y,
        width: inner_w as u16,
        height: body_h as u16,
    };
    let end = (scroll + body_h).min(total_lines);
    let visible: Vec<Line<'static>> = body_lines[scroll.min(total_lines)..end].to_vec();
    frame.render_widget(
        Paragraph::new(visible).style(Style::default().bg(bg)),
        body_area,
    );

    // Optional inner scrollbar when content overflows
    if total_lines > body_h && modal.width >= 6 {
        let mut sb_state = ScrollbarState::new(max_scroll.max(1)).position(scroll);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .thumb_style(Style::default().fg(theme::FG_DIM).bg(bg))
            .track_style(Style::default().fg(theme::BG_CANVAS).bg(bg))
            .begin_symbol(None)
            .end_symbol(None);
        frame.render_stateful_widget(
            scrollbar,
            Rect {
                x: modal.x + modal.width.saturating_sub(1),
                y: body_area.y,
                width: 1,
                height: body_area.height,
            },
            &mut sb_state,
        );
    }

    // 3. Fixed Footer hint row
    let overflow = total_lines > body_h;
    let (footer_hint, footer_color) = match &state.active_modal {
        Some(ActiveModal::Help { .. }) => {
            let hint = if overflow {
                if inner_w >= 36 {
                    "↑↓ scroll · PgUp/PgDn · Esc close".to_string()
                } else {
                    "↑↓ scroll · Esc close".to_string()
                }
            } else {
                "Esc close".to_string()
            };
            (hint, theme::FG_DIM)
        }
        Some(ActiveModal::Skills { .. }) => {
            let hint = if !state.skills.is_empty() {
                if inner_w >= 36 {
                    "↑↓ select · Enter insert · Esc close".to_string()
                } else {
                    "↑↓ · Enter insert · Esc close".to_string()
                }
            } else if overflow {
                "↑↓ scroll · Esc close".to_string()
            } else {
                "Esc close".to_string()
            };
            (hint, theme::FG_DIM)
        }
        Some(ActiveModal::Sessions {
            items,
            confirm_delete,
            ..
        }) => {
            if let Some(target_id) = confirm_delete {
                (
                    format!("Delete {target_id}? Enter/y confirm · Esc cancel"),
                    theme::ACCENT_YELLOW,
                )
            } else if !items.is_empty() {
                let hint = if inner_w >= 46 {
                    "↑↓ select · Enter resume · d delete · Esc close".to_string()
                } else {
                    "↑↓ · Enter resume · d del · Esc".to_string()
                };
                (hint, theme::FG_DIM)
            } else {
                ("Esc close".to_string(), theme::FG_DIM)
            }
        }
        Some(ActiveModal::Models {
            filter, required, ..
        }) => {
            let hint = if !filter.is_empty() {
                if inner_w >= 54 {
                    "↑↓ select · Enter pick · Esc clear filter · Ctrl+R refresh".to_string()
                } else {
                    "↑↓ · Enter · Esc clear · ^R refresh".to_string()
                }
            } else if *required {
                if inner_w >= 56 {
                    "Type to filter · ↑↓ select · Enter pick · Ctrl+R refresh · Esc quit".to_string()
                } else {
                    "Filter · ↑↓ · Enter · ^R · Esc quit".to_string()
                }
            } else if inner_w >= 56 {
                "Type to filter · ↑↓ select · Enter switch · Ctrl+R refresh · Esc close".to_string()
            } else {
                "Filter · ↑↓ · Enter · ^R · Esc".to_string()
            };
            (hint, theme::FG_DIM)
        }
        None => ("Esc close".to_string(), theme::FG_DIM),
    };
    frame.render_widget(
        Paragraph::new(Span::styled(
            truncate_display(&footer_hint, inner_w),
            Style::default().fg(footer_color).bg(bg),
        )),
        Rect {
            x: inner_x,
            y: footer_y,
            width: inner_w as u16,
            height: 1,
        },
    );
}

fn push_help_section(
    lines: &mut Vec<Line<'static>>,
    title: &'static str,
    rows: &[(&'static str, &'static str)],
    trigger_color: Color,
    inner_w: usize,
    bg: Color,
) {
    lines.push(pad_surface_line(
        vec![Span::styled(
            title,
            Style::default()
                .fg(theme::ACCENT_HEADING)
                .bg(bg)
                .add_modifier(Modifier::BOLD),
        )],
        inner_w,
        bg,
    ));

    let trigger_style = Style::default()
        .fg(trigger_color)
        .bg(bg)
        .add_modifier(Modifier::BOLD);
    let desc_style = Style::default().fg(theme::FG_PRIMARY).bg(bg);
    let pad_style = Style::default().bg(bg);

    if inner_w >= 50 {
        let key_col = 23usize;
        let desc_w = inner_w.saturating_sub(key_col).max(10);
        for &(trigger, desc) in rows {
            let wrapped = wrap_plain_text(desc, desc_w, "", pad_style, desc_style);
            let trig_w = UnicodeWidthStr::width(trigger);
            let gap = " ".repeat(key_col.saturating_sub(trig_w).max(1));
            for (idx, wline) in wrapped.into_iter().enumerate() {
                let text = wline.to_string();
                let spans = if idx == 0 {
                    vec![
                        Span::styled(trigger, trigger_style),
                        Span::styled(gap.clone(), pad_style),
                        Span::styled(text, desc_style),
                    ]
                } else {
                    vec![
                        Span::styled(" ".repeat(key_col), pad_style),
                        Span::styled(text, desc_style),
                    ]
                };
                lines.push(pad_surface_line(spans, inner_w, bg));
            }
        }
    } else {
        // Stacked narrow layout for terminals down to 40 cols so nothing clips horizontally.
        for &(trigger, desc) in rows {
            lines.push(pad_surface_line(
                vec![Span::styled(truncate_display(trigger, inner_w), trigger_style)],
                inner_w,
                bg,
            ));
            let wrapped = wrap_plain_text(desc, inner_w, "  ", pad_style, desc_style);
            for wline in wrapped {
                let text = wline.to_string();
                lines.push(pad_surface_line(
                    vec![Span::styled(text, desc_style)],
                    inner_w,
                    bg,
                ));
            }
        }
    }
}

fn build_help_modal_lines(inner_w: usize, bg: Color) -> Vec<Line<'static>> {
    let mut lines = Vec::new();

    push_help_section(
        &mut lines,
        "SLASH COMMANDS",
        &[
            ("/help", "Open this help dialog"),
            ("/model [id]", "Browse or switch the active LLM model"),
            ("/skills", "Browse and insert discovered skills"),
            ("/sessions  /title", "Browse sessions / show or rename title"),
            ("/continue", "Resume an interrupted turn directly"),
            ("/<skill-id> [prompt]", "Invoke a skill directly in your turn"),
            ("/compact  /clear", "Compact history / start a fresh session"),
            ("/copy", "Copy latest assistant response to clipboard"),
            ("!<command>", "Run a single command in the sandbox"),
            ("/quit  /exit", "Exit agent"),
        ],
        theme::ACCENT_CODE,
        inner_w,
        bg,
    );

    lines.push(pad_surface_line(vec![], inner_w, bg));

    push_help_section(
        &mut lines,
        "KEYBINDINGS",
        &[
            ("Enter / Tab", "Submit prompt or autocomplete /command"),
            ("Shift+Enter / Ctrl+J", "Insert newline (Alt+Enter also works)"),
            ("Esc", "Close dialog, cancel turn, or clear input"),
            ("Ctrl+C / Ctrl+D", "Cancel active turn (or quit when idle)"),
            ("Ctrl+T / Ctrl+O", "Toggle reasoning / tool output previews"),
            ("Ctrl+Y / Ctrl+L", "Copy selection or latest / redraw screen"),
            ("PgUp / PgDn / ↑ ↓", "Scroll transcript (Ctrl+Home/End jump)"),
        ],
        theme::ACCENT_BLUE,
        inner_w,
        bg,
    );

    lines.push(pad_surface_line(vec![], inner_w, bg));

    push_help_section(
        &mut lines,
        "SELECTION & MOUSE",
        &[
            (
                "Click card",
                "Expand/collapse diffs, tools, explore, thoughts & compactions",
            ),
            ("Click + drag", "Select transcript text & auto-copy"),
            ("Double-click", "Select word & auto-copy"),
            ("Mouse wheel", "Scroll transcript or active dialog"),
        ],
        theme::ACCENT_BOLD,
        inner_w,
        bg,
    );

    lines
}

fn build_skills_modal_lines(
    state: &AppState,
    selected: usize,
    inner_w: usize,
    bg: Color,
) -> (Vec<Line<'static>>, Option<(usize, usize)>) {
    let mut lines = Vec::new();
    let pad_style = Style::default().bg(bg);

    if state.skills.is_empty() {
        for wline in wrap_plain_text(
            "No skills discovered.",
            inner_w,
            "",
            pad_style,
            Style::default()
                .fg(theme::FG_PRIMARY)
                .bg(bg)
                .add_modifier(Modifier::BOLD),
        ) {
            lines.push(pad_surface_line(
                vec![Span::styled(
                    wline.to_string(),
                    Style::default()
                        .fg(theme::FG_PRIMARY)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                )],
                inner_w,
                bg,
            ));
        }
        lines.push(pad_surface_line(vec![], inner_w, bg));
        for wline in wrap_plain_text(
            "Add <id>/SKILL.md under any of:",
            inner_w,
            "",
            pad_style,
            Style::default().fg(theme::FG_MUTED).bg(bg),
        ) {
            lines.push(pad_surface_line(
                vec![Span::styled(
                    wline.to_string(),
                    Style::default().fg(theme::FG_MUTED).bg(bg),
                )],
                inner_w,
                bg,
            ));
        }
        for path in [
            "<workspace>/.agent/skills",
            "~/.config/agent/skills",
            "--skills-dir <PATH> or skills.paths",
        ] {
            for wline in wrap_plain_text(
                path,
                inner_w,
                "  • ",
                Style::default().fg(theme::FG_DIM).bg(bg),
                Style::default().fg(theme::ACCENT_CODE).bg(bg),
            ) {
                lines.push(pad_surface_line(
                    vec![Span::styled(
                        wline.to_string(),
                        Style::default().fg(theme::ACCENT_CODE).bg(bg),
                    )],
                    inner_w,
                    bg,
                ));
            }
        }
        return (lines, None);
    }

    let highlight_bg = Color::Rgb(34, 38, 52);
    let clamped_selected = selected.min(state.skills.len() - 1);
    let mut selected_range = None;

    for (idx, skill) in state.skills.iter().enumerate() {
        if idx > 0 {
            lines.push(pad_surface_line(vec![], inner_w, bg));
        }
        let row_start = lines.len();
        let is_sel = idx == clamped_selected;
        let row_bg = if is_sel { highlight_bg } else { bg };
        let pointer = if is_sel { "▸ " } else { "  " };
        let id_str = format!("/{}", skill.id);
        let prefix_w =
            UnicodeWidthStr::width(pointer) + UnicodeWidthStr::width(id_str.as_str());

        let mut header_spans = vec![
            Span::styled(
                pointer,
                Style::default()
                    .fg(if is_sel {
                        theme::ACCENT_CODE
                    } else {
                        theme::FG_DIM
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                id_str,
                Style::default()
                    .fg(theme::ACCENT_CODE)
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
        ];
        if inner_w > prefix_w + 3 && !skill.name.is_empty() {
            let avail_name_w = inner_w.saturating_sub(prefix_w + 2);
            header_spans.push(Span::styled("  ", Style::default().bg(row_bg)));
            header_spans.push(Span::styled(
                truncate_display(&skill.name, avail_name_w),
                Style::default()
                    .fg(if is_sel {
                        theme::FG_BRIGHT
                    } else {
                        theme::FG_PRIMARY
                    })
                    .bg(row_bg)
                    .add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ));
        }
        lines.push(pad_surface_line(header_spans, inner_w, row_bg));

        let desc_style = Style::default()
            .fg(if is_sel {
                theme::FG_PRIMARY
            } else {
                theme::FG_MUTED
            })
            .bg(row_bg);
        let desc_wrapped = wrap_plain_text(
            &skill.description,
            inner_w,
            "  ",
            Style::default().bg(row_bg),
            desc_style,
        );
        for wline in desc_wrapped {
            lines.push(pad_surface_line(
                vec![Span::styled(wline.to_string(), desc_style)],
                inner_w,
                row_bg,
            ));
        }

        let row_end = lines.len();
        if is_sel {
            selected_range = Some((row_start, row_end));
        }
    }

    (lines, selected_range)
}

fn build_sessions_modal_lines(
    items: &[SessionSummary],
    current_session_id: Option<&str>,
    selected: usize,
    inner_w: usize,
    bg: Color,
) -> (Vec<Line<'static>>, Option<(usize, usize)>) {
    let mut lines = Vec::new();
    let pad_style = Style::default().bg(bg);

    if items.is_empty() {
        for wline in wrap_plain_text(
            "No saved sessions yet for this workspace.",
            inner_w,
            "",
            pad_style,
            Style::default()
                .fg(theme::FG_PRIMARY)
                .bg(bg)
                .add_modifier(Modifier::BOLD),
        ) {
            lines.push(pad_surface_line(
                vec![Span::styled(
                    wline.to_string(),
                    Style::default()
                        .fg(theme::FG_PRIMARY)
                        .bg(bg)
                        .add_modifier(Modifier::BOLD),
                )],
                inner_w,
                bg,
            ));
        }
        lines.push(pad_surface_line(vec![], inner_w, bg));
        for wline in wrap_plain_text(
            "Sessions are created automatically on your first submitted prompt and can be resumed via /sessions or `agent --resume`.",
            inner_w,
            "",
            pad_style,
            Style::default().fg(theme::FG_MUTED).bg(bg),
        ) {
            lines.push(pad_surface_line(
                vec![Span::styled(
                    wline.to_string(),
                    Style::default().fg(theme::FG_MUTED).bg(bg),
                )],
                inner_w,
                bg,
            ));
        }
        return (lines, None);
    }

    let highlight_bg = Color::Rgb(34, 38, 52);
    let clamped_selected = selected.min(items.len() - 1);
    let mut selected_range = None;

    for (idx, item) in items.iter().enumerate() {
        if idx > 0 {
            lines.push(pad_surface_line(vec![], inner_w, bg));
        }
        let row_start = lines.len();
        let is_sel = idx == clamped_selected;
        let is_current = current_session_id == Some(item.id.as_str());
        let row_bg = if is_sel { highlight_bg } else { bg };
        let pointer = if is_sel { "▸ " } else { "  " };

        let mut header_spans = vec![
            Span::styled(
                pointer,
                Style::default()
                    .fg(if is_sel {
                        theme::ACCENT_HEADING
                    } else {
                        theme::FG_DIM
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_display(&item.id, inner_w.saturating_sub(2)),
                Style::default()
                    .fg(if is_current {
                        theme::ACCENT_CODE
                    } else if is_sel {
                        theme::FG_BRIGHT
                    } else {
                        theme::ACCENT_BLUE
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
        ];

        let mut used_w = 2 + UnicodeWidthStr::width(item.id.as_str());
        let badge: Option<(&str, Color)> = if is_current {
            Some((" (current)", theme::ACCENT_CODE))
        } else if item.active {
            Some((" (active)", theme::ACCENT_YELLOW))
        } else if item.interrupted {
            Some((" (interrupted)", theme::ACCENT_YELLOW))
        } else {
            None
        };
        if let Some((label, color)) = badge
            && used_w + UnicodeWidthStr::width(label) <= inner_w
        {
            header_spans.push(Span::styled(
                label,
                Style::default().fg(color).bg(row_bg),
            ));
            used_w += UnicodeWidthStr::width(label);
        }

        let turns_label = if item.turn_count == 1 {
            "1 turn".to_string()
        } else {
            format!("{} turns", item.turn_count)
        };
        let meta = format!("{} · {turns_label}", format_utc_compact(item.updated_at));
        let meta_w = UnicodeWidthStr::width(meta.as_str());
        if used_w + 2 + meta_w <= inner_w {
            let spacer = inner_w - used_w - meta_w;
            header_spans.push(Span::styled(" ".repeat(spacer), Style::default().bg(row_bg)));
            header_spans.push(Span::styled(
                meta,
                Style::default().fg(theme::FG_DIM).bg(row_bg),
            ));
        }
        lines.push(pad_surface_line(header_spans, inner_w, row_bg));

        let title_style = Style::default()
            .fg(if is_sel {
                theme::FG_PRIMARY
            } else {
                theme::FG_MUTED
            })
            .bg(row_bg);
        let wrapped = wrap_plain_text(
            &item.title,
            inner_w,
            "  ",
            Style::default().bg(row_bg),
            title_style,
        );
        for wline in wrapped {
            lines.push(pad_surface_line(
                vec![Span::styled(wline.to_string(), title_style)],
                inner_w,
                row_bg,
            ));
        }

        let row_end = lines.len();
        if is_sel {
            selected_range = Some((row_start, row_end));
        }
    }

    (lines, selected_range)
}

#[allow(clippy::too_many_arguments)]
fn build_models_modal_lines(
    items: &[ModelInfo],
    filter: &str,
    current_model: Option<&str>,
    selected: usize,
    loading: bool,
    error: Option<&str>,
    inner_w: usize,
    bg: Color,
) -> (Vec<Line<'static>>, Option<(usize, usize)>) {
    let mut lines = Vec::new();
    let pad_style = Style::default().bg(bg);

    if let Some(err) = error {
        for wline in wrap_plain_text(
            &format!("Error: {err}"),
            inner_w,
            "",
            pad_style,
            Style::default().fg(theme::ACCENT_RED).bg(bg),
        ) {
            lines.push(pad_surface_line(
                vec![Span::styled(
                    wline.to_string(),
                    Style::default().fg(theme::ACCENT_RED).bg(bg),
                )],
                inner_w,
                bg,
            ));
        }
        if !items.is_empty() {
            lines.push(pad_surface_line(vec![], inner_w, bg));
        }
    }

    if loading && items.is_empty() {
        lines.push(pad_surface_line(
            vec![Span::styled(
                "Fetching available models from endpoint…",
                Style::default().fg(theme::FG_MUTED).bg(bg),
            )],
            inner_w,
            bg,
        ));
        return (lines, None);
    }

    if items.is_empty() {
        lines.push(pad_surface_line(
            vec![Span::styled(
                "No models returned by endpoint. Press Ctrl+R to retry.",
                Style::default().fg(theme::FG_MUTED).bg(bg),
            )],
            inner_w,
            bg,
        ));
        return (lines, None);
    }

    let filtered = filtered_model_indices(items, filter);
    if filtered.is_empty() {
        lines.push(pad_surface_line(
            vec![Span::styled(
                truncate_display(&format!("No models match \"{filter}\"."), inner_w),
                Style::default().fg(theme::FG_MUTED).bg(bg),
            )],
            inner_w,
            bg,
        ));
        return (lines, None);
    }

    let sel_clamped = selected.min(filtered.len() - 1);
    let highlight_bg = Color::Rgb(0x28, 0x2d, 0x35);
    let mut selected_range = None;

    for (pos, &idx) in filtered.iter().enumerate() {
        let item = &items[idx];
        let is_sel = pos == sel_clamped;
        let is_current = current_model.is_some_and(|c| !c.is_empty() && c == item.id);
        let row_start = lines.len();
        let row_bg = if is_sel { highlight_bg } else { bg };
        let pointer = if is_sel { "▸ " } else { "  " };

        let mut badges: Vec<(String, Color)> = Vec::new();
        if is_current {
            badges.push((" (current)".to_string(), theme::ACCENT_BLUE));
        }
        if item.supports_vision == Some(true) {
            badges.push((" · vision".to_string(), theme::ACCENT_CODE));
        }
        if let Some(ctx) = item.max_model_len {
            let ctx_label = if ctx >= 1_000 {
                format!(" · {}k", ctx / 1_000)
            } else {
                format!(" · {ctx}")
            };
            badges.push((ctx_label, theme::FG_DIM));
        }

        let badges_w: usize = badges
            .iter()
            .map(|(s, _)| UnicodeWidthStr::width(s.as_str()))
            .sum();
        let pointer_w = UnicodeWidthStr::width(pointer);
        let show_badges = inner_w > pointer_w + badges_w + 10;
        let id_max_w = if show_badges {
            inner_w.saturating_sub(pointer_w + badges_w)
        } else {
            inner_w.saturating_sub(pointer_w)
        }
        .max(4);

        let mut row_spans = vec![
            Span::styled(
                pointer,
                Style::default()
                    .fg(if is_sel {
                        theme::ACCENT_BLUE
                    } else {
                        theme::FG_DIM
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                truncate_display(&item.id, id_max_w),
                Style::default()
                    .fg(if is_sel {
                        theme::FG_BRIGHT
                    } else {
                        theme::FG_PRIMARY
                    })
                    .bg(row_bg)
                    .add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
        ];

        if show_badges {
            for (label, color) in badges {
                row_spans.push(Span::styled(label, Style::default().fg(color).bg(row_bg)));
            }
        }

        lines.push(pad_surface_line(row_spans, inner_w, row_bg));
        let row_end = lines.len();
        if is_sel {
            selected_range = Some((row_start, row_end));
        }
    }

    (lines, selected_range)
}

/// Render the compact floating `/` autocomplete popup anchored directly above the composer.
fn draw_slash_popup(
    frame: &mut Frame<'_>,
    area: Rect,
    grid: PageGrid,
    composer_card: Rect,
    suggestions: &[SlashSuggestion],
    selected: usize,
) {
    let avail_h = composer_card.y.saturating_sub(area.y + 1);
    if avail_h < 2 || suggestions.is_empty() {
        return;
    }

    let visible_items = suggestions
        .len()
        .min(8)
        .min(avail_h.saturating_sub(1) as usize)
        .max(1);
    let popup_h = (visible_items + 1) as u16;
    let gap: u16 = if avail_h > popup_h { 1 } else { 0 };
    let popup_y = composer_card.y.saturating_sub(popup_h + gap);
    let popup = grid.content_rect(popup_y, popup_h);
    if popup.width < 12 || popup.height < 2 {
        return;
    }

    let bg = theme::BG_SURFACE;
    let highlight_bg = Color::Rgb(0x28, 0x2d, 0x35);

    frame.render_widget(Clear, popup);
    frame.render_widget(Block::default().style(Style::default().bg(bg)), popup);
    let buf = frame.buffer_mut();
    for y in popup.y..popup.y + popup.height {
        buf[(popup.x, y)]
            .set_symbol("▎")
            .set_style(Style::default().fg(theme::ACCENT_CODE).bg(bg));
    }

    let left_gutter = 2usize; // "▎ "
    let right_pad = 1usize;
    let inner_x = popup.x + left_gutter as u16;
    let inner_w = (popup.width as usize)
        .saturating_sub(left_gutter + right_pad)
        .max(6);

    let sel = selected.min(suggestions.len() - 1);
    let start = if suggestions.len() <= visible_items {
        0
    } else if sel >= visible_items {
        (sel + 1)
            .saturating_sub(visible_items)
            .min(suggestions.len() - visible_items)
    } else {
        0
    };
    let end = (start + visible_items).min(suggestions.len());

    let cmd_col_w = suggestions[start..end]
        .iter()
        .map(|s| UnicodeWidthStr::width(s.command.as_str()))
        .max()
        .unwrap_or(8)
        .clamp(8, (inner_w / 2).max(8));

    let mut lines: Vec<Line<'static>> = Vec::with_capacity(popup_h as usize);
    for (offset, item) in suggestions[start..end].iter().enumerate() {
        let is_sel = start + offset == sel;
        let row_bg = if is_sel { highlight_bg } else { bg };
        let pointer = if is_sel { "▸ " } else { "  " };
        let cmd_text = truncate_display(&item.command, cmd_col_w);
        let cmd_w = UnicodeWidthStr::width(cmd_text.as_str());
        let pad_after_cmd = " ".repeat(cmd_col_w.saturating_sub(cmd_w) + 2);

        let mut spans = vec![
            Span::styled(
                pointer,
                Style::default()
                    .fg(if is_sel {
                        theme::ACCENT_CODE
                    } else {
                        theme::FG_DIM
                    })
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(
                cmd_text,
                Style::default()
                    .fg(theme::ACCENT_CODE)
                    .bg(row_bg)
                    .add_modifier(if is_sel {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
        ];

        let mut used_w = UnicodeWidthStr::width(pointer) + cmd_w;
        if inner_w > used_w + 4 {
            spans.push(Span::styled(pad_after_cmd, Style::default().bg(row_bg)));
            used_w = UnicodeWidthStr::width(pointer) + cmd_col_w + 2;

            if item.is_skill && inner_w > used_w + 10 {
                let tag = "skill  ";
                spans.push(Span::styled(
                    tag,
                    Style::default().fg(theme::ACCENT_HEADING).bg(row_bg),
                ));
                used_w += UnicodeWidthStr::width(tag);
            }

            let desc_avail = inner_w.saturating_sub(used_w);
            if desc_avail >= 4 {
                spans.push(Span::styled(
                    truncate_display(&item.description, desc_avail),
                    Style::default()
                        .fg(if is_sel {
                            theme::FG_PRIMARY
                        } else {
                            theme::FG_MUTED
                        })
                        .bg(row_bg),
                ));
            }
        }
        lines.push(pad_surface_line(spans, inner_w, row_bg));
    }

    // Subtle footer hint row
    let hint_left = if inner_w >= 48 {
        "Tab complete · Enter run · ↑↓ select · Esc close"
    } else {
        "Tab · Enter · ↑↓ · Esc"
    };
    let count_right = if suggestions.len() > visible_items {
        format!("{}/{}", sel + 1, suggestions.len())
    } else {
        String::new()
    };
    let mut footer_spans = Vec::new();
    let count_w = UnicodeWidthStr::width(count_right.as_str());
    let left_avail = inner_w.saturating_sub(if count_w > 0 { count_w + 2 } else { 0 });
    let left_text = truncate_display(hint_left, left_avail);
    let left_w = UnicodeWidthStr::width(left_text.as_str());
    footer_spans.push(Span::styled(
        left_text,
        Style::default().fg(theme::FG_DIM).bg(bg),
    ));
    if !count_right.is_empty() && inner_w > left_w + count_w {
        footer_spans.push(Span::styled(
            " ".repeat(inner_w - left_w - count_w),
            Style::default().bg(bg),
        ));
        footer_spans.push(Span::styled(
            count_right,
            Style::default().fg(theme::FG_MUTED).bg(bg),
        ));
    }
    lines.push(pad_surface_line(footer_spans, inner_w, bg));

    frame.render_widget(
        Paragraph::new(lines).style(Style::default().bg(bg)),
        Rect {
            x: inner_x,
            y: popup.y,
            width: inner_w as u16,
            height: popup.height,
        },
    );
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

pub(crate) fn format_compact_tokens(n: u64) -> String {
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
