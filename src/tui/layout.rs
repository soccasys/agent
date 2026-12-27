//! CSS-inspired TUI layout tokens, responsive grid geometry, and vertical margin collapsing.
//!
//! # Box Model & Coordinate System
//!
//! Every visual region in the TUI derives its geometry from [`PageGrid`] and [`FrameLayout`] so
//! that horizontal alignment and vertical rhythm stay coherent across terminal sizes and never
//! drift between rendering (`render.rs`) and mouse hit-testing (`app.rs`):
//!
//! ```text
//! |<-- outer_margin (2 or 3) -->|<--------- content_width ---------->|<-- outer_margin -->|
//!                                                                                      sb |
//!  Top frame margin (1 row)
//!                                ▎                                   <-- card pad-top: 1
//!                                ▎ $ cmd                    0.03s    <-- text rail @ col+2
//!                                ▎                                   <-- card pad-bot: 1
//!                                  [GAP_NORMAL = 1]
//!                                ▎ glob   *.md                 4 matches <-- compact tool strip
//!                                ▎ read   README.md          1-40 of 210 <-- GAP_TIGHT = 0
//!                                  [GAP_NORMAL = 1]
//!                                  Prose, headings, lists, notices       <-- text rail @ col+2
//!                                  [GAP_SECTION = 2 before User]
//!                                ┃
//!                                ┃ Next user prompt                  <-- text rail @ col+2
//!                                ┃
//!  Transcript-to-composer gap (1 row)
//!                                ┃                                   <-- composer pad-top: 1
//!                                ┃ Ask anything about your workspace…
//!                                ┃                                   <-- composer pad-bot: 1
//!                                  agent · model · offline · vision  <-- caption @ col+2
//!  Bottom breathing gap (1 row on height >= 13; collapses to 0 on cramped terminals)
//!  ────────────────────────────── ~/workspace       5.5K tok · /help ──────────────────────
//! ```
//!
//! ## Core Principles
//!
//! 1. **Full-Width Fluid Gutters (`PageGrid`):** Uses responsive symmetric outer margins
//!    (`OUTER_MARGIN_WIDE = 3` at `>= 100` cols, `OUTER_MARGIN_NARROW = 2` below). All primary
//!    containers (transcript, cards, composer, question panel, and status bar inner content) share
//!    the exact same `content_rect` horizontal bounds. The scrollbar sits in the rightmost column
//!    of the right outer gutter so transcript cards and the composer align pixel-for-pixel.
//! 2. **Shared Text Rail (`TEXT_RAIL_OFFSET = 2`, `CARD_PAD_RIGHT = 2`):** Every readable line
//!    starts at `content_rect.x + 2` and wraps with 2 columns of right padding (`padding-inline: 2`).
//!    Surface cards place their left accent bar (`┃`/`▎`) in the 2-column gutter (`col 0..2`),
//!    while borderless prose, thoughts, compact tool steps, and captions indent by 2 spaces.
//! 3. **Semantic Vertical Margin Scale (`block_gap_lines`):**
//!    - [`GAP_TIGHT`] (`0`): consecutive compact micro-steps (non-diff `ToolActivity`,
//!      `SkillLoaded`, collapsed `Reasoning`).
//!    - [`GAP_NORMAL`] (`1`): distinct blocks within a turn (cards, prose, expanded reasoning).
//!    - [`GAP_SECTION`] (`2`): major turn boundary before any `TranscriptBlock::User`.

use ratatui::layout::{Constraint, Direction, Layout, Rect};

use crate::tui::app::TranscriptBlock;

/// Minimum supported terminal dimensions before showing the resize guard.
pub const MIN_TERMINAL_WIDTH: u16 = 40;
pub const MIN_TERMINAL_HEIGHT: u16 = 10;

/// Terminal width threshold at which outer horizontal gutters expand from 2 to 3 columns.
pub const WIDE_TERMINAL_BREAKPOINT: u16 = 100;

/// Outer left/right frame gutter (`margin-inline`) on narrower terminals (`width < 100`).
pub const OUTER_MARGIN_NARROW: u16 = 2;
/// Outer left/right frame gutter (`margin-inline`) on wide terminals (`width >= 100`).
pub const OUTER_MARGIN_WIDE: u16 = 3;

/// Left text rail offset inside `content_rect` (border `▎`/`┃` at col 0 + 1 space, or 2 spaces).
pub const TEXT_RAIL_OFFSET: usize = 2;
/// Symmetric inner right padding (`padding-right`) inside cards and non-card text blocks.
pub const CARD_PAD_RIGHT: usize = 2;
/// Vertical top/bottom padding (`padding-block`) inside surface cards and the composer box.
pub const CARD_PAD_Y: u16 = 1;

/// Left prefix string matching [`TEXT_RAIL_OFFSET`] for borderless transcript lines.
pub const RAIL_INDENT: &str = "  ";

/// Minimum/maximum visible input rows inside the composer card (excluding `CARD_PAD_Y` padding).
pub const COMPOSER_MIN_INPUT_LINES: usize = 1;
pub const COMPOSER_MAX_INPUT_LINES: usize = 6;

/// Terminal height threshold below which the 1-row bottom gap above the status bar collapses
/// so the transcript viewport never starves near `MIN_TERMINAL_HEIGHT`.
pub const COMPACT_HEIGHT_THRESHOLD: u16 = 13;

/// Vertical margin between grouped compact steps (CSS proximity grouping).
pub const GAP_TIGHT: usize = 0;
/// Standard vertical margin between distinct blocks within a single turn.
pub const GAP_NORMAL: usize = 1;
/// Generous vertical margin separating a new user turn from the preceding turn.
pub const GAP_SECTION: usize = 2;

/// Horizontal page grid shared by every frame region so outer edges and text rails align.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PageGrid {
    pub frame: Rect,
    pub outer_margin: u16,
    pub content_x: u16,
    pub content_width: u16,
    /// Single-column rect for the vertical scrollbar tucked into the right outer gutter.
    pub scrollbar_x: u16,
}

impl PageGrid {
    pub fn compute(frame: Rect) -> Self {
        let outer_margin = if frame.width >= WIDE_TERMINAL_BREAKPOINT {
            OUTER_MARGIN_WIDE
        } else {
            OUTER_MARGIN_NARROW
        };
        let content_x = frame.x.saturating_add(outer_margin);
        let content_width = frame.width.saturating_sub(outer_margin * 2).max(10);
        let scrollbar_x = frame.x + frame.width.saturating_sub(1);
        Self {
            frame,
            outer_margin,
            content_x,
            content_width,
            scrollbar_x,
        }
    }

    /// Unified horizontal container (`content_rect`) for transcript, cards, composer, and status bar.
    pub fn content_rect(self, y: u16, height: u16) -> Rect {
        Rect {
            x: self.content_x,
            y,
            width: self.content_width,
            height,
        }
    }

    /// Inner text rail rect inset by [`TEXT_RAIL_OFFSET`] on the left and [`CARD_PAD_RIGHT`] on the right.
    pub fn text_rail_rect(self, y: u16, height: u16) -> Rect {
        let pad_l = TEXT_RAIL_OFFSET as u16;
        let pad_r = CARD_PAD_RIGHT as u16;
        Rect {
            x: self.content_x.saturating_add(pad_l),
            y,
            width: self.content_width.saturating_sub(pad_l + pad_r).max(4),
            height,
        }
    }

    /// Vertical scrollbar rect placed on the far right edge inside the right outer gutter.
    pub fn scrollbar_rect(self, y: u16, height: u16) -> Rect {
        Rect {
            x: self.scrollbar_x,
            y,
            width: 1,
            height,
        }
    }
}

/// Vertical region breakdown for a single rendered frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameLayout {
    pub grid: PageGrid,
    pub transcript_band: Rect,
    /// Elevated input-only composer surface (`None` when the interactive question panel is active).
    pub composer_card: Option<Rect>,
    /// 1-row model/mode caption aligned to the shared text rail immediately below `composer_card`.
    pub composer_caption: Option<Rect>,
    /// Elevated interactive question panel (`None` when the normal composer is active).
    pub question_panel: Option<Rect>,
    /// Full-bleed bottom status strip background band.
    pub status_bar: Rect,
}

impl FrameLayout {
    /// Compute the full vertical + horizontal layout for either the normal composer or an active
    /// question panel.
    pub fn compute(
        frame: Rect,
        composer_input_lines: usize,
        question_panel_height: Option<u16>,
    ) -> Self {
        let grid = PageGrid::compute(frame);
        let bottom_gap = if frame.height >= COMPACT_HEIGHT_THRESHOLD {
            1u16
        } else {
            0u16
        };

        if let Some(q_height) = question_panel_height {
            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(1),        // Top frame breathing margin
                    Constraint::Min(3),           // Transcript viewport
                    Constraint::Length(1),        // Gap above question panel
                    Constraint::Length(q_height), // Question panel card
                    Constraint::Length(bottom_gap),
                    Constraint::Length(1),        // Status bar
                ])
                .split(frame);

            Self {
                grid,
                transcript_band: chunks[1],
                composer_card: None,
                composer_caption: None,
                question_panel: Some(grid.content_rect(chunks[3].y, chunks[3].height)),
                status_bar: chunks[5],
            }
        } else {
            let overhead = 1 + 3 + 1 + (CARD_PAD_Y * 2) + 1 + bottom_gap + 1;
            let max_input_rows = frame
                .height
                .saturating_sub(overhead)
                .clamp(
                    COMPOSER_MIN_INPUT_LINES as u16,
                    COMPOSER_MAX_INPUT_LINES as u16,
                );
            let input_rows = (composer_input_lines as u16)
                .clamp(COMPOSER_MIN_INPUT_LINES as u16, max_input_rows);
            let composer_h = input_rows + CARD_PAD_Y * 2;

            let chunks = Layout::default()
                .direction(Direction::Vertical)
                .constraints([
                    Constraint::Length(1),          // Top frame breathing margin
                    Constraint::Min(3),             // Transcript viewport
                    Constraint::Length(1),          // Gap above composer
                    Constraint::Length(composer_h), // Symmetric input-only composer card
                    Constraint::Length(1),          // Composer model/mode caption below card
                    Constraint::Length(bottom_gap), // Breathing room above status bar
                    Constraint::Length(1),          // Status bar
                ])
                .split(frame);

            Self {
                grid,
                transcript_band: chunks[1],
                composer_card: Some(grid.content_rect(chunks[3].y, chunks[3].height)),
                composer_caption: Some(grid.text_rail_rect(chunks[4].y, chunks[4].height)),
                question_panel: None,
                status_bar: chunks[6],
            }
        }
    }

    /// Full-height read-only transcript layout without composer or question panels (used by session log follower).
    pub fn compute_read_only(frame: Rect) -> Self {
        let grid = PageGrid::compute(frame);
        let bottom_gap = if frame.height >= COMPACT_HEIGHT_THRESHOLD {
            1u16
        } else {
            0u16
        };
        let chunks = Layout::default()
            .direction(Direction::Vertical)
            .constraints([
                Constraint::Length(1),          // Top frame breathing margin
                Constraint::Min(3),             // Full-height transcript viewport
                Constraint::Length(bottom_gap), // Breathing room above status bar
                Constraint::Length(1),          // Status bar
            ])
            .split(frame);

        Self {
            grid,
            transcript_band: chunks[1],
            composer_card: None,
            composer_caption: None,
            question_panel: None,
            status_bar: chunks[3],
        }
    }
}

/// Semantic vertical margin (in blank terminal rows) between two consecutive transcript blocks.
///
/// Both `draw_transcript` (`render.rs`) and `rendered_transcript_line` (`app.rs`) call this
/// function so scrolling and mouse selection coordinates can never diverge.
pub fn block_gap_lines(prev: &TranscriptBlock, next: &TranscriptBlock) -> usize {
    if matches!(next, TranscriptBlock::User { .. }) {
        return GAP_SECTION;
    }
    // Consecutive compact surface tool strips stack tightly into one cohesive activity list;
    // consecutive borderless canvas micro-steps (collapsed thoughts / skills) also group tightly.
    // Transitions between a surface strip and canvas text get `GAP_NORMAL` so surfaces breathe.
    if is_compact_tool_strip(prev) && is_compact_tool_strip(next) {
        return GAP_TIGHT;
    }
    if is_compact_canvas_step(prev) && is_compact_canvas_step(next) {
        return GAP_TIGHT;
    }
    GAP_NORMAL
}

fn is_compact_tool_strip(block: &TranscriptBlock) -> bool {
    matches!(
        block,
        TranscriptBlock::ToolActivity {
            diff_preview: None,
            ..
        }
    )
}

fn is_compact_canvas_step(block: &TranscriptBlock) -> bool {
    match block {
        TranscriptBlock::SkillLoaded { .. } => true,
        TranscriptBlock::Reasoning { collapsed, .. } => *collapsed,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::markdown::BlockRenderCache;
    use std::time::Instant;

    #[test]
    fn page_grid_adapts_gutters_at_wide_breakpoint_and_aligns_content() {
        let narrow = PageGrid::compute(Rect::new(0, 0, 80, 24));
        assert_eq!(narrow.outer_margin, OUTER_MARGIN_NARROW);
        assert_eq!(narrow.content_x, 2);
        assert_eq!(narrow.content_width, 76);
        assert_eq!(narrow.scrollbar_x, 79);
        assert!(narrow.scrollbar_x > narrow.content_x + narrow.content_width - 1);

        let wide = PageGrid::compute(Rect::new(0, 0, 180, 48));
        assert_eq!(wide.outer_margin, OUTER_MARGIN_WIDE);
        assert_eq!(wide.content_x, 3);
        assert_eq!(wide.content_width, 174);
        assert_eq!(wide.scrollbar_x, 179);
        assert_eq!(wide.text_rail_rect(0, 1).x, 5);
        assert_eq!(wide.text_rail_rect(0, 1).width, 170);
    }

    #[test]
    fn frame_layout_gives_symmetric_composer_and_bottom_gap_with_compact_fallback() {
        let normal = FrameLayout::compute(Rect::new(0, 0, 120, 30), 1, None);
        let card = normal.composer_card.unwrap();
        let caption = normal.composer_caption.unwrap();
        assert_eq!(card.height, 3); // 1 top pad + 1 input row + 1 bottom pad
        assert_eq!(caption.y, card.y + card.height);
        assert_eq!(caption.x, card.x + TEXT_RAIL_OFFSET as u16);
        assert_eq!(normal.status_bar.y, caption.y + 2); // 1 blank gap row before status bar

        // At minimum terminal height (10), bottom gap collapses cleanly so transcript keeps >= 3 rows.
        let cramped = FrameLayout::compute(Rect::new(0, 0, 60, MIN_TERMINAL_HEIGHT), 1, None);
        assert!(cramped.transcript_band.height >= 3);
        assert_eq!(
            cramped.status_bar.y,
            cramped.composer_caption.unwrap().y + 1
        );
    }

    #[test]
    fn semantic_block_gaps_group_compact_steps_and_separate_user_turns() {
        use crate::tui::app::CardDisplayMode;
        let tool = TranscriptBlock::ToolActivity {
            tool_name: "glob".into(),
            summary: "glob *.rs".into(),
            diff_preview: None,
            is_error: false,
            diff_mode: CardDisplayMode::Preview,
            version: 0,
            cache: BlockRenderCache::default(),
        };
        let diff_tool = TranscriptBlock::ToolActivity {
            tool_name: "edit_file".into(),
            summary: "edit src/lib.rs".into(),
            diff_preview: Some("+a".into()),
            is_error: false,
            diff_mode: CardDisplayMode::Preview,
            version: 0,
            cache: BlockRenderCache::default(),
        };
        let collapsed_thought = TranscriptBlock::Reasoning {
            text: "hmm".into(),
            started_at: Instant::now(),
            elapsed: None,
            collapsed: true,
            active: false,
            version: 0,
            cache: BlockRenderCache::default(),
        };
        let expanded_thought = TranscriptBlock::Reasoning {
            text: "hmm".into(),
            started_at: Instant::now(),
            elapsed: None,
            collapsed: false,
            active: false,
            version: 0,
            cache: BlockRenderCache::default(),
        };
        let prose = TranscriptBlock::AssistantMarkdown {
            text: "Done.".into(),
            streaming: false,
            footer: None,
            version: 0,
            cache: BlockRenderCache::default(),
        };
        let user = TranscriptBlock::User {
            text: "Next question".into(),
            version: 0,
            cache: BlockRenderCache::default(),
        };

        assert_eq!(block_gap_lines(&tool, &tool), GAP_TIGHT);
        assert_eq!(block_gap_lines(&collapsed_thought, &collapsed_thought), GAP_TIGHT);
        assert_eq!(block_gap_lines(&tool, &collapsed_thought), GAP_NORMAL);
        assert_eq!(block_gap_lines(&collapsed_thought, &tool), GAP_NORMAL);
        assert_eq!(block_gap_lines(&expanded_thought, &tool), GAP_NORMAL);
        assert_eq!(block_gap_lines(&tool, &diff_tool), GAP_NORMAL);
        assert_eq!(block_gap_lines(&collapsed_thought, &prose), GAP_NORMAL);
        assert_eq!(block_gap_lines(&prose, &user), GAP_SECTION);
        assert_eq!(block_gap_lines(&tool, &user), GAP_SECTION);
    }
}
