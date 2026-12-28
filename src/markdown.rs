use std::borrow::Cow;
use std::sync::OnceLock;

use pulldown_cmark::{CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use syntect::easy::HighlightLines;
use syntect::highlighting::{Style as SyntectStyle, Theme, ThemeSet};
use syntect::parsing::SyntaxSet;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::theme;

struct HighlightAssets {
    syntax_set: SyntaxSet,
    theme: Theme,
}

fn highlight_assets() -> &'static HighlightAssets {
    static ASSETS: OnceLock<HighlightAssets> = OnceLock::new();
    ASSETS.get_or_init(|| {
        let syntax_set = SyntaxSet::load_defaults_newlines();
        let theme_set = ThemeSet::load_defaults();
        let theme = theme_set
            .themes
            .get("base16-ocean.dark")
            .or_else(|| theme_set.themes.values().next())
            .cloned()
            .expect("syntect ships default themes");
        HighlightAssets { syntax_set, theme }
    })
}

/// Width- and state-keyed render cache for a single transcript block.
///
/// Supports two tiers plus bounded-memory line eviction:
/// - **Measured (`highlighted = false`):** Fast layout-only render (exact line counts and text,
///   skipping `syntect` regex highlighting for off-screen code blocks).
/// - **Highlighted (`highlighted = true`):** Full syntax-highlighted render used for blocks
///   overlapping the visible viewport. Once highlighted at a given `(width, collapsed, version)`,
///   subsequent measured queries reuse the highlighted lines without downgrading.
/// - **Height-only evicted (`has_lines = false`, `width != 0`):** Rendered `Vec<Line<'static>>`
///   dropped by LRU cache eviction while preserving the exact `line_count` for `(width, collapsed,
///   version)` so scrollbar math and height lookups stay exact with zero heap retention.
#[derive(Debug, Default, Clone)]
pub struct BlockRenderCache {
    width: u16,
    collapsed: bool,
    version: u64,
    highlighted: bool,
    line_count: usize,
    has_lines: bool,
    last_used_epoch: u64,
    lines: Vec<Line<'static>>,
}

impl BlockRenderCache {
    /// Return cached highlighted lines or render them via `render_fn`.
    pub fn get_or_render<F>(
        &mut self,
        width: u16,
        collapsed: bool,
        version: u64,
        render_fn: F,
    ) -> &[Line<'static>]
    where
        F: FnOnce(u16, bool) -> Vec<Line<'static>>,
    {
        if !self.has_lines
            || self.width != width
            || self.collapsed != collapsed
            || self.version != version
            || !self.highlighted
        {
            self.lines = render_fn(width, collapsed);
            self.width = width;
            self.collapsed = collapsed;
            self.version = version;
            self.highlighted = true;
            self.line_count = self.lines.len();
            self.has_lines = true;
        }
        &self.lines
    }

    /// Return cached lines (highlighted or measured) if key matches, or compute fast layout-only
    /// lines via `render_fn` without invoking syntax highlighting for off-screen blocks.
    pub fn get_or_render_measured<F>(
        &mut self,
        width: u16,
        collapsed: bool,
        version: u64,
        render_fn: F,
    ) -> &[Line<'static>]
    where
        F: FnOnce(u16, bool) -> Vec<Line<'static>>,
    {
        if !self.has_lines
            || self.width != width
            || self.collapsed != collapsed
            || self.version != version
        {
            self.lines = render_fn(width, collapsed);
            self.width = width;
            self.collapsed = collapsed;
            self.version = version;
            self.highlighted = false;
            self.line_count = self.lines.len();
            self.has_lines = true;
        }
        &self.lines
    }

    /// Unified cache lookup selecting either full syntax highlighting (`highlight_code = true`)
    /// or fast off-screen layout measurement (`highlight_code = false`, preserving any already
    /// highlighted entry at the same key).
    pub fn get_or_render_with_highlight<F>(
        &mut self,
        width: u16,
        collapsed: bool,
        version: u64,
        highlight_code: bool,
        render_fn: F,
    ) -> &[Line<'static>]
    where
        F: FnOnce(u16, bool, bool) -> Vec<Line<'static>>,
    {
        if highlight_code {
            self.get_or_render(width, collapsed, version, |w, c| render_fn(w, c, true))
        } else {
            self.get_or_render_measured(width, collapsed, version, |w, c| render_fn(w, c, false))
        }
    }

    /// Return the exact previously measured line count for `(width, collapsed, version)` if known,
    /// even after `evict_lines` has freed the materialized `Vec<Line<'static>>`.
    pub fn measured_height(&self, width: u16, collapsed: bool, version: u64) -> Option<usize> {
        if self.width != 0
            && self.width == width
            && self.collapsed == collapsed
            && self.version == version
        {
            Some(self.line_count)
        } else {
            None
        }
    }

    /// Whether rendered `Line` buffers are currently materialized in RAM.
    pub fn has_materialized_lines(&self) -> bool {
        self.has_lines
    }

    /// Drop materialized `Line` allocations to cap memory while preserving `measured_height`.
    pub fn evict_lines(&mut self) -> bool {
        if self.has_lines {
            self.lines = Vec::new();
            self.has_lines = false;
            self.highlighted = false;
            true
        } else {
            false
        }
    }

    /// Record the frame epoch in which this block was last rendered/inspected (for LRU eviction).
    pub fn touch(&mut self, epoch: u64) {
        self.last_used_epoch = epoch;
    }

    /// Last frame epoch in which this block was touched.
    pub fn last_used_epoch(&self) -> u64 {
        self.last_used_epoch
    }

    /// Whether the currently cached lines were rendered with full syntax highlighting.
    pub fn is_highlighted(&self) -> bool {
        self.width != 0 && self.has_lines && self.highlighted
    }

    pub fn invalidate(&mut self) {
        self.width = 0;
        self.highlighted = false;
        self.line_count = 0;
        self.has_lines = false;
        self.lines.clear();
    }
}

/// Stabilize incomplete streaming Markdown by virtually closing any open fenced code block
/// so `pulldown-cmark` and `syntect` render live code cleanly before the closing fence arrives.
pub fn stabilize_streaming_markdown(input: &str) -> Cow<'_, str> {
    let mut open_fence: Option<(char, usize)> = None;
    for line in input.lines() {
        let trimmed = line.trim_start();
        if let Some((fence_ch, fence_len)) = open_fence {
            let count = trimmed.chars().take_while(|&c| c == fence_ch).count();
            if count >= fence_len && trimmed[count..].trim().is_empty() {
                open_fence = None;
            }
        } else if trimmed.starts_with("```") {
            let count = trimmed.chars().take_while(|&c| c == '`').count();
            if !trimmed[count..].contains('`') {
                open_fence = Some(('`', count));
            }
        } else if trimmed.starts_with("~~~") {
            let count = trimmed.chars().take_while(|&c| c == '~').count();
            open_fence = Some(('~', count));
        }
    }

    if let Some((ch, len)) = open_fence {
        let mut owned = String::with_capacity(input.len() + len + 2);
        owned.push_str(input);
        if !owned.ends_with('\n') {
            owned.push('\n');
        }
        for _ in 0..len {
            owned.push(ch);
        }
        Cow::Owned(owned)
    } else {
        Cow::Borrowed(input)
    }
}

/// Render Markdown text into wrapped, styled `ratatui` lines constrained to `width` terminal columns.
pub fn render_markdown(input: &str, width: u16, streaming: bool) -> Vec<Line<'static>> {
    render_markdown_with_rail(input, width, 0, streaming)
}

/// Render Markdown text onto an elevated card surface background (`bg`), ensuring every rendered
/// line is padded to `width` columns and spans without an explicit card background adopt `bg`.
pub fn render_markdown_on_surface(input: &str, width: usize, bg: Color) -> Vec<Line<'static>> {
    render_markdown_on_surface_opts(input, width, bg, true)
}

/// Same as [`render_markdown_on_surface`], allowing callers to skip `syntect` highlighting during
/// off-screen layout measurement while keeping exact line counts and text.
pub fn render_markdown_on_surface_opts(
    input: &str,
    width: usize,
    bg: Color,
    highlight_code: bool,
) -> Vec<Line<'static>> {
    let width = width.max(10);
    let rendered = render_markdown_with_rail_opts(input, width as u16, 0, false, highlight_code);
    rendered
        .into_iter()
        .map(|line| {
            let spans: Vec<Span<'static>> = line
                .spans
                .into_iter()
                .map(|mut span| {
                    if span.style.bg.is_none() || span.style.bg == Some(theme::BG_CANVAS) {
                        span.style = span.style.bg(bg);
                    }
                    span
                })
                .collect();
            pad_surface_line(spans, width, bg)
        })
        .collect()
}

/// Render Markdown text inside a `width`-column container using a shared left/right text rail
/// (`rail_indent` columns for prose, headings, lists, tables, and rules), while full-bleed fenced
/// code blocks span `0..width` with their `▎` accent bar in the left gutter so code aligns on the
/// same reading rail as surrounding prose.
pub fn render_markdown_with_rail(
    input: &str,
    width: u16,
    rail_indent: usize,
    streaming: bool,
) -> Vec<Line<'static>> {
    render_markdown_with_rail_opts(input, width, rail_indent, streaming, true)
}

/// Same as [`render_markdown_with_rail`], with `highlight_code = false` skipping `syntect`
/// highlighting while preserving identical wrapping and line counts for off-screen layout passes.
pub fn render_markdown_with_rail_opts(
    input: &str,
    width: u16,
    rail_indent: usize,
    streaming: bool,
    highlight_code: bool,
) -> Vec<Line<'static>> {
    let width = width.max(10) as usize;
    let effective = if streaming {
        stabilize_streaming_markdown(input)
    } else {
        Cow::Borrowed(input)
    };

    let mut opts = Options::empty();
    opts.insert(Options::ENABLE_TABLES);
    opts.insert(Options::ENABLE_STRIKETHROUGH);
    opts.insert(Options::ENABLE_TASKLISTS);

    let parser = Parser::new_ext(&effective, opts);
    let mut renderer = MarkdownRenderer::new(width, rail_indent, highlight_code);
    for event in parser {
        renderer.handle_event(event);
    }
    renderer.finish()
}

/// Sanitize a single display line for terminal rendering: strips ANSI CSI/OSC escape sequences
/// and control characters (such as `\r`), and expands `\t` to spaces aligned to 4-column tab stops
/// so `unicode-width` layout measurements match `ratatui`'s cell buffer exactly.
pub fn sanitize_display_line(raw: &str) -> Cow<'_, str> {
    if !raw.chars().any(char::is_control) {
        return Cow::Borrowed(raw);
    }

    let mut out = String::with_capacity(raw.len());
    let mut col = 0usize;
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            match chars.peek().copied() {
                Some('[') => {
                    // ANSI CSI sequence: ESC [ <params/intermediates> <final 0x40..=0x7E>
                    chars.next();
                    for c in chars.by_ref() {
                        if ('@'..='~').contains(&c) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    // ANSI OSC sequence: ESC ] ... (BEL | ST)
                    chars.next();
                    while let Some(c) = chars.next() {
                        if c == '\x07' {
                            break;
                        }
                        if c == '\x1b' && chars.peek() == Some(&'\\') {
                            chars.next();
                            break;
                        }
                    }
                }
                Some(_) => {
                    // 2-byte ESC sequence (e.g. ESC =, ESC >, ESC c)
                    chars.next();
                }
                None => {}
            }
            continue;
        }
        if ch == '\t' {
            let spaces = 4 - (col % 4);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
            continue;
        }
        if ch.is_control() {
            continue;
        }
        out.push(ch);
        col += UnicodeWidthChar::width(ch).unwrap_or(0);
    }

    Cow::Owned(out)
}

/// Pad a styled `Line` to `width` columns using `bg` so elevated card surfaces stay rectangular.
pub fn pad_surface_line(mut spans: Vec<Span<'static>>, width: usize, bg: Color) -> Line<'static> {
    for span in &mut spans {
        if let Cow::Owned(clean) = sanitize_display_line(span.content.as_ref()) {
            span.content = Cow::Owned(clean);
        }
    }
    let used: usize = spans
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum();
    if used < width {
        spans.push(Span::styled(" ".repeat(width - used), Style::default().bg(bg)));
    }
    Line::from(spans)
}

/// Wrap plain text into styled `Line`s with an optional left prefix on every wrapped visual line.
pub fn wrap_plain_text(
    text: &str,
    width: usize,
    prefix: &str,
    prefix_style: Style,
    text_style: Style,
) -> Vec<Line<'static>> {
    wrap_plain_text_padded(text, width, 0, prefix, prefix_style, text_style)
}

/// Wrap plain text into styled `Line`s reserving `right_pad` columns of inner right padding
/// while still filling elevated card backgrounds (`text_style.bg`) across the full `width`.
pub fn wrap_plain_text_padded(
    text: &str,
    width: usize,
    right_pad: usize,
    prefix: &str,
    prefix_style: Style,
    text_style: Style,
) -> Vec<Line<'static>> {
    let width = width.max(8);
    let prefix_w = UnicodeWidthStr::width(prefix);
    let content_w = width.saturating_sub(prefix_w + right_pad).max(4);
    let mut out = Vec::new();

    if text.is_empty() {
        return out;
    }

    for raw_line in text.split('\n') {
        let wrapped = wrap_single_plain_line(raw_line, content_w);
        for chunk in wrapped {
            let mut spans = Vec::with_capacity(2);
            if !prefix.is_empty() {
                spans.push(Span::styled(prefix.to_string(), prefix_style));
            }
            spans.push(Span::styled(chunk, text_style));
            if let Some(bg) = text_style.bg {
                out.push(pad_surface_line(spans, width, bg));
            } else {
                out.push(Line::from(spans));
            }
        }
    }
    out
}

fn wrap_single_plain_line(line: &str, max_width: usize) -> Vec<String> {
    let clean = sanitize_display_line(line);
    if clean.is_empty() {
        return vec![String::new()];
    }
    let mut result = Vec::new();
    let mut current = String::new();
    let mut current_w = 0usize;

    for ch in clean.chars() {
        let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
        if current_w + ch_w > max_width && !current.is_empty() {
            result.push(std::mem::take(&mut current));
            current_w = 0;
        }
        current.push(ch);
        current_w += ch_w;
    }
    if !current.is_empty() {
        result.push(current);
    }
    result
}

#[derive(Clone)]
struct ListState {
    ordered: bool,
    next_index: u64,
}

#[derive(Default)]
struct TableState {
    headers: Vec<String>,
    rows: Vec<Vec<String>>,
    current_row: Vec<String>,
    current_cell: String,
    in_head: bool,
}

struct MarkdownRenderer {
    width: usize,
    rail_indent: usize,
    highlight_code: bool,
    lines: Vec<Line<'static>>,
    style_stack: Vec<Style>,
    inline_spans: Vec<Span<'static>>,
    blockquote_depth: usize,
    list_stack: Vec<ListState>,
    pending_list_marker: Option<String>,
    in_code_block: bool,
    code_lang: String,
    code_buffer: String,
    in_heading: Option<HeadingLevel>,
    link_url: Option<String>,
    table: Option<TableState>,
}

impl MarkdownRenderer {
    fn new(width: usize, rail_indent: usize, highlight_code: bool) -> Self {
        Self {
            width,
            rail_indent,
            highlight_code,
            lines: Vec::new(),
            style_stack: vec![Style::default().fg(theme::FG_PRIMARY)],
            inline_spans: Vec::new(),
            blockquote_depth: 0,
            list_stack: Vec::new(),
            pending_list_marker: None,
            in_code_block: false,
            code_lang: String::new(),
            code_buffer: String::new(),
            in_heading: None,
            link_url: None,
            table: None,
        }
    }

    /// Inner width available for prose/tables/rules after symmetric left/right rail margins.
    fn prose_width(&self) -> usize {
        self.width.saturating_sub(self.rail_indent * 2).max(8)
    }

    fn current_style(&self) -> Style {
        self.style_stack
            .last()
            .copied()
            .unwrap_or_else(|| Style::default().fg(theme::FG_PRIMARY))
    }

    fn push_style(&mut self, patch: Style) {
        let next = self.current_style().patch(patch);
        self.style_stack.push(next);
    }

    fn pop_style(&mut self) {
        if self.style_stack.len() > 1 {
            self.style_stack.pop();
        }
    }

    fn handle_event(&mut self, event: Event<'_>) {
        if let Some(table) = self.table.as_mut() {
            match event {
                Event::Start(Tag::TableHead) => {
                    table.in_head = true;
                    table.current_row.clear();
                    return;
                }
                Event::End(TagEnd::TableHead) => {
                    table.headers = std::mem::take(&mut table.current_row);
                    table.in_head = false;
                    return;
                }
                Event::Start(Tag::TableRow) => {
                    table.current_row.clear();
                    return;
                }
                Event::End(TagEnd::TableRow) => {
                    let row = std::mem::take(&mut table.current_row);
                    if table.in_head {
                        table.headers = row;
                    } else {
                        table.rows.push(row);
                    }
                    return;
                }
                Event::Start(Tag::TableCell) => {
                    table.current_cell.clear();
                    return;
                }
                Event::End(TagEnd::TableCell) => {
                    table
                        .current_row
                        .push(std::mem::take(&mut table.current_cell).trim().to_string());
                    return;
                }
                Event::Text(t) | Event::Code(t) => {
                    table.current_cell.push_str(&t);
                    return;
                }
                Event::SoftBreak | Event::HardBreak => {
                    table.current_cell.push(' ');
                    return;
                }
                Event::End(TagEnd::Table) => {
                    let finished = self.table.take().unwrap();
                    self.render_table(finished);
                    return;
                }
                _ => return,
            }
        }

        match event {
            Event::Start(tag) => self.start_tag(tag),
            Event::End(tag) => self.end_tag(tag),
            Event::Text(text) => {
                if self.in_code_block {
                    self.code_buffer.push_str(&text);
                } else {
                    self.inline_spans
                        .push(Span::styled(text.into_string(), self.current_style()));
                }
            }
            Event::Code(code) => {
                // Clean, borderless mint-green inline code with zero padding bloat.
                let style = self.current_style().fg(theme::ACCENT_CODE);
                self.inline_spans
                    .push(Span::styled(code.into_string(), style));
            }
            Event::SoftBreak => {
                if self.in_code_block {
                    self.code_buffer.push('\n');
                } else {
                    self.inline_spans
                        .push(Span::styled(" ".to_string(), self.current_style()));
                }
            }
            Event::HardBreak => {
                if self.in_code_block {
                    self.code_buffer.push('\n');
                } else {
                    self.flush_inline(false);
                }
            }
            Event::Rule => {
                self.flush_inline(false);
                self.ensure_blank_line();
                let rule = "─".repeat(self.prose_width().min(72));
                let mut spans = Vec::with_capacity(2);
                if self.rail_indent > 0 {
                    spans.push(Span::raw(" ".repeat(self.rail_indent)));
                }
                spans.push(Span::styled(rule, Style::default().fg(theme::FG_DIM)));
                self.lines.push(Line::from(spans));
                self.lines.push(Line::default());
            }
            Event::TaskListMarker(checked) => {
                let (marker, color) = if checked {
                    ("[x] ", theme::ACCENT_GREEN)
                } else {
                    ("[ ] ", theme::FG_MUTED)
                };
                self.inline_spans.push(Span::styled(
                    marker.to_string(),
                    Style::default().fg(color).add_modifier(Modifier::BOLD),
                ));
            }
            Event::Html(html) | Event::InlineHtml(html) => {
                self.inline_spans.push(Span::styled(
                    html.into_string(),
                    Style::default().fg(theme::FG_MUTED),
                ));
            }
            _ => {}
        }
    }

    fn start_tag(&mut self, tag: Tag<'_>) {
        match tag {
            Tag::Paragraph => {}
            Tag::Heading { level, .. } => {
                self.flush_inline(false);
                self.ensure_blank_line();
                self.in_heading = Some(level);
                let style = match level {
                    HeadingLevel::H1 | HeadingLevel::H2 | HeadingLevel::H3 => Style::default()
                        .fg(theme::ACCENT_HEADING)
                        .add_modifier(Modifier::BOLD),
                    _ => Style::default()
                        .fg(theme::FG_BRIGHT)
                        .add_modifier(Modifier::BOLD),
                };
                self.push_style(style);
            }
            Tag::BlockQuote(_) => {
                self.flush_inline(false);
                self.blockquote_depth += 1;
                self.push_style(
                    Style::default()
                        .fg(theme::FG_MUTED)
                        .add_modifier(Modifier::ITALIC),
                );
            }
            Tag::CodeBlock(kind) => {
                self.flush_inline(false);
                self.ensure_blank_line();
                self.in_code_block = true;
                self.code_buffer.clear();
                self.code_lang = match kind {
                    CodeBlockKind::Fenced(lang) => {
                        lang.split_whitespace().next().unwrap_or("").to_string()
                    }
                    CodeBlockKind::Indented => String::new(),
                };
            }
            Tag::List(start) => {
                self.flush_inline(false);
                self.list_stack.push(ListState {
                    ordered: start.is_some(),
                    next_index: start.unwrap_or(1),
                });
            }
            Tag::Item => {
                self.flush_inline(false);
                if let Some(top) = self.list_stack.last_mut() {
                    let marker = if top.ordered {
                        let m = format!("{}. ", top.next_index);
                        top.next_index += 1;
                        m
                    } else {
                        "- ".to_string()
                    };
                    self.pending_list_marker = Some(marker);
                }
            }
            Tag::Emphasis => {
                self.push_style(
                    Style::default()
                        .fg(theme::ACCENT_ITALIC)
                        .add_modifier(Modifier::ITALIC),
                );
            }
            Tag::Strong => {
                self.push_style(
                    Style::default()
                        .fg(theme::ACCENT_BOLD)
                        .add_modifier(Modifier::BOLD),
                );
            }
            Tag::Strikethrough => {
                self.push_style(
                    Style::default()
                        .fg(theme::FG_MUTED)
                        .add_modifier(Modifier::CROSSED_OUT),
                );
            }
            Tag::Link { dest_url, .. } => {
                self.link_url = Some(dest_url.into_string());
                self.push_style(
                    Style::default()
                        .fg(theme::ACCENT_LINK)
                        .add_modifier(Modifier::UNDERLINED),
                );
            }
            Tag::Table(_) => {
                self.flush_inline(false);
                self.ensure_blank_line();
                self.table = Some(TableState::default());
            }
            _ => {}
        }
    }

    fn end_tag(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => {
                let trailing_blank = self.list_stack.is_empty() && self.blockquote_depth == 0;
                self.flush_inline(trailing_blank);
            }
            TagEnd::Heading(_) => {
                self.flush_inline(true);
                self.pop_style();
                self.in_heading = None;
            }
            TagEnd::BlockQuote(_) => {
                self.flush_inline(false);
                self.blockquote_depth = self.blockquote_depth.saturating_sub(1);
                self.pop_style();
                if self.blockquote_depth == 0 {
                    self.ensure_blank_line();
                }
            }
            TagEnd::CodeBlock => {
                self.in_code_block = false;
                let lang = std::mem::take(&mut self.code_lang);
                let code = std::mem::take(&mut self.code_buffer);
                self.render_code_block(&lang, &code);
            }
            TagEnd::List(_) => {
                self.flush_inline(false);
                self.list_stack.pop();
                if self.list_stack.is_empty() {
                    self.ensure_blank_line();
                }
            }
            TagEnd::Item => {
                self.flush_inline(false);
            }
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                self.pop_style();
            }
            TagEnd::Link => {
                self.pop_style();
                if let Some(url) = self.link_url.take()
                    && !url.is_empty()
                {
                    self.inline_spans.push(Span::styled(
                        format!(" ({url})"),
                        Style::default().fg(theme::FG_MUTED),
                    ));
                }
            }
            _ => {}
        }
    }

    fn flush_inline(&mut self, add_blank_after: bool) {
        if self.inline_spans.is_empty() && self.pending_list_marker.is_none() {
            return;
        }
        let spans = std::mem::take(&mut self.inline_spans);
        let indent_depth = self.list_stack.len().saturating_sub(1);
        let mut first_prefix = Vec::new();
        let mut cont_prefix = Vec::new();

        if self.rail_indent > 0 {
            let rail = " ".repeat(self.rail_indent);
            first_prefix.push(Span::raw(rail.clone()));
            cont_prefix.push(Span::raw(rail));
        }

        for _ in 0..self.blockquote_depth {
            first_prefix.push(Span::styled("▎ ", Style::default().fg(theme::FG_DIM)));
            cont_prefix.push(Span::styled("▎ ", Style::default().fg(theme::FG_DIM)));
        }

        if indent_depth > 0 {
            let pad = "  ".repeat(indent_depth);
            first_prefix.push(Span::raw(pad.clone()));
            cont_prefix.push(Span::raw(pad));
        }

        if let Some(marker) = self.pending_list_marker.take() {
            let marker_w = UnicodeWidthStr::width(marker.as_str());
            first_prefix.push(Span::styled(
                marker,
                Style::default().fg(theme::ACCENT_LIST),
            ));
            cont_prefix.push(Span::raw(" ".repeat(marker_w)));
        }

        let wrap_limit = self.width.saturating_sub(self.rail_indent).max(8);
        let wrapped = wrap_styled_spans(spans, wrap_limit, &first_prefix, &cont_prefix);
        self.lines.extend(wrapped);

        if add_blank_after {
            self.lines.push(Line::default());
        }
    }

    /// Render a fenced code block as a clean elevated charcoal surface with a subtle left bar,
    /// symmetric inner padding (`padding: 1 2`), and no right-side border so mouse selection
    /// copies clean source code.
    fn render_code_block(&mut self, lang: &str, code: &str) {
        let bg = theme::BG_SURFACE;
        let bar_style = Style::default().fg(theme::FG_DIM).bg(bg);
        let right_pad = self.rail_indent.max(2);
        let inner_w = self.width.saturating_sub(2 + right_pad).max(8);

        self.lines.push(pad_surface_line(
            vec![Span::styled("▎", bar_style)],
            self.width,
            bg,
        ));
        if !lang.is_empty() {
            self.lines.push(pad_surface_line(
                vec![
                    Span::styled("▎ ", bar_style),
                    Span::styled(lang.to_string(), Style::default().fg(theme::FG_MUTED).bg(bg)),
                ],
                self.width,
                bg,
            ));
        }

        let code_lines: Vec<&str> = if code.is_empty() {
            vec![""]
        } else {
            code.lines().collect()
        };

        let mut highlighter = if self.highlight_code {
            let assets = highlight_assets();
            let syntax = if lang.is_empty() {
                assets.syntax_set.find_syntax_plain_text()
            } else {
                assets
                    .syntax_set
                    .find_syntax_by_token(lang)
                    .unwrap_or_else(|| assets.syntax_set.find_syntax_plain_text())
            };
            Some((HighlightLines::new(syntax, &assets.theme), &assets.syntax_set))
        } else {
            None
        };

        for raw_line in code_lines {
            let clean_line = sanitize_display_line(raw_line);
            let highlighted: Vec<Span<'static>> = if let Some((hl, syntax_set)) = &mut highlighter {
                match hl.highlight_line(clean_line.as_ref(), syntax_set) {
                    Ok(regions) => regions
                        .into_iter()
                        .map(|(st, txt)| Span::styled(txt.to_string(), syntect_to_ratatui(st, bg)))
                        .collect(),
                    Err(_) => vec![Span::styled(
                        clean_line.into_owned(),
                        Style::default().fg(theme::FG_PRIMARY).bg(bg),
                    )],
                }
            } else {
                vec![Span::styled(
                    clean_line.into_owned(),
                    Style::default().fg(theme::FG_PRIMARY).bg(bg),
                )]
            };

            let wrapped = wrap_code_spans(highlighted, inner_w, bg);
            for content_spans in wrapped {
                let mut row = Vec::with_capacity(content_spans.len() + 2);
                row.push(Span::styled("▎ ", bar_style));
                row.extend(content_spans);
                self.lines.push(pad_surface_line(row, self.width, bg));
            }
        }

        self.lines.push(pad_surface_line(
            vec![Span::styled("▎", bar_style)],
            self.width,
            bg,
        ));
        self.lines.push(Line::default());
    }

    /// Render a minimalist Markdown table with violet headers, subtle horizontal divider,
    /// and light vertical column separators (no bulky outer cage).
    fn render_table(&mut self, table: TableState) {
        let num_cols = table
            .headers
            .len()
            .max(table.rows.iter().map(Vec::len).max().unwrap_or(0));
        if num_cols == 0 {
            return;
        }

        let mut col_widths = vec![1usize; num_cols];
        for (i, h) in table.headers.iter().enumerate() {
            col_widths[i] = col_widths[i].max(UnicodeWidthStr::width(h.as_str()));
        }
        for row in &table.rows {
            for (i, c) in row.iter().enumerate() {
                if i < num_cols {
                    col_widths[i] = col_widths[i].max(UnicodeWidthStr::width(c.as_str()));
                }
            }
        }

        // Column separators " │ " take 3 columns between adjacent columns.
        let overhead = num_cols.saturating_sub(1) * 3;
        let budget = self.prose_width().saturating_sub(overhead).max(num_cols * 2);
        let total_content: usize = col_widths.iter().sum();
        if total_content > budget {
            let mut remaining = total_content - budget;
            while remaining > 0 {
                if let Some((idx, _)) = col_widths
                    .iter()
                    .enumerate()
                    .filter(|&(_, &w)| w > 2)
                    .max_by_key(|&(_, &w)| w)
                {
                    col_widths[idx] -= 1;
                    remaining -= 1;
                } else {
                    break;
                }
            }
        }

        let sep_style = Style::default().fg(theme::FG_DIM);
        let header_style = Style::default()
            .fg(theme::ACCENT_HEADING)
            .add_modifier(Modifier::BOLD);
        let cell_style = Style::default().fg(theme::FG_PRIMARY);

        if !table.headers.is_empty() {
            self.lines.extend(render_minimal_table_row(
                &table.headers,
                &col_widths,
                self.rail_indent,
                header_style,
                sep_style,
            ));
            let mut rule = String::new();
            for (i, &w) in col_widths.iter().enumerate() {
                rule.push_str(&"─".repeat(w));
                if i + 1 < col_widths.len() {
                    rule.push_str("─┼─");
                }
            }
            let mut rule_spans = Vec::with_capacity(2);
            if self.rail_indent > 0 {
                rule_spans.push(Span::raw(" ".repeat(self.rail_indent)));
            }
            rule_spans.push(Span::styled(rule, sep_style));
            self.lines.push(Line::from(rule_spans));
        }

        for row in &table.rows {
            self.lines.extend(render_minimal_table_row(
                row,
                &col_widths,
                self.rail_indent,
                cell_style,
                sep_style,
            ));
        }
        self.lines.push(Line::default());
    }

    fn ensure_blank_line(&mut self) {
        if let Some(last) = self.lines.last()
            && !last.spans.is_empty()
        {
            self.lines.push(Line::default());
        }
    }

    fn finish(mut self) -> Vec<Line<'static>> {
        self.flush_inline(false);
        if self.in_code_block {
            let lang = std::mem::take(&mut self.code_lang);
            let code = std::mem::take(&mut self.code_buffer);
            self.render_code_block(&lang, &code);
        }
        if let Some(table) = self.table.take() {
            self.render_table(table);
        }
        while self
            .lines
            .last()
            .is_some_and(|l| l.spans.is_empty() || l.width() == 0)
        {
            self.lines.pop();
        }
        self.lines
    }
}

fn render_minimal_table_row(
    cells: &[String],
    widths: &[usize],
    rail_indent: usize,
    cell_style: Style,
    sep_style: Style,
) -> Vec<Line<'static>> {
    let wrapped_cells: Vec<Vec<String>> = widths
        .iter()
        .enumerate()
        .map(|(i, &w)| {
            let text = cells.get(i).map(String::as_str).unwrap_or("");
            wrap_single_plain_line(text, w)
        })
        .collect();

    let row_height = wrapped_cells.iter().map(Vec::len).max().unwrap_or(1);
    let mut lines = Vec::with_capacity(row_height);

    for line_idx in 0..row_height {
        let mut spans = Vec::with_capacity(widths.len() * 2 + 1);
        if rail_indent > 0 {
            spans.push(Span::raw(" ".repeat(rail_indent)));
        }
        for (col_idx, &w) in widths.iter().enumerate() {
            let text = wrapped_cells[col_idx]
                .get(line_idx)
                .map(String::as_str)
                .unwrap_or("");
            let used = UnicodeWidthStr::width(text);
            let pad = w.saturating_sub(used);
            if col_idx + 1 < widths.len() {
                spans.push(Span::styled(
                    format!("{text}{}", " ".repeat(pad)),
                    cell_style,
                ));
                spans.push(Span::styled(" │ ", sep_style));
            } else {
                spans.push(Span::styled(text.to_string(), cell_style));
            }
        }
        lines.push(Line::from(spans));
    }
    lines
}

fn syntect_to_ratatui(st: SyntectStyle, bg: Color) -> Style {
    let mut out = Style::default()
        .fg(Color::Rgb(st.foreground.r, st.foreground.g, st.foreground.b))
        .bg(bg);
    if st
        .font_style
        .contains(syntect::highlighting::FontStyle::BOLD)
    {
        out = out.add_modifier(Modifier::BOLD);
    }
    if st
        .font_style
        .contains(syntect::highlighting::FontStyle::ITALIC)
    {
        out = out.add_modifier(Modifier::ITALIC);
    }
    out
}

fn wrap_code_spans(
    spans: Vec<Span<'static>>,
    max_width: usize,
    bg: Color,
) -> Vec<Vec<Span<'static>>> {
    let max_width = max_width.max(4);
    let mut rows: Vec<Vec<Span<'static>>> = Vec::new();
    let mut current_row: Vec<Span<'static>> = Vec::new();
    let mut row_w = 0usize;

    for span in spans {
        let style = span.style.bg(bg);
        let mut acc = String::new();
        for ch in span.content.chars() {
            let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
            if row_w + ch_w > max_width && (row_w > 0 || !acc.is_empty()) {
                if !acc.is_empty() {
                    current_row.push(Span::styled(std::mem::take(&mut acc), style));
                }
                rows.push(std::mem::take(&mut current_row));
                row_w = 0;
            }
            acc.push(ch);
            row_w += ch_w;
        }
        if !acc.is_empty() {
            current_row.push(Span::styled(acc, style));
        }
    }

    if !current_row.is_empty() || rows.is_empty() {
        rows.push(current_row);
    }
    rows
}

/// Word-aware Unicode-width wrapper over styled spans with distinct first-line & continuation prefixes.
fn wrap_styled_spans(
    spans: Vec<Span<'static>>,
    total_width: usize,
    first_prefix: &[Span<'static>],
    cont_prefix: &[Span<'static>],
) -> Vec<Line<'static>> {
    let first_pw: usize = first_prefix
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum();
    let cont_pw: usize = cont_prefix
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum();

    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut current: Vec<Span<'static>> = first_prefix.to_vec();
    let mut current_w = first_pw;
    let mut line_max = total_width.max(first_pw + 4);

    let mut tokens: Vec<(String, Style, bool)> = Vec::new();
    for span in spans {
        let style = span.style;
        let mut buf = String::new();
        let mut buf_is_ws: Option<bool> = None;
        for ch in span.content.chars() {
            let is_ws = ch.is_whitespace();
            if buf_is_ws == Some(is_ws) {
                buf.push(ch);
            } else {
                if let Some(prev_ws) = buf_is_ws {
                    tokens.push((std::mem::take(&mut buf), style, prev_ws));
                }
                buf.push(ch);
                buf_is_ws = Some(is_ws);
            }
        }
        if let Some(prev_ws) = buf_is_ws {
            tokens.push((buf, style, prev_ws));
        }
    }

    let mut is_first_line = true;

    for (tok, style, is_ws) in tokens {
        let tok_w = UnicodeWidthStr::width(tok.as_str());

        if is_ws {
            if current_w == if is_first_line { first_pw } else { cont_pw } && !is_first_line {
                continue;
            }
            if current_w + tok_w <= line_max {
                current.push(Span::styled(tok, style));
                current_w += tok_w;
            } else {
                lines.push(Line::from(std::mem::take(&mut current)));
                is_first_line = false;
                current = cont_prefix.to_vec();
                current_w = cont_pw;
                line_max = total_width.max(cont_pw + 4);
            }
            continue;
        }

        let avail_on_fresh = total_width.saturating_sub(cont_pw).max(4);
        if current_w + tok_w <= line_max {
            current.push(Span::styled(tok, style));
            current_w += tok_w;
        } else if tok_w <= avail_on_fresh {
            lines.push(Line::from(std::mem::take(&mut current)));
            is_first_line = false;
            current = cont_prefix.to_vec();
            current_w = cont_pw;
            line_max = total_width.max(cont_pw + 4);
            current.push(Span::styled(tok, style));
            current_w += tok_w;
        } else {
            let mut piece = String::new();
            for ch in tok.chars() {
                let ch_w = UnicodeWidthChar::width(ch).unwrap_or(0);
                if current_w + ch_w > line_max && (!piece.is_empty() || current_w > cont_pw) {
                    if !piece.is_empty() {
                        current.push(Span::styled(std::mem::take(&mut piece), style));
                    }
                    lines.push(Line::from(std::mem::take(&mut current)));
                    is_first_line = false;
                    current = cont_prefix.to_vec();
                    current_w = cont_pw;
                    line_max = total_width.max(cont_pw + 4);
                }
                piece.push(ch);
                current_w += ch_w;
            }
            if !piece.is_empty() {
                current.push(Span::styled(piece, style));
            }
        }
    }

    if !current.is_empty() {
        lines.push(Line::from(current));
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stabilizes_unclosed_code_fences_mid_stream() {
        let partial = "Here is code:\n```rust\nfn main() {\n    println!(\"hi\");";
        let stabilized = stabilize_streaming_markdown(partial);
        assert!(stabilized.ends_with("\n```"));

        let lines = render_markdown(partial, 60, true);
        let joined: String = lines
            .iter()
            .map(|l| l.to_string())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("rust"));
        assert!(joined.contains("println!"));
    }

    #[test]
    fn renders_tables_within_narrow_viewport_without_panicking() {
        let md = "| Column One | Column Two | Column Three |\n|---|---|---|\n| alpha value here | beta value here | gamma value here |";
        for width in [20, 40, 80, 120] {
            let lines = render_markdown(md, width, false);
            assert!(!lines.is_empty());
            for line in &lines {
                assert!(
                    line.width() <= width as usize,
                    "line exceeded width {width}: '{}' (w={})",
                    line,
                    line.width()
                );
            }
        }
    }

    #[test]
    fn streaming_prefixes_never_panic_and_converge() {
        let doc = "# Heading\n\nSome **bold** and `code` with [link](https://example.com).\n\n- item 1\n  - nested\n\n```rust\nlet x = 42;\n```\n\n| A | B |\n|---|---|\n| 1 | 2 |\n";
        for end in 0..=doc.len() {
            if doc.is_char_boundary(end) {
                let _ = render_markdown(&doc[..end], 60, true);
            }
        }
        let streamed_final = render_markdown(doc, 60, true);
        let oneshot_final = render_markdown(doc, 60, false);
        assert_eq!(streamed_final, oneshot_final);
    }

    #[test]
    fn block_cache_reuses_and_invalidates_on_width_change() {
        let mut cache = BlockRenderCache::default();
        let mut calls = 0;
        let _ = cache.get_or_render(80, false, 1, |w, _| {
            calls += 1;
            render_markdown("hello **world**", w, false)
        });
        let _ = cache.get_or_render(80, false, 1, |w, _| {
            calls += 1;
            render_markdown("hello **world**", w, false)
        });
        assert_eq!(calls, 1);
        let _ = cache.get_or_render(60, false, 1, |w, _| {
            calls += 1;
            render_markdown("hello **world**", w, false)
        });
        assert_eq!(calls, 2);
    }

    #[test]
    fn sanitizes_ansi_escapes_tabs_and_control_chars_with_exact_surface_width() {
        assert_eq!(
            sanitize_display_line("\x1b[31merror\x1b[0m\tmsg\r").as_ref(),
            "error   msg"
        );
        assert_eq!(
            sanitize_display_line("\tindented\x1b]0;title\x07").as_ref(),
            "    indented"
        );

        let lines = wrap_plain_text_padded(
            "\x1b[32mPASS\x1b[0m\tfoo\r",
            30,
            2,
            "▎ ",
            Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
            Style::default().fg(theme::FG_PRIMARY).bg(theme::BG_SURFACE),
        );
        assert_eq!(lines.len(), 1);
        let rendered = lines[0].to_string();
        assert!(!rendered.chars().any(char::is_control));
        assert!(rendered.contains("PASS    foo"));
        assert_eq!(lines[0].width(), 30);
    }

    #[test]
    fn render_markdown_on_surface_paints_surface_bg_and_pads_to_width() {
        let md = "Found two paths:\n- `src/auth/jwt.rs`\n- **cookie** sessions";
        let lines = render_markdown_on_surface(md, 48, theme::BG_SURFACE);
        assert!(lines.len() >= 3);
        let text: String = lines.iter().map(|l| l.to_string()).collect::<Vec<_>>().join("\n");
        assert!(text.contains("Found two paths:"));
        assert!(text.contains("src/auth/jwt.rs"));
        assert!(text.contains("cookie"));
        for line in &lines {
            assert_eq!(line.width(), 48);
            for span in &line.spans {
                assert_ne!(span.style.bg, None);
                assert_ne!(span.style.bg, Some(theme::BG_CANVAS));
            }
        }
    }

    #[test]
    fn measured_markdown_matches_highlighted_line_counts_and_text_exactly() {
        let doc = concat!(
            "# Summary\n\n",
            "Intro paragraph with **bold**, `inline`, and long wrapping prose.\n\n",
            "```rust\n",
            "pub fn compute_extremely_long_identifier_name(alpha: usize, beta: &str) -> Result<String, std::io::Error> {\n",
            "    // unicode comment: 日本語 café\n",
            "\tlet x = alpha * 42;\n",
            "    Ok(format!(\"{beta}:{x}\"))\n",
            "}\n",
            "```\n\n",
            "```python\n",
            "def greet(name):\n",
            "    return f'hello {name}'\n",
            "```\n",
        );

        for width in [36u16, 60, 80, 120] {
            let measured = render_markdown_with_rail_opts(doc, width, 2, false, false);
            let highlighted = render_markdown_with_rail_opts(doc, width, 2, false, true);
            assert_eq!(
                measured.len(),
                highlighted.len(),
                "line count diverged at width {width}"
            );
            for (i, (m, h)) in measured.iter().zip(highlighted.iter()).enumerate() {
                assert_eq!(
                    m.to_string(),
                    h.to_string(),
                    "line {i} text diverged at width {width}"
                );
            }
        }

        // Cache upgrades from measured -> highlighted without ever downgrading back.
        let mut cache = BlockRenderCache::default();
        let mut calls = 0;
        let _ = cache.get_or_render_with_highlight(80, false, 1, false, |w, _, hl| {
            calls += 1;
            render_markdown_with_rail_opts(doc, w, 2, false, hl)
        });
        assert!(!cache.is_highlighted());
        assert_eq!(calls, 1);

        let _ = cache.get_or_render_with_highlight(80, false, 1, true, |w, _, hl| {
            calls += 1;
            render_markdown_with_rail_opts(doc, w, 2, false, hl)
        });
        assert!(cache.is_highlighted());
        assert_eq!(calls, 2);

        // Subsequent measured lookup reuses the highlighted entry (no downgrade, no re-render).
        let _ = cache.get_or_render_with_highlight(80, false, 1, false, |w, _, hl| {
            calls += 1;
            render_markdown_with_rail_opts(doc, w, 2, false, hl)
        });
        assert!(cache.is_highlighted());
        assert_eq!(calls, 2);
    }

    #[test]
    fn block_cache_eviction_drops_lines_while_preserving_measured_height() {
        let mut cache = BlockRenderCache::default();
        let len = cache
            .get_or_render(80, false, 1, |w, _| {
                render_markdown("Line one.\n\nLine two with **bold**.", w, false)
            })
            .len();
        assert!(len >= 3);
        assert!(cache.has_materialized_lines());
        assert!(cache.is_highlighted());
        assert_eq!(cache.measured_height(80, false, 1), Some(len));

        cache.touch(42);
        assert_eq!(cache.last_used_epoch(), 42);
        assert!(cache.evict_lines());
        assert!(!cache.has_materialized_lines());
        assert!(!cache.is_highlighted());
        assert!(!cache.evict_lines());
        // Exact measured height survives eviction for the same key, misses on changed key.
        assert_eq!(cache.measured_height(80, false, 1), Some(len));
        assert_eq!(cache.measured_height(60, false, 1), None);
        assert_eq!(cache.measured_height(80, true, 1), None);
        assert_eq!(cache.measured_height(80, false, 2), None);

        // Re-rendering after eviction re-materializes lines cleanly.
        let len2 = cache
            .get_or_render(80, false, 1, |w, _| {
                render_markdown("Line one.\n\nLine two with **bold**.", w, false)
            })
            .len();
        assert_eq!(len2, len);
        assert!(cache.has_materialized_lines());
        assert!(cache.is_highlighted());
    }
}
