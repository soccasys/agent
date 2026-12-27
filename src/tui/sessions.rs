//! Dedicated full-screen TUI session manager (`agent sessions`).
//!
//! Operates completely offline against [`SessionStore`] across all workspaces, supporting:
//! - Flat newest-first browsing with workspace badge, size, turns, and status (`active`/`interrupted`/`missing`)
//! - Live substring search (`/`) across title, ID, workspace path, and model
//! - Scope toggle (`w`: all workspaces vs current workspace) and sort cycling (`s`: recent/size/workspace/turns)
//! - Inline custom title editing (`r`) persisted to `meta.json` and `events.jsonl`
//! - Multi-select (`Space`, `a`), bulk delete (`d`/`Delete` + confirm), and orphan/retention prune (`p` + confirm)
//! - Direct resume (`Enter`) returning [`SessionsTuiOutcome::Resume`] so `main.rs` seamlessly launches the agent TUI

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Duration, Instant};

use crossterm::event::{
    Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers, MouseButton, MouseEvent,
    MouseEventKind,
};
use futures_util::StreamExt;
use ratatui::Frame;
use ratatui::layout::{Constraint, Direction, Layout, Position, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{
    Block, Paragraph, Scrollbar, ScrollbarOrientation, ScrollbarState,
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::session::{
    PrunePlan, SessionError, SessionStore, SessionSummary, format_bytes_compact,
    format_utc_compact, format_utc_short, normalize_custom_title, plan_prune_sessions,
    unix_now_secs,
};
use crate::theme;
use crate::tui::layout::{
    CARD_PAD_RIGHT, COMPACT_HEIGHT_THRESHOLD, MIN_TERMINAL_HEIGHT, MIN_TERMINAL_WIDTH, PageGrid,
    TEXT_RAIL_OFFSET,
};
use crate::tui::{TerminalGuard, install_panic_hook, write_terminal_title};

const TOAST_TTL: Duration = Duration::from_secs(4);
const ROW_HIGHLIGHT_BG: Color = Color::Rgb(34, 38, 52);
const ROW_MARKED_BG: Color = Color::Rgb(22, 26, 36);

/// Unique identifier for a session across workspaces.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct SessionKey {
    pub workspace: PathBuf,
    pub id: String,
}

impl SessionKey {
    pub fn from_summary(s: &SessionSummary) -> Self {
        Self {
            workspace: s.workspace.clone(),
            id: s.id.clone(),
        }
    }
}

/// Active workspace filter scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkspaceScope {
    All,
    Current,
}

impl WorkspaceScope {
    pub fn toggle(self) -> Self {
        match self {
            Self::All => Self::Current,
            Self::Current => Self::All,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::All => "All workspaces",
            Self::Current => "Current workspace",
        }
    }
}

/// Sort criterion for the session list.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SortOrder {
    Recent,
    Size,
    Workspace,
    Turns,
}

impl SortOrder {
    pub fn next(self) -> Self {
        match self {
            Self::Recent => Self::Size,
            Self::Size => Self::Workspace,
            Self::Workspace => Self::Turns,
            Self::Turns => Self::Recent,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Recent => "recent",
            Self::Size => "size",
            Self::Workspace => "workspace",
            Self::Turns => "turns",
        }
    }
}

/// Active interaction mode in the session manager TUI.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionsMode {
    Normal,
    Search,
    Rename {
        key: SessionKey,
        original_title: String,
        input: String,
        cursor: usize,
    },
    ConfirmDelete {
        targets: Vec<SessionSummary>,
    },
    ConfirmPrune {
        plan: PrunePlan,
        scope: WorkspaceScope,
    },
}

/// Pure side-effect action emitted by [`SessionsApp`] input handlers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionsAction {
    None,
    Resume {
        workspace: PathBuf,
        session_id: String,
    },
    Follow {
        workspace: PathBuf,
        session_id: String,
    },
    Learn {
        workspace: PathBuf,
        session_id: String,
    },
    Rename {
        workspace: PathBuf,
        session_id: String,
        new_title: String,
    },
    DeleteBatch {
        targets: Vec<(PathBuf, String)>,
        is_prune: bool,
    },
    Refresh,
    Quit,
}

/// Terminal outcome of [`run_sessions_tui`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionsTuiOutcome {
    Quit,
    Resume {
        workspace: PathBuf,
        session_id: String,
    },
    Follow {
        workspace: PathBuf,
        session_id: String,
    },
    Learn {
        workspace: PathBuf,
        session_id: String,
    },
}

/// Pure state container for the dedicated session manager TUI (fully testable headlessly).
pub struct SessionsApp {
    pub all_sessions: Vec<SessionSummary>,
    pub filtered_indices: Vec<usize>,
    pub selected_idx: usize,
    pub scroll_offset: usize,
    pub marked: HashSet<SessionKey>,
    pub scope: WorkspaceScope,
    pub sort_order: SortOrder,
    pub filter_query: String,
    pub filter_cursor: usize,
    pub mode: SessionsMode,
    pub current_workspace: PathBuf,
    pub home_dir: Option<PathBuf>,
    pub retention_max_sessions: usize,
    pub retention_max_age_days: Option<u64>,
    pub toast: Option<(String, Instant)>,
    pub list_area: Rect,
    pub visible_slots: usize,
    pub item_stride: usize,
    pub dirty: bool,
}

impl SessionsApp {
    pub fn new(
        sessions: Vec<SessionSummary>,
        current_workspace: PathBuf,
        home_dir: Option<PathBuf>,
        start_current_only: bool,
        retention_max_sessions: usize,
        retention_max_age_days: Option<u64>,
    ) -> Self {
        let scope = if start_current_only {
            WorkspaceScope::Current
        } else {
            WorkspaceScope::All
        };
        let mut app = Self {
            all_sessions: sessions,
            filtered_indices: Vec::new(),
            selected_idx: 0,
            scroll_offset: 0,
            marked: HashSet::new(),
            scope,
            sort_order: SortOrder::Recent,
            filter_query: String::new(),
            filter_cursor: 0,
            mode: SessionsMode::Normal,
            current_workspace,
            home_dir,
            retention_max_sessions,
            retention_max_age_days,
            toast: None,
            list_area: Rect::default(),
            visible_slots: 1,
            item_stride: 3,
            dirty: true,
        };
        app.rebuild_view(None);
        app
    }

    pub fn terminal_title(&self) -> String {
        "sessions · agent".to_string()
    }

    pub fn set_toast(&mut self, msg: impl Into<String>) {
        self.toast = Some((msg.into(), Instant::now()));
        self.dirty = true;
    }

    pub fn expire_toast(&mut self) {
        if let Some((_, ts)) = &self.toast
            && ts.elapsed() >= TOAST_TTL
        {
            self.toast = None;
            self.dirty = true;
        }
    }

    /// Replace the backing session list (after refresh, rename, or delete) while preserving
    /// cursor focus on the same session when still present.
    pub fn set_sessions(&mut self, sessions: Vec<SessionSummary>) {
        let preserve = self.current_item().map(SessionKey::from_summary);
        let idle_keys: HashSet<SessionKey> = sessions
            .iter()
            .filter(|s| !s.active)
            .map(SessionKey::from_summary)
            .collect();
        self.marked.retain(|k| idle_keys.contains(k));
        self.all_sessions = sessions;
        self.rebuild_view(preserve.as_ref());
        self.dirty = true;
    }

    pub fn current_item(&self) -> Option<&SessionSummary> {
        self.filtered_indices
            .get(self.selected_idx)
            .and_then(|&idx| self.all_sessions.get(idx))
    }

    pub fn marked_count_and_bytes(&self) -> (usize, u64) {
        let mut count = 0usize;
        let mut bytes = 0u64;
        for s in &self.all_sessions {
            if !s.active && self.marked.contains(&SessionKey::from_summary(s)) {
                count += 1;
                bytes = bytes.saturating_add(s.size_bytes);
            }
        }
        (count, bytes)
    }

    pub fn total_visible_bytes(&self) -> u64 {
        self.filtered_indices
            .iter()
            .filter_map(|&idx| self.all_sessions.get(idx))
            .map(|s| s.size_bytes)
            .sum()
    }

    fn rebuild_view(&mut self, preserve_key: Option<&SessionKey>) {
        let needle = self.filter_query.trim().to_ascii_lowercase();
        let mut indices: Vec<usize> = self
            .all_sessions
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                if self.scope == WorkspaceScope::Current && s.workspace != self.current_workspace {
                    return false;
                }
                if needle.is_empty() {
                    return true;
                }
                let ws_str = s.workspace.to_string_lossy();
                let ws_tilde = abbreviate_home(&s.workspace, self.home_dir.as_deref());
                s.title.to_ascii_lowercase().contains(&needle)
                    || s.id.to_ascii_lowercase().contains(&needle)
                    || s.model.to_ascii_lowercase().contains(&needle)
                    || ws_str.to_ascii_lowercase().contains(&needle)
                    || ws_tilde.to_ascii_lowercase().contains(&needle)
            })
            .map(|(i, _)| i)
            .collect();

        let sort_order = self.sort_order;
        let sessions = &self.all_sessions;
        indices.sort_by(|&ai, &bi| {
            let a = &sessions[ai];
            let b = &sessions[bi];
            match sort_order {
                SortOrder::Recent => b
                    .updated_at
                    .cmp(&a.updated_at)
                    .then_with(|| b.id.cmp(&a.id)),
                SortOrder::Size => b
                    .size_bytes
                    .cmp(&a.size_bytes)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
                    .then_with(|| b.id.cmp(&a.id)),
                SortOrder::Workspace => a
                    .workspace
                    .cmp(&b.workspace)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
                    .then_with(|| b.id.cmp(&a.id)),
                SortOrder::Turns => b
                    .turn_count
                    .cmp(&a.turn_count)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
                    .then_with(|| b.id.cmp(&a.id)),
            }
        });

        self.filtered_indices = indices;
        if self.filtered_indices.is_empty() {
            self.selected_idx = 0;
            self.scroll_offset = 0;
            return;
        }

        if let Some(key) = preserve_key
            && let Some(pos) = self.filtered_indices.iter().position(|&idx| {
                let s = &self.all_sessions[idx];
                s.id == key.id && s.workspace == key.workspace
            })
        {
            self.selected_idx = pos;
        } else {
            self.selected_idx = self.selected_idx.min(self.filtered_indices.len() - 1);
        }
        self.ensure_selection_visible();
    }

    fn ensure_selection_visible(&mut self) {
        let total = self.filtered_indices.len();
        if total == 0 {
            self.scroll_offset = 0;
            return;
        }
        let slots = self.visible_slots.max(1);
        if self.selected_idx < self.scroll_offset {
            self.scroll_offset = self.selected_idx;
        } else if self.selected_idx >= self.scroll_offset + slots {
            self.scroll_offset = self.selected_idx + 1 - slots;
        }
        let max_scroll = total.saturating_sub(slots);
        self.scroll_offset = self.scroll_offset.min(max_scroll);
    }

    pub fn handle_key_event(&mut self, key: KeyEvent) -> SessionsAction {
        self.handle_key_event_at(key, unix_now_secs())
    }

    /// Deterministic key handler accepting an explicit Unix timestamp for testing prune logic.
    pub fn handle_key_event_at(&mut self, key: KeyEvent, now_secs: u64) -> SessionsAction {
        if key.kind == KeyEventKind::Release {
            return SessionsAction::None;
        }
        if key.code == KeyCode::Char('c') && key.modifiers.contains(KeyModifiers::CONTROL) {
            return SessionsAction::Quit;
        }

        self.dirty = true;
        match &self.mode {
            SessionsMode::Normal => self.handle_normal_key(key, now_secs),
            SessionsMode::Search => self.handle_search_key(key),
            SessionsMode::Rename { .. } => self.handle_rename_key(key),
            SessionsMode::ConfirmDelete { .. } => self.handle_confirm_delete_key(key),
            SessionsMode::ConfirmPrune { .. } => self.handle_confirm_prune_key(key),
        }
    }

    fn handle_normal_key(&mut self, key: KeyEvent, now_secs: u64) -> SessionsAction {
        let len = self.filtered_indices.len();
        let page = self.visible_slots.max(1);

        match (key.code, key.modifiers) {
            (KeyCode::Char('q'), KeyModifiers::NONE) => SessionsAction::Quit,
            (KeyCode::Esc, _) => {
                if !self.marked.is_empty() {
                    self.marked.clear();
                    self.set_toast("Cleared selection");
                    SessionsAction::None
                } else if !self.filter_query.is_empty() {
                    let preserve = self.current_item().map(SessionKey::from_summary);
                    self.filter_query.clear();
                    self.filter_cursor = 0;
                    self.rebuild_view(preserve.as_ref());
                    SessionsAction::None
                } else {
                    SessionsAction::Quit
                }
            }
            (KeyCode::Up, _) | (KeyCode::Char('k'), KeyModifiers::NONE) => {
                if self.selected_idx > 0 {
                    self.selected_idx -= 1;
                    self.ensure_selection_visible();
                }
                SessionsAction::None
            }
            (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::NONE) => {
                if self.selected_idx + 1 < len {
                    self.selected_idx += 1;
                    self.ensure_selection_visible();
                }
                SessionsAction::None
            }
            (KeyCode::PageUp, _) | (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
                self.selected_idx = self.selected_idx.saturating_sub(page);
                self.ensure_selection_visible();
                SessionsAction::None
            }
            (KeyCode::PageDown, _) | (KeyCode::Char('d'), KeyModifiers::CONTROL) => {
                if len > 0 {
                    self.selected_idx = (self.selected_idx + page).min(len - 1);
                    self.ensure_selection_visible();
                }
                SessionsAction::None
            }
            (KeyCode::Home, _) | (KeyCode::Char('g'), KeyModifiers::NONE) => {
                self.selected_idx = 0;
                self.ensure_selection_visible();
                SessionsAction::None
            }
            (KeyCode::End, _) | (KeyCode::Char('G'), KeyModifiers::SHIFT)
            | (KeyCode::Char('G'), KeyModifiers::NONE) => {
                if len > 0 {
                    self.selected_idx = len - 1;
                    self.ensure_selection_visible();
                }
                SessionsAction::None
            }
            (KeyCode::Char('/'), KeyModifiers::NONE) => {
                self.filter_cursor = self.filter_query.chars().count();
                self.mode = SessionsMode::Search;
                SessionsAction::None
            }
            (KeyCode::Char('w'), KeyModifiers::NONE) => {
                let preserve = self.current_item().map(SessionKey::from_summary);
                self.scope = self.scope.toggle();
                self.rebuild_view(preserve.as_ref());
                self.set_toast(format!("Scope: {}", self.scope.label()));
                SessionsAction::None
            }
            (KeyCode::Char('s'), KeyModifiers::NONE) => {
                let preserve = self.current_item().map(SessionKey::from_summary);
                self.sort_order = self.sort_order.next();
                self.rebuild_view(preserve.as_ref());
                self.set_toast(format!("Sorted by {}", self.sort_order.label()));
                SessionsAction::None
            }
            (KeyCode::Char(' '), KeyModifiers::NONE) => {
                if let Some(item) = self.current_item().cloned() {
                    if item.active {
                        self.set_toast("Cannot select an active session");
                    } else {
                        let key = SessionKey::from_summary(&item);
                        if !self.marked.remove(&key) {
                            self.marked.insert(key);
                        }
                    }
                }
                SessionsAction::None
            }
            (KeyCode::Char('a'), KeyModifiers::NONE) => {
                let visible_idle: Vec<SessionKey> = self
                    .filtered_indices
                    .iter()
                    .filter_map(|&idx| self.all_sessions.get(idx))
                    .filter(|s| !s.active)
                    .map(SessionKey::from_summary)
                    .collect();
                if visible_idle.is_empty() {
                    self.set_toast("No idle sessions visible to select");
                } else {
                    let all_marked = visible_idle.iter().all(|k| self.marked.contains(k));
                    if all_marked {
                        for k in &visible_idle {
                            self.marked.remove(k);
                        }
                        self.set_toast("Cleared visible selection");
                    } else {
                        let count = visible_idle.len();
                        for k in visible_idle {
                            self.marked.insert(k);
                        }
                        self.set_toast(format!("Selected {count} idle session(s)"));
                    }
                }
                SessionsAction::None
            }
            (KeyCode::Char('c'), KeyModifiers::NONE) => {
                if !self.marked.is_empty() {
                    self.marked.clear();
                    self.set_toast("Cleared selection");
                }
                SessionsAction::None
            }
            (KeyCode::Char('r'), KeyModifiers::NONE) => {
                if let Some(item) = self.current_item().cloned() {
                    if item.active {
                        self.set_toast("Cannot rename a session open in another process");
                    } else {
                        let initial = if item.title == "(untitled session)" {
                            String::new()
                        } else {
                            item.title.clone()
                        };
                        let cursor = initial.chars().count();
                        self.mode = SessionsMode::Rename {
                            key: SessionKey::from_summary(&item),
                            original_title: item.title,
                            input: initial,
                            cursor,
                        };
                    }
                }
                SessionsAction::None
            }
            (KeyCode::Char('d'), KeyModifiers::NONE) | (KeyCode::Delete, _) => {
                let targets = self.collect_delete_targets();
                if targets.is_empty() {
                    if self.current_item().is_some_and(|s| s.active) {
                        self.set_toast("Cannot delete a session open in another process");
                    }
                } else {
                    self.mode = SessionsMode::ConfirmDelete { targets };
                }
                SessionsAction::None
            }
            (KeyCode::Char('p'), KeyModifiers::NONE) => {
                let scoped: Vec<SessionSummary> = match self.scope {
                    WorkspaceScope::All => self.all_sessions.clone(),
                    WorkspaceScope::Current => self
                        .all_sessions
                        .iter()
                        .filter(|s| s.workspace == self.current_workspace)
                        .cloned()
                        .collect(),
                };
                let plan = plan_prune_sessions(
                    &scoped,
                    self.retention_max_sessions,
                    self.retention_max_age_days,
                    now_secs,
                );
                if plan.is_empty() {
                    self.set_toast("No orphaned or expired idle sessions to prune");
                } else {
                    self.mode = SessionsMode::ConfirmPrune {
                        plan,
                        scope: self.scope,
                    };
                }
                SessionsAction::None
            }
            (KeyCode::Char('f'), KeyModifiers::NONE) => {
                if let Some(item) = self.current_item() {
                    SessionsAction::Follow {
                        workspace: item.workspace.clone(),
                        session_id: item.id.clone(),
                    }
                } else {
                    SessionsAction::None
                }
            }
            (KeyCode::Char('l'), KeyModifiers::NONE) => {
                if let Some(item) = self.current_item() {
                    SessionsAction::Learn {
                        workspace: item.workspace.clone(),
                        session_id: item.id.clone(),
                    }
                } else {
                    SessionsAction::None
                }
            }
            (KeyCode::Char('R'), KeyModifiers::SHIFT)
            | (KeyCode::Char('R'), KeyModifiers::NONE)
            | (KeyCode::F(5), _) => SessionsAction::Refresh,
            (KeyCode::Enter, KeyModifiers::NONE) => {
                if let Some(item) = self.current_item() {
                    if item.active {
                        self.set_toast("Session is currently open in another agent process (press f to follow)");
                        SessionsAction::None
                    } else if !item.workspace_exists {
                        self.set_toast("Cannot resume: workspace directory no longer exists");
                        SessionsAction::None
                    } else {
                        SessionsAction::Resume {
                            workspace: item.workspace.clone(),
                            session_id: item.id.clone(),
                        }
                    }
                } else {
                    SessionsAction::None
                }
            }
            _ => SessionsAction::None,
        }
    }

    fn collect_delete_targets(&self) -> Vec<SessionSummary> {
        if !self.marked.is_empty() {
            return self
                .all_sessions
                .iter()
                .filter(|s| !s.active && self.marked.contains(&SessionKey::from_summary(s)))
                .cloned()
                .collect();
        }
        match self.current_item() {
            Some(item) if !item.active => vec![item.clone()],
            _ => Vec::new(),
        }
    }

    fn handle_search_key(&mut self, key: KeyEvent) -> SessionsAction {
        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                let preserve = self.current_item().map(SessionKey::from_summary);
                self.filter_query.clear();
                self.filter_cursor = 0;
                self.mode = SessionsMode::Normal;
                self.rebuild_view(preserve.as_ref());
            }
            (KeyCode::Enter, _) => {
                self.mode = SessionsMode::Normal;
            }
            (KeyCode::Up, _) => {
                self.mode = SessionsMode::Normal;
                if self.selected_idx > 0 {
                    self.selected_idx -= 1;
                    self.ensure_selection_visible();
                }
            }
            (KeyCode::Down, _) => {
                self.mode = SessionsMode::Normal;
                if self.selected_idx + 1 < self.filtered_indices.len() {
                    self.selected_idx += 1;
                    self.ensure_selection_visible();
                }
            }
            _ => {
                let changed = edit_single_line(&mut self.filter_query, &mut self.filter_cursor, key);
                if changed {
                    let preserve = self.current_item().map(SessionKey::from_summary);
                    self.rebuild_view(preserve.as_ref());
                }
            }
        }
        SessionsAction::None
    }

    fn handle_rename_key(&mut self, key: KeyEvent) -> SessionsAction {
        match (key.code, key.modifiers) {
            (KeyCode::Esc, _) => {
                self.mode = SessionsMode::Normal;
                SessionsAction::None
            }
            (KeyCode::Enter, _) => {
                let SessionsMode::Rename {
                    key: target_key,
                    original_title,
                    input,
                    ..
                } = std::mem::replace(&mut self.mode, SessionsMode::Normal)
                else {
                    return SessionsAction::None;
                };
                match normalize_custom_title(&input) {
                    Ok(normalized) if normalized == original_title => {
                        self.set_toast("Title unchanged");
                        SessionsAction::None
                    }
                    Ok(normalized) => SessionsAction::Rename {
                        workspace: target_key.workspace,
                        session_id: target_key.id,
                        new_title: normalized,
                    },
                    Err(err) => {
                        self.set_toast(err.to_string());
                        // Stay in rename mode so user can fix input.
                        let cursor = input.chars().count();
                        self.mode = SessionsMode::Rename {
                            key: target_key,
                            original_title,
                            input,
                            cursor,
                        };
                        SessionsAction::None
                    }
                }
            }
            _ => {
                if let SessionsMode::Rename { input, cursor, .. } = &mut self.mode {
                    edit_single_line(input, cursor, key);
                }
                SessionsAction::None
            }
        }
    }

    fn handle_confirm_delete_key(&mut self, key: KeyEvent) -> SessionsAction {
        match key.code {
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                let SessionsMode::ConfirmDelete { targets } =
                    std::mem::replace(&mut self.mode, SessionsMode::Normal)
                else {
                    return SessionsAction::None;
                };
                let pairs: Vec<(PathBuf, String)> = targets
                    .into_iter()
                    .map(|s| (s.workspace, s.id))
                    .collect();
                SessionsAction::DeleteBatch {
                    targets: pairs,
                    is_prune: false,
                }
            }
            KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                self.mode = SessionsMode::Normal;
                SessionsAction::None
            }
            _ => SessionsAction::None,
        }
    }

    fn handle_confirm_prune_key(&mut self, key: KeyEvent) -> SessionsAction {
        match key.code {
            KeyCode::Enter | KeyCode::Char('y') | KeyCode::Char('Y') => {
                let SessionsMode::ConfirmPrune { plan, .. } =
                    std::mem::replace(&mut self.mode, SessionsMode::Normal)
                else {
                    return SessionsAction::None;
                };
                SessionsAction::DeleteBatch {
                    targets: plan.all_targets(),
                    is_prune: true,
                }
            }
            KeyCode::Esc | KeyCode::Char('n') | KeyCode::Char('N') => {
                self.mode = SessionsMode::Normal;
                SessionsAction::None
            }
            _ => SessionsAction::None,
        }
    }

    pub fn handle_paste(&mut self, text: &str) {
        let sanitized: String = text
            .chars()
            .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
            .filter(|c| !c.is_control())
            .collect();
        if sanitized.is_empty() {
            return;
        }
        match &mut self.mode {
            SessionsMode::Search => {
                insert_str_at_char(&mut self.filter_query, &mut self.filter_cursor, &sanitized);
                let preserve = self.current_item().map(SessionKey::from_summary);
                self.rebuild_view(preserve.as_ref());
                self.dirty = true;
            }
            SessionsMode::Rename { input, cursor, .. } => {
                insert_str_at_char(input, cursor, &sanitized);
                self.dirty = true;
            }
            _ => {}
        }
    }

    pub fn handle_mouse_event(&mut self, mouse: MouseEvent) -> SessionsAction {
        if !matches!(self.mode, SessionsMode::Normal) {
            return SessionsAction::None;
        }
        let len = self.filtered_indices.len();
        if len == 0 {
            return SessionsAction::None;
        }
        match mouse.kind {
            MouseEventKind::ScrollUp => {
                if self.selected_idx > 0 {
                    self.selected_idx -= 1;
                    self.ensure_selection_visible();
                    self.dirty = true;
                }
            }
            MouseEventKind::ScrollDown => {
                if self.selected_idx + 1 < len {
                    self.selected_idx += 1;
                    self.ensure_selection_visible();
                    self.dirty = true;
                }
            }
            MouseEventKind::Down(MouseButton::Left) => {
                let area = self.list_area;
                if mouse.column >= area.x
                    && mouse.column < area.x + area.width
                    && mouse.row >= area.y
                    && mouse.row < area.y + area.height
                {
                    let rel_y = (mouse.row - area.y) as usize;
                    let stride = self.item_stride.max(2);
                    // Ignore clicks on the blank separator row between items.
                    if rel_y % stride < 2 {
                        let target = self.scroll_offset + (rel_y / stride);
                        if target < len {
                            self.selected_idx = target;
                            self.ensure_selection_visible();
                            self.dirty = true;
                        }
                    }
                }
            }
            _ => {}
        }
        SessionsAction::None
    }
}

/// Edit a single-line text buffer at char index `cursor`. Returns `true` if `buf` changed.
fn edit_single_line(buf: &mut String, cursor: &mut usize, key: KeyEvent) -> bool {
    let char_len = buf.chars().count();
    *cursor = (*cursor).min(char_len);

    match (key.code, key.modifiers) {
        (KeyCode::Left, _) => {
            *cursor = cursor.saturating_sub(1);
            false
        }
        (KeyCode::Right, _) => {
            if *cursor < char_len {
                *cursor += 1;
            }
            false
        }
        (KeyCode::Home, _) | (KeyCode::Char('a'), KeyModifiers::CONTROL) => {
            *cursor = 0;
            false
        }
        (KeyCode::End, _) | (KeyCode::Char('e'), KeyModifiers::CONTROL) => {
            *cursor = char_len;
            false
        }
        (KeyCode::Char('u'), KeyModifiers::CONTROL) => {
            if *cursor == 0 {
                return false;
            }
            let byte_idx = char_to_byte_idx(buf, *cursor);
            buf.drain(..byte_idx);
            *cursor = 0;
            true
        }
        (KeyCode::Char('w'), KeyModifiers::CONTROL) => {
            if *cursor == 0 {
                return false;
            }
            let chars: Vec<char> = buf.chars().collect();
            let mut new_cur = *cursor;
            while new_cur > 0 && chars[new_cur - 1].is_whitespace() {
                new_cur -= 1;
            }
            while new_cur > 0 && !chars[new_cur - 1].is_whitespace() {
                new_cur -= 1;
            }
            let start = char_to_byte_idx(buf, new_cur);
            let end = char_to_byte_idx(buf, *cursor);
            buf.drain(start..end);
            *cursor = new_cur;
            true
        }
        (KeyCode::Backspace, _) => {
            if *cursor == 0 {
                return false;
            }
            let start = char_to_byte_idx(buf, *cursor - 1);
            let end = char_to_byte_idx(buf, *cursor);
            buf.drain(start..end);
            *cursor -= 1;
            true
        }
        (KeyCode::Delete, _) => {
            if *cursor >= char_len {
                return false;
            }
            let start = char_to_byte_idx(buf, *cursor);
            let end = char_to_byte_idx(buf, *cursor + 1);
            buf.drain(start..end);
            true
        }
        (KeyCode::Char(c), m)
            if !m.contains(KeyModifiers::CONTROL) && !m.contains(KeyModifiers::ALT) && !c.is_control() =>
        {
            let byte_idx = char_to_byte_idx(buf, *cursor);
            buf.insert(byte_idx, c);
            *cursor += 1;
            true
        }
        _ => false,
    }
}

fn insert_str_at_char(buf: &mut String, cursor: &mut usize, text: &str) {
    let char_len = buf.chars().count();
    *cursor = (*cursor).min(char_len);
    let byte_idx = char_to_byte_idx(buf, *cursor);
    buf.insert_str(byte_idx, text);
    *cursor += text.chars().count();
}

fn char_to_byte_idx(s: &str, char_idx: usize) -> usize {
    s.char_indices()
        .nth(char_idx)
        .map(|(b, _)| b)
        .unwrap_or(s.len())
}

// ============================================================================
// Rendering
// ============================================================================

/// Render the full-screen session manager TUI into `frame`.
pub fn draw_sessions(frame: &mut Frame, state: &mut SessionsApp) {
    let area = frame.area();
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_CANVAS)),
        area,
    );

    if area.width < MIN_TERMINAL_WIDTH || area.height < MIN_TERMINAL_HEIGHT {
        draw_min_size_guard(frame, area);
        return;
    }

    let grid = PageGrid::compute(area);
    let compact = area.height < COMPACT_HEIGHT_THRESHOLD;
    let top_margin = if compact { 0u16 } else { 1u16 };
    let show_search = matches!(state.mode, SessionsMode::Search) || !state.filter_query.is_empty();
    let search_h = if show_search { 1u16 } else { 0u16 };
    let mid_gap = if compact { 0u16 } else { 1u16 };
    let detail_h = if compact { 2u16 } else { 4u16 };
    let bottom_gap = if compact { 0u16 } else { 1u16 };

    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Length(top_margin),
            Constraint::Length(1),        // Header bar
            Constraint::Length(search_h), // Optional search bar
            Constraint::Length(mid_gap),  // Gap above list
            Constraint::Min(3),           // Main session list
            Constraint::Length(mid_gap),  // Gap above detail/action card
            Constraint::Length(detail_h), // Detail / rename / confirm card
            Constraint::Length(bottom_gap),
            Constraint::Length(1),        // Full-bleed status bar
        ])
        .split(area);

    let header_rect = grid.content_rect(chunks[1].y, chunks[1].height);
    draw_header(frame, state, header_rect);

    if show_search {
        let search_rect = grid.content_rect(chunks[2].y, chunks[2].height);
        draw_search_bar(frame, state, search_rect);
    }

    let list_rect = grid.content_rect(chunks[4].y, chunks[4].height);
    let scrollbar_rect = grid.scrollbar_rect(chunks[4].y, chunks[4].height);
    draw_session_list(frame, state, list_rect, scrollbar_rect);

    let detail_rect = grid.content_rect(chunks[6].y, chunks[6].height);
    draw_detail_card(frame, state, detail_rect);

    draw_status_bar(frame, state, grid, chunks[8]);
}

fn draw_min_size_guard(frame: &mut Frame, area: Rect) {
    let msg = format!(
        "Terminal too small ({}x{}). Minimum required: {}x{}.",
        area.width, area.height, MIN_TERMINAL_WIDTH, MIN_TERMINAL_HEIGHT
    );
    let y = area.y + area.height / 2;
    let rect = Rect {
        x: area.x,
        y,
        width: area.width,
        height: 1,
    };
    let line = Line::from(Span::styled(
        truncate_end(&msg, area.width as usize),
        Style::default()
            .fg(theme::ACCENT_YELLOW)
            .bg(theme::BG_CANVAS)
            .add_modifier(Modifier::BOLD),
    ));
    frame.render_widget(Paragraph::new(line), rect);
}

fn draw_header(frame: &mut Frame, state: &SessionsApp, rect: Rect) {
    let w = rect.width as usize;
    let visible_count = state.filtered_indices.len();
    let total_count = state.all_sessions.len();
    let total_bytes = format_bytes_compact(state.total_visible_bytes());
    let count_label = if visible_count == total_count && state.scope == WorkspaceScope::All {
        format!("{visible_count} · {total_bytes}")
    } else {
        format!("{visible_count}/{total_count} · {total_bytes}")
    };

    let scope_color = match state.scope {
        WorkspaceScope::All => theme::ACCENT_BLUE,
        WorkspaceScope::Current => theme::ACCENT_CODE,
    };

    let mut left_spans = vec![
        Span::styled(
            "Sessions",
            Style::default()
                .fg(theme::ACCENT_HEADING)
                .bg(theme::BG_CANVAS)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled("  ", Style::default().bg(theme::BG_CANVAS)),
        Span::styled(
            state.scope.label(),
            Style::default()
                .fg(scope_color)
                .bg(theme::BG_CANVAS)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            format!(" ({count_label})"),
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_CANVAS),
        ),
    ];

    let sort_pill = format!(" · sort: {}", state.sort_order.label());
    let left_w: usize = left_spans
        .iter()
        .map(|s| UnicodeWidthStr::width(s.content.as_ref()))
        .sum();
    let sort_w = UnicodeWidthStr::width(sort_pill.as_str());
    let mut used_w = left_w;
    if used_w + sort_w <= w {
        left_spans.push(Span::styled(
            sort_pill,
            Style::default().fg(theme::FG_DIM).bg(theme::BG_CANVAS),
        ));
        used_w += sort_w;
    }

    let (marked_count, marked_bytes) = state.marked_count_and_bytes();
    let right_text = if marked_count > 0 {
        format!(
            "{marked_count} selected ({})",
            format_bytes_compact(marked_bytes)
        )
    } else {
        "[w] scope  [s] sort  [/] search".to_string()
    };
    let right_color = if marked_count > 0 {
        theme::ACCENT_BLUE
    } else {
        theme::FG_DIM
    };
    let right_w = UnicodeWidthStr::width(right_text.as_str());
    if used_w + 2 + right_w <= w {
        let gap = w - used_w - right_w;
        left_spans.push(Span::styled(
            " ".repeat(gap),
            Style::default().bg(theme::BG_CANVAS),
        ));
        left_spans.push(Span::styled(
            right_text,
            Style::default().fg(right_color).bg(theme::BG_CANVAS),
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(left_spans)), rect);
}

fn draw_search_bar(frame: &mut Frame, state: &SessionsApp, rect: Rect) {
    let w = rect.width as usize;
    let is_editing = matches!(state.mode, SessionsMode::Search);
    let accent = if is_editing {
        theme::ACCENT_BLUE
    } else {
        theme::FG_DIM
    };

    let matches_label = format!(" {} matches ", state.filtered_indices.len());
    let matches_w = UnicodeWidthStr::width(matches_label.as_str());
    // Prefix: "┃ / " (4 cols) + right padding (1 col)
    let prefix_w = 4usize;
    let avail_input_w = w.saturating_sub(prefix_w + matches_w + 1).max(4);

    let (visible_query, cursor_col) =
        slice_input_for_viewport(&state.filter_query, state.filter_cursor, avail_input_w);
    let query_w = UnicodeWidthStr::width(visible_query.as_str());

    let mut spans = vec![
        Span::styled("┃ ", Style::default().fg(accent).bg(theme::BG_SURFACE)),
        Span::styled(
            "/ ",
            Style::default()
                .fg(theme::ACCENT_BLUE)
                .bg(theme::BG_SURFACE)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(
            visible_query,
            Style::default().fg(theme::FG_BRIGHT).bg(theme::BG_SURFACE),
        ),
    ];

    let used = prefix_w + query_w;
    if used + matches_w <= w {
        let pad = w - used - matches_w;
        spans.push(Span::styled(
            " ".repeat(pad),
            Style::default().bg(theme::BG_SURFACE),
        ));
        spans.push(Span::styled(
            matches_label,
            Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
        ));
    } else if used < w {
        spans.push(Span::styled(
            " ".repeat(w - used),
            Style::default().bg(theme::BG_SURFACE),
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), rect);

    if is_editing {
        let cx = rect.x + (prefix_w + cursor_col).min(w.saturating_sub(1)) as u16;
        frame.set_cursor_position(Position::new(cx, rect.y));
    }
}

fn draw_session_list(
    frame: &mut Frame,
    state: &mut SessionsApp,
    rect: Rect,
    scrollbar_rect: Rect,
) {
    state.list_area = rect;
    let stride = if rect.height >= 6 { 3usize } else { 2usize };
    state.item_stride = stride;
    let visible_slots = ((rect.height as usize) + (stride - 2)) / stride;
    state.visible_slots = visible_slots.max(1);
    state.ensure_selection_visible();

    if state.filtered_indices.is_empty() {
        draw_empty_state(frame, state, rect);
        return;
    }

    let w = rect.width as usize;
    let total = state.filtered_indices.len();
    let end = (state.scroll_offset + state.visible_slots).min(total);
    let mut lines: Vec<Line<'static>> = Vec::with_capacity(rect.height as usize);

    for view_idx in state.scroll_offset..end {
        if view_idx > state.scroll_offset && stride == 3 {
            lines.push(Line::from(Span::styled(
                " ".repeat(w),
                Style::default().bg(theme::BG_CANVAS),
            )));
        }

        let item = &state.all_sessions[state.filtered_indices[view_idx]];
        let is_selected = view_idx == state.selected_idx;
        let is_marked = !item.active && state.marked.contains(&SessionKey::from_summary(item));
        let is_current_ws = item.workspace == state.current_workspace;

        let row_bg = if is_selected {
            ROW_HIGHLIGHT_BG
        } else if is_marked {
            ROW_MARKED_BG
        } else {
            theme::BG_CANVAS
        };

        let (rail_ch, rail_fg) = if is_selected {
            ("┃ ", theme::ACCENT_HEADING)
        } else if is_marked {
            ("▎ ", theme::ACCENT_BLUE)
        } else {
            ("  ", theme::BG_CANVAS)
        };

        let (check_str, check_fg) = if item.active {
            ("[•] ", theme::ACCENT_YELLOW)
        } else if is_marked {
            ("[✓] ", theme::ACCENT_BLUE)
        } else {
            ("[ ] ", theme::FG_DIM)
        };

        let badge: Option<(&str, Color)> = if item.active {
            Some((" (active)", theme::ACCENT_YELLOW))
        } else if !item.workspace_exists {
            Some((" (missing)", theme::ACCENT_RED))
        } else if item.interrupted {
            Some((" (interrupted)", theme::ACCENT_YELLOW))
        } else {
            None
        };

        let meta_right = format!(
            "{}t · {} · {}",
            item.turn_count,
            format_bytes_compact(item.size_bytes),
            format_utc_short(item.updated_at)
        );
        let meta_w = UnicodeWidthStr::width(meta_right.as_str());
        let badge_w = badge.map_or(0, |(b, _)| UnicodeWidthStr::width(b));
        let prefix_w = 2 + 4; // rail (2) + checkbox (4)
        let right_pad = 1usize;

        let show_meta = w >= prefix_w + 10 + meta_w + 2 + right_pad;
        let reserved_right = if show_meta { meta_w + 2 + right_pad } else { right_pad };
        let show_badge = badge.is_some() && w >= prefix_w + 8 + badge_w + reserved_right;
        let title_budget = w
            .saturating_sub(prefix_w + if show_badge { badge_w } else { 0 } + reserved_right)
            .max(4);
        let title_display = truncate_end(&item.title, title_budget);
        let title_w = UnicodeWidthStr::width(title_display.as_str());

        let mut line1_spans = vec![
            Span::styled(
                rail_ch,
                Style::default()
                    .fg(rail_fg)
                    .bg(row_bg)
                    .add_modifier(Modifier::BOLD),
            ),
            Span::styled(check_str, Style::default().fg(check_fg).bg(row_bg)),
            Span::styled(
                title_display,
                Style::default()
                    .fg(if is_selected {
                        theme::FG_BRIGHT
                    } else {
                        theme::FG_PRIMARY
                    })
                    .bg(row_bg)
                    .add_modifier(if is_selected {
                        Modifier::BOLD
                    } else {
                        Modifier::empty()
                    }),
            ),
        ];

        let mut used1 = prefix_w + title_w;
        if show_badge && let Some((b_label, b_color)) = badge {
            line1_spans.push(Span::styled(b_label, Style::default().fg(b_color).bg(row_bg)));
            used1 += badge_w;
        }
        if show_meta {
            let gap = w.saturating_sub(used1 + meta_w + right_pad);
            line1_spans.push(Span::styled(" ".repeat(gap), Style::default().bg(row_bg)));
            line1_spans.push(Span::styled(
                meta_right,
                Style::default().fg(theme::FG_DIM).bg(row_bg),
            ));
            used1 += gap + meta_w;
        }
        if used1 < w {
            line1_spans.push(Span::styled(
                " ".repeat(w - used1),
                Style::default().bg(row_bg),
            ));
        }
        lines.push(Line::from(line1_spans));

        // Line 2: workspace · id · model
        let ws_display_full = abbreviate_home(&item.workspace, state.home_dir.as_deref());
        let id_part = format!(" · {}", item.id);
        let model_part = if item.model.is_empty() {
            String::new()
        } else {
            format!(" · {}", item.model)
        };
        let sub_indent = "    "; // align under title (4 spaces after 2-col rail)
        let sub_prefix_w = 2 + 4;
        let inner_avail = w.saturating_sub(sub_prefix_w + right_pad);

        let id_w = UnicodeWidthStr::width(id_part.as_str());
        let model_w = UnicodeWidthStr::width(model_part.as_str());
        let show_model = !model_part.is_empty() && inner_avail >= id_w + model_w + 14;
        let show_id = inner_avail >= id_w + 10;

        let tail_w = (if show_id { id_w } else { 0 }) + (if show_model { model_w } else { 0 });
        let ws_budget = inner_avail.saturating_sub(tail_w).max(8);
        let ws_short = truncate_start_path(&ws_display_full, ws_budget);
        let ws_w = UnicodeWidthStr::width(ws_short.as_str());

        let ws_color = if !item.workspace_exists {
            theme::ACCENT_RED
        } else if is_current_ws {
            theme::ACCENT_CODE
        } else if is_selected {
            theme::FG_PRIMARY
        } else {
            theme::FG_MUTED
        };

        let mut line2_spans = vec![
            Span::styled(rail_ch, Style::default().fg(rail_fg).bg(row_bg)),
            Span::styled(sub_indent, Style::default().bg(row_bg)),
            Span::styled(ws_short, Style::default().fg(ws_color).bg(row_bg)),
        ];
        let mut used2 = sub_prefix_w + ws_w;
        if show_id {
            line2_spans.push(Span::styled(
                id_part,
                Style::default().fg(theme::FG_DIM).bg(row_bg),
            ));
            used2 += id_w;
        }
        if show_model {
            line2_spans.push(Span::styled(
                model_part,
                Style::default().fg(theme::FG_DIM).bg(row_bg),
            ));
            used2 += model_w;
        }
        if used2 < w {
            line2_spans.push(Span::styled(
                " ".repeat(w - used2),
                Style::default().bg(row_bg),
            ));
        }
        lines.push(Line::from(line2_spans));
    }

    frame.render_widget(Paragraph::new(lines), rect);

    if total > state.visible_slots {
        let mut sb_state = ScrollbarState::new(total.saturating_sub(state.visible_slots) + 1)
            .position(state.scroll_offset);
        let scrollbar = Scrollbar::new(ScrollbarOrientation::VerticalRight)
            .begin_symbol(None)
            .end_symbol(None)
            .track_symbol(Some("│"))
            .thumb_symbol("┃")
            .track_style(Style::default().fg(Color::Rgb(36, 38, 46)).bg(theme::BG_CANVAS))
            .thumb_style(Style::default().fg(theme::FG_DIM).bg(theme::BG_CANVAS));
        frame.render_stateful_widget(scrollbar, scrollbar_rect, &mut sb_state);
    }
}

fn draw_empty_state(frame: &mut Frame, state: &SessionsApp, rect: Rect) {
    let (headline, hint) = if state.all_sessions.is_empty() {
        (
            "No saved sessions found.",
            "Start `agent` in any workspace to create a persisted session automatically.",
        )
    } else if !state.filter_query.is_empty() {
        (
            "No sessions match your search filter.",
            "Press Esc to clear the search filter, or / to refine it.",
        )
    } else {
        (
            "No saved sessions in the current workspace.",
            "Press w to view sessions across all workspaces.",
        )
    };

    let card_h = 4u16.min(rect.height);
    let y = rect.y + rect.height.saturating_sub(card_h) / 2;
    let card = Rect {
        x: rect.x,
        y,
        width: rect.width,
        height: card_h,
    };
    let w = card.width as usize;
    let inner_w = w.saturating_sub(TEXT_RAIL_OFFSET + CARD_PAD_RIGHT).max(4);

    let mut lines = Vec::new();
    if card_h >= 4 {
        lines.push(surface_rail_line(theme::FG_DIM, vec![], w, theme::BG_SURFACE));
    }
    lines.push(surface_rail_line(
        theme::ACCENT_HEADING,
        vec![Span::styled(
            truncate_end(headline, inner_w),
            Style::default()
                .fg(theme::FG_PRIMARY)
                .bg(theme::BG_SURFACE)
                .add_modifier(Modifier::BOLD),
        )],
        w,
        theme::BG_SURFACE,
    ));
    lines.push(surface_rail_line(
        theme::ACCENT_HEADING,
        vec![Span::styled(
            truncate_end(hint, inner_w),
            Style::default().fg(theme::FG_MUTED).bg(theme::BG_SURFACE),
        )],
        w,
        theme::BG_SURFACE,
    ));
    if card_h >= 4 {
        lines.push(surface_rail_line(theme::FG_DIM, vec![], w, theme::BG_SURFACE));
    }
    frame.render_widget(Paragraph::new(lines), card);
}

fn draw_detail_card(frame: &mut Frame, state: &SessionsApp, rect: Rect) {
    let w = rect.width as usize;
    let h = rect.height as usize;
    let inner_w = w.saturating_sub(TEXT_RAIL_OFFSET + CARD_PAD_RIGHT).max(4);
    let padded = h >= 4;

    match &state.mode {
        SessionsMode::Rename {
            key, input, cursor, ..
        } => {
            let accent = theme::ACCENT_CODE;
            let mut lines = Vec::new();
            if padded {
                lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
            }
            let title_label = format!("Rename title · {}", key.id);
            lines.push(surface_rail_line(
                accent,
                vec![Span::styled(
                    truncate_end(&title_label, inner_w),
                    Style::default()
                        .fg(theme::ACCENT_CODE)
                        .bg(theme::BG_SURFACE)
                        .add_modifier(Modifier::BOLD),
                )],
                w,
                theme::BG_SURFACE,
            ));

            let prefix = "> ";
            let input_avail = inner_w.saturating_sub(2).max(4);
            let (visible_in, cursor_col) = slice_input_for_viewport(input, *cursor, input_avail);
            let input_row_idx = lines.len();
            lines.push(surface_rail_line(
                accent,
                vec![
                    Span::styled(
                        prefix,
                        Style::default()
                            .fg(theme::ACCENT_CODE)
                            .bg(theme::BG_SURFACE)
                            .add_modifier(Modifier::BOLD),
                    ),
                    Span::styled(
                        visible_in,
                        Style::default()
                            .fg(theme::FG_BRIGHT)
                            .bg(theme::BG_SURFACE),
                    ),
                ],
                w,
                theme::BG_SURFACE,
            ));
            if padded {
                lines.push(surface_rail_line(
                    accent,
                    vec![Span::styled(
                        truncate_end("Enter save · Esc cancel", inner_w),
                        Style::default().fg(theme::FG_DIM).bg(theme::BG_SURFACE),
                    )],
                    w,
                    theme::BG_SURFACE,
                ));
            }
            frame.render_widget(Paragraph::new(lines), rect);
            let cx = rect.x + (TEXT_RAIL_OFFSET + 2 + cursor_col).min(w.saturating_sub(1)) as u16;
            let cy = rect.y + input_row_idx as u16;
            frame.set_cursor_position(Position::new(cx, cy));
        }
        SessionsMode::ConfirmDelete { targets } => {
            let accent = theme::ACCENT_RED;
            let total_bytes: u64 = targets.iter().map(|s| s.size_bytes).sum();
            let prompt = if targets.len() == 1 {
                let s = &targets[0];
                format!(
                    "Delete session \"{}\" ({})?",
                    truncate_end(&s.title, 44),
                    format_bytes_compact(s.size_bytes)
                )
            } else {
                format!(
                    "Delete {} selected sessions ({})?",
                    targets.len(),
                    format_bytes_compact(total_bytes)
                )
            };
            let sub = "Permanently deletes events.jsonl & image blobs.  Enter/y confirm · Esc cancel";
            let mut lines = Vec::new();
            if padded {
                lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
            }
            lines.push(surface_rail_line(
                accent,
                vec![Span::styled(
                    truncate_end(&prompt, inner_w),
                    Style::default()
                        .fg(theme::ACCENT_RED)
                        .bg(theme::BG_SURFACE)
                        .add_modifier(Modifier::BOLD),
                )],
                w,
                theme::BG_SURFACE,
            ));
            lines.push(surface_rail_line(
                accent,
                vec![Span::styled(
                    truncate_end(sub, inner_w),
                    Style::default().fg(theme::FG_MUTED).bg(theme::BG_SURFACE),
                )],
                w,
                theme::BG_SURFACE,
            ));
            if padded {
                lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
            }
            frame.render_widget(Paragraph::new(lines), rect);
        }
        SessionsMode::ConfirmPrune { plan, scope } => {
            let accent = theme::ACCENT_YELLOW;
            let mut reasons = Vec::new();
            if !plan.orphaned.is_empty() {
                reasons.push(format!("{} missing workspace", plan.orphaned.len()));
            }
            if !plan.expired.is_empty() {
                reasons.push(format!("{} expired/over-cap", plan.expired.len()));
            }
            let scope_tag = match scope {
                WorkspaceScope::All => "all workspaces",
                WorkspaceScope::Current => "current workspace",
            };
            let prompt = format!(
                "Prune {} idle session(s) in {scope_tag} ({} · {})?",
                plan.total_count(),
                reasons.join(", "),
                format_bytes_compact(plan.total_bytes())
            );
            let sub = "Active sessions are never deleted.  Enter/y confirm · Esc cancel";
            let mut lines = Vec::new();
            if padded {
                lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
            }
            lines.push(surface_rail_line(
                accent,
                vec![Span::styled(
                    truncate_end(&prompt, inner_w),
                    Style::default()
                        .fg(theme::ACCENT_YELLOW)
                        .bg(theme::BG_SURFACE)
                        .add_modifier(Modifier::BOLD),
                )],
                w,
                theme::BG_SURFACE,
            ));
            lines.push(surface_rail_line(
                accent,
                vec![Span::styled(
                    truncate_end(sub, inner_w),
                    Style::default().fg(theme::FG_MUTED).bg(theme::BG_SURFACE),
                )],
                w,
                theme::BG_SURFACE,
            ));
            if padded {
                lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
            }
            frame.render_widget(Paragraph::new(lines), rect);
        }
        SessionsMode::Normal | SessionsMode::Search => {
            if let Some(item) = state.current_item() {
                let accent = if item.active || item.interrupted {
                    theme::ACCENT_YELLOW
                } else if !item.workspace_exists {
                    theme::ACCENT_RED
                } else if item.workspace == state.current_workspace {
                    theme::ACCENT_CODE
                } else {
                    theme::ACCENT_BLUE
                };
                let ws_str = abbreviate_home(&item.workspace, state.home_dir.as_deref());
                let ws_note = if !item.workspace_exists {
                    "  (directory missing)"
                } else if item.workspace == state.current_workspace {
                    "  (current workspace)"
                } else {
                    ""
                };
                let ws_note_color = if !item.workspace_exists {
                    theme::ACCENT_RED
                } else {
                    theme::ACCENT_CODE
                };

                let turns_str = if item.turn_count == 1 {
                    "1 turn".to_string()
                } else {
                    format!("{} turns", item.turn_count)
                };
                let model_str = if item.model.is_empty() {
                    "unknown model"
                } else {
                    item.model.as_str()
                };
                let details = format!(
                    "{} · {} · {} · {} · updated {}",
                    item.id,
                    model_str,
                    turns_str,
                    format_bytes_compact(item.size_bytes),
                    format_utc_compact(item.updated_at)
                );

                let note_w = UnicodeWidthStr::width(ws_note);
                let ws_budget = inner_w.saturating_sub(note_w).max(8);
                let mut line1_spans = vec![Span::styled(
                    truncate_start_path(&ws_str, ws_budget),
                    Style::default()
                        .fg(theme::FG_BRIGHT)
                        .bg(theme::BG_SURFACE)
                        .add_modifier(Modifier::BOLD),
                )];
                if !ws_note.is_empty() && inner_w >= note_w + 8 {
                    line1_spans.push(Span::styled(
                        ws_note,
                        Style::default().fg(ws_note_color).bg(theme::BG_SURFACE),
                    ));
                }

                let mut lines = Vec::new();
                if padded {
                    lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
                }
                lines.push(surface_rail_line(accent, line1_spans, w, theme::BG_SURFACE));
                lines.push(surface_rail_line(
                    accent,
                    vec![Span::styled(
                        truncate_end(&details, inner_w),
                        Style::default().fg(theme::FG_MUTED).bg(theme::BG_SURFACE),
                    )],
                    w,
                    theme::BG_SURFACE,
                ));
                if padded {
                    lines.push(surface_rail_line(accent, vec![], w, theme::BG_SURFACE));
                }
                frame.render_widget(Paragraph::new(lines), rect);
            } else {
                let mut lines = Vec::new();
                for _ in 0..h {
                    lines.push(surface_rail_line(
                        theme::FG_DIM,
                        vec![],
                        w,
                        theme::BG_SURFACE,
                    ));
                }
                frame.render_widget(Paragraph::new(lines), rect);
            }
        }
    }
}

fn draw_status_bar(frame: &mut Frame, state: &SessionsApp, grid: PageGrid, band: Rect) {
    frame.render_widget(
        Block::default().style(Style::default().bg(theme::BG_STATUS)),
        band,
    );
    let inner = grid.content_rect(band.y, band.height);
    let w = inner.width as usize;

    let (left_text, left_color) = if let Some((msg, _)) = &state.toast {
        (msg.clone(), theme::ACCENT_YELLOW)
    } else {
        (
            abbreviate_home(&state.current_workspace, state.home_dir.as_deref()),
            theme::FG_MUTED,
        )
    };

    let right_full = match &state.mode {
        SessionsMode::Normal => {
            "Enter resume · f follow · l learn · Space sel · a all · r rename · d del · p prune · q quit"
        }
        SessionsMode::Search => "Type to filter · Enter apply · Esc clear",
        SessionsMode::Rename { .. } => "Enter save · Esc cancel",
        SessionsMode::ConfirmDelete { .. } | SessionsMode::ConfirmPrune { .. } => {
            "Enter/y confirm · Esc/n cancel"
        }
    };
    let right_short = match &state.mode {
        SessionsMode::Normal => "Enter res · f fol · l learn · r ren · d del · p prune · q quit",
        SessionsMode::Search => "Enter apply · Esc clear",
        SessionsMode::Rename { .. } => "Enter save · Esc cancel",
        SessionsMode::ConfirmDelete { .. } | SessionsMode::ConfirmPrune { .. } => {
            "y confirm · n cancel"
        }
    };

    let right_label = if UnicodeWidthStr::width(right_full) + 12 <= w {
        right_full
    } else if UnicodeWidthStr::width(right_short) + 6 <= w {
        right_short
    } else {
        ""
    };
    let right_w = UnicodeWidthStr::width(right_label);
    let left_budget = if right_w > 0 {
        w.saturating_sub(right_w + 2)
    } else {
        w
    };
    let left_shown = truncate_end(&left_text, left_budget);
    let left_w = UnicodeWidthStr::width(left_shown.as_str());

    let mut spans = vec![Span::styled(
        left_shown,
        Style::default().fg(left_color).bg(theme::BG_STATUS),
    )];
    if right_w > 0 {
        let gap = w.saturating_sub(left_w + right_w);
        spans.push(Span::styled(
            " ".repeat(gap),
            Style::default().bg(theme::BG_STATUS),
        ));
        spans.push(Span::styled(
            right_label,
            Style::default().fg(theme::FG_DIM).bg(theme::BG_STATUS),
        ));
    }

    frame.render_widget(Paragraph::new(Line::from(spans)), inner);
}

fn surface_rail_line(
    accent: Color,
    mut content: Vec<Span<'static>>,
    total_w: usize,
    bg: Color,
) -> Line<'static> {
    let mut spans = Vec::with_capacity(content.len() + 2);
    spans.push(Span::styled("┃ ", Style::default().fg(accent).bg(bg)));
    let mut used = 2usize;
    for sp in content.drain(..) {
        used += UnicodeWidthStr::width(sp.content.as_ref());
        spans.push(sp);
    }
    if used < total_w {
        spans.push(Span::styled(" ".repeat(total_w - used), Style::default().bg(bg)));
    }
    Line::from(spans)
}

fn abbreviate_home(path: &Path, home: Option<&Path>) -> String {
    if let Some(h) = home
        && let Ok(rel) = path.strip_prefix(h)
    {
        if rel.as_os_str().is_empty() {
            return "~".to_string();
        }
        return format!("~/{}", rel.display());
    }
    path.display().to_string()
}

fn truncate_end(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    if UnicodeWidthStr::width(s) <= max_cols {
        return s.to_string();
    }
    let mut out = String::new();
    let mut width = 0usize;
    let limit = max_cols.saturating_sub(1);
    for ch in s.chars() {
        let cw = ch.width().unwrap_or(0);
        if width + cw > limit {
            break;
        }
        out.push(ch);
        width += cw;
    }
    out.push('…');
    out
}

fn truncate_start_path(s: &str, max_cols: usize) -> String {
    if max_cols == 0 {
        return String::new();
    }
    if UnicodeWidthStr::width(s) <= max_cols {
        return s.to_string();
    }
    let limit = max_cols.saturating_sub(1);
    let chars: Vec<char> = s.chars().collect();
    let mut width = 0usize;
    let mut start = chars.len();
    for i in (0..chars.len()).rev() {
        let cw = chars[i].width().unwrap_or(0);
        if width + cw > limit {
            break;
        }
        width += cw;
        start = i;
    }
    let mut out = String::with_capacity(max_cols + 3);
    out.push('…');
    for ch in &chars[start..] {
        out.push(*ch);
    }
    out
}

/// Slice a single-line editable input to fit within `max_cols`, returning `(visible_text, cursor_col)`.
fn slice_input_for_viewport(input: &str, cursor_chars: usize, max_cols: usize) -> (String, usize) {
    if max_cols == 0 {
        return (String::new(), 0);
    }
    let chars: Vec<char> = input.chars().collect();
    let cur = cursor_chars.min(chars.len());
    // Compute display widths per char.
    let widths: Vec<usize> = chars.iter().map(|c| c.width().unwrap_or(0)).collect();
    let cursor_total_w: usize = widths[..cur].iter().sum();

    // Choose start char index so cursor stays visible within `max_cols - 1` (leaving 1 col for cursor at end).
    let target_offset = cursor_total_w.saturating_sub(max_cols.saturating_sub(1));
    let mut skipped_w = 0usize;
    let mut start_idx = 0usize;
    while start_idx < cur && skipped_w < target_offset {
        skipped_w += widths[start_idx];
        start_idx += 1;
    }

    let mut out = String::new();
    let mut used_w = 0usize;
    let mut cursor_col = 0usize;
    for i in start_idx..chars.len() {
        if i == cur {
            cursor_col = used_w;
        }
        let cw = widths[i];
        if used_w + cw > max_cols {
            break;
        }
        out.push(chars[i]);
        used_w += cw;
    }
    if cur == chars.len() {
        cursor_col = used_w.min(max_cols.saturating_sub(1));
    }
    (out, cursor_col)
}

// ============================================================================
// Async Event Loop Runner
// ============================================================================

/// Run the dedicated offline session manager TUI (`agent sessions`).
///
/// On [`SessionsTuiOutcome::Resume`] or [`SessionsTuiOutcome::Follow`], returns the live
/// [`TerminalGuard`] so the caller can transition seamlessly into the main TUI or follower
/// without leaving and re-entering the alternate screen.
pub async fn run_sessions_tui(
    store: Arc<dyn SessionStore>,
    current_workspace: PathBuf,
    start_current_only: bool,
) -> anyhow::Result<(SessionsTuiOutcome, Option<TerminalGuard>)> {
    let initial_sessions = store.list_all_sessions()?;
    let (max_per_ws, max_age_days) = store.retention_limits();
    let home_dir = std::env::var_os("HOME").map(PathBuf::from);

    install_panic_hook();
    let mut state = SessionsApp::new(
        initial_sessions,
        current_workspace,
        home_dir,
        start_current_only,
        max_per_ws,
        max_age_days,
    );
    let mut guard = TerminalGuard::enter()?;

    let mut last_drawn_size = Some(
        guard
            .terminal
            .draw(|f| draw_sessions(f, &mut state))?
            .area
            .as_size(),
    );
    let _ = write_terminal_title(&state.terminal_title());
    state.dirty = false;

    let mut term_events = EventStream::new();
    let mut toast_tick = tokio::time::interval(Duration::from_millis(200));
    toast_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    let mut sigterm =
        tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
    let mut sighup = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok();

    let outcome = loop {
        tokio::select! {
            _ = async {
                match &mut sigterm {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {
                break SessionsTuiOutcome::Quit;
            }
            _ = async {
                match &mut sighup {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => {
                break SessionsTuiOutcome::Quit;
            }
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        match state.handle_key_event(key) {
                            SessionsAction::None => {}
                            SessionsAction::Resume { workspace, session_id } => {
                                state.set_toast(format!("Resuming session {session_id}…"));
                                let _ = guard.terminal.draw(|f| draw_sessions(f, &mut state));
                                break SessionsTuiOutcome::Resume { workspace, session_id };
                            }
                            SessionsAction::Follow { workspace, session_id } => {
                                state.set_toast(format!("Opening follower for {session_id}…"));
                                let _ = guard.terminal.draw(|f| draw_sessions(f, &mut state));
                                break SessionsTuiOutcome::Follow { workspace, session_id };
                            }
                            SessionsAction::Learn { workspace, session_id } => {
                                state.set_toast(format!("Opening learn mode for {session_id}…"));
                                let _ = guard.terminal.draw(|f| draw_sessions(f, &mut state));
                                break SessionsTuiOutcome::Learn { workspace, session_id };
                            }
                            SessionsAction::Rename { workspace, session_id, new_title } => {
                                match store.rename_session(&workspace, &session_id, &new_title) {
                                    Ok(saved) => {
                                        if let Ok(items) = store.list_all_sessions() {
                                            state.set_sessions(items);
                                        }
                                        state.set_toast(format!("Renamed to \"{saved}\""));
                                    }
                                    Err(err) => {
                                        state.set_toast(format!("Rename failed: {err}"));
                                    }
                                }
                            }
                            SessionsAction::DeleteBatch { targets, is_prune } => {
                                let mut deleted = 0usize;
                                let mut locked = 0usize;
                                let mut errors = 0usize;
                                for (ws, id) in targets {
                                    match store.delete_session(&ws, &id) {
                                        Ok(()) => deleted += 1,
                                        Err(SessionError::Locked(_)) => locked += 1,
                                        Err(_) => errors += 1,
                                    }
                                }
                                if let Ok(items) = store.list_all_sessions() {
                                    state.set_sessions(items);
                                }
                                let verb = if is_prune { "Pruned" } else { "Deleted" };
                                let mut msg = format!(
                                    "{verb} {deleted} session{}",
                                    if deleted == 1 { "" } else { "s" }
                                );
                                if locked > 0 {
                                    msg.push_str(&format!(" ({locked} skipped: active)"));
                                }
                                if errors > 0 {
                                    msg.push_str(&format!(" ({errors} failed)"));
                                }
                                state.set_toast(msg);
                            }
                            SessionsAction::Refresh => {
                                match store.list_all_sessions() {
                                    Ok(items) => {
                                        state.set_sessions(items);
                                        state.set_toast("Refreshed session list");
                                    }
                                    Err(err) => {
                                        state.set_toast(format!("Refresh failed: {err}"));
                                    }
                                }
                            }
                            SessionsAction::Quit => break SessionsTuiOutcome::Quit,
                        }
                        last_drawn_size = Some(
                            guard
                                .terminal
                                .draw(|f| draw_sessions(f, &mut state))?
                                .area
                                .as_size(),
                        );
                        state.dirty = false;
                    }
                    Some(Ok(Event::Paste(text))) => {
                        state.handle_paste(&text);
                        last_drawn_size = Some(
                            guard
                                .terminal
                                .draw(|f| draw_sessions(f, &mut state))?
                                .area
                                .as_size(),
                        );
                        state.dirty = false;
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        let _ = state.handle_mouse_event(mouse);
                        if state.dirty {
                            last_drawn_size = Some(
                                guard
                                    .terminal
                                    .draw(|f| draw_sessions(f, &mut state))?
                                    .area
                                    .as_size(),
                            );
                            state.dirty = false;
                        }
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        last_drawn_size = Some(
                            guard
                                .terminal
                                .draw(|f| draw_sessions(f, &mut state))?
                                .area
                                .as_size(),
                        );
                        state.dirty = false;
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break SessionsTuiOutcome::Quit,
                }
            }
            _ = toast_tick.tick() => {
                state.expire_toast();
                if state.dirty || crate::tui::terminal_size_changed(&guard, last_drawn_size) {
                    last_drawn_size = Some(
                        guard
                            .terminal
                            .draw(|f| draw_sessions(f, &mut state))?
                            .area
                            .as_size(),
                    );
                    state.dirty = false;
                }
            }
        }
    };

    match outcome {
        SessionsTuiOutcome::Quit => {
            drop(guard);
            Ok((SessionsTuiOutcome::Quit, None))
        }
        other => Ok((other, Some(guard))),
    }
}
