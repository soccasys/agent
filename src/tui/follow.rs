//! Lock-free read-only live TUI follower for saved or active session logs (`events.jsonl`).
//!
//! Reuses [`AppState`] and [`crate::tui::render::draw`] in read-only mode (hiding the composer
//! and question panels) and polls [`SessionLogFollower`] incrementally without touching `.lock`.

use std::path::PathBuf;
use std::time::Duration;

use crossterm::event::{Event, EventStream, KeyCode, KeyEvent, KeyEventKind, KeyModifiers};
use futures_util::{FutureExt, StreamExt};

use ratatui::layout::Size;

use crate::session::{SessionLogFollower, format_bytes_compact};
use crate::tui::app::{
    AppAction, AppState, FollowHeaderState, LoadEarlierRequest, NoticeKind,
};
use crate::tui::{
    TerminalGuard, draw_frame, install_panic_hook, terminal_size_changed, write_osc52_clipboard,
    write_terminal_title,
};

const FOLLOW_POLL_INTERVAL: Duration = Duration::from_millis(250);

/// Pure key/mouse handler for the read-only session follower (`true` => quit).
pub fn handle_follow_key(state: &mut AppState, key: KeyEvent) -> bool {
    if key.kind == KeyEventKind::Release {
        return false;
    }
    match (key.code, key.modifiers) {
        (KeyCode::Char('q'), KeyModifiers::NONE)
        | (KeyCode::Esc, _)
        | (KeyCode::Char('c'), KeyModifiers::CONTROL) => return true,
        (KeyCode::Up, _) | (KeyCode::Char('k'), KeyModifiers::NONE) => {
            state.scroll_up(1);
            if state.is_near_top_for_prefetch() {
                state
                    .pending_load_earlier
                    .get_or_insert(LoadEarlierRequest::PrefetchKeepPosition);
            }
        }
        (KeyCode::Down, _) | (KeyCode::Char('j'), KeyModifiers::NONE) => state.scroll_down(1),
        (KeyCode::PageUp, _) => {
            let page = state.last_viewport_height.saturating_sub(2).max(1);
            state.scroll_up(page);
            if state.is_near_top_for_prefetch() {
                state
                    .pending_load_earlier
                    .get_or_insert(LoadEarlierRequest::PrefetchKeepPosition);
            }
        }
        (KeyCode::PageDown, _) => {
            let page = state.last_viewport_height.saturating_sub(2).max(1);
            state.scroll_down(page);
        }
        (KeyCode::Home, _) | (KeyCode::Char('g'), KeyModifiers::NONE) => {
            state.scroll_to_top_or_request_older();
        }
        (KeyCode::End, _) | (KeyCode::Char('G'), _) => state.scroll_to_bottom(),
        (KeyCode::Char('t'), KeyModifiers::NONE) | (KeyCode::Char('t'), KeyModifiers::CONTROL) => {
            state.toggle_reasoning_blocks();
        }
        (KeyCode::Char('o'), KeyModifiers::NONE) | (KeyCode::Char('o'), KeyModifiers::CONTROL) => {
            state.toggle_tool_blocks();
        }
        _ => {}
    }
    false
}

/// Apply one incremental poll batch from [`SessionLogFollower`] onto a read-only [`AppState`].
pub fn apply_follow_poll(state: &mut AppState, follower: &mut SessionLogFollower) {
    match follower.poll() {
        Ok(batch) => {
            let header_changed = state
                .read_only_follow
                .as_ref()
                .map(|f| f.active != batch.active || f.earlier_bytes != batch.earlier_bytes)
                .unwrap_or(true);
            if header_changed {
                state.read_only_follow = Some(FollowHeaderState {
                    active: batch.active,
                    earlier_bytes: batch.earlier_bytes,
                });
                state.dirty = true;
            }
            for rec in batch.records {
                state.apply_session_record(rec);
            }
            for warn in batch.warnings {
                state.push_notice(NoticeKind::Warning, warn);
            }
        }
        Err(err) => {
            state.set_toast(format!("Follow read error: {err}"));
        }
    }
}

/// Service any pending backward history pagination request (from scroll-up near the top,
/// second `g`/`Home` press at row 0, or clicking the top "earlier history" banner).
pub fn apply_follow_load_older(state: &mut AppState, follower: &mut SessionLogFollower) -> bool {
    let Some(mode) = state.take_pending_load_earlier() else {
        return false;
    };
    if !follower.has_earlier_history() {
        if let Some(follow) = &mut state.read_only_follow {
            follow.earlier_bytes = 0;
        }
        return false;
    }
    match follower.load_older() {
        Ok(older) => {
            state.prepend_session_records(older.records, older.earlier_bytes, mode);
            for warn in older.warnings {
                state.push_notice(NoticeKind::Warning, warn);
            }
            if mode != LoadEarlierRequest::PrefetchKeepPosition {
                if older.earlier_bytes == 0 {
                    state.set_toast("Loaded all remaining session history");
                } else {
                    state.set_toast(format!(
                        "Loaded {} earlier ({} remaining)",
                        format_bytes_compact(older.loaded_bytes),
                        format_bytes_compact(older.earlier_bytes),
                    ));
                }
            }
            true
        }
        Err(err) => {
            state.set_toast(format!("Follow history read error: {err}"));
            false
        }
    }
}

/// Build an initialized read-only [`AppState`] for following a session directory.
pub fn new_follow_app_state(
    session_id: String,
    workspace_display: String,
    reasoning_expanded_default: bool,
    active: bool,
) -> AppState {
    let mut state = AppState::new(
        String::new(),
        String::new(),
        false,
        workspace_display,
        reasoning_expanded_default,
    );
    state.current_session_id = Some(session_id);
    state.read_only_follow = Some(FollowHeaderState {
        active,
        earlier_bytes: 0,
    });
    state
}

/// Run the live read-only TUI follower on `session_dir` until the user quits (`q`/`Esc`/`Ctrl+C`).
pub async fn run_follow_tui(
    session_dir: PathBuf,
    session_id: String,
    workspace_display: String,
    reasoning_expanded_default: bool,
    terminal_guard: Option<TerminalGuard>,
) -> anyhow::Result<()> {
    let mut follower = SessionLogFollower::open(session_dir)?;
    let initial_active = follower.is_active();
    let mut state = new_follow_app_state(
        session_id.clone(),
        workspace_display,
        reasoning_expanded_default,
        initial_active,
    );
    apply_follow_poll(&mut state, &mut follower);

    install_panic_hook();
    let mut guard = match terminal_guard {
        Some(existing) => existing,
        None => TerminalGuard::enter()?,
    };
    let mut last_drawn_size: Option<Size> = None;
    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
    let _ = write_terminal_title(&format!("agent follow · {session_id}"));
    state.dirty = false;

    let mut term_events = EventStream::new();
    let mut poll_tick = tokio::time::interval(FOLLOW_POLL_INTERVAL);
    poll_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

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
            } => break,
            _ = async {
                match &mut sighup {
                    Some(s) => { s.recv().await; }
                    None => std::future::pending::<()>().await,
                }
            } => break,
            maybe_term = term_events.next() => {
                match maybe_term {
                    Some(Ok(Event::Key(key))) => {
                        if handle_follow_key(&mut state, key) {
                            break;
                        }
                        apply_follow_load_older(&mut state, &mut follower);
                        if state.dirty {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    Some(Ok(Event::Mouse(mouse))) => {
                        if let AppAction::CopyClipboard(copied) = state.handle_mouse_event(mouse) {
                            let _ = write_osc52_clipboard(&copied);
                        }
                        apply_follow_load_older(&mut state, &mut follower);
                        let mut quit_requested = false;
                        for _ in 0..64 {
                            match term_events.next().now_or_never() {
                                Some(Some(Ok(Event::Mouse(next_mouse)))) => {
                                    if let AppAction::CopyClipboard(copied) =
                                        state.handle_mouse_event(next_mouse)
                                    {
                                        let _ = write_osc52_clipboard(&copied);
                                    }
                                    apply_follow_load_older(&mut state, &mut follower);
                                }
                                Some(Some(Ok(Event::Key(key)))) => {
                                    if handle_follow_key(&mut state, key) {
                                        quit_requested = true;
                                    }
                                    apply_follow_load_older(&mut state, &mut follower);
                                    break;
                                }
                                Some(Some(Ok(Event::Resize(_, _)))) => {
                                    state.dirty = true;
                                    break;
                                }
                                _ => break,
                            }
                        }
                        if quit_requested {
                            break;
                        }
                        if state.dirty {
                            draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                            state.dirty = false;
                        }
                    }
                    Some(Ok(Event::Resize(_, _))) => {
                        draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                        state.dirty = false;
                    }
                    Some(Ok(_)) => {}
                    Some(Err(_)) | None => break,
                }
            }
            _ = poll_tick.tick() => {
                state.expire_toast();
                apply_follow_poll(&mut state, &mut follower);
                if state.dirty || terminal_size_changed(&guard, last_drawn_size) {
                    draw_frame(&mut guard, &mut state, &mut last_drawn_size)?;
                    state.dirty = false;
                }
            }
        }
    }

    drop(guard);
    Ok(())
}
