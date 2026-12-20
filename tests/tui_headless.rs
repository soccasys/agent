use std::time::Duration;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use ratatui::Terminal;
use ratatui::backend::TestBackend;

use agent::agent::AgentEvent;
use agent::sandbox::ToolRunStatus;
use agent::tui::app::{AppAction, AppState};
use agent::tui::render;

fn key(code: KeyCode, modifiers: KeyModifiers) -> KeyEvent {
    KeyEvent::new(code, modifiers)
}

fn buffer_text(terminal: &Terminal<TestBackend>) -> String {
    let buf = terminal.backend().buffer();
    let mut out = String::new();
    for y in 0..buf.area.height {
        for x in 0..buf.area.width {
            out.push_str(buf[(x, y)].symbol());
        }
        out.push('\n');
    }
    out
}

#[test]
fn renders_streaming_markdown_tables_and_toggles_reasoning() {
    let mut state = AppState::new(
        "nvidia/Qwen3.8-Flash".into(),
        "http://192.168.1.8:8000/v1".into(),
        false,
        "/tmp/project".into(),
        false, // reasoning collapsed by default
    );

    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::ReasoningDelta(
        "Secret reasoning step 1\nSecret reasoning step 2".into(),
    ));
    state.apply_agent_event(AgentEvent::ToolStarted {
        call_id: "c1".into(),
        command: "ls -la".into(),
    });
    state.apply_agent_event(AgentEvent::ToolFinished {
        call_id: "c1".into(),
        command: "ls -la".into(),
        status: ToolRunStatus::Success,
        exit_code: Some(0),
        duration: Duration::from_millis(42),
        output_preview: "Cargo.toml\nsrc".into(),
        truncated: false,
    });
    state.apply_agent_event(AgentEvent::ContentDelta(
        "# Summary\n\n| File | Kind |\n|---|---|\n| `Cargo.toml` | Manifest |\n\n```rust\nfn main() {}\n```"
            .into(),
    ));
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(90, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let collapsed_screen = buffer_text(&terminal);
    assert!(collapsed_screen.contains("Summary"));
    assert!(collapsed_screen.contains("Cargo.toml"));
    assert!(collapsed_screen.contains("fn main()"));
    assert!(!collapsed_screen.contains("Secret reasoning step 1"));

    // Toggle reasoning expanded via Ctrl+T
    state.handle_key_event(key(KeyCode::Char('t'), KeyModifiers::CONTROL));
    state.scroll_to_top();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let expanded_screen = buffer_text(&terminal);
    assert!(expanded_screen.contains("Secret reasoning step 1"));
}

#[test]
fn min_terminal_size_guard_prevents_panics_on_tiny_viewports() {
    let mut state = AppState::new(
        "test-model".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    for (w, h) in [(10, 5), (39, 10), (40, 9), (40, 10), (120, 40)] {
        let backend = TestBackend::new(w, h);
        let mut terminal = Terminal::new(backend).unwrap();
        terminal.draw(|f| render::draw(f, &mut state)).unwrap();
        let screen = buffer_text(&terminal);
        if w < render::MIN_TERMINAL_WIDTH || h < render::MIN_TERMINAL_HEIGHT {
            assert!(screen.contains("Terminal") || w < 20);
        } else {
            assert!(screen.contains("test-model"));
        }
    }
}

#[test]
fn smart_auto_follow_pauses_on_scroll_up_and_resumes_on_bottom() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    let long_md = (1..=60)
        .map(|i| format!("- Bullet line number {i}"))
        .collect::<Vec<_>>()
        .join("\n");
    state.apply_agent_event(AgentEvent::ContentDelta(long_md));
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(80, 20);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    assert!(state.follow_bottom);
    assert!(state.scroll_offset > 0);

    // Scroll up pauses auto-follow
    state.handle_key_event(key(KeyCode::PageUp, KeyModifiers::NONE));
    assert!(!state.follow_bottom);

    // Jump to bottom resumes auto-follow
    state.handle_key_event(key(KeyCode::End, KeyModifiers::CONTROL));
    assert!(state.follow_bottom);
}

#[test]
fn slash_commands_and_multiline_paste_behave_cleanly() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    // Multiline paste must not submit prematurely
    state.handle_paste("line 1\nline 2");
    assert_eq!(state.composer.text(), "line 1\nline 2");

    // Enter submits the pasted prompt
    let action = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(action, AppAction::SubmitPrompt("line 1\nline 2".into()));

    // Assistant replies
    state.apply_agent_event(AgentEvent::ContentDelta("**bold reply**".into()));
    state.apply_agent_event(AgentEvent::TurnFinished);

    // /copy returns latest raw Markdown
    state.handle_paste("/copy");
    let copy_act = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(copy_act, AppAction::CopyClipboard("**bold reply**".into()));

    // /clear resets history
    state.handle_paste("/clear");
    let clear_act = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(clear_act, AppAction::ClearHistory);

    // /quit exits
    state.handle_paste("/quit");
    let quit_act = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(quit_act, AppAction::Quit);
}
