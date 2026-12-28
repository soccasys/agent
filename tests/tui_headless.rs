use std::sync::Arc;
use std::time::Duration;

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use ratatui::Terminal;
use ratatui::backend::TestBackend;
use ratatui::style::Modifier;

use agent::agent::AgentEvent;
use agent::question::{QuestionAnswer, QuestionItem, QuestionOption, QuestionResponse};
use agent::sandbox::ToolRunStatus;
use agent::session::{
    LoadedSession, SavedTurnUsage, SessionNoticeKind, SessionSummary, TranscriptSnapshot,
};
use agent::skills::{Skill, SkillRegistry};
use agent::theme;
use agent::tui::app::{ActiveModal, AgentUiStatus, AppAction, AppState, TerminalTitleState};
use agent::tui::layout::{self, TEXT_RAIL_OFFSET};
use agent::tui::render;
use agent::tui::sessions::{
    SessionsAction, SessionsApp, SessionsMode, SortOrder, WorkspaceScope, draw_sessions,
};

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

fn mouse(kind: MouseEventKind, column: u16, row: u16) -> MouseEvent {
    MouseEvent {
        kind,
        column,
        row,
        modifiers: KeyModifiers::NONE,
    }
}

#[test]
fn mouse_drag_selection_highlights_and_copies_console_text() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.blocks.clear();
    state.apply_agent_event(AgentEvent::ContentDelta(
        "Alpha beta gamma\n\nSecond line delta".into(),
    ));
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(80, 20);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    // Transcript starts at `transcript_rect` (x = 2, y = 1) with prose aligned on the
    // shared text rail at `x + TEXT_RAIL_OFFSET`:
    // line 0 (screen y = 1): "  Alpha beta gamma"
    // line 1 (screen y = 2): ""
    // line 2 (screen y = 3): "  Second line delta"
    let ox = state.transcript_rect.x + TEXT_RAIL_OFFSET as u16;
    let oy = state.transcript_rect.y;

    // 1. Forward single-line drag over "beta" (cols 6..=9 on line 0)
    assert_eq!(
        state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), ox + 6, oy)),
        AppAction::None
    );
    assert_eq!(
        state.handle_mouse_event(mouse(MouseEventKind::Drag(MouseButton::Left), ox + 9, oy)),
        AppAction::None
    );
    let copied =
        state.handle_mouse_event(mouse(MouseEventKind::Up(MouseButton::Left), ox + 9, oy));
    assert_eq!(copied, AppAction::CopyClipboard("beta".into()));

    // Verify visual selection highlight is drawn onto the ratatui buffer cells
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let buf = terminal.backend().buffer();
    assert_eq!(buf[(ox + 6, oy)].bg, theme::BG_SELECTION);
    assert_eq!(buf[(ox + 9, oy)].bg, theme::BG_SELECTION);
    assert_ne!(buf[(ox + 5, oy)].bg, theme::BG_SELECTION);

    // Ctrl+Y copies active selection
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y'), KeyModifiers::CONTROL)),
        AppAction::CopyClipboard("beta".into())
    );

    // Esc clears active selection
    state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));
    assert!(state.selection.is_none());

    // 2. Reverse multi-line drag from "Second" (col 5, line 2) up to "gamma" (col 11, line 0)
    state.handle_mouse_event(mouse(
        MouseEventKind::Down(MouseButton::Left),
        ox + 5,
        oy + 2,
    ));
    state.handle_mouse_event(mouse(MouseEventKind::Drag(MouseButton::Left), ox + 11, oy));
    let multi =
        state.handle_mouse_event(mouse(MouseEventKind::Up(MouseButton::Left), ox + 11, oy));
    assert_eq!(multi, AppAction::CopyClipboard("gamma\n\nSecond".into()));

    // 3. Double-click on "delta" (col 14, line 2) selects and copies the full word
    state.handle_mouse_event(mouse(
        MouseEventKind::Down(MouseButton::Left),
        ox + 14,
        oy + 2,
    ));
    state.handle_mouse_event(mouse(
        MouseEventKind::Up(MouseButton::Left),
        ox + 14,
        oy + 2,
    ));
    let dbl = state.handle_mouse_event(mouse(
        MouseEventKind::Down(MouseButton::Left),
        ox + 14,
        oy + 2,
    ));
    assert_eq!(dbl, AppAction::CopyClipboard("delta".into()));
}

#[test]
fn interactive_question_panel_supports_batch_multiselect_custom_and_dismiss() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    let questions = vec![
        QuestionItem {
            header: "Storage".into(),
            context: None,
            question: "Which storage backend should we use?".into(),
            options: vec![
                QuestionOption {
                    label: "SQLite (Recommended)".into(),
                    description: "Embedded local file database".into(),
                },
                QuestionOption {
                    label: "Postgres".into(),
                    description: "Client-server SQL database".into(),
                },
            ],
            placeholder: None,
            multiple: false,
        },
        QuestionItem {
            header: "Features".into(),
            context: None,
            question: "Select optional features to include:".into(),
            options: vec![
                QuestionOption {
                    label: "Metrics".into(),
                    description: "Prometheus metrics endpoint".into(),
                },
                QuestionOption {
                    label: "Tracing".into(),
                    description: "OpenTelemetry spans".into(),
                },
            ],
            placeholder: None,
            multiple: true,
        },
    ];

    state.open_question("call_q".into(), questions.clone());

    let backend = TestBackend::new(90, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen1 = buffer_text(&terminal);
    assert!(screen1.contains("[1/2]"));
    assert!(screen1.contains("Storage"));
    assert!(screen1.contains("SQLite (Recommended)"));
    assert!(screen1.contains("Type your own answer"));

    // Select option 1 ("SQLite (Recommended)") with Enter -> advances to Q2
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(state.active_question.as_ref().unwrap().current, 1);

    // On Q2 (multi-select): toggle "Metrics" (index 0) with Space, move down to custom row (index 2), type custom answer
    state.handle_key_event(key(KeyCode::Char(' '), KeyModifiers::NONE));
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)); // enter custom input mode
    assert!(state.active_question.as_ref().unwrap().typing_custom);
    state.handle_paste("Audit Log");
    let submitted = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));

    assert_eq!(
        submitted,
        AppAction::SubmitQuestion(QuestionResponse::Answered(vec![
            QuestionAnswer {
                header: "Storage".into(),
                context: None,
                question: "Which storage backend should we use?".into(),
                selected: vec!["SQLite (Recommended)".into()],
            },
            QuestionAnswer {
                header: "Features".into(),
                context: None,
                question: "Select optional features to include:".into(),
                selected: vec!["Metrics".into(), "Audit Log".into()],
            },
        ]))
    );
    assert!(state.active_question.is_none());

    // Applying QuestionAnswered appends the summary card to the transcript
    if let AppAction::SubmitQuestion(QuestionResponse::Answered(answers)) = submitted {
        state.apply_agent_event(AgentEvent::QuestionAnswered {
            answers,
            dismissed: false,
        });
    }
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after = buffer_text(&terminal);
    assert!(after.contains("SQLite (Recommended)"));
    assert!(after.contains("Metrics, Audit Log"));

    // Dismissing via Esc yields Dismissed
    state.open_question("call_q2".into(), questions);
    let dismissed = state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));
    assert_eq!(
        dismissed,
        AppAction::SubmitQuestion(QuestionResponse::Dismissed)
    );
}

#[test]
fn slash_skills_list_and_direct_skill_invocation() {
    let reg = Arc::new(SkillRegistry::from_skills(vec![
        Skill {
            id: "debug".into(),
            name: "Debug".into(),
            description: "Isolate root causes".into(),
            body: "Debug systematically.".into(),
            host_dir: std::path::PathBuf::from("/tmp/debug"),
            files: vec![],
        },
        Skill {
            id: "grill-me".into(),
            name: "Grill Me".into(),
            description: "Pressure-test designs".into(),
            body: "Challenge assumptions sharply.".into(),
            host_dir: std::path::PathBuf::from("/tmp/grill-me"),
            files: vec![],
        },
    ]));

    let mut state = AppState::with_skills(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
        reg,
    );

    // /skills opens the floating skill picker modal without polluting the transcript.
    state.handle_paste("/skills");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(matches!(state.active_modal, Some(ActiveModal::Skills { .. })));
    assert!(
        state.blocks.is_empty(),
        "/skills modal must not append notices into the transcript"
    );

    let backend = TestBackend::new(90, 24);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let list_screen = buffer_text(&terminal);
    assert!(list_screen.contains("Skills (2)"));
    assert!(list_screen.contains("/debug"));
    assert!(list_screen.contains("/grill-me"));
    assert!(list_screen.contains("Grill Me"));
    assert!(list_screen.contains("Enter insert"));

    // Paste & stray typing are trapped while the modal is open.
    state.handle_paste("ignored");
    assert!(state.composer.is_empty());

    // Move selection down to /grill-me and press Enter to pre-fill the composer and close modal.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());
    assert_eq!(state.composer.text(), "/grill-me ");

    // Append prompt text and submit -> injects <skill_content> directly.
    state.handle_paste("review my auth design");
    match state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)) {
        AppAction::SubmitPrompt(prompt) => {
            assert!(prompt.contains("<skill_content name=\"Grill Me\">"));
            assert!(prompt.contains("Base directory: /skills/grill-me"));
            assert!(prompt.contains("review my auth design"));
        }
        other => panic!("expected SubmitPrompt, got {other:?}"),
    }

    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after_screen = buffer_text(&terminal);
    assert!(after_screen.contains("skill grill-me"));
}

#[test]
fn renders_diff_card_explore_progress_and_compact_command() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.max_context_tokens = Some(100_000);

    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "e1".into(),
        tool_name: "edit_file".into(),
        summary: "edit src/lib.rs (+1 -1)".into(),
        diff_preview: Some("@@ -1,1 +1,1 @@\n-old\n+new".into()),
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::ExploreStarted {
        call_id: "x1".into(),
        mission: "inspect auth flow".into(),
    });
    state.apply_agent_event(AgentEvent::ExploreProgress {
        call_id: "x1".into(),
        status: "step 2/15: grep 'token'".into(),
    });
    state.apply_agent_event(AgentEvent::ExploreFinished {
        call_id: "x1".into(),
        steps: 3,
        duration: Duration::from_secs(2),
        context_tokens: Some(12_000),
        tokens_per_sec: Some(48.5),
        is_error: false,
        preview: "Auth tokens are validated in src/auth.rs".into(),
    });
    state.apply_agent_event(AgentEvent::TurnUsage {
        prompt_tokens: 25_000,
        completion_tokens: 500,
        elapsed: Duration::from_secs(2),
        tokens_per_sec: Some(250.0),
    });
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(96, 30);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("edit   src/lib.rs"));
    assert!(screen.contains("+1 -1"));
    assert!(screen.contains("+new"));
    assert!(screen.contains("explore"));
    assert!(screen.contains("done (3 steps"));
    assert!(screen.contains("12.0K tok (12%)"));
    assert!(screen.contains("48.5 tok/s"));
    assert!(screen.contains("(26%)"));

    // /compact triggers AppAction::Compact
    state.handle_paste("/compact");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::Compact
    );
}

#[test]
fn renders_vision_badge_and_read_image_activity_card() {
    let mut state = AppState::new(
        "qwen3-vl".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.vision_enabled = true;
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "img1".into(),
        tool_name: "read_image".into(),
        summary: "read_image assets/ui.png (PNG 1280x720, 48 KiB)".into(),
        diff_preview: None,
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(96, 24);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("· vision"));
    assert!(screen.contains("image  assets/ui.png"));
    assert!(screen.contains("PNG 1280x720, 48 KiB"));
}

#[test]
fn verifies_css_box_model_alignment_semantic_gaps_and_inline_bash_meta() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.blocks.clear();

    // Consecutive compact tool strips stack tightly (GAP_TIGHT = 0), while transitioning to
    // canvas `Thought` inserts GAP_NORMAL = 1 so elevated surfaces breathe.
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "g1".into(),
        tool_name: "glob".into(),
        summary: "glob *.rs (2 matches)".into(),
        diff_preview: None,
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "r1".into(),
        tool_name: "read_file".into(),
        summary: "read README.md (1-40 of 210)".into(),
        diff_preview: None,
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::ReasoningDelta("checking files".into()));

    // Bash card with short command -> timing should appear inline on the `$ cmd` header row
    state.apply_agent_event(AgentEvent::ToolStarted {
        call_id: "b1".into(),
        command: "echo hello".into(),
    });
    state.apply_agent_event(AgentEvent::ToolFinished {
        call_id: "b1".into(),
        command: "echo hello".into(),
        status: ToolRunStatus::Success,
        exit_code: Some(0),
        duration: Duration::from_millis(30),
        output_preview: "hello\n".into(),
        truncated: false,
    });

    // Assistant prose + new User turn (2-line section gap before User)
    state.apply_agent_event(AgentEvent::ContentDelta("All set.".into()));
    state.apply_agent_event(AgentEvent::TurnFinished);
    state.handle_paste("Next step?");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SubmitPrompt("Next step?".into())
    );
    state.apply_agent_event(AgentEvent::TurnFinished);

    let backend = TestBackend::new(120, 34);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let buf = terminal.backend().buffer();
    let grid = layout::PageGrid::compute(buf.area);
    assert_eq!(grid.outer_margin, layout::OUTER_MARGIN_WIDE);
    assert_eq!(state.transcript_rect.x, grid.content_x);
    assert_eq!(state.transcript_rect.width, grid.content_width);

    let rows: Vec<String> = (0..buf.area.height)
        .map(|y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
        })
        .collect();

    let find_row = |needle: &str| -> usize {
        rows.iter()
            .position(|r| r.contains(needle))
            .unwrap_or_else(|| panic!("expected row containing '{needle}' in:\n{}", rows.join("\n")))
    };

    // 1. Consecutive compact tool strips sit on consecutive rows (GAP_TIGHT = 0) with aligned
    //    verb & target columns on BG_SURFACE, followed by GAP_NORMAL = 1 before canvas Thought.
    let glob_y = find_row("glob   *.rs");
    let read_y = find_row("read   README.md");
    let thought_y = find_row("Thought");
    assert_eq!(read_y, glob_y + 1);
    assert_eq!(thought_y, read_y + 2);

    let rail_x = (grid.content_x + TEXT_RAIL_OFFSET as u16) as usize;
    assert_eq!(buf[(grid.content_x, glob_y as u16)].symbol(), "▎");
    assert_eq!(buf[(grid.content_x, read_y as u16)].symbol(), "▎");
    assert_eq!(buf[(rail_x as u16, glob_y as u16)].bg, theme::BG_SURFACE);
    assert_eq!(buf[(rail_x as u16, read_y as u16)].bg, theme::BG_SURFACE);
    assert_eq!(buf[(rail_x as u16, thought_y as u16)].symbol(), "▸");
    assert!(rows[glob_y].contains("2 matches"));
    assert!(rows[read_y].contains("1-40 of 210"));

    // 2. Bash card has GAP_NORMAL = 1 above it, left bar at content_x, `$` on rail_x,
    //    and inline right-aligned `0.03s` on the exact same row with 2-col right padding.
    let bash_cmd_y = find_row("$ echo hello");
    assert_eq!(bash_cmd_y, thought_y + 3); // 1 blank gap + 1 card top-pad row + cmd row
    assert_eq!(buf[(grid.content_x, bash_cmd_y as u16)].symbol(), "▎");
    assert_eq!(buf[(rail_x as u16, bash_cmd_y as u16)].symbol(), "$");
    assert!(
        rows[bash_cmd_y].contains("0.03s"),
        "expected inline 0.03s on bash header row: {}",
        rows[bash_cmd_y]
    );
    // Card background extends cleanly to the exact right edge of content_rect.
    let right_edge_x = grid.content_x + grid.content_width - 1;
    assert_eq!(buf[(right_edge_x, glob_y as u16)].bg, theme::BG_SURFACE);
    assert_eq!(buf[(right_edge_x, bash_cmd_y as u16)].bg, theme::BG_SURFACE);
    assert_eq!(buf[(right_edge_x + 1, bash_cmd_y as u16)].bg, theme::BG_CANVAS);

    // 3. Assistant prose aligns on rail_x, followed by GAP_SECTION = 2 before the new User card.
    let prose_y = find_row("All set.");
    assert_eq!(buf[(rail_x as u16, prose_y as u16)].symbol(), "A");
    let user_y = find_row("Next step?");
    assert_eq!(user_y, prose_y + 4); // 2 blank section-gap rows + 1 card top-pad row + text row
    assert_eq!(buf[(grid.content_x, user_y as u16)].symbol(), "┃");
    assert_eq!(buf[(rail_x as u16, user_y as u16)].symbol(), "N");

    // 4. Composer card shares exact left/right edges with transcript cards, has symmetric
    //    3-row height for 1-line prompt, caption directly below on canvas, and 1 blank gap
    //    above the bottom status bar.
    let composer_y = find_row("Ask anything about your workspace");
    let caption_y = find_row("qwen3 · offline");
    let status_y = (buf.area.height - 1) as usize;
    assert_eq!(buf[(grid.content_x, composer_y as u16)].symbol(), "┃");
    assert_eq!(buf[(right_edge_x, composer_y as u16)].bg, theme::BG_SURFACE);
    assert_eq!(buf[(right_edge_x + 1, composer_y as u16)].bg, theme::BG_CANVAS);
    assert_eq!(caption_y, composer_y + 2); // 1 bottom-pad row inside card, then caption row
    assert_eq!(buf[(rail_x as u16, caption_y as u16)].bg, theme::BG_CANVAS);
    assert_eq!(status_y, caption_y + 2); // 1 blank canvas gap above status bar
}

#[test]
fn renders_centered_empty_state_with_non_redundant_facts_and_clears_on_first_prompt() {
    let reg = Arc::new(SkillRegistry::from_skills(vec![Skill {
        id: "debug".into(),
        name: "Debug".into(),
        description: "Root-cause debugging".into(),
        body: "Isolate root causes.".into(),
        host_dir: std::path::PathBuf::from("/tmp/debug"),
        files: vec![],
    }]));

    let mut state = AppState::with_skills(
        "qwen3".into(),
        "http://192.168.1.8:8000/v1".into(),
        false,
        "/work".into(),
        false,
        reg,
    );
    state.max_context_tokens = Some(262_144);

    let backend = TestBackend::new(120, 32);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let empty_screen = buffer_text(&terminal);
    assert!(empty_screen.contains("endpoint"));
    assert!(empty_screen.contains("http://192.168.1.8:8000/v1"));
    assert!(empty_screen.contains("262.1K tokens"));
    assert!(empty_screen.contains("1 loaded"));
    assert!(!empty_screen.contains("Connected to"));
    assert!(!empty_screen.contains("Type /help"));

    // Verify the empty-state card is centered (not flush left against content_x).
    let buf = terminal.backend().buffer();
    let grid = layout::PageGrid::compute(buf.area);
    let endpoint_row = (0..buf.area.height)
        .find(|&y| {
            (0..buf.area.width)
                .map(|x| buf[(x, y)].symbol())
                .collect::<String>()
                .contains("http://192.168.1.8:8000/v1")
        })
        .expect("endpoint row visible");
    assert!(
        endpoint_row > state.transcript_rect.y + 3,
        "expected vertically centered empty state, got row {endpoint_row}"
    );
    assert_eq!(
        buf[(grid.content_x, endpoint_row)].bg,
        theme::BG_CANVAS,
        "empty-state card should be centered inside the viewport, not full-width"
    );

    // Submitting the first prompt replaces the empty state completely with zero leftover banner.
    state.handle_paste("Hello agent");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SubmitPrompt("Hello agent".into())
    );
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let active_screen = buffer_text(&terminal);
    assert!(active_screen.contains("Hello agent"));
    assert!(!active_screen.contains("http://192.168.1.8:8000/v1"));

    // /clear returns cleanly to the centered empty state with a status-bar toast.
    state.handle_paste("/clear");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::ClearHistory
    );
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let cleared_screen = buffer_text(&terminal);
    assert!(cleared_screen.contains("http://192.168.1.8:8000/v1"));
    assert!(cleared_screen.contains("Conversation cleared"));
}

#[test]
fn help_modal_renders_over_dimmed_scrim_without_polluting_transcript_and_closes_on_esc() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    state.handle_paste("/help");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(state.active_modal, Some(ActiveModal::Help { scroll: 0 }));
    assert!(
        state.blocks.is_empty(),
        "/help must not append any transcript block"
    );

    let backend = TestBackend::new(100, 32);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let screen = buffer_text(&terminal);
    assert!(screen.contains("Help"));
    assert!(screen.contains("SLASH COMMANDS"));
    assert!(screen.contains("KEYBINDINGS"));
    assert!(screen.contains("SELECTION & MOUSE"));
    assert!(screen.contains("Esc close"));

    // Outer frame cells outside the floating modal should be dimmed by the backdrop scrim,
    // while the modal's left ┃ accent bar should render crisp ACCENT_BLUE on BG_SURFACE.
    let buf = terminal.backend().buffer();
    assert!(buf[(0, 0)].modifier.contains(Modifier::DIM));
    let has_modal_accent_bar = (0..buf.area.height).any(|y| {
        (0..buf.area.width).any(|x| {
            let cell = &buf[(x, y)];
            cell.symbol() == "┃"
                && cell.fg == theme::ACCENT_BLUE
                && cell.bg == theme::BG_SURFACE
                && !cell.modifier.contains(Modifier::DIM)
        })
    });
    assert!(has_modal_accent_bar, "expected un-dimmed ┃ accent bar on help modal");

    // Non-Esc keys, paste, and mouse clicks do not close the modal or leak into the composer.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('q'), KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    state.handle_paste("leaked text");
    assert_eq!(
        state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), 0, 0)),
        AppAction::None
    );
    assert!(state.active_modal.is_some());
    assert!(state.composer.is_empty());

    // Esc closes the modal cleanly and restores the un-dimmed empty state.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());
    assert!(state.blocks.is_empty());

    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after = buffer_text(&terminal);
    assert!(!after.contains("SLASH COMMANDS"));
    assert!(after.contains("http://localhost:8000/v1"));
    assert!(!terminal.backend().buffer()[(0, 0)].modifier.contains(Modifier::DIM));
}

#[test]
fn modal_input_precedence_with_busy_turn_ctrl_c_and_incoming_question() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    // 1. Busy turn + open /help: first Esc closes modal only; second Esc cancels turn.
    state.apply_agent_event(AgentEvent::TurnStarted);
    assert!(state.is_busy());

    state.handle_paste("/help");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_some());

    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());
    assert!(state.is_busy());

    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::CancelTurn
    );

    // 2. Busy turn + open /help: Ctrl+C stays global (closes modal + cancels turn).
    state.handle_paste("/help");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(state.active_modal.is_some());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
        AppAction::CancelTurn
    );
    assert!(state.active_modal.is_none());

    // 3. Incoming interactive question while modal is open: modal stays on top until Esc.
    state.handle_paste("/help");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    state.open_question(
        "call_q".into(),
        vec![QuestionItem {
            header: "Confirm".into(),
            context: None,
            question: "Proceed?".into(),
            options: vec![
                QuestionOption {
                    label: "Yes".into(),
                    description: "Continue".into(),
                },
                QuestionOption {
                    label: "No".into(),
                    description: "Stop".into(),
                },
            ],
            placeholder: None,
            multiple: false,
        }],
    );
    assert!(state.active_modal.is_some());
    assert!(state.active_question.is_some());

    let backend = TestBackend::new(90, 26);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let layered = buffer_text(&terminal);
    assert!(layered.contains("SLASH COMMANDS"));

    // Enter while modal is on top does NOT submit the underlying question.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_question.is_some());

    // Esc closes the modal first, exposing the active question underneath.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());
    assert!(state.active_question.is_some());

    // Now Enter answers the exposed question.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SubmitQuestion(QuestionResponse::Answered(vec![QuestionAnswer {
            header: "Confirm".into(),
            context: None,
            question: "Proceed?".into(),
            selected: vec!["Yes".into()],
        }]))
    );

    // 4. Idle + open /help: Ctrl+C still quits globally.
    state.apply_agent_event(AgentEvent::TurnFinished);
    state.handle_paste("/help");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(state.active_modal.is_some());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('c'), KeyModifiers::CONTROL)),
        AppAction::Quit
    );
    assert!(state.active_modal.is_none());
}

#[test]
fn modals_scroll_and_wrap_cleanly_at_min_terminal_size_40x10() {
    let skills: Vec<Skill> = (1..=8)
        .map(|i| Skill {
            id: format!("skill-{i}"),
            name: format!("Skill {i}"),
            description: format!("Description for skill number {i} with wrapping text"),
            body: format!("Body {i}"),
            host_dir: std::path::PathBuf::from(format!("/tmp/skill-{i}")),
            files: vec![],
        })
        .collect();

    let mut state = AppState::with_skills(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
        Arc::new(SkillRegistry::from_skills(skills)),
    );

    let backend = TestBackend::new(render::MIN_TERMINAL_WIDTH, render::MIN_TERMINAL_HEIGHT);
    let mut terminal = Terminal::new(backend).unwrap();

    // 1. /help scrolls smoothly at 40x10.
    state.handle_paste("/help");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let top_screen = buffer_text(&terminal);
    assert!(top_screen.contains("Help"));
    assert!(top_screen.contains("SLASH COMMANDS"));
    assert!(state.last_modal_total_lines > state.last_modal_viewport_height);

    // Jump to bottom -> reveals SELECTION & MOUSE.
    state.handle_key_event(key(KeyCode::End, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let bottom_screen = buffer_text(&terminal);
    assert!(bottom_screen.contains("Mouse wheel"));

    // Scroll back up via mouse wheel + Home.
    state.handle_mouse_event(mouse(MouseEventKind::ScrollUp, 10, 5));
    state.handle_key_event(key(KeyCode::Home, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("SLASH COMMANDS"));
    state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));

    // 2. /skills scrolls & keeps selected skill visible at 40x10.
    state.handle_paste("/skills");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("/skill-1"));

    state.handle_key_event(key(KeyCode::End, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("/skill-8"));

    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(state.active_modal.is_none());
    assert_eq!(state.composer.text(), "/skill-8 ");

    // 3. Empty /skills modal displays discovery paths and ignores Enter.
    let mut empty_state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    empty_state.handle_paste("/skills");
    empty_state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut empty_state)).unwrap();
    let empty_skills_screen = buffer_text(&terminal);
    assert!(empty_skills_screen.contains("No skills discovered"));
    empty_state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(empty_state.active_modal.is_some());
    assert!(empty_state.composer.is_empty());
    empty_state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));
    assert!(empty_state.active_modal.is_none());
}

#[test]
fn webfetch_shows_live_status_full_url_wrapping_parens_and_two_line_redirects() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    // 1. Live in-flight Fetching caption
    state.apply_agent_event(AgentEvent::WebFetchStarted {
        call_id: "wf1".into(),
        url: "https://docs.rs/ratatui/latest/ratatui/widgets/struct.Paragraph.html".into(),
    });
    assert!(state.is_busy());

    let backend = TestBackend::new(96, 20);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let live_screen = buffer_text(&terminal);
    assert!(live_screen.contains("Fetching https://docs.rs/ratatui/latest/ratatui/widgets/"));
    assert!(live_screen.contains("Esc to cancel"));

    // 2. Direct full URL with parentheses + query params renders cleanly and resets status
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "wf1".into(),
        tool_name: "webfetch".into(),
        summary: "webfetch https://en.wikipedia.org/wiki/Rust_(programming_language)?s=1 (18 KiB)"
            .into(),
        diff_preview: None,
        is_error: false,
    });
    assert_eq!(state.status, agent::tui::app::AgentUiStatus::Thinking);

    // 3. Redirected fetch renders on two lines (requested on line 1, dim `→ ` + final on line 2)
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "wf2".into(),
        tool_name: "webfetch".into(),
        summary:
            "webfetch http://short.example/docs\n→ https://docs.example.org/v2/guide?ref=home (9 KiB)"
                .into(),
        diff_preview: None,
        is_error: false,
    });

    // 4. Extra-long URL wraps cleanly without losing characters
    let long_url = "https://example.org/very/long/documentation/path/that/definitely/exceeds/ninety-six/columns/in/width?query=alpha&sort=desc";
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "wf3".into(),
        tool_name: "webfetch".into(),
        summary: format!("webfetch {long_url} (4 KiB)"),
        diff_preview: None,
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::TurnFinished);

    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("https://en.wikipedia.org/wiki/Rust_(programming_language)?s=1"));
    assert!(screen.contains("18 KiB"));
    assert!(screen.contains("http://short.example/docs"));
    assert!(screen.contains("→ https://docs.example.org/v2/guide?ref=home"));
    assert!(screen.contains("9 KiB"));
    assert!(screen.contains("https://example.org/very/long/documentation/path/"));
    assert!(screen.contains("query=alpha&sort=desc"));
    assert!(screen.contains("4 KiB"));

    // Verify the redirect arrow `→` renders in dim foreground while URL stays FG_PRIMARY.
    let buf = terminal.backend().buffer();
    let has_dim_arrow = (0..buf.area.height).any(|y| {
        (0..buf.area.width).any(|x| {
            let cell = &buf[(x, y)];
            cell.symbol() == "→" && cell.fg == theme::FG_DIM && cell.bg == theme::BG_SURFACE
        })
    });
    assert!(has_dim_arrow, "expected dim redirect arrow `→` on surface row");
}

#[test]
fn terminal_title_tracks_working_question_done_error_cancel_and_acknowledgement() {
    let mut state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/home/user/projects/my-app/".into(),
        false,
    );

    // 1. Initial idle title uses directory basename.
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Idle);
    assert_eq!(state.terminal_title(), "agent · my-app");

    // 2. Active turn phases show working glyph.
    state.apply_agent_event(AgentEvent::TurnStarted);
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Working);
    assert_eq!(state.terminal_title(), "⟳ my-app · agent");

    state.apply_agent_event(AgentEvent::ContentDelta("Checking…".into()));
    assert_eq!(state.terminal_title(), "⟳ my-app · agent");

    state.apply_agent_event(AgentEvent::ToolStarted {
        call_id: "c1".into(),
        command: "cargo test".into(),
    });
    assert_eq!(state.terminal_title(), "⟳ my-app · agent");

    // 3. Interactive question switches title to question glyph; answering returns to working.
    state.open_question(
        "q1".into(),
        vec![QuestionItem {
            header: "Mode".into(),
            context: None,
            question: "Pick one".into(),
            placeholder: None,
            multiple: false,
            options: vec![QuestionOption {
                label: "Fast".into(),
                description: "Quick path".into(),
            }],
        }],
    );
    assert_eq!(
        state.terminal_title_state(),
        TerminalTitleState::AwaitingQuestion
    );
    assert_eq!(state.terminal_title(), "? my-app · agent");

    // Focusing the terminal while awaiting a question must NOT clear the question indicator.
    state.handle_focus_gained();
    assert_eq!(state.terminal_title(), "? my-app · agent");

    let action = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(action, AppAction::SubmitQuestion(_)));
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Working);
    assert_eq!(state.terminal_title(), "⟳ my-app · agent");

    // 4. Normal completion switches to done glyph.
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Done);
    assert_eq!(state.terminal_title(), "✓ my-app · agent");

    // Mouse movement alone must not silently clear the done marker.
    state.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::Moved,
        column: 5,
        row: 5,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(state.terminal_title(), "✓ my-app · agent");

    // FocusGained clears done marker back to idle.
    state.handle_focus_gained();
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Idle);
    assert_eq!(state.terminal_title(), "agent · my-app");

    // 5. Keypress also clears done marker (fallback for terminals without focus reporting).
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title(), "✓ my-app · agent");
    state.handle_key_event(key(KeyCode::Char('a'), KeyModifiers::NONE));
    assert_eq!(state.terminal_title(), "agent · my-app");

    // 6. Paste and mouse scroll also clear done marker.
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title(), "✓ my-app · agent");
    state.handle_paste("hi");
    assert_eq!(state.terminal_title(), "agent · my-app");

    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title(), "✓ my-app · agent");
    state.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::ScrollUp,
        column: 5,
        row: 5,
        modifiers: KeyModifiers::NONE,
    });
    assert_eq!(state.terminal_title(), "agent · my-app");

    // 7. User-cancelled turn returns straight to idle (does not show done).
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::TurnCancelled);
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Idle);
    assert_eq!(state.terminal_title(), "agent · my-app");

    // 8. Error turn shows error glyph and clears on focus/key.
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::TurnError("boom".into()));
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.terminal_title_state(), TerminalTitleState::Error);
    assert_eq!(state.terminal_title(), "✗ my-app · agent");
    state.handle_focus_gained();
    assert_eq!(state.terminal_title(), "agent · my-app");
}

#[test]
fn terminal_title_handles_root_empty_control_chars_and_long_dir_names() {
    let root_state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/".into(),
        false,
    );
    assert_eq!(root_state.terminal_title(), "agent · /");

    let mut empty_state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "   ".into(),
        false,
    );
    assert_eq!(empty_state.terminal_title(), "agent");
    empty_state.apply_agent_event(AgentEvent::TurnStarted);
    assert_eq!(empty_state.terminal_title(), "⟳ agent");
    empty_state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(empty_state.terminal_title(), "✓ agent");

    let ctrl_state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/tmp/bad\x1b\x07\nname".into(),
        false,
    );
    assert_eq!(ctrl_state.terminal_title(), "agent · badname");

    let long_name = "a".repeat(60);
    let long_state = AppState::new(
        "m".into(),
        "http://localhost:8000/v1".into(),
        false,
        format!("/tmp/{long_name}"),
        false,
    );
    let title = long_state.terminal_title();
    assert!(title.starts_with("agent · "));
    assert!(title.ends_with('…'));
    assert!(title.chars().count() < 55);
}

#[test]
fn sessions_modal_supports_browsing_switching_delete_confirm_and_restore_fidelity() {
    let mut state = AppState::new(
        "qwen-new".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    // When session persistence is disabled (--no-save), /sessions emits a toast instead of opening.
    state.handle_paste("/sessions");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());

    // Enable persistence and invoke /sessions -> returns OpenSessionsModal.
    state.session_persistence_enabled = true;
    state.current_session_id = Some("20261222-100000-aaaaaa".into());
    state.handle_paste("/sessions");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::OpenSessionsModal
    );

    let items = vec![
        SessionSummary {
            id: "20261222-100000-aaaaaa".into(),
            workspace: std::path::PathBuf::from("/work"),
            model: "qwen-new".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_100,
            turn_count: 2,
            title: "Current active session".into(),
            interrupted: false,
            active: true,
            size_bytes: 2048,
            workspace_exists: true,
        },
        SessionSummary {
            id: "20261222-090000-bbbbbb".into(),
            workspace: std::path::PathBuf::from("/work"),
            model: "qwen-old".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_050,
            turn_count: 3,
            title: "Other terminal session".into(),
            interrupted: false,
            active: true,
            size_bytes: 4096,
            workspace_exists: true,
        },
        SessionSummary {
            id: "20261222-080000-cccccc".into(),
            workspace: std::path::PathBuf::from("/work"),
            model: "qwen-old".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_010,
            turn_count: 1,
            title: "Interrupted refactor work".into(),
            interrupted: true,
            active: false,
            size_bytes: 1024,
            workspace_exists: true,
        },
    ];
    state.open_sessions_modal(items);

    let backend = TestBackend::new(90, 24);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("Sessions (3)"));
    assert!(screen.contains("(current)"));
    assert!(screen.contains("(active)"));
    assert!(screen.contains("(interrupted)"));
    assert!(screen.contains("Interrupted refactor work"));

    // Renders safely at minimum 40x10 terminal size too.
    let mut tiny = Terminal::new(TestBackend::new(40, 10)).unwrap();
    tiny.draw(|f| render::draw(f, &mut state)).unwrap();

    // Move down to active-elsewhere session -> Enter refused, d refused.
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_some());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('d'), KeyModifiers::NONE)),
        AppAction::None
    );

    // Move down to idle interrupted session -> d opens confirmation, Esc cancels confirm only.
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('d'), KeyModifiers::NONE)),
        AppAction::None
    );
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let confirm_screen = buffer_text(&terminal);
    assert!(confirm_screen.contains("Delete 20261222-080000-cccccc?"));

    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_some());

    // Confirm delete with d -> y emits DeleteSession.
    state.handle_key_event(key(KeyCode::Char('d'), KeyModifiers::NONE));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('y'), KeyModifiers::NONE)),
        AppAction::DeleteSession("20261222-080000-cccccc".into())
    );

    // Pressing Enter on the idle session switches into it and closes the modal.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SwitchSession("20261222-080000-cccccc".into())
    );
    assert!(state.active_modal.is_none());

    // Restore full-fidelity session and verify all block kinds + drift/interrupted notices render.
    let loaded = LoadedSession {
        id: "20261222-080000-cccccc".into(),
        workspace: std::path::PathBuf::from("/work"),
        saved_model: "qwen-old".into(),
        created_at: 1_700_000_000,
        messages: vec![],
        last_prompt_tokens: 1200,
        last_usage: Some(SavedTurnUsage {
            prompt_tokens: 1200,
            completion_tokens: 150,
            elapsed_ms: 2100,
            tokens_per_sec: Some(71.4),
            model: "qwen-old".into(),
        }),
        transcript: vec![
            TranscriptSnapshot::User {
                text: "/debug fix auth".into(),
            },
            TranscriptSnapshot::SkillLoaded {
                id: "debug".into(),
                name: "Debug".into(),
            },
            TranscriptSnapshot::Reasoning {
                text: "Checking auth.rs".into(),
                elapsed_ms: 500,
            },
            TranscriptSnapshot::ToolActivity {
                tool_name: "edit_file".into(),
                summary: "edit src/auth.rs (+1 -1)".into(),
                diff_preview: Some("@@ -1 +1 @@\n-old\n+new".into()),
                is_error: false,
            },
            TranscriptSnapshot::ToolCall {
                call_id: "c2".into(),
                command: "cargo test".into(),
                status: ToolRunStatus::Cancelled,
                exit_code: None,
                duration_ms: 0,
                output: "Interrupted before completion.".into(),
                truncated: false,
            },
            TranscriptSnapshot::Notice {
                kind: SessionNoticeKind::Info,
                text: "Prior notice".into(),
            },
        ],
        pending_shell_context: vec![],
        title: Some("/debug fix auth".into()),
        title_manually_set: false,
        user_turn_count: 1,
        interrupted: true,
        can_continue: true,
        repaired_tool_calls: 1,
        stripped_images: 2,
        warnings: vec!["Ignored an incomplete trailing record from an interrupted write.".into()],
    };
    state.restore_session(&loaded);
    assert_eq!(
        state.current_session_id.as_deref(),
        Some("20261222-080000-cccccc")
    );

    let mut tall = Terminal::new(TestBackend::new(100, 40)).unwrap();
    tall.draw(|f| render::draw(f, &mut state)).unwrap();
    let restored_screen = buffer_text(&tall);
    let normalized = restored_screen
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");
    assert!(normalized.contains("skill debug"));
    assert!(normalized.contains("src/auth.rs"));
    assert!(normalized.contains("cargo test"));
    assert!(normalized.contains("Model changed on resume: qwen-old -> qwen-new"));
    assert!(normalized.contains("Omitted 2 persisted image(s)"));
    assert!(
        normalized.contains("/continue to resume")
            && normalized.contains("repaired 1 incomplete tool call"),
        "normalized screen: {normalized}"
    );

    // /continue dispatches AppAction::ContinueTurn.
    state.handle_paste("/continue");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::ContinueTurn
    );
}

fn sample_manager_sessions() -> Vec<SessionSummary> {
    vec![
        SessionSummary {
            id: "20261222-140000-111111".into(),
            workspace: std::path::PathBuf::from("/home/dev/repo-alpha"),
            model: "qwen3-coder".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_500,
            turn_count: 5,
            title: "Fix markdown table wrapping".into(),
            interrupted: true,
            active: false,
            size_bytes: 12 * 1024,
            workspace_exists: true,
        },
        SessionSummary {
            id: "20261221-100000-222222".into(),
            workspace: std::path::PathBuf::from("/home/dev/repo-beta"),
            model: "qwen3-vl".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_300,
            turn_count: 14,
            title: "Refactor OAuth middleware".into(),
            interrupted: false,
            active: false,
            size_bytes: 2 * 1024 * 1024,
            workspace_exists: true,
        },
        SessionSummary {
            id: "20261220-090000-333333".into(),
            workspace: std::path::PathBuf::from("/home/dev/repo-alpha"),
            model: "qwen3-coder".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_200,
            turn_count: 2,
            title: "Live running session".into(),
            interrupted: false,
            active: true,
            size_bytes: 4096,
            workspace_exists: true,
        },
        SessionSummary {
            id: "20261101-080000-444444".into(),
            workspace: std::path::PathBuf::from("/tmp/deleted-experiment"),
            model: "qwen3-coder".into(),
            created_at: 1_690_000_000,
            updated_at: 1_690_000_100,
            turn_count: 1,
            title: "Old deleted workspace prototype".into(),
            interrupted: false,
            active: false,
            size_bytes: 2048,
            workspace_exists: false,
        },
    ]
}

#[test]
fn sessions_tui_renders_all_workspaces_filter_scope_sort_and_resume() {
    let mut app = SessionsApp::new(
        sample_manager_sessions(),
        std::path::PathBuf::from("/home/dev/repo-alpha"),
        Some(std::path::PathBuf::from("/home/dev")),
        false,
        50,
        Some(30),
    );

    // Renders cleanly at standard, minimum (40x10), and sub-minimum (30x8) dimensions.
    for (w, h) in [(30, 8), (40, 10), (110, 30)] {
        let mut term = Terminal::new(TestBackend::new(w, h)).unwrap();
        term.draw(|f| draw_sessions(f, &mut app)).unwrap();
        let screen = buffer_text(&term);
        if w < render::MIN_TERMINAL_WIDTH || h < render::MIN_TERMINAL_HEIGHT {
            assert!(screen.contains("Terminal too small"), "screen: {screen}");
        } else if w == 110 {
            assert!(screen.contains("All workspaces"), "screen: {screen}");
            assert!(screen.contains("Fix markdown table wrapping"), "screen: {screen}");
            assert!(screen.contains("Refactor OAuth middleware"), "screen: {screen}");
            assert!(screen.contains("~/repo-alpha"), "screen: {screen}");
            assert!(screen.contains("~/repo-beta"), "screen: {screen}");
            assert!(screen.contains("(interrupted)"), "screen: {screen}");
            assert!(screen.contains("(active)"), "screen: {screen}");
            assert!(screen.contains("(missing)"), "screen: {screen}");
        }
    }

    // Live search `/` filters across title, model, workspace, and ID.
    app.handle_key_event(key(KeyCode::Char('/'), KeyModifiers::NONE));
    assert_eq!(app.mode, SessionsMode::Search);
    app.handle_paste("oauth");
    assert_eq!(app.filtered_indices.len(), 1);
    assert_eq!(app.current_item().unwrap().id, "20261221-100000-222222");

    // Enter applies filter and returns to Normal mode; Enter again resumes that cross-workspace session.
    app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert_eq!(app.mode, SessionsMode::Normal);
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::Resume {
            workspace: std::path::PathBuf::from("/home/dev/repo-beta"),
            session_id: "20261221-100000-222222".into(),
        }
    );

    // Esc clears active search filter before quitting.
    assert_eq!(
        app.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        SessionsAction::None
    );
    assert_eq!(app.filtered_indices.len(), 4);

    // `w` toggles to Current workspace only (2 sessions in repo-alpha).
    app.handle_key_event(key(KeyCode::Char('w'), KeyModifiers::NONE));
    assert_eq!(app.scope, WorkspaceScope::Current);
    assert_eq!(app.filtered_indices.len(), 2);

    // Back to All workspaces, `s` cycles sort order to Size (2.0 MiB session moves to top).
    app.handle_key_event(key(KeyCode::Char('w'), KeyModifiers::NONE));
    app.handle_key_event(key(KeyCode::Char('s'), KeyModifiers::NONE));
    assert_eq!(app.sort_order, SortOrder::Size);
    assert_eq!(
        app.all_sessions[app.filtered_indices[0]].id,
        "20261221-100000-222222"
    );

    // Refuses to resume active session or missing-workspace session.
    // Cycle back to Recent so indices are deterministic: 0=alpha-idle, 1=beta-idle, 2=active, 3=missing.
    app.handle_key_event(key(KeyCode::Char('s'), KeyModifiers::NONE)); // Workspace
    app.handle_key_event(key(KeyCode::Char('s'), KeyModifiers::NONE)); // Turns
    app.handle_key_event(key(KeyCode::Char('s'), KeyModifiers::NONE)); // Recent
    assert_eq!(app.sort_order, SortOrder::Recent);

    app.selected_idx = 2; // active
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::None
    );
    assert!(app.toast.as_ref().unwrap().0.contains("another agent process"));

    app.selected_idx = 3; // missing workspace
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::None
    );
    assert!(app.toast.as_ref().unwrap().0.contains("no longer exists"));
}

#[test]
fn sessions_tui_supports_multiselect_bulk_delete_rename_and_prune_confirmation() {
    let mut app = SessionsApp::new(
        sample_manager_sessions(),
        std::path::PathBuf::from("/home/dev/repo-alpha"),
        Some(std::path::PathBuf::from("/home/dev")),
        false,
        50,
        Some(30),
    );

    // 1. Inline rename (`r`), edit title, reject empty, submit new title.
    app.handle_key_event(key(KeyCode::Char('r'), KeyModifiers::NONE));
    assert!(matches!(app.mode, SessionsMode::Rename { .. }));

    // Clear with Ctrl+U and try submitting empty -> stays in Rename mode with error toast.
    app.handle_key_event(key(KeyCode::Char('u'), KeyModifiers::CONTROL));
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::None
    );
    assert!(matches!(app.mode, SessionsMode::Rename { .. }));

    // Paste new title and submit -> emits Rename action.
    app.handle_paste("Markdown table fix");
    let mut term = Terminal::new(TestBackend::new(100, 26)).unwrap();
    term.draw(|f| draw_sessions(f, &mut app)).unwrap();
    let rename_screen = buffer_text(&term);
    assert!(rename_screen.contains("Rename title"), "screen: {rename_screen}");
    assert!(
        rename_screen.contains("Markdown table fix"),
        "screen: {rename_screen}"
    );
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::Rename {
            workspace: std::path::PathBuf::from("/home/dev/repo-alpha"),
            session_id: "20261222-140000-111111".into(),
            new_title: "Markdown table fix".into(),
        }
    );
    assert_eq!(app.mode, SessionsMode::Normal);

    // 2. Multi-select with Space (active session cannot be selected) and `a` select-all idle.
    app.selected_idx = 2; // active
    app.handle_key_event(key(KeyCode::Char(' '), KeyModifiers::NONE));
    assert!(app.marked.is_empty());

    app.selected_idx = 0;
    app.handle_key_event(key(KeyCode::Char(' '), KeyModifiers::NONE));
    app.selected_idx = 1;
    app.handle_key_event(key(KeyCode::Char(' '), KeyModifiers::NONE));
    assert_eq!(app.marked.len(), 2);

    // Press `d` -> opens bulk ConfirmDelete card showing count, then `y` emits DeleteBatch.
    app.handle_key_event(key(KeyCode::Char('d'), KeyModifiers::NONE));
    assert!(matches!(app.mode, SessionsMode::ConfirmDelete { .. }));
    term.draw(|f| draw_sessions(f, &mut app)).unwrap();
    let del_screen = buffer_text(&term);
    assert!(
        del_screen.contains("Delete 2 selected sessions"),
        "screen: {del_screen}"
    );
    let del_action = app.handle_key_event(key(KeyCode::Char('y'), KeyModifiers::NONE));
    match del_action {
        SessionsAction::DeleteBatch { targets, is_prune } => {
            assert!(!is_prune);
            assert_eq!(targets.len(), 2);
        }
        other => panic!("expected DeleteBatch, got {other:?}"),
    }

    // 3. Prune (`p`) detects the orphaned missing-workspace session and asks confirmation.
    let now_secs = 1_700_000_600u64;
    app.handle_key_event_at(key(KeyCode::Char('p'), KeyModifiers::NONE), now_secs);
    assert!(matches!(app.mode, SessionsMode::ConfirmPrune { .. }));
    term.draw(|f| draw_sessions(f, &mut app)).unwrap();
    let prune_screen = buffer_text(&term);
    assert!(
        prune_screen.contains("Prune 1 idle session")
            && prune_screen.contains("1 missing workspace"),
        "screen: {prune_screen}"
    );
    assert_eq!(
        app.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        SessionsAction::DeleteBatch {
            targets: vec![(
                std::path::PathBuf::from("/tmp/deleted-experiment"),
                "20261101-080000-444444".into(),
            )],
            is_prune: true,
        }
    );
}

#[test]
fn models_modal_supports_startup_selection_filtering_refresh_and_mid_session_switch() {
    use agent::llm::ModelInfo;

    let models = vec![
        ModelInfo {
            id: "qwen3-coder-32b".into(),
            max_model_len: Some(131_072),
            supports_vision: Some(false),
        },
        ModelInfo {
            id: "llama3.2-vision-11b".into(),
            max_model_len: Some(65_536),
            supports_vision: Some(true),
        },
        ModelInfo {
            id: "deepseek-r1".into(),
            max_model_len: None,
            supports_vision: None,
        },
    ];

    let mut state = AppState::new(
        String::new(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.open_models_modal(models.clone(), true, false);

    // Render startup-required modal on both normal and minimum 40x10 sizes without panicking.
    let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("Select Model (3)"), "screen: {screen}");
    assert!(screen.contains("qwen3-coder-32b"));
    assert!(screen.contains("llama3.2-vision-11b"));
    assert!(screen.contains("vision"));

    let mut tiny = Terminal::new(TestBackend::new(40, 10)).unwrap();
    tiny.draw(|f| render::draw(f, &mut state)).unwrap();

    // Typing filters live; Esc clears filter first without quitting.
    for ch in "vision".chars() {
        assert_eq!(
            state.handle_key_event(key(KeyCode::Char(ch), KeyModifiers::NONE)),
            AppAction::None
        );
    }
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let filtered_screen = buffer_text(&terminal);
    assert!(filtered_screen.contains("Select Model (1/3)"));
    assert!(filtered_screen.contains("llama3.2-vision-11b"));
    assert!(!filtered_screen.contains("deepseek-r1"));

    // First Esc clears the filter; modal remains open.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_some());

    // Ctrl+R requests model refresh.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('r'), KeyModifiers::CONTROL)),
        AppAction::RefreshModels
    );
    state.set_models_modal_items(models.clone());

    // Second Esc in startup-required mode exits cleanly.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::Quit
    );

    // Re-open, filter to "vision", press Enter -> emits SwitchModel.
    state.open_models_modal(models.clone(), true, false);
    state.handle_paste("vision");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SwitchModel {
            model: models[1].clone(),
            lookup_metadata: false,
        }
    );
    assert!(state.active_modal.is_none());

    // Initial ModelSwitched updates state silently (no clutter notice on blank session).
    state.apply_agent_event(AgentEvent::ModelSwitched {
        model: "llama3.2-vision-11b".into(),
        max_context_tokens: Some(65_536),
        vision_enabled: true,
        stripped_images: 0,
        initial: true,
    });
    assert_eq!(state.model, "llama3.2-vision-11b");
    assert_eq!(state.max_context_tokens, Some(65_536));
    assert!(state.vision_enabled);
    assert!(state.blocks.is_empty());

    // Mid-conversation `/model` opens modal & requests RefreshModels.
    state.handle_paste("/model");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::RefreshModels
    );
    assert!(matches!(state.active_modal, Some(ActiveModal::Models { required: false, loading: true, .. })));
    // Esc closes non-required modal without quitting.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.active_modal.is_none());

    // Direct `/model qwen3-coder-32b` emits SwitchModel with lookup_metadata=true.
    state.handle_paste("/model qwen3-coder-32b");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SwitchModel {
            model: ModelInfo {
                id: "qwen3-coder-32b".into(),
                max_model_len: None,
                supports_vision: None,
            },
            lookup_metadata: true,
        }
    );

    // Mid-conversation ModelSwitched updates state and renders switch + stripped-image notices.
    state.apply_agent_event(AgentEvent::ModelSwitched {
        model: "qwen3-coder-32b".into(),
        max_context_tokens: Some(131_072),
        vision_enabled: false,
        stripped_images: 2,
        initial: false,
    });
    assert_eq!(state.model, "qwen3-coder-32b");
    assert!(!state.vision_enabled);
    assert_eq!(state.max_context_tokens, Some(131_072));

    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after = buffer_text(&terminal);
    assert!(after.contains("Switched model to qwen3-coder-32b"));
    assert!(after.contains("Stripped 2 images"));
}

#[test]
fn read_only_session_follower_renders_live_records_status_update_and_hides_composer() {
    use agent::llm::ChatMessage;
    use agent::session::{JsonlSessionStore, SessionLogFollower, SessionRecord, SessionStore};
    use agent::status::StatusKind;
    use agent::tui::follow::{apply_follow_poll, handle_follow_key, new_follow_app_state};

    let root = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let ws = std::fs::canonicalize(ws_dir.path()).unwrap();
    let store = JsonlSessionStore::with_root(root.path().to_path_buf(), 50, Some(30));

    let mut writer = store.create_session(&ws, "qwen3-coder").unwrap();
    let sid = writer.session_id().unwrap().to_string();
    writer
        .append(&SessionRecord::UserPrompt {
            display_text: "Investigate flaky test".into(),
            llm_prompt: "Investigate flaky test".into(),
            preloaded_skill: None,
            timestamp: 1_700_000_000,
        })
        .unwrap();
    writer
        .append(&SessionRecord::ToolStatusUpdateFinished {
            call_id: "su-1".into(),
            status: StatusKind::Completed,
            message: "Root cause fixed in **worker.rs**.".into(),
            llm_message: ChatMessage::tool_result("su-1", "Status update (completed) recorded."),
        })
        .unwrap();

    let session_dir = store.find_session_dir(&ws, &sid).unwrap();
    let mut follower = SessionLogFollower::open(session_dir).unwrap();
    let mut state = new_follow_app_state(sid.clone(), ws.display().to_string(), false, true);
    apply_follow_poll(&mut state, &mut follower);

    let backend = TestBackend::new(100, 24);
    let mut terminal = Terminal::new(backend).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let rendered = buffer_text(&terminal);

    assert!(rendered.contains("FOLLOW [active]"), "screen:\n{rendered}");
    assert!(rendered.contains("Investigate flaky test"), "screen:\n{rendered}");
    assert!(rendered.contains("status_update · completed"), "screen:\n{rendered}");
    assert!(rendered.contains("Root cause fixed in worker.rs."), "screen:\n{rendered}");
    // Composer placeholder and `/help` prompt must not appear in read-only follow mode.
    assert!(!rendered.contains("/help commands"), "screen:\n{rendered}");

    // Dropping writer marks session idle on next poll.
    drop(writer);
    apply_follow_poll(&mut state, &mut follower);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let idle_rendered = buffer_text(&terminal);
    assert!(idle_rendered.contains("FOLLOW [idle]"), "screen:\n{idle_rendered}");

    // `q` exits follower cleanly.
    assert!(handle_follow_key(&mut state, key(KeyCode::Char('q'), KeyModifiers::NONE)));

    // `agent sessions` `f` key emits Follow even on an active session.
    let mut sess_app = SessionsApp::new(
        vec![SessionSummary {
            id: sid.clone(),
            workspace: ws.clone(),
            model: "qwen3-coder".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_000,
            turn_count: 1,
            title: "Active worker".into(),
            interrupted: false,
            active: true,
            size_bytes: 512,
            workspace_exists: true,
        }],
        ws.clone(),
        None,
        false,
        50,
        Some(30),
    );
    assert_eq!(
        sess_app.handle_key_event(key(KeyCode::Char('f'), KeyModifiers::NONE)),
        SessionsAction::Follow {
            workspace: ws,
            session_id: sid,
        }
    );
}

#[test]
fn slash_completion_popup_filters_completes_navigates_and_dismisses_cleanly() {
    let skills = Arc::new(SkillRegistry::from_skills(vec![Skill {
        id: "grill-me".into(),
        name: "Grill Me".into(),
        description: "Pressure test design ideas".into(),
        body: "# Grill Me".into(),
        host_dir: std::path::PathBuf::from("/tmp/grill-me"),
        files: vec![],
    }]));

    let mut state = AppState::with_skills(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
        skills,
    );

    // Typing `/` opens the popup listing built-ins and discovered skills.
    state.handle_key_event(key(KeyCode::Char('/'), KeyModifiers::NONE));
    let suggestions = state.slash_suggestions();
    assert!(suggestions.len() >= 10);
    assert!(suggestions.iter().any(|s| s.command == "/model" && !s.is_skill));
    assert!(suggestions.iter().any(|s| s.command == "/grill-me" && s.is_skill));

    // Renders cleanly on standard and minimum 40x10 terminals without panicking.
    let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let screen = buffer_text(&terminal);
    assert!(screen.contains("/help"), "screen: {screen}");
    assert!(screen.contains("/model"), "screen: {screen}");
    assert!(screen.contains("Tab complete"), "screen: {screen}");

    let mut tiny = Terminal::new(TestBackend::new(40, 10)).unwrap();
    tiny.draw(|f| render::draw(f, &mut state)).unwrap();

    // Down/Up move selection and wrap cleanly.
    assert_eq!(state.slash_popup.selected, 0);
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    assert_eq!(state.slash_popup.selected, 1);
    state.handle_key_event(key(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(state.slash_popup.selected, 0);
    state.handle_key_event(key(KeyCode::Up, KeyModifiers::NONE));
    assert_eq!(state.slash_popup.selected, suggestions.len() - 1);

    // First Esc dismisses popup without clearing `/`; second Esc clears composer.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.slash_suggestions().is_empty());
    assert_eq!(state.composer.text(), "/");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(state.composer.is_empty());

    // Alias filtering: `/res` matches `/sessions` (alias `/resume`).
    state.handle_paste("/res");
    let res_matches = state.slash_suggestions();
    assert!(!res_matches.is_empty());
    assert_eq!(res_matches[0].command, "/sessions");

    // Tab on `/mo` completes `/model ` (with trailing space) and closes popup automatically.
    state.composer.clear();
    state.handle_paste("/mo");
    assert_eq!(state.slash_suggestions()[0].command, "/model");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Tab, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(state.composer.text(), "/model ");
    assert!(state.slash_suggestions().is_empty());

    // Enter on partial built-in `/he` executes `/help` immediately.
    state.composer.clear();
    state.handle_paste("/he");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(matches!(state.active_modal, Some(ActiveModal::Help { .. })));
    state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));

    // Enter on partial skill `/gr` inserts `/grill-me ` without firing off an LLM prompt yet.
    state.handle_paste("/gr");
    assert_eq!(state.slash_suggestions()[0].command, "/grill-me");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(state.composer.text(), "/grill-me ");
    assert!(state.slash_suggestions().is_empty());

    // Exact `/grill-me` + Enter submits the skill turn immediately as before.
    state.composer.clear();
    state.handle_paste("/grill-me");
    let act = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(matches!(act, AppAction::SubmitPrompt(_)));
}

#[test]
fn bang_shell_command_shows_shell_mode_runs_and_reverts_to_normal_mode() {
    use agent::tui::app::AgentUiStatus;

    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    assert!(!state.is_shell_mode());

    // Typing `!` enters visual shell mode with ACCENT_CODE bar and sandbox caption.
    state.handle_key_event(key(KeyCode::Char('!'), KeyModifiers::NONE));
    assert!(state.is_shell_mode());

    let mut terminal = Terminal::new(TestBackend::new(90, 24)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let shell_screen = buffer_text(&terminal);
    assert!(shell_screen.contains("! bash"), "screen: {shell_screen}");
    assert!(
        shell_screen.contains("sandbox (offline)"),
        "screen: {shell_screen}"
    );
    let buf = terminal.backend().buffer();
    let has_shell_accent = (0..buf.area.height).any(|y| {
        (0..buf.area.width).any(|x| {
            let cell = &buf[(x, y)];
            cell.symbol() == "┃" && cell.fg == theme::ACCENT_CODE && cell.bg == theme::BG_SURFACE
        })
    });
    assert!(has_shell_accent, "expected ACCENT_CODE composer bar in ! shell mode");

    // Submitting bare `!` stays idle and does not launch a shell command.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert!(!state.is_busy());

    // Backspacing `!` exits shell mode cleanly.
    state.handle_key_event(key(KeyCode::Backspace, KeyModifiers::NONE));
    assert!(!state.is_shell_mode());

    // Submitting `!git status` emits RunShellCommand and immediately reverts composer to normal mode.
    state.handle_paste("!git status");
    assert!(state.is_shell_mode());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::RunShellCommand("git status".into())
    );
    assert!(state.composer.is_empty());
    assert!(!state.is_shell_mode());
    assert!(matches!(state.status, AgentUiStatus::RunningBash(ref c) if c == "git status"));

    // Receiving ToolStarted -> ToolFinished -> ShellCommandFinished renders the card and returns to Idle.
    state.apply_agent_event(AgentEvent::ToolStarted {
        call_id: "shell_1".into(),
        command: "git status".into(),
    });
    state.apply_agent_event(AgentEvent::ToolFinished {
        call_id: "shell_1".into(),
        command: "git status".into(),
        status: ToolRunStatus::Success,
        exit_code: Some(0),
        duration: Duration::from_millis(42),
        output_preview: "On branch main\nnothing to commit".into(),
        truncated: false,
    });
    state.apply_agent_event(AgentEvent::ShellCommandFinished);
    assert_eq!(state.status, AgentUiStatus::Idle);

    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after = buffer_text(&terminal);
    assert!(after.contains("git status"), "after: {after}");
    assert!(after.contains("On branch main"), "after: {after}");
    assert!(after.contains("qwen3"), "composer caption should return to normal model mode");
}

#[test]
fn live_step_usage_compaction_reset_and_explore_subagent_telemetry_render_accurately() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.max_context_tokens = Some(100_000);

    let mut terminal = Terminal::new(TestBackend::new(100, 26)).unwrap();

    // Start a multi-step turn: StepUsage immediately updates the bottom status bar before TurnFinished.
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::StepUsage {
        prompt_tokens: 19_500,
        completion_tokens: 500,
        tokens_per_sec: Some(62.4),
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let step1 = buffer_text(&terminal);
    assert!(step1.contains("20.0K tok (20%) · 62.4 tok/s"), "step1: {step1}");

    // A tiny step (tokens_per_sec = None) updates context occupancy while carrying forward 62.4 tok/s.
    state.apply_agent_event(AgentEvent::StepUsage {
        prompt_tokens: 34_800,
        completion_tokens: 200,
        tokens_per_sec: None,
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let step2 = buffer_text(&terminal);
    assert!(step2.contains("35.0K tok (35%) · 62.4 tok/s"), "step2: {step2}");

    // Explore subagent updates live ExploreCard with its own context + tok/s without touching the main bar.
    state.apply_agent_event(AgentEvent::ExploreStarted {
        call_id: "x1".into(),
        mission: "inspect parser".into(),
    });
    state.apply_agent_event(AgentEvent::ExploreUsage {
        call_id: "x1".into(),
        context_tokens: Some(8_000),
        tokens_per_sec: Some(71.2),
    });
    state.apply_agent_event(AgentEvent::ExploreProgress {
        call_id: "x1".into(),
        status: "step 2: read src/lib.rs".into(),
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let during_explore = buffer_text(&terminal);
    assert!(
        during_explore.contains("8.0K tok (8%) · 71.2 tok/s"),
        "during_explore: {during_explore}"
    );
    assert!(
        during_explore.contains("35.0K tok (35%) · 62.4 tok/s"),
        "main status bar must stay pinned to main context: {during_explore}"
    );

    // Narrow 40x12 viewport wraps ExploreCard telemetry cleanly without panicking.
    let mut narrow = Terminal::new(TestBackend::new(40, 12)).unwrap();
    narrow.draw(|f| render::draw(f, &mut state)).unwrap();

    // Final step updates latest step tok/s to 41.0; TurnUsage puts turn-average 55.0 on the
    // assistant footer while keeping latest step 41.0 in the bottom status bar.
    state.apply_agent_event(AgentEvent::ExploreFinished {
        call_id: "x1".into(),
        steps: 3,
        duration: Duration::from_secs(3),
        context_tokens: Some(11_000),
        tokens_per_sec: Some(68.0),
        is_error: false,
        preview: "Parser verified.".into(),
    });
    state.apply_agent_event(AgentEvent::ContentDelta("All done.".into()));
    state.apply_agent_event(AgentEvent::StepUsage {
        prompt_tokens: 49_000,
        completion_tokens: 1_000,
        tokens_per_sec: Some(41.0),
    });
    state.apply_agent_event(AgentEvent::TurnUsage {
        prompt_tokens: 49_000,
        completion_tokens: 1_000,
        elapsed: Duration::from_secs(6),
        tokens_per_sec: Some(55.0),
    });
    state.apply_agent_event(AgentEvent::TurnFinished);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let done = buffer_text(&terminal);
    assert!(done.contains("qwen3 · 6.0s · 55.0 tok/s"), "footer: {done}");
    assert!(done.contains("50.0K tok (50%) · 41.0 tok/s"), "bar: {done}");
    assert!(
        done.contains("11.0K tok (11%) · 68.0 tok/s"),
        "explore finished card: {done}"
    );

    // ContextCompacted clears stale telemetry from the status bar immediately.
    state.apply_agent_event(AgentEvent::ContextCompacted {
        before_messages: 12,
        summary_chars: 400,
        automatic: false,
        message: "## Session Summary\n\nSummary body.".into(),
    });
    assert!(state.telemetry.is_none());
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let compacted = buffer_text(&terminal);
    assert!(!compacted.contains("50.0K tok"), "compacted: {compacted}");
}

#[test]
fn compaction_in_progress_indicator_renders_for_manual_and_auto_compaction() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    let mut terminal = Terminal::new(TestBackend::new(96, 24)).unwrap();

    // 1. Manual /compact: TurnStarted must not clobber AgentUiStatus::Compacting back to Thinking.
    state.handle_paste("/compact");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::Compact
    );
    state.apply_agent_event(AgentEvent::TurnStarted);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let manual_after_turn_started = buffer_text(&terminal);
    assert!(
        manual_after_turn_started.contains("Compacting context…"),
        "manual /compact after TurnStarted: {manual_after_turn_started}"
    );
    assert!(
        !manual_after_turn_started.contains("Thinking…"),
        "TurnStarted must not overwrite Compacting: {manual_after_turn_started}"
    );

    state.apply_agent_event(AgentEvent::CompactionStarted { automatic: false });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("Compacting context…"));

    state.apply_agent_event(AgentEvent::ContextCompacted {
        before_messages: 10,
        summary_chars: 300,
        automatic: false,
        message: "## Session Summary\n\nManual summary.".into(),
    });
    state.apply_agent_event(AgentEvent::TurnFinished);
    assert_eq!(state.status, AgentUiStatus::Idle);

    // 2. Auto-compaction mid-turn right after a bash tool finishes:
    // CompactionStarted must replace stale RunningBash status with Compacting context…
    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::ToolStarted {
        call_id: "c1".into(),
        command: "cargo test".into(),
    });
    state.apply_agent_event(AgentEvent::ToolFinished {
        call_id: "c1".into(),
        command: "cargo test".into(),
        status: ToolRunStatus::Success,
        exit_code: Some(0),
        duration: Duration::from_secs(1),
        output_preview: "ok".into(),
        truncated: false,
    });
    state.apply_agent_event(AgentEvent::CompactionStarted { automatic: true });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let auto_compacting = buffer_text(&terminal);
    assert!(
        auto_compacting.contains("Compacting context…"),
        "auto compaction status: {auto_compacting}"
    );
    assert!(
        !auto_compacting.contains("Running bash:"),
        "stale bash status should be replaced: {auto_compacting}"
    );

    // If auto-compaction fails with a warning, status cleanly leaves Compacting back to Thinking.
    state.apply_agent_event(AgentEvent::LoopGuardWarning(
        "Auto-compaction failed (hit max_tokens); continuing with existing context.".into(),
    ));
    assert_eq!(state.status, AgentUiStatus::Thinking);

    // If auto-compaction succeeds, status also transitions to Thinking for the next step.
    state.apply_agent_event(AgentEvent::CompactionStarted { automatic: true });
    assert_eq!(state.status, AgentUiStatus::Compacting);
    state.apply_agent_event(AgentEvent::ContextCompacted {
        before_messages: 14,
        summary_chars: 500,
        automatic: true,
        message: "## Session Summary\n\nAuto summary.".into(),
    });
    assert_eq!(state.status, AgentUiStatus::Thinking);
}

#[test]
fn tool_call_preparing_after_thought_finalizes_reasoning_and_shows_tool_name() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    let mut terminal = Terminal::new(TestBackend::new(96, 24)).unwrap();

    state.apply_agent_event(AgentEvent::TurnStarted);
    state.apply_agent_event(AgentEvent::AssistantStepStarted);
    state.apply_agent_event(AgentEvent::ReasoningDelta("Planning the edit...".into()));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let thinking = buffer_text(&terminal);
    assert!(thinking.contains("Thinking…"), "thinking: {thinking}");

    // Tool call starts streaming without a name yet: reasoning finalizes to Thought and caption shows Streaming…
    state.apply_agent_event(AgentEvent::ToolCallPreparing { tool_name: None });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let unnamed_prep = buffer_text(&terminal);
    assert!(
        unnamed_prep.contains("Streaming…"),
        "unnamed tool prep should show Streaming…: {unnamed_prep}"
    );
    assert!(
        unnamed_prep.contains("Thought ·"),
        "reasoning block should finalize immediately on tool prep: {unnamed_prep}"
    );
    assert!(
        !unnamed_prep.contains("Thinking…"),
        "no active Thinking… should remain: {unnamed_prep}"
    );

    // Once the tool name arrives, caption updates to Preparing <tool>…
    state.apply_agent_event(AgentEvent::ToolCallPreparing {
        tool_name: Some("edit_file".into()),
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let named_prep = buffer_text(&terminal);
    assert!(
        named_prep.contains("Preparing edit_file…"),
        "named tool prep: {named_prep}"
    );

    // Parallel tool call updates caption to the latest tool being prepared.
    state.apply_agent_event(AgentEvent::ToolCallPreparing {
        tool_name: Some("bash".into()),
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let second_prep = buffer_text(&terminal);
    assert!(
        second_prep.contains("Preparing bash…"),
        "second tool prep: {second_prep}"
    );

    // Fast tool completion clears PreparingTool status back to Thinking.
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "e1".into(),
        tool_name: "edit_file".into(),
        summary: "edit src/lib.rs (+1 -1)".into(),
        diff_preview: None,
        is_error: false,
    });
    assert_eq!(state.status, AgentUiStatus::Thinking);
}

#[test]
fn composer_soft_wraps_long_input_expands_scrolls_and_tracks_cursor() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    // 60x24 terminal: outer_margin=2, content_width=56, text_rail_width=52.
    let mut terminal = Terminal::new(TestBackend::new(60, 24)).unwrap();

    // Type a single-line prompt with no newlines that wraps across 3 visual rows.
    let prompt = "alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra";
    state.handle_paste(prompt);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let screen = buffer_text(&terminal);
    assert!(screen.contains("alpha bravo"), "first wrapped line missing: {screen}");
    assert!(screen.contains("romeo sierra"), "last wrapped line missing: {screen}");

    let cursor_end = terminal.get_cursor_position().unwrap();
    let grid = layout::PageGrid::compute(ratatui::layout::Rect::new(0, 0, 60, 24));
    let rail = grid.text_rail_rect(0, 1);
    assert!(
        cursor_end.x >= rail.x && cursor_end.x < rail.x + rail.width,
        "cursor x={} out of rail bounds {}..{}",
        cursor_end.x,
        rail.x,
        rail.x + rail.width
    );

    // Pressing Up moves the cursor up one visual wrapped line inside the composer.
    state.handle_key_event(key(KeyCode::Up, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let cursor_up = terminal.get_cursor_position().unwrap();
    assert_eq!(cursor_up.y, cursor_end.y - 1);

    // Pressing Down returns to the bottom wrapped line.
    state.handle_key_event(key(KeyCode::Down, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let cursor_down = terminal.get_cursor_position().unwrap();
    assert_eq!(cursor_down.y, cursor_end.y);

    // Exceeding COMPOSER_MAX_INPUT_LINES (6 rows) scrolls the composer to keep the newest text & cursor visible.
    state.composer.clear();
    let very_long = (1..=55)
        .map(|i| format!("token{i:02}"))
        .collect::<Vec<_>>()
        .join(" ");
    state.handle_paste(&very_long);
    state.handle_paste(" TAIL_MARKER");
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let scrolled_screen = buffer_text(&terminal);
    assert!(
        scrolled_screen.contains("TAIL_MARKER"),
        "tail of long wrapped composer text must remain visible: {scrolled_screen}"
    );
    assert!(
        state.composer_scroll > 0,
        "expected composer to scroll vertically past 6 visual rows"
    );

    // Cramped terminal at MIN_TERMINAL_HEIGHT (40x10) must never starve transcript or status bar.
    let mut tiny = Terminal::new(TestBackend::new(40, 10)).unwrap();
    tiny.draw(|f| render::draw(f, &mut state)).unwrap();
    let tiny_screen = buffer_text(&tiny);
    assert!(
        tiny_screen.contains("TAIL_MARKER"),
        "tail should stay visible even on 40x10 terminal: {tiny_screen}"
    );
    assert!(
        tiny_screen.contains("/help"),
        "status bar must remain visible on 40x10 terminal: {tiny_screen}"
    );
}

#[test]
fn question_custom_answer_soft_wraps_scrolls_and_supports_cursor_editing() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    state.open_question(
        "q1".into(),
        vec![QuestionItem {
            header: "Approach".into(),
            context: None,
            question: "How should we proceed?".into(),
            options: vec![
                QuestionOption {
                    label: "Fast path".into(),
                    description: "Minimal change".into(),
                },
                QuestionOption {
                    label: "Full refactor".into(),
                    description: "Clean up all callers".into(),
                },
            ],
            placeholder: None,
            multiple: false,
        }],
    );

    let mut terminal = Terminal::new(TestBackend::new(60, 20)).unwrap();

    // Jump directly to row 3 ("Type your own answer") to enter custom typing mode.
    state.handle_key_event(key(KeyCode::Char('3'), KeyModifiers::NONE));
    assert!(state.active_question.as_ref().unwrap().typing_custom);

    // Type a long free-form answer that wraps across multiple lines.
    let answer = "Please implement soft wrapping with accurate cursor tracking so the final ENDWORD stays visible";
    state.handle_paste(answer);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let screen = buffer_text(&terminal);
    assert!(screen.contains("Custom: Please"), "start of custom answer missing: {screen}");
    assert!(screen.contains("ENDWORD"), "wrapped custom answer missing ENDWORD: {screen}");
    assert!(screen.contains("stays visible"), "end of wrapped custom answer missing: {screen}");

    let cursor_end = terminal.get_cursor_position().unwrap();
    let grid = layout::PageGrid::compute(ratatui::layout::Rect::new(0, 0, 60, 20));
    let rail = grid.text_rail_rect(0, 1);
    assert!(
        cursor_end.x > rail.x && cursor_end.x < rail.x + rail.width,
        "custom answer cursor should sit inside rail, got x={}",
        cursor_end.x
    );

    // Mid-text cursor editing: move Left 7 chars (before "visible"), insert "very ".
    for _ in 0..7 {
        state.handle_key_event(key(KeyCode::Left, KeyModifiers::NONE));
    }
    state.handle_paste("very ");
    // Verify Up moves cursor up a visual wrapped line inside the custom answer.
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let before_up = terminal.get_cursor_position().unwrap();
    state.handle_key_event(key(KeyCode::Up, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after_up = terminal.get_cursor_position().unwrap();
    assert_eq!(after_up.y, before_up.y - 1);

    // Jump to End and append enough words to exceed the 65% panel height cap so body scrolling engages.
    state.handle_key_event(key(KeyCode::End, KeyModifiers::NONE));
    let overflow = (1..=45)
        .map(|i| format!("extra{i:02}"))
        .collect::<Vec<_>>()
        .join(" ");
    state.handle_paste(" ");
    state.handle_paste(&overflow);
    state.handle_paste(" FINAL_SENTINEL");
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    let scrolled = buffer_text(&terminal);
    assert!(
        scrolled.contains("FINAL_SENTINEL"),
        "long custom answer must scroll panel to keep latest typed text visible: {scrolled}"
    );

    // Press Esc to leave typing mode while preserving the custom answer; it should still render wrapped.
    state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));
    assert!(!state.active_question.as_ref().unwrap().typing_custom);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let preserved = buffer_text(&terminal);
    assert!(
        preserved.contains("Type your own answer:"),
        "preserved custom answer label missing: {preserved}"
    );

    // Re-enter typing mode and submit with Enter: full edited answer is returned.
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    let action = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    match action {
        AppAction::SubmitQuestion(QuestionResponse::Answered(answers)) => {
            assert_eq!(answers.len(), 1);
            assert!(answers[0].selected[0].contains("ENDWORD stays very visible"));
            assert!(answers[0].selected[0].ends_with("FINAL_SENTINEL"));
        }
        other => panic!("expected SubmitQuestion(Answered), got {other:?}"),
    }
}

#[test]
fn ctrl_l_emits_redraw_action_in_all_modes() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('l'), KeyModifiers::CONTROL)),
        AppAction::Redraw
    );

    // Also works when a modal is open.
    state.handle_paste("/help");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    assert!(state.active_modal.is_some());
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('l'), KeyModifiers::CONTROL)),
        AppAction::Redraw
    );
    state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE));

    // Also works while a question prompt is active (including inside typing_custom).
    state.open_question(
        "q1".into(),
        vec![QuestionItem {
            header: "Check".into(),
            context: None,
            question: "Proceed?".into(),
            options: vec![QuestionOption {
                label: "Yes".into(),
                description: String::new(),
            }],
            placeholder: None,
            multiple: false,
        }],
    );
    state.handle_key_event(key(KeyCode::Char('2'), KeyModifiers::NONE));
    assert_eq!(
        state.handle_key_event(key(KeyCode::Char('l'), KeyModifiers::CONTROL)),
        AppAction::Redraw
    );
}

#[test]
fn open_ended_question_with_markdown_context_supports_multiline_scroll_and_summary_preservation() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://localhost:8000/v1".into(),
        false,
        "/work".into(),
        false,
    );

    // Build a rich Markdown context tall enough to overflow the 65% question panel cap on 22 rows.
    let mut ctx = String::from("### Current Architecture\n\nFound existing handlers in `src/api/`:\n");
    for i in 1..=14 {
        ctx.push_str(&format!("- Endpoint **v{i}** uses `handler_{i}.rs`\n"));
    }
    ctx.push_str("\nTOP_CONTEXT_END");

    state.open_question(
        "q_open".into(),
        vec![
            QuestionItem {
                header: "SLA".into(),
                context: Some(ctx.clone()),
                question: "What throughput and latency targets do you need?".into(),
                options: Vec::new(),
                placeholder: Some("e.g. <50ms p99 at 5k req/s".into()),
                multiple: false,
            },
            QuestionItem {
                header: "Deploy".into(),
                context: Some("Deploy target impacts binary packaging.".into()),
                question: "Which target environment?".into(),
                options: vec![
                    QuestionOption {
                        label: "Single Linux VM".into(),
                        description: "Systemd service".into(),
                    },
                    QuestionOption {
                        label: "Kubernetes".into(),
                        description: "Containerized pods".into(),
                    },
                ],
                placeholder: None,
                multiple: false,
            },
        ],
    );

    // Open-ended question opens directly in typing mode and starts scrolled to top of Markdown context.
    {
        let q = state.active_question.as_ref().unwrap();
        assert!(q.is_open_ended());
        assert!(q.typing_custom);
        assert!(q.manual_scroll);
    }

    let mut terminal = Terminal::new(TestBackend::new(76, 22)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let initial = buffer_text(&terminal);
    assert!(
        initial.contains("Current Architecture"),
        "long Markdown context should start at top so user can read it first: {initial}"
    );
    assert!(
        initial.contains("(free text)"),
        "open-ended header indicator missing: {initial}"
    );
    assert!(
        initial.contains("PgUp/PgDn scroll"),
        "overflow scroll hint missing: {initial}"
    );

    // PageDown scrolls inside the overflowing question panel to reveal the question & placeholder.
    state.handle_key_event(key(KeyCode::PageDown, KeyModifiers::NONE));
    state.handle_key_event(key(KeyCode::PageDown, KeyModifiers::NONE));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let scrolled = buffer_text(&terminal);
    assert!(
        scrolled.contains("What throughput and latency targets do you need?"),
        "question prompt should be visible after PageDown: {scrolled}"
    );
    assert!(
        scrolled.contains("e.g. <50ms p99 at 5k req/s"),
        "open-ended placeholder missing: {scrolled}"
    );

    // Mouse wheel up over the question panel scrolls back up into context without snapping away.
    let panel = state.active_question.as_ref().unwrap().panel_rect;
    state.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::ScrollUp,
        column: panel.x + 4,
        row: panel.y + 2,
        modifiers: KeyModifiers::NONE,
    });
    let scroll_after_wheel = state.active_question.as_ref().unwrap().body_scroll;
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert_eq!(
        state.active_question.as_ref().unwrap().body_scroll,
        scroll_after_wheel,
        "manual scroll must not snap back before typing"
    );

    // Typing resumes auto-follow to the answer input; Shift+Enter and paste preserve newlines.
    state.handle_paste("p99 < 40ms");
    state.handle_key_event(key(KeyCode::Enter, KeyModifiers::SHIFT));
    state.handle_paste("sustained 10k req/s\nwith graceful backpressure");
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let typed = buffer_text(&terminal);
    assert!(typed.contains("p99 < 40ms"), "first line missing: {typed}");
    assert!(typed.contains("sustained 10k req/s"), "second line missing: {typed}");
    assert!(
        typed.contains("with graceful backpressure"),
        "pasted third line missing: {typed}"
    );

    // Tab switches to the choice-based second tab (leaving typing_custom false), BackTab returns to free text.
    state.handle_key_event(key(KeyCode::Tab, KeyModifiers::NONE));
    assert!(!state.active_question.as_ref().unwrap().is_open_ended());
    assert!(!state.active_question.as_ref().unwrap().typing_custom);
    state.handle_key_event(key(KeyCode::BackTab, KeyModifiers::SHIFT));
    assert!(state.active_question.as_ref().unwrap().is_open_ended());
    assert!(state.active_question.as_ref().unwrap().typing_custom);

    // Enter submits the open-ended answer and advances automatically to tab 2; Enter selects choice 1.
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    assert_eq!(state.active_question.as_ref().unwrap().current, 1);
    let action = state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE));
    let answers = match action {
        AppAction::SubmitQuestion(QuestionResponse::Answered(answers)) => answers,
        other => panic!("expected SubmitQuestion(Answered), got {other:?}"),
    };
    assert_eq!(answers.len(), 2);
    assert_eq!(
        answers[0].selected,
        vec!["p99 < 40ms\nsustained 10k req/s\nwith graceful backpressure"]
    );
    assert!(
        answers[0]
            .context
            .as_deref()
            .is_some_and(|c| c.contains("Current Architecture"))
    );
    assert_eq!(answers[1].selected, vec!["Single Linux VM"]);

    // Applying QuestionAnswered renders preserved Markdown context inside QuestionSummary.
    state.apply_agent_event(AgentEvent::QuestionAnswered {
        answers,
        dismissed: false,
    });
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let summary = buffer_text(&terminal);
    assert!(
        summary.contains("Deploy target impacts binary packaging."),
        "QuestionSummary must preserve Markdown context in transcript: {summary}"
    );
    assert!(summary.contains("Single Linux VM"));

    // Verify Esc directly dismisses an open-ended question without needing a second keypress.
    state.open_question(
        "q_esc".into(),
        vec![QuestionItem {
            header: "Notes".into(),
            context: None,
            question: "Anything else?".into(),
            options: Vec::new(),
            placeholder: None,
            multiple: false,
        }],
    );
    assert_eq!(
        state.handle_key_event(key(KeyCode::Esc, KeyModifiers::NONE)),
        AppAction::SubmitQuestion(QuestionResponse::Dismissed)
    );
}

#[test]
fn resumed_session_reflows_blocks_to_new_terminal_widths() {
    use agent::session::{LoadedSession, TranscriptSnapshot};

    let long_prose = "This is a deliberately long assistant paragraph that should wrap differently when resumed in an 80-column pane versus a 140-column wide terminal window or a narrow 56-column split.";
    let loaded = LoadedSession {
        id: "20261227-120000-abcdef".into(),
        workspace: std::path::PathBuf::from("/tmp/ws"),
        saved_model: "qwen3".into(),
        created_at: 1_700_000_000,
        messages: Vec::new(),
        transcript: vec![
            TranscriptSnapshot::User {
                text: "Explain the layout reflow behavior across terminal resizes in detail.".into(),
            },
            TranscriptSnapshot::AssistantMarkdown {
                text: format!("{long_prose}\n\n```rust\nlet value = 42;\n```"),
                footer: Some("qwen3 · 1.2s · 40.0 tok/s".into()),
            },
            TranscriptSnapshot::ToolActivity {
                tool_name: "edit_file".into(),
                summary: "edit src/lib.rs (+2 -1)".into(),
                diff_preview: Some("@@ -1,2 +1,3 @@\n-old\n+new\n+more".into()),
                is_error: false,
            },
        ],
        last_usage: None,
        last_prompt_tokens: 0,
        pending_shell_context: Vec::new(),
        title: None,
        title_manually_set: false,
        user_turn_count: 1,
        interrupted: false,
        can_continue: false,
        repaired_tool_calls: 0,
        stripped_images: 0,
        warnings: Vec::new(),
    };

    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );
    state.restore_session(&loaded);

    // 1. Render at 80x30 (content_width = 76).
    let mut term_80 = Terminal::new(TestBackend::new(80, 30)).unwrap();
    term_80.draw(|f| render::draw(f, &mut state)).unwrap();
    assert_eq!(state.last_content_width, 76);
    let prose_lines_80 = state.blocks[1].render_lines(76).len();
    let user_line_w_80 = state.blocks[0].render_lines(76)[0].width();
    assert_eq!(user_line_w_80, 76);

    // 2. Same restored state rendered in a wider 140x30 terminal (content_width = 134).
    let mut term_140 = Terminal::new(TestBackend::new(140, 30)).unwrap();
    term_140.draw(|f| render::draw(f, &mut state)).unwrap();
    assert_eq!(state.last_content_width, 134);
    let prose_lines_140 = state.blocks[1].render_lines(134).len();
    let user_line_w_140 = state.blocks[0].render_lines(134)[0].width();
    let diff_line_w_140 = state.blocks[2].render_lines(134)[0].width();
    assert_eq!(user_line_w_140, 134);
    assert_eq!(diff_line_w_140, 134);
    assert!(
        prose_lines_140 < prose_lines_80,
        "wider terminal should wrap prose into fewer lines ({prose_lines_140} vs {prose_lines_80})"
    );

    // 3. Narrow 56x24 terminal (content_width = 52): every card & line fits cleanly within 52 cols.
    let mut term_56 = Terminal::new(TestBackend::new(56, 24)).unwrap();
    term_56.draw(|f| render::draw(f, &mut state)).unwrap();
    assert_eq!(state.last_content_width, 52);
    for block in &mut state.blocks {
        for line in block.render_lines(52) {
            assert!(
                line.width() <= 52,
                "rendered line exceeded narrow content_width 52: '{}' ({})",
                line,
                line.width()
            );
        }
    }
}

#[test]
fn mouse_click_expands_and_collapses_cards_without_breaking_selection() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );

    // 1. Truncated 35-line diff card (> DIFF_PREVIEW_LINES = 20).
    let big_diff = (1..=35)
        .map(|i| format!("+let diff_item_{i:02} = {i};"))
        .collect::<Vec<_>>()
        .join("\n");
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "e1".into(),
        tool_name: "edit_file".into(),
        summary: "edit src/big.rs (+35 -0)".into(),
        diff_preview: Some(big_diff),
        is_error: false,
    });

    // 2. Truncated 24-line bash card (> BASH_PREVIEW_LINES = 16).
    let big_bash = (1..=24)
        .map(|i| format!("bash-line-{i:02}"))
        .collect::<Vec<_>>()
        .join("\n");
    state.apply_agent_event(AgentEvent::ToolFinished {
        call_id: "b1".into(),
        command: "seq 1 24".into(),
        status: ToolRunStatus::Success,
        exit_code: Some(0),
        duration: Duration::from_millis(25),
        output_preview: big_bash,
        truncated: false,
    });

    // 3. Truncated 12-line ExploreCard (> EXPLORE_PREVIEW_LINES = 6).
    let big_explore = (1..=12)
        .map(|i| format!("finding-{i:02}"))
        .collect::<Vec<_>>()
        .join("\n");
    state.apply_agent_event(AgentEvent::ExploreStarted {
        call_id: "x1".into(),
        mission: "Audit crates".into(),
    });
    state.apply_agent_event(AgentEvent::ExploreFinished {
        call_id: "x1".into(),
        steps: 3,
        duration: Duration::from_millis(200),
        context_tokens: Some(1200),
        tokens_per_sec: Some(50.0),
        is_error: false,
        preview: big_explore,
    });

    // 4. Collapsed Reasoning block.
    state.apply_agent_event(AgentEvent::ReasoningDelta("deep thought secret".into()));
    state.apply_agent_event(AgentEvent::TurnFinished);

    let mut terminal = Terminal::new(TestBackend::new(100, 60)).unwrap();
    let click_row = |state: &mut AppState, term: &mut Terminal<TestBackend>, needle: &str| {
        term.draw(|f| render::draw(f, state)).unwrap();
        let rect = state.transcript_rect;
        let text = buffer_text(term);
        let row = text
            .lines()
            .enumerate()
            .find(|(_, line)| line.contains(needle))
            .map(|(idx, _)| idx as u16)
            .unwrap_or_else(|| panic!("expected '{needle}' in frame:\n{text}"));
        let col = rect.x + 4;
        state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), col, row));
        state.handle_mouse_event(mouse(MouseEventKind::Up(MouseButton::Left), col, row));
        term.draw(|f| render::draw(f, state)).unwrap();
    };

    // Initially: diff shows 15 hidden lines, bash shows 8 earlier lines, explore shows 6 more lines, thought collapsed.
    state.scroll_to_top();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let initial = buffer_text(&terminal);
    assert!(initial.contains("15 more diff lines — click to expand"), "{initial}");
    assert!(!initial.contains("diff_item_35"), "{initial}");
    assert!(initial.contains("8 earlier lines — click to expand"), "{initial}");
    assert!(!initial.contains("bash-line-01"), "{initial}");

    // Click right in the middle of the diff body -> expands full 35-line diff!
    click_row(&mut state, &mut terminal, "diff_item_05");
    let after_diff_expand = buffer_text(&terminal);
    assert!(after_diff_expand.contains("diff_item_35"), "{after_diff_expand}");
    assert!(
        after_diff_expand.contains("click to collapse (35 diff lines)"),
        "{after_diff_expand}"
    );

    let find_display_col = |frame_text: &str, row: u16, needle: &str| -> u16 {
        let line = frame_text.lines().nth(row as usize).unwrap();
        let byte_idx = line.find(needle).unwrap();
        unicode_width::UnicodeWidthStr::width(&line[..byte_idx]) as u16
    };

    // Drag-selecting text inside the expanded diff body copies text WITHOUT collapsing the card!
    let diff_body_row = after_diff_expand
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("diff_item_05"))
        .map(|(idx, _)| idx as u16)
        .unwrap();
    let diff_col = find_display_col(&after_diff_expand, diff_body_row, "diff_item_05");
    state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), diff_col, diff_body_row));
    state.handle_mouse_event(mouse(
        MouseEventKind::Drag(MouseButton::Left),
        diff_col + 11,
        diff_body_row,
    ));
    let dragged = state.handle_mouse_event(mouse(
        MouseEventKind::Up(MouseButton::Left),
        diff_col + 11,
        diff_body_row,
    ));
    assert_eq!(dragged, AppAction::CopyClipboard("diff_item_05".into()));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(
        buffer_text(&terminal).contains("diff_item_35"),
        "drag-selecting inside diff body must not collapse the diff card"
    );

    // Clicking anywhere inside the expanded diff body collapses it cleanly with ▸ 35 lines badge!
    click_row(&mut state, &mut terminal, "diff_item_10");
    let after_diff_collapse = buffer_text(&terminal);
    assert!(!after_diff_collapse.contains("diff_item_01"), "{after_diff_collapse}");
    assert!(after_diff_collapse.contains("▸ 35 lines"), "{after_diff_collapse}");

    // Drag-selecting across the collapsed diff header copies text WITHOUT expanding the card!
    let hdr_row = after_diff_collapse
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("src/big.rs"))
        .map(|(idx, _)| idx as u16)
        .unwrap();
    let hdr_col = find_display_col(&after_diff_collapse, hdr_row, "src/big.rs");
    state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), hdr_col, hdr_row));
    state.handle_mouse_event(mouse(MouseEventKind::Drag(MouseButton::Left), hdr_col + 9, hdr_row));
    let drag_copy = state.handle_mouse_event(mouse(
        MouseEventKind::Up(MouseButton::Left),
        hdr_col + 9,
        hdr_row,
    ));
    assert!(matches!(drag_copy, AppAction::CopyClipboard(ref s) if s.contains("src/big.rs")));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(
        !buffer_text(&terminal).contains("diff_item_01"),
        "dragging over header must select text, not toggle collapse"
    );

    // Click inside bash output body -> expands full 24-line output!
    click_row(&mut state, &mut terminal, "bash-line-20");
    let after_bash_expand = buffer_text(&terminal);
    assert!(after_bash_expand.contains("bash-line-01"), "{after_bash_expand}");
    assert!(after_bash_expand.contains("bash-line-24"), "{after_bash_expand}");

    // Click inside expanded bash output -> collapses bash card cleanly.
    click_row(&mut state, &mut terminal, "bash-line-05");
    let after_bash_collapse = buffer_text(&terminal);
    assert!(!after_bash_collapse.contains("bash-line-24"), "{after_bash_collapse}");
    assert!(after_bash_collapse.contains("24 lines"), "{after_bash_collapse}");

    // Click inside ExploreCard preview body -> reveals finding-12!
    click_row(&mut state, &mut terminal, "finding-03");
    let after_explore_expand = buffer_text(&terminal);
    assert!(after_explore_expand.contains("finding-12"), "{after_explore_expand}");

    // Click Reasoning header -> expands to reveal deep thought secret; clicking thought body collapses it!
    click_row(&mut state, &mut terminal, "▸ Thought");
    let after_thought_expand = buffer_text(&terminal);
    assert!(
        after_thought_expand.contains("deep thought secret"),
        "{after_thought_expand}"
    );
    click_row(&mut state, &mut terminal, "deep thought secret");
    let after_thought_collapse = buffer_text(&terminal);
    assert!(
        !after_thought_collapse.contains("deep thought secret"),
        "{after_thought_collapse}"
    );
}

#[test]
fn resumed_large_session_lazily_highlights_only_visible_blocks() {
    use agent::session::{LoadedSession, TranscriptSnapshot};

    let mut transcript = Vec::new();
    for i in 0..30 {
        transcript.push(TranscriptSnapshot::User {
            text: format!("Turn {i} prompt"),
        });
        transcript.push(TranscriptSnapshot::AssistantMarkdown {
            text: format!(
                "Turn {i} explanation.\n\n```rust\nfn turn_{i}(x: usize) -> usize {{\n    x + {i}\n}}\n```"
            ),
            footer: Some("qwen3 · 1.0s".into()),
        });
    }

    let loaded = LoadedSession {
        id: "20261227-130000-112233".into(),
        workspace: std::path::PathBuf::from("/tmp/ws"),
        saved_model: "qwen3".into(),
        created_at: 1_700_000_000,
        messages: Vec::new(),
        transcript,
        last_usage: None,
        last_prompt_tokens: 0,
        pending_shell_context: Vec::new(),
        title: None,
        title_manually_set: false,
        user_turn_count: 30,
        interrupted: false,
        can_continue: false,
        repaired_tool_calls: 0,
        stripped_images: 0,
        warnings: Vec::new(),
    };

    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );
    state.restore_session(&loaded);

    let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let total_after_bottom_draw = state.last_total_lines;

    // Early off-screen AssistantMarkdown block (index 1) must stay measured-only (zero syntect),
    // while the visible bottom AssistantMarkdown block (last index) is syntax-highlighted.
    assert!(
        !state.blocks[1].is_cache_highlighted(),
        "off-screen top AssistantMarkdown block must not run syntect during initial bottom draw"
    );
    let last_md_idx = state.blocks.len() - 2; // before the trailing "Resumed session..." Notice
    assert!(
        state.blocks[last_md_idx].is_cache_highlighted(),
        "visible bottom AssistantMarkdown block must be syntax-highlighted"
    );

    // Scrolling to the top lazily highlights block 1 without changing total_lines by a single row.
    state.scroll_to_top();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(
        state.blocks[1].is_cache_highlighted(),
        "top AssistantMarkdown block must highlight once scrolled into view"
    );
    assert_eq!(
        state.last_total_lines, total_after_bottom_draw,
        "lazy syntax highlighting must never shift total_lines"
    );
}

#[test]
fn slash_title_command_displays_and_updates_session_title() {
    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );

    // `/title` appears in slash autocomplete suggestions.
    state.handle_paste("/tit");
    let suggestions = state.slash_suggestions();
    assert!(suggestions.iter().any(|s| s.command == "/title"));

    // `/title` with no args reports current title status.
    state.composer.clear();
    state.handle_paste("/title");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    let mut terminal = Terminal::new(TestBackend::new(80, 20)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("no title yet"));

    // `/title Custom Goal` emits `AppAction::SetSessionTitle`.
    state.handle_paste("/title Custom Goal");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::SetSessionTitle("Custom Goal".into())
    );

    // `AgentEvent::TitleChanged` updates `current_session_title` and `/title` prints it.
    state.apply_agent_event(AgentEvent::TitleChanged {
        title: "Custom Goal".into(),
        manual: true,
    });
    assert_eq!(state.current_session_title.as_deref(), Some("Custom Goal"));

    state.handle_paste("/title");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::None
    );
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(buffer_text(&terminal).contains("Session title: Custom Goal"));

    // `/clear` resets `current_session_title`.
    state.handle_paste("/clear");
    assert_eq!(
        state.handle_key_event(key(KeyCode::Enter, KeyModifiers::NONE)),
        AppAction::ClearHistory
    );
    assert_eq!(state.current_session_title, None);
}

#[test]
fn learn_mode_shortcut_in_sessions_tui_and_lesson_diff_card_rendering() {
    use agent::agent::PromptSubmission;
    use agent::session::SessionSummary;
    use agent::tui::sessions::{SessionsAction, SessionsApp};
    use std::path::PathBuf;

    let mut sessions_app = SessionsApp::new(
        vec![SessionSummary {
            id: "20261227-120000-abcdef".into(),
            workspace: PathBuf::from("/tmp/repo"),
            workspace_exists: true,
            model: "qwen3".into(),
            created_at: 1_700_000_000,
            updated_at: 1_700_000_100,
            turn_count: 4,
            title: "Fix xterm mouse".into(),
            active: true,
            interrupted: false,
            size_bytes: 4096,
        }],
        PathBuf::from("/tmp/repo"),
        None,
        false,
        50,
        Some(30),
    );
    // `l` launches read-only `Learn` even on an `[active]` session.
    assert_eq!(
        sessions_app.handle_key_event(key(KeyCode::Char('l'), KeyModifiers::NONE)),
        SessionsAction::Learn {
            workspace: PathBuf::from("/tmp/repo"),
            session_id: "20261227-120000-abcdef".into(),
        }
    );

    // Enqueued initial submission + `save_lesson` diff card render cleanly in the TUI.
    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "learn:20261227-120000-abcdef".into(),
        false,
    );
    state.enqueue_initial_submission(&PromptSubmission {
        display_text: "Analyze session 20261227-120000-abcdef for reusable skill lessons".into(),
        llm_prompt: "huge digest".into(),
        preloaded_skill: None,
    });
    state.apply_agent_event(AgentEvent::ToolActivity {
        call_id: "ls_1".into(),
        tool_name: "save_lesson".into(),
        summary: "save_lesson xterm-mouse.md (created, +12 -0)".into(),
        diff_preview: Some("@@ -1,0 +1,2 @@\n+name: \"XTerm Mouse\"\n+kind: update_skill".into()),
        is_error: false,
    });
    state.apply_agent_event(AgentEvent::TurnFinished);

    let mut terminal = Terminal::new(TestBackend::new(100, 28)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let frame = buffer_text(&terminal);
    assert!(frame.contains("Analyze session 20261227-120000-abcdef"), "{frame}");
    assert!(frame.contains("lesson"), "{frame}");
    assert!(frame.contains("xterm-mouse.md"), "{frame}");
    assert!(frame.contains("+name: \"XTerm Mouse\""), "{frame}");
}

#[test]
fn compaction_result_starts_collapsed_and_expands_on_click_across_live_resume_and_follow() {
    use agent::llm::ChatMessage;
    use agent::session::{LoadedSession, SessionRecord, TranscriptSnapshot};

    let handoff = "[Context compacted — prior conversation history was summarized to stay within context limits]\n\n\
## Session Summary\n\n\
- Updated `src/tui/app.rs` for collapsible compaction cards.\n\
- Verified `cargo test` passes.\n\n\
## Previously Loaded Skills\n\n\
- `rust-tui` (Rust TUI)\n\n\
Continue cleanly from this state without repeating already-completed work.";

    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );
    state.apply_agent_event(AgentEvent::ContextCompacted {
        before_messages: 18,
        summary_chars: 210,
        automatic: false,
        message: handoff.into(),
    });

    let mut terminal = Terminal::new(TestBackend::new(100, 32)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let initial = buffer_text(&terminal);
    assert!(
        initial.contains("▸ Compacted conversation context (18 messages -> 210 char summary)."),
        "collapsed header missing:\n{initial}"
    );
    assert!(initial.contains("click to view"), "{initial}");
    assert!(
        !initial.contains("Session Summary") && !initial.contains("Updated src/tui/app.rs"),
        "compaction body must stay hidden by default:\n{initial}"
    );

    // Ctrl+O is dedicated to tool/diff/explore cards and must not expand compaction blocks.
    state.handle_key_event(key(KeyCode::Char('o'), KeyModifiers::CONTROL));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let after_ctrl_o = buffer_text(&terminal);
    assert!(
        !after_ctrl_o.contains("Session Summary"),
        "Ctrl+O must not expand compaction blocks:\n{after_ctrl_o}"
    );

    let click_row = |state: &mut AppState, term: &mut Terminal<TestBackend>, needle: &str| {
        term.draw(|f| render::draw(f, state)).unwrap();
        let rect = state.transcript_rect;
        let text = buffer_text(term);
        let row = text
            .lines()
            .enumerate()
            .find(|(_, line)| line.contains(needle))
            .map(|(idx, _)| idx as u16)
            .unwrap_or_else(|| panic!("expected '{needle}' in frame:\n{text}"));
        let col = rect.x + 4;
        state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), col, row));
        state.handle_mouse_event(mouse(MouseEventKind::Up(MouseButton::Left), col, row));
        term.draw(|f| render::draw(f, state)).unwrap();
    };

    // Single-clicking the collapsed compaction row expands the full compacted message inline.
    click_row(&mut state, &mut terminal, "Compacted conversation context");
    let expanded = buffer_text(&terminal);
    assert!(
        expanded.contains("▾ Compacted conversation context (18 messages -> 210 char summary)."),
        "expanded header missing:\n{expanded}"
    );
    assert!(expanded.contains("Session Summary"), "{expanded}");
    assert!(expanded.contains("src/tui/app.rs"), "{expanded}");
    assert!(expanded.contains("Previously Loaded Skills"), "{expanded}");
    assert!(expanded.contains("rust-tui"), "{expanded}");
    assert!(expanded.contains("▾ click to collapse"), "{expanded}");

    // Drag-selecting text inside the expanded card copies it cleanly without collapsing.
    let body_row = expanded
        .lines()
        .enumerate()
        .find(|(_, line)| line.contains("src/tui/app.rs"))
        .map(|(idx, _)| idx as u16)
        .unwrap();
    let line_str = expanded.lines().nth(body_row as usize).unwrap();
    let byte_idx = line_str.find("src/tui/app.rs").unwrap();
    let col = unicode_width::UnicodeWidthStr::width(&line_str[..byte_idx]) as u16;
    state.handle_mouse_event(mouse(MouseEventKind::Down(MouseButton::Left), col, body_row));
    state.handle_mouse_event(mouse(
        MouseEventKind::Drag(MouseButton::Left),
        col + 13,
        body_row,
    ));
    let copied = state.handle_mouse_event(mouse(
        MouseEventKind::Up(MouseButton::Left),
        col + 13,
        body_row,
    ));
    assert_eq!(copied, AppAction::CopyClipboard("src/tui/app.rs".into()));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(
        buffer_text(&terminal).contains("Session Summary"),
        "drag-selecting inside expanded compaction card must not collapse it"
    );

    // Narrow viewport renders both expanded and collapsed states without panicking.
    let mut narrow = Terminal::new(TestBackend::new(40, 12)).unwrap();
    narrow.draw(|f| render::draw(f, &mut state)).unwrap();

    // Clicking anywhere on the expanded compaction card collapses it back cleanly.
    click_row(&mut state, &mut terminal, "Session Summary");
    let collapsed_again = buffer_text(&terminal);
    assert!(collapsed_again.contains("▸ Compacted conversation context"), "{collapsed_again}");
    assert!(!collapsed_again.contains("Session Summary"), "{collapsed_again}");

    // Resumed session (`TranscriptSnapshot::Compacted`) starts collapsed and expands on click.
    let loaded = LoadedSession {
        id: "20261227-140000-aabbcc".into(),
        workspace: std::path::PathBuf::from("/tmp/ws"),
        saved_model: "qwen3".into(),
        created_at: 1_700_000_000,
        messages: Vec::new(),
        transcript: vec![TranscriptSnapshot::Compacted {
            before_messages: 22,
            summary_chars: 350,
            automatic: true,
            message: "## Session Summary\n\nRestored compaction payload.".into(),
        }],
        last_usage: None,
        last_prompt_tokens: 0,
        pending_shell_context: Vec::new(),
        title: None,
        title_manually_set: false,
        user_turn_count: 1,
        interrupted: false,
        can_continue: false,
        repaired_tool_calls: 0,
        stripped_images: 0,
        warnings: Vec::new(),
    };
    state.restore_session(&loaded);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let restored = buffer_text(&terminal);
    assert!(
        restored.contains("▸ Auto-compacted conversation context (22 messages -> 350 char summary)."),
        "{restored}"
    );
    assert!(!restored.contains("Restored compaction payload."), "{restored}");
    click_row(&mut state, &mut terminal, "Auto-compacted conversation context");
    assert!(buffer_text(&terminal).contains("Restored compaction payload."));

    // Live-tail replay (`SessionRecord::Compacted`) also starts collapsed and expands on click.
    let mut follower = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );
    follower.apply_session_record(SessionRecord::Compacted {
        compacted_messages: vec![
            ChatMessage::system("sys prompt"),
            ChatMessage::user("## Session Summary\n\nFollowed compaction payload."),
        ],
        before_messages: 9,
        summary_chars: 120,
        automatic: false,
        timestamp: 1_700_000_010,
    });
    terminal.draw(|f| render::draw(f, &mut follower)).unwrap();
    let followed = buffer_text(&terminal);
    assert!(followed.contains("▸ Compacted conversation context (9 messages -> 120 char summary)."));
    assert!(!followed.contains("Followed compaction payload."));
    click_row(&mut follower, &mut terminal, "Compacted conversation context");
    let followed_expanded = buffer_text(&terminal);
    assert!(followed_expanded.contains("Followed compaction payload."));
    assert!(!followed_expanded.contains("sys prompt"));
}

#[test]
fn follow_tail_window_shows_banner_supports_chunked_home_scroll_prefetch_and_banner_click() {
    use agent::session::{JsonlSessionStore, SessionLogFollower, SessionRecord, SessionStore};
    use agent::tui::follow::{
        apply_follow_load_older, apply_follow_poll, handle_follow_key, new_follow_app_state,
    };

    let tmp = tempfile::TempDir::new().unwrap();
    let ws = tmp.path().join("repo");
    std::fs::create_dir_all(&ws).unwrap();
    let store = JsonlSessionStore::with_root(tmp.path().join("sessions"), 50, Some(30));

    let mut writer = store.create_session(&ws, "qwen-tail").unwrap();
    let sid = writer.session_id().unwrap().to_string();
    for i in 0..40usize {
        writer
            .append(&SessionRecord::UserPrompt {
                display_text: format!("Question #{i:02} {}", "q".repeat(80)),
                llm_prompt: format!("Question #{i:02} {}", "q".repeat(80)),
                preloaded_skill: None,
                timestamp: 1_700_000_000 + i as u64,
            })
            .unwrap();
        writer
            .append(&SessionRecord::AssistantFinal {
                content: format!("Answer #{i:02} {}", "a".repeat(120)),
            })
            .unwrap();
    }

    let session_dir = store.session_dir(&ws, &sid).unwrap();
    let mut follower = SessionLogFollower::open_with_window(session_dir, 1500, 1500).unwrap();
    let mut state = new_follow_app_state(sid, ws.display().to_string(), false, true);
    apply_follow_poll(&mut state, &mut follower);

    let initial_blocks = state.blocks.len();
    let initial_earlier = state.follow_earlier_bytes();
    assert!(initial_earlier > 0, "tail window should leave earlier history unloaded");
    assert!(initial_blocks < 80, "should only load recent tail, got {initial_blocks} blocks");

    let mut terminal = Terminal::new(TestBackend::new(100, 24)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let bottom_screen = buffer_text(&terminal);
    assert!(bottom_screen.contains("Answer #39"), "{bottom_screen}");

    // First `g` jumps to top of the loaded window WITHOUT loading earlier chunks yet.
    assert!(!handle_follow_key(&mut state, key(KeyCode::Char('g'), KeyModifiers::NONE)));
    assert!(
        !apply_follow_load_older(&mut state, &mut follower),
        "first g press must not eagerly load older history"
    );
    assert_eq!(state.blocks.len(), initial_blocks);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    let top_screen = buffer_text(&terminal);
    assert!(top_screen.contains("earlier history"), "{top_screen}");
    assert!(
        top_screen.contains("G / End to jump to bottom"),
        "follow mode jump-to-bottom pill should advertise G / End:\n{top_screen}"
    );

    // Second `g` while already at row 0 loads the next older chunk.
    assert!(!handle_follow_key(&mut state, key(KeyCode::Char('g'), KeyModifiers::NONE)));
    assert!(
        apply_follow_load_older(&mut state, &mut follower),
        "second g press at row 0 should load the next older chunk"
    );
    assert!(state.blocks.len() > initial_blocks);
    assert!(state.follow_earlier_bytes() < initial_earlier);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    // Clicking the top banner loads another older chunk.
    let before_click = state.blocks.len();
    let banner_row = (0..24u16)
        .find(|&y| {
            let line: String = (0..100u16)
                .map(|x| terminal.backend().buffer()[(x, y)].symbol())
                .collect();
            line.contains("earlier history")
        })
        .expect("earlier history banner row must be visible");
    let click_x = state.transcript_rect.x + 2;
    state.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::Down(MouseButton::Left),
        column: click_x,
        row: banner_row,
        modifiers: KeyModifiers::NONE,
    });
    state.handle_mouse_event(MouseEvent {
        kind: MouseEventKind::Up(MouseButton::Left),
        column: click_x,
        row: banner_row,
        modifiers: KeyModifiers::NONE,
    });
    assert!(
        apply_follow_load_older(&mut state, &mut follower),
        "clicking top banner should load another older chunk"
    );
    assert!(state.blocks.len() > before_click);
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    // Scrolling up repeatedly near the top seamlessly prefetches until all history is loaded.
    let mut safety = 0;
    while follower.has_earlier_history() && safety < 200 {
        handle_follow_key(&mut state, key(KeyCode::PageUp, KeyModifiers::NONE));
        apply_follow_load_older(&mut state, &mut follower);
        terminal.draw(|f| render::draw(f, &mut state)).unwrap();
        safety += 1;
    }
    assert_eq!(state.follow_earlier_bytes(), 0);
    assert_eq!(state.blocks.len(), 80);

    // `G` returns straight to the bottom with auto-follow re-enabled.
    handle_follow_key(&mut state, key(KeyCode::Char('G'), KeyModifiers::SHIFT));
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();
    assert!(state.follow_bottom);
    assert!(buffer_text(&terminal).contains("Answer #39"));
}

#[test]
fn large_transcript_virtualizes_viewport_rendering_and_caps_lru_render_caches() {
    use agent::llm::ChatMessage;
    use agent::sandbox::ToolRunStatus;
    use agent::session::SessionRecord;
    use agent::tui::app::MAX_CACHED_RENDER_BLOCKS;

    let mut state = AppState::new(
        "qwen3".into(),
        "http://127.0.0.1:8000/v1".into(),
        false,
        "/tmp/ws".into(),
        false,
    );

    // Populate 900 blocks (300 reasoning + 300 bash + 300 assistant markdown), well above
    // `EXACT_MEASURE_BLOCK_THRESHOLD` (256) and `MAX_CACHED_RENDER_BLOCKS` (256).
    for i in 0..300usize {
        state.apply_session_record(SessionRecord::AssistantReasoning {
            text: format!("Reasoning step {i}\nDetail line A\nDetail line B\nDetail line C"),
            elapsed_ms: 250,
        });
        state.apply_session_record(SessionRecord::ToolBashFinished {
            call_id: format!("call-{i}"),
            command: format!("cargo check --step {i}"),
            status: ToolRunStatus::Success,
            exit_code: Some(0),
            duration_ms: 42,
            output_preview: format!("ok step {i}\nline 2\nline 3"),
            truncated: false,
            llm_message: ChatMessage::tool_result(format!("call-{i}"), "ok"),
        });
        state.apply_session_record(SessionRecord::AssistantFinal {
            content: format!("Completed step **{i}**.\n\n```rust\nlet step = {i};\n```"),
        });
    }
    assert_eq!(state.blocks.len(), 900);

    let mut terminal = Terminal::new(TestBackend::new(100, 30)).unwrap();
    terminal.draw(|f| render::draw(f, &mut state)).unwrap();

    // Only blocks near the visible bottom viewport should have materialized render caches.
    let cached_initial = state
        .blocks
        .iter()
        .filter(|b| b.has_materialized_cache())
        .count();
    assert!(
        cached_initial < 40,
        "initial bottom draw must only materialize visible blocks, got {cached_initial}"
    );
    assert!(buffer_text(&terminal).contains("Completed step 299"));

    // Expanding all 300 reasoning blocks (`t`) and resizing must still only materialize visible blocks.
    state.toggle_reasoning_blocks();
    let mut resized = Terminal::new(TestBackend::new(72, 24)).unwrap();
    resized.draw(|f| render::draw(f, &mut state)).unwrap();
    let cached_after_toggle_and_resize = state
        .blocks
        .iter()
        .filter(|b| b.has_materialized_cache())
        .count();
    assert!(
        cached_after_toggle_and_resize < 60,
        "global reasoning toggle + resize must stay O(viewport), materialized {cached_after_toggle_and_resize}"
    );

    // Scroll across the entire transcript to force hundreds of blocks to render; LRU eviction
    // must keep materialized cache count strictly <= MAX_CACHED_RENDER_BLOCKS.
    state.scroll_to_top();
    for _ in 0..80 {
        resized.draw(|f| render::draw(f, &mut state)).unwrap();
        let cached_now = state
            .blocks
            .iter()
            .filter(|b| b.has_materialized_cache())
            .count();
        assert!(
            cached_now <= MAX_CACHED_RENDER_BLOCKS,
            "LRU render cache exceeded cap: {cached_now} > {MAX_CACHED_RENDER_BLOCKS}"
        );
        state.scroll_down(22);
    }
}
