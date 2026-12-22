use std::fs::OpenOptions;
use std::io::Write;
use std::process::Command;

use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

use agent::session::{
    JsonlSessionStore, SessionRecord, SessionStore, TurnOutcome, unix_now_secs,
};
use tempfile::TempDir;

fn seed_session(
    store: &JsonlSessionStore,
    workspace: &std::path::Path,
    title: &str,
    interrupted: bool,
) -> String {
    let mut writer = store.create_session(workspace, "mock-model").unwrap();
    let id = writer.session_id().unwrap().to_string();
    let now = unix_now_secs();
    writer
        .append(&SessionRecord::UserPrompt {
            display_text: title.into(),
            llm_prompt: title.into(),
            preloaded_skill: None,
            timestamp: now,
        })
        .unwrap();
    if !interrupted {
        writer
            .append(&SessionRecord::AssistantFinal {
                content: "Done.".into(),
            })
            .unwrap();
        writer
            .append(&SessionRecord::TurnEnded {
                outcome: TurnOutcome::Completed,
                timestamp: now + 1,
            })
            .unwrap();
    }
    id
}

#[test]
fn cli_list_sessions_and_delete_session_work_offline_and_respect_locks() {
    let dir = TempDir::new().unwrap();
    let ws = dir.path().join("project");
    let sessions_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&ws).unwrap();
    let ws = std::fs::canonicalize(&ws).unwrap();

    let store = JsonlSessionStore::with_root(sessions_dir.clone(), 50, Some(30));
    let id_done = seed_session(&store, &ws, "Refactor parser module", false);
    let id_int = seed_session(&store, &ws, "Debug sandbox crash", true);

    let bin = env!("CARGO_BIN_EXE_agent");

    // --list-sessions works completely offline (no LLM server needed).
    let list_out = Command::new(bin)
        .args([
            "--workspace",
            ws.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--list-sessions",
        ])
        .output()
        .unwrap();
    assert!(
        list_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&list_out.stderr)
    );
    let stdout = String::from_utf8_lossy(&list_out.stdout);
    assert!(stdout.contains(&id_done), "stdout: {stdout}");
    assert!(stdout.contains(&id_int), "stdout: {stdout}");
    assert!(stdout.contains("[interrupted]"), "stdout: {stdout}");
    assert!(stdout.contains("Refactor parser module"), "stdout: {stdout}");

    // Hold lock on `id_int` and verify --delete-session refuses to delete it.
    let (_loaded, held_lock) = store.open_session(&ws, &id_int, "sys", false).unwrap();
    let del_locked = Command::new(bin)
        .args([
            "--workspace",
            ws.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--delete-session",
            &id_int,
        ])
        .output()
        .unwrap();
    assert!(!del_locked.status.success());
    let stderr = String::from_utf8_lossy(&del_locked.stderr);
    assert!(stderr.contains("another agent process"), "stderr: {stderr}");
    drop(held_lock);

    // Deleting an idle session succeeds.
    let del_ok = Command::new(bin)
        .args([
            "--workspace",
            ws.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--delete-session",
            &id_done,
        ])
        .output()
        .unwrap();
    assert!(
        del_ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&del_ok.stderr)
    );
    let remaining = store.list_sessions(&ws).unwrap();
    assert_eq!(remaining.len(), 1);
    assert_eq!(remaining[0].id, id_int);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cli_resume_fails_fast_before_tui_on_missing_locked_or_workspace_mismatch() {
    // Tiny mock HTTP server answering GET /v1/models with a single model so CLI reaches --resume.
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        loop {
            let Ok((mut sock, _)) = listener.accept().await else {
                break;
            };
            tokio::spawn(async move {
                let mut buf = [0u8; 2048];
                let n = sock.read(&mut buf).await.unwrap_or(0);
                let req = String::from_utf8_lossy(&buf[..n]);
                let body = if req.starts_with("GET /v1/models") {
                    r#"{"object":"list","data":[{"id":"mock-model","max_model_len":8192}]}"#
                } else {
                    "{}"
                };
                let status = if req.starts_with("GET /v1/models") {
                    "200 OK"
                } else {
                    "404 Not Found"
                };
                let resp = format!(
                    "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                );
                let _ = sock.write_all(resp.as_bytes()).await;
            });
        }
    });

    let dir = TempDir::new().unwrap();
    let ws_a = dir.path().join("ws-a");
    let ws_b = dir.path().join("ws-b");
    let sessions_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&ws_a).unwrap();
    std::fs::create_dir_all(&ws_b).unwrap();
    let ws_a = std::fs::canonicalize(&ws_a).unwrap();
    let ws_b = std::fs::canonicalize(&ws_b).unwrap();

    let bin = env!("CARGO_BIN_EXE_agent");
    let base_url = format!("http://{addr}/v1");

    // 1. --resume with zero saved sessions fails fast.
    let out_empty = Command::new(bin)
        .args([
            "--base-url",
            &base_url,
            "--model",
            "mock-model",
            "--vision=false",
            "--workspace",
            ws_a.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--resume",
        ])
        .output()
        .unwrap();
    assert!(!out_empty.status.success());
    let err_empty = String::from_utf8_lossy(&out_empty.stderr);
    assert!(
        err_empty.contains("no saved sessions"),
        "stderr: {err_empty}"
    );

    // Seed a session in ws_a.
    let store = JsonlSessionStore::with_root(sessions_dir.clone(), 50, Some(30));
    let id_a = seed_session(&store, &ws_a, "Work in repo A", false);

    // 2. --resume <id_a> from ws_b fails fast with WorkspaceMismatch.
    let out_mismatch = Command::new(bin)
        .args([
            "--base-url",
            &base_url,
            "--model",
            "mock-model",
            "--vision=false",
            "--workspace",
            ws_b.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--resume",
            &id_a,
        ])
        .output()
        .unwrap();
    assert!(!out_mismatch.status.success());
    let err_mismatch = String::from_utf8_lossy(&out_mismatch.stderr);
    assert!(
        err_mismatch.contains("belongs to workspace"),
        "stderr: {err_mismatch}"
    );

    // 3. --resume <id_a> while locked by another handle fails fast with Locked.
    let (_loaded, held_lock) = store.open_session(&ws_a, &id_a, "sys", false).unwrap();
    let out_locked = Command::new(bin)
        .args([
            "--base-url",
            &base_url,
            "--model",
            "mock-model",
            "--vision=false",
            "--workspace",
            ws_a.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--resume",
            &id_a,
        ])
        .output()
        .unwrap();
    assert!(!out_locked.status.success());
    let err_locked = String::from_utf8_lossy(&out_locked.stderr);
    assert!(
        err_locked.contains("another agent process"),
        "stderr: {err_locked}"
    );
    drop(held_lock);

    // 4. --resume + --no-save fails immediately at config validation.
    let out_conflict = Command::new(bin)
        .args([
            "--workspace",
            ws_a.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "--resume",
            "--no-save",
        ])
        .output()
        .unwrap();
    assert!(!out_conflict.status.success());
    let err_conflict = String::from_utf8_lossy(&out_conflict.stderr);
    assert!(
        err_conflict.contains("cannot be combined"),
        "stderr: {err_conflict}"
    );

    // 5. Simulate partial write crash and verify open_latest_session still recovers cleanly.
    let events_path = store.session_dir(&ws_a, &id_a).unwrap().join("events.jsonl");
    let mut f = OpenOptions::new().append(true).open(&events_path).unwrap();
    writeln!(f, "{{\"type\":\"user_prompt\",\"display_text\":\"half").unwrap();
    drop(f);
    let (recovered, _) = store.open_latest_session(&ws_a, "sys", false).unwrap();
    assert_eq!(recovered.id, id_a);
    assert!(recovered.interrupted);
    assert!(!recovered.warnings.is_empty());
    assert_eq!(recovered.messages.last().unwrap().content_text(), Some("Done."));

    server.abort();
}

#[test]
fn cli_sessions_list_subcommand_works_offline_across_workspaces_and_supports_current_filter() {
    let dir = TempDir::new().unwrap();
    let ws_a = dir.path().join("alpha-repo");
    let ws_b = dir.path().join("beta-repo");
    let sessions_dir = dir.path().join("sessions");
    std::fs::create_dir_all(&ws_a).unwrap();
    std::fs::create_dir_all(&ws_b).unwrap();
    let ws_a = std::fs::canonicalize(&ws_a).unwrap();
    let ws_b = std::fs::canonicalize(&ws_b).unwrap();

    let store = JsonlSessionStore::with_root(sessions_dir.clone(), 50, Some(30));
    let id_a = seed_session(&store, &ws_a, "Alpha task", false);
    let id_b = seed_session(&store, &ws_b, "Beta task", true);
    store
        .rename_session(&ws_a, &id_a, "Custom Alpha Title")
        .unwrap();

    // Delete ws_b so it shows up as [missing workspace] in cross-workspace listing.
    std::fs::remove_dir_all(&ws_b).unwrap();

    let bin = env!("CARGO_BIN_EXE_agent");

    // 1. `agent sessions --list` lists across ALL workspaces offline.
    let all_out = Command::new(bin)
        .args([
            "sessions",
            "--list",
            "--workspace",
            ws_a.to_str().unwrap(),
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        all_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&all_out.stderr)
    );
    let stdout_all = String::from_utf8_lossy(&all_out.stdout);
    assert!(stdout_all.contains(&id_a), "stdout: {stdout_all}");
    assert!(stdout_all.contains(&id_b), "stdout: {stdout_all}");
    assert!(
        stdout_all.contains("Custom Alpha Title"),
        "stdout: {stdout_all}"
    );
    assert!(
        stdout_all.contains("[missing workspace]"),
        "stdout: {stdout_all}"
    );

    // 2. `agent sessions --list --current` filters to only the current workspace.
    let cur_out = Command::new(bin)
        .args([
            "--sessions-dir",
            sessions_dir.to_str().unwrap(),
            "sessions",
            "--list",
            "--current",
            "--workspace",
            ws_a.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(
        cur_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&cur_out.stderr)
    );
    let stdout_cur = String::from_utf8_lossy(&cur_out.stdout);
    assert!(stdout_cur.contains(&id_a), "stdout: {stdout_cur}");
    assert!(!stdout_cur.contains(&id_b), "stdout: {stdout_cur}");
}
