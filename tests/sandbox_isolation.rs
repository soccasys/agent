use std::path::PathBuf;
use std::time::{Duration, Instant};

use tempfile::TempDir;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use agent::config::SandboxSettings;
use agent::sandbox::{BashToolArgs, SandboxHost, ToolExecutor, ToolRunStatus};

fn worker_bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_agent"))
}

fn default_settings(allow_network: bool, ro_binds: Vec<PathBuf>) -> SandboxSettings {
    SandboxSettings {
        allow_network,
        default_timeout: Duration::from_secs(30),
        max_timeout: Duration::from_secs(60),
        default_max_lines: 1000,
        default_output_bytes: 256 * 1024,
        max_output_bytes: 1024 * 1024,
        ro_binds,
        ro_bind_targets: vec![],
        extra_paths: vec![],
        extra_envs: vec![],
    }
}

fn bash(cmd: &str) -> BashToolArgs {
    BashToolArgs {
        command: cmd.to_string(),
        timeout: None,
        max_lines: None,
        output_limit: None,
    }
}

#[tokio::test]
async fn workspace_is_writable_at_work_and_persists_to_host() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    let out = host
        .execute_bash(
            bash("pwd && echo 'sandbox-ok' > /work/created.txt && cat created.txt"),
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(out.status, ToolRunStatus::Success, "output: {}", out.display_output);
    assert!(out.display_output.contains("/work"));
    assert!(out.display_output.contains("sandbox-ok"));
    assert_eq!(
        std::fs::read_to_string(ws.path().join("created.txt")).unwrap().trim(),
        "sandbox-ok"
    );
}

#[tokio::test]
async fn container_root_and_system_dirs_are_readonly() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    for target in ["/pwn_root", "/etc/pwn_etc", "/usr/pwn_usr"] {
        let out = host
            .execute_bash(
                bash(&format!("touch {target}")),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_ne!(
            out.status,
            ToolRunStatus::Success,
            "writing to {target} unexpectedly succeeded! output: {}",
            out.display_output
        );
    }
}

#[tokio::test]
async fn host_home_is_hidden_and_ro_binds_are_strictly_readonly() {
    let ws = TempDir::new().unwrap();
    let ro_dir = TempDir::new().unwrap();
    let ro_file = ro_dir.path().join("readonly.txt");
    std::fs::write(&ro_file, "secret-data").unwrap();

    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![ro_dir.path().to_path_buf()]),
        worker_bin(),
    );

    // Host $HOME should not exist in container (only /tmp is HOME).
    if let Ok(real_home) = std::env::var("HOME") {
        let out = host
            .execute_bash(
                bash(&format!("test -e '{real_home}'")),
                CancellationToken::new(),
            )
            .await
            .unwrap();
        assert_ne!(
            out.status,
            ToolRunStatus::Success,
            "host HOME {real_home} should not be visible inside sandbox"
        );
    }

    // Configured ro_bind should be readable...
    let read_out = host
        .execute_bash(
            bash(&format!("cat '{}'", ro_file.display())),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        read_out.status,
        ToolRunStatus::Success,
        "ro_bind read failed: {}",
        read_out.display_output
    );
    assert_eq!(read_out.display_output.trim(), "secret-data");

    // ...and strictly non-writable.
    let write_out = host
        .execute_bash(
            bash(&format!("echo hacked >> '{}'", ro_file.display())),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(
        write_out.status,
        ToolRunStatus::Success,
        "writing to ro_bind unexpectedly succeeded"
    );
    assert_eq!(std::fs::read_to_string(&ro_file).unwrap(), "secret-data");
}

#[tokio::test]
async fn default_sandbox_blocks_network_connections() {
    let ws = TempDir::new().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();

    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    // Bash built-in /dev/tcp attempts a TCP connection without requiring curl/nc.
    let out = host
        .execute_bash(
            bash(&format!("exec 3<>/dev/tcp/127.0.0.1/{port}")),
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_ne!(
        out.status,
        ToolRunStatus::Success,
        "offline sandbox unexpectedly connected to host loopback port {port}"
    );
}

#[tokio::test]
async fn fresh_container_per_call_has_ephemeral_tmp() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    let first = host
        .execute_bash(
            bash("echo ephemeral > /tmp/marker && cat /tmp/marker"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(first.status, ToolRunStatus::Success);
    assert_eq!(first.display_output.trim(), "ephemeral");

    let second = host
        .execute_bash(bash("test -e /tmp/marker"), CancellationToken::new())
        .await
        .unwrap();
    assert_ne!(
        second.status,
        ToolRunStatus::Success,
        "/tmp/marker leaked across separate bash invocations"
    );
}

#[tokio::test]
async fn timeout_kills_background_process_tree_and_cleans_tempdir() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    let marker_sleep = "123.987";
    let started = Instant::now();
    let out = host
        .execute_bash(
            BashToolArgs {
                command: format!("(sleep {marker_sleep}) & sleep {marker_sleep}"),
                timeout: Some(1),
                max_lines: None,
                output_limit: None,
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(out.status, ToolRunStatus::TimedOut);
    assert!(
        started.elapsed() < Duration::from_secs(5),
        "timeout took too long: {:?}",
        started.elapsed()
    );

    // Give kernel a brief moment to reap PID namespace children, then verify zero orphans.
    tokio::time::sleep(Duration::from_millis(150)).await;
    let mut surviving = Vec::new();
    for entry in std::fs::read_dir("/proc").unwrap().flatten() {
        let cmdline = entry.path().join("cmdline");
        if let Ok(bytes) = std::fs::read(&cmdline) {
            let text = String::from_utf8_lossy(&bytes);
            if text.contains(marker_sleep) {
                surviving.push(text.into_owned());
            }
        }
    }
    assert!(
        surviving.is_empty(),
        "found orphan sandbox background processes still alive: {surviving:?}"
    );
}

#[tokio::test]
async fn output_limit_kills_flood_and_truncates_cleanly() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    let out = host
        .execute_bash(
            BashToolArgs {
                command: "yes 'flood-data-line-0123456789'".to_string(),
                timeout: Some(10),
                max_lines: Some(100),
                output_limit: Some(4096),
            },
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(out.status, ToolRunStatus::OutputLimitExceeded);
    assert!(out.truncated);
    assert!(out.display_output.contains("OUTPUT LIMIT EXCEEDED (4096 bytes)"));
}

#[tokio::test]
async fn invalid_utf8_binary_output_does_not_panic() {
    let ws = TempDir::new().unwrap();
    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    );

    let out = host
        .execute_bash(
            bash("printf '\\xff\\xfe\\xfdhello\\n'"),
            CancellationToken::new(),
        )
        .await
        .unwrap();

    assert_eq!(out.status, ToolRunStatus::Success);
    assert!(out.display_output.contains("hello"));
}

#[tokio::test]
async fn skill_ro_bind_targets_are_readable_and_strictly_readonly() {
    let ws = TempDir::new().unwrap();
    let skill_dir = TempDir::new().unwrap();
    std::fs::create_dir_all(skill_dir.path().join("references")).unwrap();
    std::fs::write(
        skill_dir.path().join("references/blueprints.md"),
        "blueprint-content-ok",
    )
    .unwrap();

    let mut settings = default_settings(false, vec![]);
    settings.ro_bind_targets = vec![(
        skill_dir.path().to_path_buf(),
        PathBuf::from("/skills/project-docs"),
    )];

    let host = SandboxHost::with_worker_exe(ws.path().to_path_buf(), settings, worker_bin());

    let read_out = host
        .execute_bash(
            bash("cat /skills/project-docs/references/blueprints.md"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_eq!(
        read_out.status,
        ToolRunStatus::Success,
        "skill read failed: {}",
        read_out.display_output
    );
    assert_eq!(read_out.display_output.trim(), "blueprint-content-ok");

    let write_out = host
        .execute_bash(
            bash("touch /skills/project-docs/pwn"),
            CancellationToken::new(),
        )
        .await
        .unwrap();
    assert_ne!(
        write_out.status,
        ToolRunStatus::Success,
        "writing into /skills/project-docs unexpectedly succeeded"
    );
}

#[tokio::test]
async fn readonly_work_mode_allows_reads_and_blocks_writes_inside_work() {
    let ws = TempDir::new().unwrap();
    std::fs::write(ws.path().join("data.txt"), "immutable-value").unwrap();

    let host = SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        default_settings(false, vec![]),
        worker_bin(),
    )
    .into_readonly();

    let read_out = host
        .execute_bash(bash("cat /work/data.txt"), CancellationToken::new())
        .await
        .unwrap();
    assert_eq!(read_out.status, ToolRunStatus::Success);
    assert_eq!(read_out.display_output.trim(), "immutable-value");

    let write_out = host
        .execute_bash(bash("touch /work/should_fail"), CancellationToken::new())
        .await
        .unwrap();
    assert_ne!(
        write_out.status,
        ToolRunStatus::Success,
        "read-only /work unexpectedly allowed creating a file"
    );
    assert!(!ws.path().join("should_fail").exists());
}
