use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use agent::agent::{Agent, AgentEvent, AgentOptions, is_history_structurally_valid};
use agent::config::{SandboxSettings, default_system_prompt};
use agent::llm::{OpenAiClient, resolve_model};
use agent::sandbox::SandboxHost;

/// Opt-in live end-to-end smoke test against a running vLLM endpoint.
/// Run with:
///   cargo test --test live_vllm_smoke -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn live_vllm_model_discovery_and_sandboxed_bash_roundtrip() {
    let base_url = std::env::var("AGENT_LIVE_BASE_URL")
        .unwrap_or_else(|_| "http://192.168.1.8:8000/v1".to_string());
    let api_key = std::env::var("AGENT_API_KEY").ok();

    let llm = Arc::new(OpenAiClient::new(&base_url, api_key).expect("init client"));
    let model = resolve_model(llm.as_ref(), None, &base_url)
        .await
        .expect("discover served vLLM model");
    println!("Discovered model: {model}");

    let ws = TempDir::new().unwrap();
    let sandbox = Arc::new(SandboxHost::with_worker_exe(
        ws.path().to_path_buf(),
        SandboxSettings {
            allow_network: false,
            default_timeout: Duration::from_secs(30),
            max_timeout: Duration::from_secs(60),
            default_max_lines: 500,
            default_output_bytes: 256 * 1024,
            max_output_bytes: 1024 * 1024,
            ro_binds: vec![],
            ro_bind_targets: vec![],
            extra_paths: vec![],
            extra_envs: vec![],
        },
        PathBuf::from(env!("CARGO_BIN_EXE_agent")),
    ));

    let mut agent = Agent::new(
        llm,
        sandbox,
        AgentOptions {
            model,
            system_prompt: default_system_prompt(false),
            temperature: Some(0.0),
            max_tokens: Some(1024),
            max_turns: 5,
            allow_network: false,
        },
    );

    let (tx, mut rx) = mpsc::channel(256);
    agent
        .run_turn(
            "Use the bash tool to write exactly 'hello from sandbox' into /work/hello.txt and then verify it.".into(),
            CancellationToken::new(),
            &tx,
        )
        .await;

    let mut saw_tool = false;
    let mut final_content = String::new();
    while let Ok(ev) = rx.try_recv() {
        match ev {
            AgentEvent::ToolFinished { command, status, .. } => {
                println!("Tool finished: {command} -> {status:?}");
                saw_tool = true;
            }
            AgentEvent::ContentDelta(c) => final_content.push_str(&c),
            AgentEvent::TurnError(e) => panic!("unexpected turn error: {e}"),
            _ => {}
        }
    }

    assert!(saw_tool, "expected live model to invoke bash tool");
    assert!(
        !final_content.trim().is_empty(),
        "expected non-empty final assistant response"
    );
    assert!(is_history_structurally_valid(agent.messages()));
    let created = std::fs::read_to_string(ws.path().join("hello.txt"))
        .expect("expected sandbox bash call to create /work/hello.txt");
    assert!(
        created.contains("hello from sandbox"),
        "unexpected file content: {created:?}"
    );
}
