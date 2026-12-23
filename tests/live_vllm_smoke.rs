use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use tempfile::TempDir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use agent::agent::{Agent, AgentEvent, AgentOptions, AgentToolbox, is_history_structurally_valid};
use agent::config::{SandboxSettings, default_system_prompt};
use agent::fs_tools::WorkspaceFsTools;
use agent::llm::{OpenAiClient, resolve_model, resolve_model_info};
use agent::sandbox::SandboxHost;
use agent::skills::SkillRegistry;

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
            git_name: None,
            git_email: None,
        },
        PathBuf::from(env!("CARGO_BIN_EXE_agent")),
    ));

    let mut agent = Agent::new(
        llm,
        sandbox,
        AgentOptions::basic(
            model,
            default_system_prompt(false),
            Some(0.0),
            Some(1024),
            Some(5),
            false,
        ),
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

#[tokio::test]
#[ignore]
async fn live_vllm_vision_auto_discovery_and_read_image_roundtrip() {
    let base_url = std::env::var("AGENT_LIVE_BASE_URL")
        .unwrap_or_else(|_| "http://192.168.1.8:8000/v1".to_string());
    let api_key = std::env::var("AGENT_API_KEY").ok();

    let llm = Arc::new(OpenAiClient::new(&base_url, api_key).expect("init client"));
    let info = resolve_model_info(llm.as_ref(), None, &base_url)
        .await
        .expect("discover served vLLM model info");
    println!(
        "Discovered model: {} (max_model_len={:?}, supports_vision={:?})",
        info.id, info.max_model_len, info.supports_vision
    );
    assert_eq!(
        info.supports_vision,
        Some(true),
        "expected vLLM /tokenize probe to detect vision support automatically"
    );

    let ws = TempDir::new().unwrap();
    // Valid 32x32 solid green RGB PNG (RGB 0, 200, 0)
    let green_png_b64 = "iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAKElEQVR4nO3NQQkAAAgAseufzFim8CEM9l9NtwQCgUAgEAgEAsGXYAEoXSAue61SigAAAABJRU5ErkJggg==";
    let green_png = base64::Engine::decode(
        &base64::engine::general_purpose::STANDARD,
        green_png_b64,
    )
    .unwrap();
    std::fs::write(ws.path().join("square.png"), green_png).unwrap();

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
            git_name: None,
            git_email: None,
        },
        PathBuf::from(env!("CARGO_BIN_EXE_agent")),
    ));
    let fs_tools = Arc::new(WorkspaceFsTools::new(
        ws.path().to_path_buf(),
        Arc::new(SkillRegistry::empty()),
    ));

    let mut opts = AgentOptions::basic(
        info.id,
        default_system_prompt(false),
        Some(0.0),
        Some(512),
        Some(5),
        false,
    );
    opts.vision_enabled = info.supports_vision.unwrap_or(false);

    let mut agent = Agent::with_toolbox(
        llm,
        AgentToolbox {
            bash: sandbox,
            ro_bash: None,
            fs_tools: Some(fs_tools),
            webfetch: None,
            prompter: None,
            skills: Arc::new(SkillRegistry::empty()),
        },
        opts,
    );

    let (tx, mut rx) = mpsc::channel(256);
    agent
        .run_turn(
            "Use the read_image tool to inspect square.png and tell me its single dominant color in one word.".into(),
            CancellationToken::new(),
            &tx,
        )
        .await;

    let mut saw_read_image = false;
    let mut final_content = String::new();
    while let Ok(ev) = rx.try_recv() {
        match ev {
            AgentEvent::ToolActivity {
                tool_name,
                summary,
                is_error,
                ..
            } => {
                println!("Tool activity: {tool_name} -> {summary} (err={is_error})");
                if tool_name == "read_image" && !is_error {
                    saw_read_image = true;
                }
            }
            AgentEvent::ContentDelta(c) => final_content.push_str(&c),
            AgentEvent::TurnError(e) => panic!("unexpected turn error: {e}"),
            _ => {}
        }
    }

    println!("Final assistant response: {final_content:?}");
    assert!(saw_read_image, "expected live model to invoke read_image");
    assert!(is_history_structurally_valid(agent.messages()));
    assert!(
        final_content.to_ascii_lowercase().contains("green"),
        "expected model to recognize green image, got: {final_content:?}"
    );
}
