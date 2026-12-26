use std::path::PathBuf;
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixListener;
use tokio_util::sync::CancellationToken;

use agent::agent::AgentOptions;
use agent::broker::ResumeCommandSpec;
use agent::broker::control::{
    BrokerCommand, CONTROL_PROTOCOL_VERSION, ControlBrokerClient, UnixControlConfig,
    WorkerIdentity, WorkerMessage, WorkerState,
};
use agent::headless::{HeadlessLaunchConfig, run_headless};
use agent::llm::{ChatRequest, DeltaStream, LlmClient, LlmError, StreamDelta};
use agent::question::QuestionAnswer;
use agent::sandbox::{BashToolArgs, SandboxError, ToolExecutionOutput, ToolExecutor, ToolRunStatus};
use agent::session::{JsonlSessionStore, SessionLogFollower, SessionRecord, SessionStore};
use agent::skills::SkillRegistry;
use agent::status::StatusKind;

struct ScriptedLlm {
    responses: Mutex<Vec<Vec<Result<StreamDelta, LlmError>>>>,
}

impl ScriptedLlm {
    fn new(responses: Vec<Vec<Result<StreamDelta, LlmError>>>) -> Self {
        Self {
            responses: Mutex::new(responses),
        }
    }
}

#[async_trait]
impl LlmClient for ScriptedLlm {
    async fn list_models(&self) -> Result<Vec<String>, LlmError> {
        Ok(vec!["qwen3-coder".into()])
    }

    async fn chat_stream(
        &self,
        _request: ChatRequest,
        _cancel: CancellationToken,
    ) -> Result<DeltaStream, LlmError> {
        let mut guard = self.responses.lock().unwrap();
        let batch = if guard.is_empty() {
            vec![]
        } else {
            guard.remove(0)
        };
        Ok(Box::pin(futures_util::stream::iter(batch)))
    }
}

struct DummyBash;

#[async_trait]
impl ToolExecutor for DummyBash {
    async fn execute_bash(
        &self,
        args: BashToolArgs,
        _cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput, SandboxError> {
        Ok(ToolExecutionOutput {
            command: args.command,
            status: ToolRunStatus::Success,
            exit_code: Some(0),
            duration: Duration::from_millis(2),
            display_output: "ok".into(),
            llm_output: "ok".into(),
            truncated: false,
        })
    }
}

fn tool_call_stream(id: &str, name: &str, args: &str) -> Vec<Result<StreamDelta, LlmError>> {
    vec![
        Ok(StreamDelta::ToolCallDelta {
            index: 0,
            id: Some(id.into()),
            name: Some(name.into()),
            arguments: Some(args.into()),
        }),
        Ok(StreamDelta::FinishReason("tool_calls".into())),
    ]
}

async fn read_worker_msg<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> WorkerMessage {
    let mut line = String::new();
    let n = tokio::time::timeout(Duration::from_secs(3), reader.read_line(&mut line))
        .await
        .expect("timed out reading worker NDJSON frame")
        .expect("io error reading worker frame");
    assert!(n > 0, "unexpected EOF on broker socket");
    serde_json::from_str(line.trim()).expect("valid WorkerMessage JSON")
}

async fn send_broker_cmd<W: AsyncWriteExt + Unpin>(writer: &mut W, cmd: &BrokerCommand) {
    let mut raw = serde_json::to_vec(cmd).unwrap();
    raw.push(b'\n');
    writer.write_all(&raw).await.unwrap();
    writer.flush().await.unwrap();
}

#[tokio::test]
async fn end_to_end_unix_broker_worker_persists_session_and_streams_to_follower() {
    let tmp = tempfile::tempdir().unwrap();
    let ws_dir = tempfile::tempdir().unwrap();
    let ws = std::fs::canonicalize(ws_dir.path()).unwrap();
    let sock_path = tmp.path().join("broker.sock");
    let sessions_root = tmp.path().join("sessions");

    let listener = UnixListener::bind(&sock_path).unwrap();
    let store = Arc::new(JsonlSessionStore::with_root(
        sessions_root,
        50,
        Some(30),
    ));

    let llm = Arc::new(ScriptedLlm::new(vec![
        tool_call_stream(
            "q-1",
            "question",
            r#"{"questions":[{"header":"Target","context":"Found **2** crates.","question":"Which crate?","options":[{"label":"core","description":"Core crate"}]}]}"#,
        ),
        tool_call_stream(
            "su-1",
            "status_update",
            r#"{"status":"completed","message":"Updated `core` crate and verified tests."}"#,
        ),
    ]));

    let shutdown = CancellationToken::new();
    let mut cfg = UnixControlConfig::new(sock_path.clone());
    cfg.log_to_stderr = false;
    let client = ControlBrokerClient::connect_unix(
        cfg,
        WorkerIdentity {
            worker_id: "e2e-worker".into(),
            pid: std::process::id(),
            workspace: ws.clone(),
            model: "qwen3-coder".into(),
        },
        WorkerState::Idle,
        None,
        shutdown.clone(),
    )
    .await
    .unwrap();

    let mut opts = AgentOptions::basic(
        "qwen3-coder".into(),
        "sys".into(),
        None,
        None,
        None,
        false,
    );
    opts.non_interactive = true;

    let worker_store: Arc<dyn SessionStore> = store.clone();
    let worker_ws = ws.clone();
    let runner = tokio::spawn(run_headless(HeadlessLaunchConfig {
        llm,
        bash: Arc::new(DummyBash),
        ro_bash: None,
        fs_tools: None,
        webfetch: None,
        skills: Arc::new(SkillRegistry::empty()),
        agent_opts: opts,
        workspace: worker_ws,
        session_store: worker_store,
        resumed_session: None,
        initial_prompt: None,
        control_broker: Some(client),
        passive_broker: None,
        resume_spec: ResumeCommandSpec::default(),
        log_to_stderr: false,
        shutdown_signal: shutdown,
    }));

    let (stream, _) = listener.accept().await.unwrap();
    let (r, mut w) = stream.into_split();
    let mut reader = BufReader::new(r);

    // 1. Handshake Hello(Idle).
    let hello = read_worker_msg(&mut reader).await;
    assert!(matches!(
        hello,
        WorkerMessage::Hello {
            protocol_version: CONTROL_PROTOCOL_VERSION,
            ref worker_id,
            state: WorkerState::Idle,
            ..
        } if worker_id == "e2e-worker"
    ));

    // 2. Broker sends prompt.
    send_broker_cmd(
        &mut w,
        &BrokerCommand::Prompt {
            id: Some("req-1".into()),
            prompt: "Refactor target crate".into(),
        },
    )
    .await;

    // 3. Receive Question over Unix socket.
    let mut session_id = None;
    loop {
        match read_worker_msg(&mut reader).await {
            WorkerMessage::State {
                session_id: sid, ..
            } => {
                if sid.is_some() {
                    session_id = sid;
                }
            }
            WorkerMessage::Question { id, questions, .. } => {
                assert_eq!(id, "q-1");
                assert_eq!(questions[0].header, "Target");
                break;
            }
            other => panic!("unexpected message before question: {other:?}"),
        }
    }

    // 4. Broker answers question.
    send_broker_cmd(
        &mut w,
        &BrokerCommand::QuestionAnswer {
            id: "q-1".into(),
            answers: vec![QuestionAnswer {
                header: "Target".into(),
                context: Some("Found **2** crates.".into()),
                question: "Which crate?".into(),
                selected: vec!["core".into()],
            }],
            dismissed: false,
        },
    )
    .await;

    // 5. Receive StatusUpdate + Idle.
    let mut got_status = false;
    loop {
        match read_worker_msg(&mut reader).await {
            WorkerMessage::StatusUpdate {
                id,
                status,
                message,
                session_id: sid,
                ..
            } => {
                assert_eq!(id, "su-1");
                assert_eq!(status, StatusKind::Completed);
                assert_eq!(message, "Updated `core` crate and verified tests.");
                if sid.is_some() {
                    session_id = sid;
                }
                send_broker_cmd(&mut w, &BrokerCommand::Ack { id }).await;
                got_status = true;
            }
            WorkerMessage::State {
                state: WorkerState::Idle,
                session_id: sid,
                ..
            } if got_status => {
                if sid.is_some() {
                    session_id = sid;
                }
                break;
            }
            _ => {}
        }
    }

    let sid = session_id.expect("worker must persist and announce session_id");

    // 6. While worker is still running (holding `.lock`), lock-free SessionLogFollower sees all records.
    let session_dir = store.find_session_dir(&ws, &sid).unwrap();
    let mut follower = SessionLogFollower::open(session_dir).unwrap();
    let batch = follower.poll().unwrap();
    assert!(batch.active, "worker still holds session lock");
    assert!(
        batch
            .records
            .iter()
            .any(|r| matches!(r, SessionRecord::ToolQuestionFinished { .. }))
    );
    assert!(batch.records.iter().any(|r| matches!(
        r,
        SessionRecord::ToolStatusUpdateFinished {
            status: StatusKind::Completed,
            ..
        }
    )));

    // 7. Broker sends Shutdown -> worker exits cleanly with code 0 and releases lock.
    send_broker_cmd(&mut w, &BrokerCommand::Shutdown { id: Some("end".into()) }).await;
    let outcome = tokio::time::timeout(Duration::from_secs(3), runner)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(outcome.exit_code, 0);
    assert_eq!(outcome.saved_session_id.as_deref(), Some(sid.as_str()));

    let after = follower.poll().unwrap();
    assert!(!after.active, "session lock must be released on shutdown");
}

#[test]
fn cli_non_interactive_fails_fast_on_missing_prompt_or_unreachable_broker() {
    let bin = PathBuf::from(env!("CARGO_BIN_EXE_agent"));
    let ws = tempfile::tempdir().unwrap();

    // 1. `--non-interactive` with no prompt (stdin = /dev/null) and no broker socket fails fast.
    let out1 = Command::new(&bin)
        .arg("--non-interactive")
        .arg("--workspace")
        .arg(ws.path())
        .env_remove("AGENT_BROKER_SOCKET")
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(!out1.status.success());
    let stderr1 = String::from_utf8_lossy(&out1.stderr);
    assert!(
        stderr1.contains("requires an initial prompt"),
        "stderr: {stderr1}"
    );

    // 2. `--prompt` without `--non-interactive` fails fast in config validation.
    let out2 = Command::new(&bin)
        .arg("--prompt")
        .arg("hello")
        .arg("--workspace")
        .arg(ws.path())
        .output()
        .unwrap();
    assert!(!out2.status.success());
    let stderr2 = String::from_utf8_lossy(&out2.stderr);
    assert!(
        stderr2.contains("requires --non-interactive"),
        "stderr: {stderr2}"
    );
}
