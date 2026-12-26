//! Structured bidirectional control-plane broker protocol and persistent Unix socket client.
//!
//! Distinct from passive lifecycle observer brokers ([`super::AgentBroker`] / [`super::herdr`]),
//! a control-plane broker actively drives a `--non-interactive` worker: submitting prompts,
//! answering blocking `question` calls, cancelling in-flight turns, acknowledging turn-ending
//! `status_update` / `turn_error` reports, and requesting clean shutdown.
//!
//! Wire format: newline-delimited UTF-8 JSON (`\n` terminated, max 1 MiB per frame) over a
//! persistent Unix domain socket.

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;
use tokio::sync::mpsc;
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::question::{QuestionAnswer, QuestionItem};
use crate::status::{StatusKind, StatusUpdate};

/// Current control-plane NDJSON wire protocol version.
pub const CONTROL_PROTOCOL_VERSION: u32 = 1;

/// Maximum inbound/outbound NDJSON frame size (1 MiB, ample for rich Markdown question contexts).
pub const MAX_CONTROL_LINE_BYTES: usize = 1024 * 1024;

/// Initial reconnect backoff after an unexpected Unix socket drop.
pub const DEFAULT_INITIAL_RECONNECT_BACKOFF: Duration = Duration::from_millis(100);

/// Maximum reconnect backoff cap.
pub const DEFAULT_MAX_RECONNECT_BACKOFF: Duration = Duration::from_secs(2);

/// Coarse worker lifecycle state reported over the control-plane protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Idle,
    Working,
    Blocked,
}

/// Structured error codes returned in [`WorkerMessage::CommandError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandErrorCode {
    Busy,
    InvalidCommand,
    NoActiveQuestion,
}

/// Inbound command sent from the control-plane broker to the headless worker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum BrokerCommand {
    Prompt {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        prompt: String,
    },
    QuestionAnswer {
        id: String,
        #[serde(default)]
        answers: Vec<QuestionAnswer>,
        #[serde(default)]
        dismissed: bool,
    },
    Cancel {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Shutdown {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    Ack {
        id: String,
    },
}

/// Outbound message sent from the headless worker to the control-plane broker.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum WorkerMessage {
    Hello {
        protocol_version: u32,
        worker_id: String,
        pid: u32,
        workspace: PathBuf,
        model: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
        state: WorkerState,
        seq: u64,
    },
    State {
        seq: u64,
        state: WorkerState,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    Question {
        seq: u64,
        id: String,
        questions: Vec<QuestionItem>,
    },
    StatusUpdate {
        seq: u64,
        id: String,
        status: StatusKind,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    TurnError {
        seq: u64,
        id: String,
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    CommandError {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        code: CommandErrorCode,
        message: String,
    },
}

/// Static worker identity announced in [`WorkerMessage::Hello`] on initial connect and reconnect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerIdentity {
    pub worker_id: String,
    pub pid: u32,
    pub workspace: PathBuf,
    pub model: String,
}

/// Configuration for [`UnixControlBroker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnixControlConfig {
    pub socket_path: PathBuf,
    pub initial_reconnect_backoff: Duration,
    pub max_reconnect_backoff: Duration,
    /// When true, emits concise connect/reconnect diagnostics to stderr.
    pub log_to_stderr: bool,
}

impl UnixControlConfig {
    pub fn new(socket_path: PathBuf) -> Self {
        Self {
            socket_path,
            initial_reconnect_backoff: DEFAULT_INITIAL_RECONNECT_BACKOFF,
            max_reconnect_backoff: DEFAULT_MAX_RECONNECT_BACKOFF,
            log_to_stderr: true,
        }
    }
}

/// Internal outbound operation queued from the headless worker to the connection manager.
#[derive(Debug, Clone)]
pub enum ControlOutbound {
    UpdateState {
        state: WorkerState,
        session_id: Option<String>,
    },
    UpdateSession {
        session_id: Option<String>,
    },
    AskQuestion {
        id: String,
        questions: Vec<QuestionItem>,
    },
    ClearQuestion {
        id: String,
    },
    ReportStatus {
        update: StatusUpdate,
        session_id: Option<String>,
    },
    ReportTurnError {
        id: String,
        error: String,
        session_id: Option<String>,
    },
    CommandError {
        request_id: Option<String>,
        code: CommandErrorCode,
        message: String,
    },
    /// Clear any unacknowledged turn-end outcome (e.g., when the broker submits a new prompt).
    ClearUnackedOutcome,
}

/// Handle used by the headless worker to send structured outbound updates to a control-plane broker.
#[derive(Clone)]
pub struct ControlBrokerSender {
    tx: mpsc::UnboundedSender<ControlOutbound>,
}

impl ControlBrokerSender {
    pub fn set_state(&self, state: WorkerState, session_id: Option<String>) {
        let _ = self.tx.send(ControlOutbound::UpdateState { state, session_id });
    }

    pub fn set_session(&self, session_id: Option<String>) {
        let _ = self.tx.send(ControlOutbound::UpdateSession { session_id });
    }

    pub fn ask_question(&self, id: String, questions: Vec<QuestionItem>) {
        let _ = self
            .tx
            .send(ControlOutbound::AskQuestion { id, questions });
    }

    pub fn clear_question(&self, id: String) {
        let _ = self.tx.send(ControlOutbound::ClearQuestion { id });
    }

    pub fn report_status(&self, update: StatusUpdate, session_id: Option<String>) {
        let _ = self
            .tx
            .send(ControlOutbound::ReportStatus { update, session_id });
    }

    pub fn report_turn_error(&self, id: String, error: String, session_id: Option<String>) {
        let _ = self.tx.send(ControlOutbound::ReportTurnError {
            id,
            error,
            session_id,
        });
    }

    pub fn send_command_error(
        &self,
        request_id: Option<String>,
        code: CommandErrorCode,
        message: impl Into<String>,
    ) {
        let _ = self.tx.send(ControlOutbound::CommandError {
            request_id,
            code,
            message: message.into(),
        });
    }

    pub fn clear_unacked_outcome(&self) {
        let _ = self.tx.send(ControlOutbound::ClearUnackedOutcome);
    }
}

/// Active bidirectional control-plane broker connection + background reconnect driver.
pub struct ControlBrokerClient {
    sender: ControlBrokerSender,
    commands_rx: mpsc::UnboundedReceiver<BrokerCommand>,
    shutdown: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl ControlBrokerClient {
    /// Connect immediately to a control-plane broker Unix domain socket, failing fast if the
    /// socket is missing or unreachable, and spawn the persistent reconnect/delivery worker.
    pub async fn connect_unix(
        config: UnixControlConfig,
        identity: WorkerIdentity,
        initial_state: WorkerState,
        initial_session_id: Option<String>,
        shutdown: CancellationToken,
    ) -> anyhow::Result<Self> {
        let initial_stream = UnixStream::connect(&config.socket_path)
            .await
            .map_err(|err| {
                anyhow::anyhow!(
                    "failed to connect to control broker socket '{}': {err}",
                    config.socket_path.display()
                )
            })?;

        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();

        let worker_shutdown = shutdown.clone();
        let task = tokio::spawn(async move {
            run_unix_control_loop(
                config,
                identity,
                initial_stream,
                initial_state,
                initial_session_id,
                out_rx,
                cmd_tx,
                worker_shutdown,
            )
            .await;
        });

        Ok(Self {
            sender: ControlBrokerSender { tx: out_tx },
            commands_rx: cmd_rx,
            shutdown,
            task: Some(task),
        })
    }

    /// Construct an in-memory pair for deterministic unit tests without sockets.
    pub fn in_memory() -> (
        Self,
        mpsc::UnboundedSender<BrokerCommand>,
        mpsc::UnboundedReceiver<ControlOutbound>,
    ) {
        let (out_tx, out_rx) = mpsc::unbounded_channel();
        let (cmd_tx, cmd_rx) = mpsc::unbounded_channel();
        let client = Self {
            sender: ControlBrokerSender { tx: out_tx },
            commands_rx: cmd_rx,
            shutdown: CancellationToken::new(),
            task: None,
        };
        (client, cmd_tx, out_rx)
    }

    pub fn sender(&self) -> ControlBrokerSender {
        self.sender.clone()
    }

    pub fn split(
        mut self,
    ) -> (
        ControlBrokerSender,
        mpsc::UnboundedReceiver<BrokerCommand>,
        ControlBrokerGuard,
    ) {
        let guard = ControlBrokerGuard {
            shutdown: self.shutdown.clone(),
            task: self.task.take(),
        };
        (self.sender.clone(), self.commands_rx, guard)
    }
}

/// Shutdown guard ensuring the background socket task flushes cleanly and stops on exit.
pub struct ControlBrokerGuard {
    shutdown: CancellationToken,
    task: Option<JoinHandle<()>>,
}

impl ControlBrokerGuard {
    pub async fn close(mut self, timeout: Duration) {
        self.shutdown.cancel();
        if let Some(mut task) = self.task.take()
            && tokio::time::timeout(timeout, &mut task).await.is_err()
        {
            task.abort();
        }
    }
}

impl Drop for ControlBrokerGuard {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

struct ConnectionState {
    identity: WorkerIdentity,
    state: WorkerState,
    session_id: Option<String>,
    pending_question: Option<(String, Vec<QuestionItem>)>,
    unacked_outcome: Option<(String, WorkerMessage)>,
    seq: AtomicU64,
}

impl ConnectionState {
    fn next_seq(&self) -> u64 {
        self.seq.fetch_add(1, Ordering::SeqCst) + 1
    }

    fn build_hello(&self) -> WorkerMessage {
        WorkerMessage::Hello {
            protocol_version: CONTROL_PROTOCOL_VERSION,
            worker_id: self.identity.worker_id.clone(),
            pid: self.identity.pid,
            workspace: self.identity.workspace.clone(),
            model: self.identity.model.clone(),
            session_id: self.session_id.clone(),
            state: self.state,
            seq: self.next_seq(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_unix_control_loop(
    config: UnixControlConfig,
    identity: WorkerIdentity,
    initial_stream: UnixStream,
    initial_state: WorkerState,
    initial_session_id: Option<String>,
    mut out_rx: mpsc::UnboundedReceiver<ControlOutbound>,
    cmd_tx: mpsc::UnboundedSender<BrokerCommand>,
    shutdown: CancellationToken,
) {
    let mut conn_state = ConnectionState {
        identity,
        state: initial_state,
        session_id: initial_session_id,
        pending_question: None,
        unacked_outcome: None,
        seq: AtomicU64::new(0),
    };

    let mut current_stream = Some(initial_stream);
    let mut backoff = config.initial_reconnect_backoff;
    let mut ever_disconnected = false;

    loop {
        let stream = match current_stream.take() {
            Some(s) => s,
            None => {
                // Reconnect loop while continuing to absorb outbound state transitions so our
                // cached state, pending question, and unacked outcome stay completely up to date.
                let mut connected: Option<UnixStream> = None;
                while connected.is_none() {
                    if shutdown.is_cancelled() {
                        return;
                    }
                    match UnixStream::connect(&config.socket_path).await {
                        Ok(s) => {
                            if config.log_to_stderr && ever_disconnected {
                                eprintln!(
                                    "[agent] Reconnected to control broker at {}",
                                    config.socket_path.display()
                                );
                            }
                            backoff = config.initial_reconnect_backoff;
                            connected = Some(s);
                        }
                        Err(_) => {
                            let sleep = tokio::time::sleep(backoff);
                            tokio::pin!(sleep);
                            loop {
                                tokio::select! {
                                    biased;
                                    _ = shutdown.cancelled() => return,
                                    op = out_rx.recv() => {
                                        match op {
                                            Some(op) => {
                                                let _ = apply_outbound(&mut conn_state, op);
                                            }
                                            None => return,
                                        }
                                    }
                                    _ = &mut sleep => break,
                                }
                            }
                            backoff = (backoff * 2).min(config.max_reconnect_backoff);
                        }
                    }
                }
                connected.unwrap()
            }
        };

        let (read_half, mut write_half) = stream.into_split();
        let mut reader = BufReader::new(read_half);

        // 1. Handshake + idempotent replay of any pending question or unacked turn-end outcome.
        let mut init_msgs = vec![conn_state.build_hello()];
        if let Some((q_id, questions)) = &conn_state.pending_question {
            init_msgs.push(WorkerMessage::Question {
                seq: conn_state.next_seq(),
                id: q_id.clone(),
                questions: questions.clone(),
            });
        }
        if let Some((_, outcome)) = &conn_state.unacked_outcome {
            init_msgs.push(outcome.clone());
        }

        let mut handshake_ok = true;
        for msg in init_msgs {
            if write_ndjson(&mut write_half, &msg).await.is_err() {
                handshake_ok = false;
                break;
            }
        }
        if !handshake_ok {
            ever_disconnected = true;
            if config.log_to_stderr {
                eprintln!(
                    "[agent] Control broker connection lost during handshake; retrying..."
                );
            }
            continue;
        }

        // 2. Active bidirectional NDJSON session.
        let mut line_buf = Vec::new();
        let disconnected = loop {
            tokio::select! {
                biased;
                _ = shutdown.cancelled() => {
                    // Drain any already-queued outbound messages (best-effort) before closing.
                    while let Ok(op) = out_rx.try_recv() {
                        if let Some(msg) = apply_outbound(&mut conn_state, op) {
                            let _ = write_ndjson(&mut write_half, &msg).await;
                        }
                    }
                    let _ = write_half.shutdown().await;
                    return;
                }
                op = out_rx.recv() => {
                    let Some(op) = op else {
                        let _ = write_half.shutdown().await;
                        return;
                    };
                    if let Some(msg) = apply_outbound(&mut conn_state, op)
                        && write_ndjson(&mut write_half, &msg).await.is_err()
                    {
                        break true;
                    }
                }
                read_res = read_bounded_line(&mut reader, &mut line_buf, MAX_CONTROL_LINE_BYTES) => {
                    match read_res {
                        Ok(LineRead::Eof) => break true,
                        Ok(LineRead::TooLong) => {
                            let err_msg = WorkerMessage::CommandError {
                                request_id: None,
                                code: CommandErrorCode::InvalidCommand,
                                message: format!(
                                    "command line exceeded maximum size of {MAX_CONTROL_LINE_BYTES} bytes"
                                ),
                            };
                            if write_ndjson(&mut write_half, &err_msg).await.is_err() {
                                break true;
                            }
                        }
                        Ok(LineRead::Line(text)) => {
                            let trimmed = text.trim();
                            if trimmed.is_empty() {
                                continue;
                            }
                            match serde_json::from_str::<BrokerCommand>(trimmed) {
                                Ok(BrokerCommand::Ack { id }) => {
                                    if conn_state
                                        .unacked_outcome
                                        .as_ref()
                                        .is_some_and(|(pending_id, _)| pending_id == &id)
                                    {
                                        conn_state.unacked_outcome = None;
                                    }
                                }
                                Ok(cmd) => {
                                    if matches!(cmd, BrokerCommand::Prompt { .. }) {
                                        // Starting a new prompt implicitly acknowledges any prior turn outcome.
                                        conn_state.unacked_outcome = None;
                                    }
                                    if cmd_tx.send(cmd).is_err() {
                                        return;
                                    }
                                }
                                Err(err) => {
                                    let err_msg = WorkerMessage::CommandError {
                                        request_id: extract_request_id(trimmed),
                                        code: CommandErrorCode::InvalidCommand,
                                        message: format!("invalid broker command JSON: {err}"),
                                    };
                                    if write_ndjson(&mut write_half, &err_msg).await.is_err() {
                                        break true;
                                    }
                                }
                            }
                        }
                        Err(_) => break true,
                    }
                }
            }
        };

        if disconnected {
            ever_disconnected = true;
            if shutdown.is_cancelled() {
                return;
            }
            if config.log_to_stderr {
                eprintln!(
                    "[agent] Control broker disconnected ({}); reconnecting...",
                    config.socket_path.display()
                );
            }
        }
    }
}

fn apply_outbound(state: &mut ConnectionState, op: ControlOutbound) -> Option<WorkerMessage> {
    match op {
        ControlOutbound::UpdateState {
            state: new_state,
            session_id,
        } => {
            if session_id.is_some() {
                state.session_id = session_id;
            }
            if state.state == new_state {
                return None;
            }
            state.state = new_state;
            Some(WorkerMessage::State {
                seq: state.next_seq(),
                state: new_state,
                session_id: state.session_id.clone(),
            })
        }
        ControlOutbound::UpdateSession { session_id } => {
            if state.session_id == session_id {
                return None;
            }
            state.session_id = session_id;
            Some(WorkerMessage::State {
                seq: state.next_seq(),
                state: state.state,
                session_id: state.session_id.clone(),
            })
        }
        ControlOutbound::AskQuestion { id, questions } => {
            state.pending_question = Some((id.clone(), questions.clone()));
            Some(WorkerMessage::Question {
                seq: state.next_seq(),
                id,
                questions,
            })
        }
        ControlOutbound::ClearQuestion { id } => {
            if state
                .pending_question
                .as_ref()
                .is_some_and(|(qid, _)| qid == &id)
            {
                state.pending_question = None;
            }
            None
        }
        ControlOutbound::ReportStatus { update, session_id } => {
            if session_id.is_some() {
                state.session_id = session_id;
            }
            let msg = WorkerMessage::StatusUpdate {
                seq: state.next_seq(),
                id: update.id.clone(),
                status: update.status,
                message: update.message,
                session_id: state.session_id.clone(),
            };
            state.unacked_outcome = Some((update.id, msg.clone()));
            Some(msg)
        }
        ControlOutbound::ReportTurnError {
            id,
            error,
            session_id,
        } => {
            if session_id.is_some() {
                state.session_id = session_id;
            }
            let msg = WorkerMessage::TurnError {
                seq: state.next_seq(),
                id: id.clone(),
                error,
                session_id: state.session_id.clone(),
            };
            state.unacked_outcome = Some((id, msg.clone()));
            Some(msg)
        }
        ControlOutbound::CommandError {
            request_id,
            code,
            message,
        } => Some(WorkerMessage::CommandError {
            request_id,
            code,
            message,
        }),
        ControlOutbound::ClearUnackedOutcome => {
            state.unacked_outcome = None;
            None
        }
    }
}

async fn write_ndjson<W: AsyncWriteExt + Unpin>(
    writer: &mut W,
    msg: &WorkerMessage,
) -> std::io::Result<()> {
    let mut payload = serde_json::to_vec(msg)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    payload.push(b'\n');
    writer.write_all(&payload).await?;
    writer.flush().await
}

enum LineRead {
    Line(String),
    TooLong,
    Eof,
}

async fn read_bounded_line<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<LineRead> {
    buf.clear();
    let mut limited = reader.take((max_bytes as u64).saturating_add(1));
    let n = limited.read_until(b'\n', buf).await?;
    if n == 0 {
        return Ok(LineRead::Eof);
    }
    if buf.len() > max_bytes {
        // Drain the rest of the oversized line so subsequent commands stay framed cleanly.
        let mut discard = Vec::new();
        while !buf.ends_with(b"\n") {
            discard.clear();
            let more = reader.read_until(b'\n', &mut discard).await?;
            if more == 0 || discard.ends_with(b"\n") {
                break;
            }
        }
        return Ok(LineRead::TooLong);
    }
    Ok(LineRead::Line(String::from_utf8_lossy(buf).into_owned()))
}

fn extract_request_id(raw: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v.get("id")?.as_str().map(String::from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::UnixListener;

    fn test_identity() -> WorkerIdentity {
        WorkerIdentity {
            worker_id: "worker-test".into(),
            pid: 4242,
            workspace: PathBuf::from("/tmp/repo"),
            model: "qwen3-coder".into(),
        }
    }

    async fn read_msg<R: tokio::io::AsyncBufRead + Unpin>(reader: &mut R) -> WorkerMessage {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(2), reader.read_line(&mut line))
            .await
            .expect("timed out reading worker message")
            .expect("io error reading worker message");
        assert!(n > 0, "unexpected EOF while waiting for worker message");
        serde_json::from_str(line.trim()).expect("valid WorkerMessage JSON")
    }

    async fn write_cmd<W: AsyncWriteExt + Unpin>(writer: &mut W, cmd: &BrokerCommand) {
        let mut bytes = serde_json::to_vec(cmd).unwrap();
        bytes.push(b'\n');
        writer.write_all(&bytes).await.unwrap();
        writer.flush().await.unwrap();
    }

    #[tokio::test]
    async fn connect_unix_fails_fast_when_socket_is_missing() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("no-broker.sock");
        let mut cfg = UnixControlConfig::new(missing);
        cfg.log_to_stderr = false;

        let res = ControlBrokerClient::connect_unix(
            cfg,
            test_identity(),
            WorkerState::Idle,
            None,
            CancellationToken::new(),
        )
        .await;
        assert!(res.is_err(), "missing socket must fail fast at startup");
    }

    #[tokio::test]
    async fn unix_control_broker_handshakes_handles_invalid_json_and_replays_pending_on_reconnect() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("control.sock");
        let listener = UnixListener::bind(&sock).unwrap();

        let mut cfg = UnixControlConfig::new(sock.clone());
        cfg.initial_reconnect_backoff = Duration::from_millis(20);
        cfg.max_reconnect_backoff = Duration::from_millis(50);
        cfg.log_to_stderr = false;

        let shutdown = CancellationToken::new();
        let client = ControlBrokerClient::connect_unix(
            cfg,
            test_identity(),
            WorkerState::Idle,
            Some("sess-1".into()),
            shutdown.clone(),
        )
        .await
        .expect("initial connect must succeed");
        let (sender, mut cmd_rx, guard) = client.split();

        // Connection 1: accept and verify initial hello.
        let (stream1, _) = listener.accept().await.unwrap();
        let (r1, mut w1) = stream1.into_split();
        let mut reader1 = BufReader::new(r1);

        let hello = read_msg(&mut reader1).await;
        assert!(matches!(
            hello,
            WorkerMessage::Hello {
                protocol_version: CONTROL_PROTOCOL_VERSION,
                ref worker_id,
                state: WorkerState::Idle,
                ..
            } if worker_id == "worker-test"
        ));

        // Send malformed JSON -> worker replies with CommandError without dropping connection.
        w1.write_all(b"{\"id\":\"bad-1\",\"type\":\"unknown_op\"}\n")
            .await
            .unwrap();
        w1.flush().await.unwrap();
        let err_resp = read_msg(&mut reader1).await;
        assert_eq!(
            err_resp,
            WorkerMessage::CommandError {
                request_id: Some("bad-1".into()),
                code: CommandErrorCode::InvalidCommand,
                message: match &err_resp {
                    WorkerMessage::CommandError { message, .. } => message.clone(),
                    _ => unreachable!(),
                },
            }
        );

        // Send valid prompt -> received on cmd_rx.
        write_cmd(
            &mut w1,
            &BrokerCommand::Prompt {
                id: Some("p-1".into()),
                prompt: "Run tests".into(),
            },
        )
        .await;
        let received = tokio::time::timeout(Duration::from_secs(2), cmd_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            received,
            BrokerCommand::Prompt {
                id: Some("p-1".into()),
                prompt: "Run tests".into(),
            }
        );

        // Worker transitions to Blocked and asks a question.
        sender.set_state(WorkerState::Blocked, Some("sess-1".into()));
        let _ = read_msg(&mut reader1).await;
        sender.ask_question(
            "q-1".into(),
            vec![QuestionItem {
                header: "Mode".into(),
                context: None,
                question: "Which target?".into(),
                options: vec![],
                placeholder: None,
                multiple: false,
            }],
        );
        let q_msg = read_msg(&mut reader1).await;
        assert!(matches!(q_msg, WorkerMessage::Question { ref id, .. } if id == "q-1"));

        // Broker crashes / drops socket before answering q-1!
        drop(reader1);
        drop(w1);

        // Connection 2: worker reconnects, sends Hello(Blocked) + replays pending Question(q-1).
        let (stream2, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
            .await
            .expect("worker must reconnect after socket drop")
            .unwrap();
        let (r2, w2) = stream2.into_split();
        let mut reader2 = BufReader::new(r2);

        let hello2 = read_msg(&mut reader2).await;
        assert!(matches!(
            hello2,
            WorkerMessage::Hello {
                state: WorkerState::Blocked,
                ..
            }
        ));
        let replayed_q = read_msg(&mut reader2).await;
        assert!(matches!(
            replayed_q,
            WorkerMessage::Question { ref id, .. } if id == "q-1"
        ));

        // Clear question, emit unacked status_update, then drop socket BEFORE acking!
        sender.clear_question("q-1".into());
        sender.set_state(WorkerState::Idle, Some("sess-1".into()));
        let _ = read_msg(&mut reader2).await;
        sender.report_status(
            StatusUpdate {
                id: "su-1".into(),
                status: StatusKind::Completed,
                message: "All green".into(),
            },
            Some("sess-1".into()),
        );
        let su_msg = read_msg(&mut reader2).await;
        assert!(matches!(
            su_msg,
            WorkerMessage::StatusUpdate {
                ref id,
                status: StatusKind::Completed,
                ..
            } if id == "su-1"
        ));
        drop(reader2);
        drop(w2);

        // Connection 3: worker replays unacked StatusUpdate(su-1), then broker ACKs it.
        let (stream3, _) = tokio::time::timeout(Duration::from_secs(2), listener.accept())
            .await
            .unwrap()
            .unwrap();
        let (r3, mut w3) = stream3.into_split();
        let mut reader3 = BufReader::new(r3);
        let _hello3 = read_msg(&mut reader3).await;
        let replayed_su = read_msg(&mut reader3).await;
        assert!(matches!(
            replayed_su,
            WorkerMessage::StatusUpdate { ref id, .. } if id == "su-1"
        ));

        write_cmd(&mut w3, &BrokerCommand::Ack { id: "su-1".into() }).await;
        write_cmd(&mut w3, &BrokerCommand::Shutdown { id: Some("bye".into()) }).await;
        let bye = tokio::time::timeout(Duration::from_secs(2), cmd_rx.recv())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            bye,
            BrokerCommand::Shutdown {
                id: Some("bye".into())
            }
        );

        guard.close(Duration::from_millis(500)).await;
    }
}
