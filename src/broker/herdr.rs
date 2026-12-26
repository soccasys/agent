use std::path::PathBuf;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::UnixStream;

use crate::broker::{AgentBroker, BrokerAgentState, BrokerSessionInfo, BrokerSnapshot};

/// Stable, non-`herdr:` integration source identifier registered with Herdr.
pub const HERDR_SOURCE: &str = "agent-tui";

/// Display/identity name reported to Herdr (must not collide with Herdr's built-in agent IDs).
pub const HERDR_AGENT_NAME: &str = "agent";

/// Per-request Unix socket I/O timeout so a slow or hung Herdr server can never stall shutdown.
pub const DEFAULT_HERDR_IO_TIMEOUT: Duration = Duration::from_millis(300);

/// Herdr protocol limits for `resume_argv`.
pub const MAX_RESUME_ARGV_LEN: usize = 64;
pub const MAX_RESUME_ARGV_BYTES: usize = 8 * 1024;

/// Maximum sanitized character length for a Herdr status `--message`.
pub const MAX_MESSAGE_CHARS: usize = 160;

/// Cap response line reads so a malformed/hostile peer cannot allocate unbounded memory.
const MAX_RESPONSE_LINE_BYTES: usize = 64 * 1024;

/// Configuration for connecting to an enclosing Herdr server over its local Unix domain socket.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HerdrConfig {
    pub pane_id: String,
    pub socket_path: PathBuf,
    pub source: String,
    pub agent: String,
    pub io_timeout: Duration,
}

impl HerdrConfig {
    /// Detect Herdr environment variables injected into managed pane processes.
    ///
    /// Returns `None` outside Herdr (`HERDR_ENV != "1"`) or when either `HERDR_PANE_ID` or
    /// `HERDR_SOCKET_PATH` is absent/empty.
    pub fn from_env<F>(env: &F) -> Option<Self>
    where
        F: Fn(&str) -> Option<String>,
    {
        if env("HERDR_ENV").as_deref().map(str::trim) != Some("1") {
            return None;
        }
        let pane_id = non_empty(env("HERDR_PANE_ID"))?;
        let socket_path = PathBuf::from(non_empty(env("HERDR_SOCKET_PATH"))?);
        Some(Self {
            pane_id,
            socket_path,
            source: HERDR_SOURCE.to_string(),
            agent: HERDR_AGENT_NAME.to_string(),
            io_timeout: DEFAULT_HERDR_IO_TIMEOUT,
        })
    }
}

fn non_empty(val: Option<String>) -> Option<String> {
    val.map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

#[derive(Debug, Default)]
struct HerdrReportedState {
    any_report_attempted: bool,
    has_claimed_pane: bool,
    last_state: Option<BrokerAgentState>,
    last_message: Option<String>,
    last_session: Option<BrokerSessionInfo>,
}

/// Herdr [`AgentBroker`] implementation using direct newline-delimited JSON over `HERDR_SOCKET_PATH`.
pub struct HerdrBroker {
    config: HerdrConfig,
    last_seq: AtomicU64,
    next_req_id: AtomicU64,
    state: Mutex<HerdrReportedState>,
}

impl HerdrBroker {
    pub fn new(config: HerdrConfig) -> Self {
        Self {
            config,
            last_seq: AtomicU64::new(0),
            next_req_id: AtomicU64::new(1),
            state: Mutex::new(HerdrReportedState::default()),
        }
    }

    fn next_seq(&self) -> u64 {
        let now_us = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_micros().min(u64::MAX as u128) as u64)
            .unwrap_or(1)
            .max(1);
        loop {
            let prev = self.last_seq.load(Ordering::Relaxed);
            let next = now_us.max(prev.saturating_add(1));
            if self
                .last_seq
                .compare_exchange_weak(prev, next, Ordering::SeqCst, Ordering::Relaxed)
                .is_ok()
            {
                return next;
            }
        }
    }

    fn next_id(&self) -> String {
        let n = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        format!("agent-{n}")
    }

    async fn send_request<P: Serialize>(&self, method: &'static str, params: &P) -> SendOutcome {
        let req = JsonRpcRequest {
            id: self.next_id(),
            method,
            params,
        };
        let Ok(mut payload) = serde_json::to_vec(&req) else {
            return SendOutcome::TransportError;
        };
        payload.push(b'\n');

        let socket_path = &self.config.socket_path;
        let io_future = async {
            let mut stream = UnixStream::connect(socket_path).await.ok()?;
            stream.write_all(&payload).await.ok()?;
            stream.flush().await.ok()?;

            let mut reader = BufReader::new(stream).take(MAX_RESPONSE_LINE_BYTES as u64);
            let mut line = String::new();
            let n = reader.read_line(&mut line).await.ok()?;
            if n == 0 {
                return Some(SendOutcome::TransportError);
            }
            let parsed: ResponseEnvelope = match serde_json::from_str(line.trim()) {
                Ok(v) => v,
                Err(_) => return Some(SendOutcome::TransportError),
            };
            if let Some(err) = parsed.error {
                Some(SendOutcome::ErrorCode(err.code))
            } else {
                Some(SendOutcome::Accepted)
            }
        };

        match tokio::time::timeout(self.config.io_timeout, io_future).await {
            Ok(Some(outcome)) => outcome,
            _ => SendOutcome::TransportError,
        }
    }

    async fn send_full_report(
        &self,
        snapshot: &BrokerSnapshot,
        message: Option<&str>,
        clear_previous_session: bool,
    ) -> SendOutcome {
        let (agent_session_id, resume_argv) = match &snapshot.session {
            Some(session) => (
                Some(session.session_id.as_str()),
                validate_resume_argv(&session.resume_argv),
            ),
            None if clear_previous_session => (None, validate_resume_argv(&snapshot.relaunch_argv)),
            None => (None, None),
        };

        let params = PaneReportAgentParams {
            pane_id: &self.config.pane_id,
            source: &self.config.source,
            agent: &self.config.agent,
            state: map_state(snapshot.state),
            seq: self.next_seq(),
            message,
            agent_session_id,
            resume_argv,
        };
        self.send_request("pane.report_agent", &params).await
    }
}

#[async_trait]
impl AgentBroker for HerdrBroker {
    fn name(&self) -> &'static str {
        "herdr"
    }

    async fn report(&self, snapshot: &BrokerSnapshot) {
        let message = sanitize_message(snapshot.message.as_deref());

        let (need_full_report, session_changed, had_prev_session) = {
            let mut st = self.state.lock().unwrap();
            st.any_report_attempted = true;
            let state_changed = !st.has_claimed_pane
                || st.last_state != Some(snapshot.state)
                || st.last_message != message;
            let session_changed = st.last_session != snapshot.session;
            let had_prev_session = st.last_session.is_some();
            (state_changed, session_changed, had_prev_session)
        };

        if need_full_report {
            let outcome = self
                .send_full_report(
                    snapshot,
                    message.as_deref(),
                    had_prev_session && snapshot.session.is_none(),
                )
                .await;
            if outcome == SendOutcome::Accepted {
                let mut st = self.state.lock().unwrap();
                st.has_claimed_pane = true;
                st.last_state = Some(snapshot.state);
                st.last_message = message;
                st.last_session = snapshot.session.clone();
            }
            return;
        }

        if !session_changed {
            return;
        }

        if let Some(session) = &snapshot.session {
            let params = PaneReportAgentSessionParams {
                pane_id: &self.config.pane_id,
                source: &self.config.source,
                agent: &self.config.agent,
                seq: self.next_seq(),
                agent_session_id: Some(session.session_id.as_str()),
                resume_argv: validate_resume_argv(&session.resume_argv),
            };
            match self.send_request("pane.report_agent_session", &params).await {
                SendOutcome::Accepted => {
                    let mut st = self.state.lock().unwrap();
                    st.last_session = Some(session.clone());
                }
                SendOutcome::ErrorCode(Some(code)) if code == "resume_not_accepted" => {
                    // Server lost our pane claim (e.g. after restart/handoff); re-claim atomically.
                    if self.send_full_report(snapshot, message.as_deref(), false).await
                        == SendOutcome::Accepted
                    {
                        let mut st = self.state.lock().unwrap();
                        st.has_claimed_pane = true;
                        st.last_state = Some(snapshot.state);
                        st.last_message = message;
                        st.last_session = Some(session.clone());
                    }
                }
                _ => {}
            }
        } else if had_prev_session {
            // Session was cleared (`/clear`) while state stayed Idle: replace the stale `--resume`
            // command with a clean relaunch command without releasing pane ownership.
            if self.send_full_report(snapshot, message.as_deref(), true).await
                == SendOutcome::Accepted
            {
                let mut st = self.state.lock().unwrap();
                st.last_session = None;
            }
        }
    }

    async fn release(&self) {
        let should_send = {
            let st = self.state.lock().unwrap();
            st.has_claimed_pane || st.any_report_attempted
        };
        if !should_send {
            return;
        }

        let params = PaneReleaseAgentParams {
            pane_id: &self.config.pane_id,
            source: &self.config.source,
            agent: &self.config.agent,
            seq: self.next_seq(),
        };
        let _ = self.send_request("pane.release_agent", &params).await;

        let mut st = self.state.lock().unwrap();
        st.has_claimed_pane = false;
        st.last_state = None;
        st.last_message = None;
        st.last_session = None;
    }
}

fn map_state(state: BrokerAgentState) -> &'static str {
    match state {
        BrokerAgentState::Idle => "idle",
        BrokerAgentState::Working => "working",
        BrokerAgentState::Blocked => "blocked",
    }
}

/// Validate `argv` against Herdr's `resume_argv` rules so an unsafe argument (such as a path
/// containing an apostrophe) omits `resume_argv` rather than causing `invalid_resume_argv` to
/// reject the entire state report.
pub fn validate_resume_argv(argv: &[String]) -> Option<Vec<String>> {
    if argv.is_empty() || argv.len() > MAX_RESUME_ARGV_LEN {
        return None;
    }
    let first = &argv[0];
    if first.is_empty()
        || first.contains('/')
        || first.contains('\\')
        || first.chars().any(|c| c.is_whitespace() || c.is_control() || c == '\'')
    {
        return None;
    }

    let mut total_bytes: usize = 0;
    for arg in argv {
        if arg.chars().any(|c| c == '\'' || c.is_control()) {
            return None;
        }
        total_bytes = total_bytes.saturating_add(arg.len());
        if total_bytes > MAX_RESUME_ARGV_BYTES {
            return None;
        }
    }
    Some(argv.to_vec())
}

/// Collapse whitespace, remove control characters, and bound `message` to [`MAX_MESSAGE_CHARS`].
pub fn sanitize_message(raw: Option<&str>) -> Option<String> {
    let raw = raw?;
    let mut cleaned = String::with_capacity(raw.len().min(MAX_MESSAGE_CHARS));
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = if ch == '\n' || ch == '\r' || ch == '\t' {
            ' '
        } else if ch.is_control() {
            continue;
        } else {
            ch
        };
        if mapped.is_whitespace() {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(mapped);
            prev_space = false;
        }
    }
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.chars().count() <= MAX_MESSAGE_CHARS {
        Some(trimmed.to_string())
    } else {
        let mut out: String = trimmed.chars().take(MAX_MESSAGE_CHARS - 1).collect();
        out.push('…');
        Some(out)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum SendOutcome {
    Accepted,
    ErrorCode(Option<String>),
    TransportError,
}

#[derive(Serialize)]
struct JsonRpcRequest<'a, P> {
    id: String,
    method: &'static str,
    params: &'a P,
}

#[derive(Serialize)]
struct PaneReportAgentParams<'a> {
    pane_id: &'a str,
    source: &'a str,
    agent: &'a str,
    state: &'static str,
    seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    message: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resume_argv: Option<Vec<String>>,
}

#[derive(Serialize)]
struct PaneReportAgentSessionParams<'a> {
    pane_id: &'a str,
    source: &'a str,
    agent: &'a str,
    seq: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    agent_session_id: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    resume_argv: Option<Vec<String>>,
}

#[derive(Serialize)]
struct PaneReleaseAgentParams<'a> {
    pane_id: &'a str,
    source: &'a str,
    agent: &'a str,
    seq: u64,
}

#[derive(Deserialize)]
struct ResponseEnvelope {
    #[serde(default)]
    error: Option<ResponseError>,
}

#[derive(Deserialize)]
struct ResponseError {
    #[serde(default)]
    code: Option<String>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;
    use tokio::net::UnixListener;

    #[test]
    fn validate_resume_argv_enforces_herdr_constraints() {
        assert_eq!(validate_resume_argv(&[]), None);
        assert_eq!(
            validate_resume_argv(&["/usr/local/bin/agent".into()]),
            None
        );
        assert_eq!(validate_resume_argv(&["./agent".into()]), None);
        assert_eq!(
            validate_resume_argv(&["agent".into(), "--workspace".into(), "/tmp/bob's".into()]),
            None
        );
        assert_eq!(
            validate_resume_argv(&["agent".into(), "--system-prompt".into(), "line1\nline2".into()]),
            None
        );
        let too_many: Vec<String> = std::iter::once("agent".to_string())
            .chain((0..64).map(|i| format!("a{i}")))
            .collect();
        assert_eq!(validate_resume_argv(&too_many), None);

        let too_big = vec!["agent".into(), "x".repeat(MAX_RESUME_ARGV_BYTES)];
        assert_eq!(validate_resume_argv(&too_big), None);

        let ok = vec![
            "agent".into(),
            "--model".into(),
            "qwen3".into(),
            "--resume".into(),
            "20261226-120000-abcdef".into(),
        ];
        assert_eq!(validate_resume_argv(&ok), Some(ok));
    }

    #[test]
    fn sanitize_message_strips_controls_collapses_whitespace_and_truncates() {
        assert_eq!(sanitize_message(None), None);
        assert_eq!(sanitize_message(Some("   \n\t\x1b  ")), None);
        assert_eq!(
            sanitize_message(Some("  Choice:\n\tUse   Unix\x07 sockets?  ")),
            Some("Choice: Use Unix sockets?".to_string())
        );

        let long = "é".repeat(MAX_MESSAGE_CHARS + 20);
        let sanitized = sanitize_message(Some(&long)).unwrap();
        assert_eq!(sanitized.chars().count(), MAX_MESSAGE_CHARS);
        assert!(sanitized.ends_with('…'));
    }

    async fn spawn_mock_herdr_server(
        socket_path: PathBuf,
        fail_next_session_with_not_accepted: bool,
    ) -> (
        tokio::sync::mpsc::UnboundedReceiver<Value>,
        tokio::task::JoinHandle<()>,
    ) {
        let listener = UnixListener::bind(&socket_path).expect("bind mock unix socket");
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
        let fail_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(
            fail_next_session_with_not_accepted,
        ));

        let handle = tokio::spawn(async move {
            while let Ok((stream, _)) = listener.accept().await {
                let tx = tx.clone();
                let fail_flag = std::sync::Arc::clone(&fail_flag);
                tokio::spawn(async move {
                    let (read_half, mut write_half) = stream.into_split();
                    let mut reader = BufReader::new(read_half);
                    let mut line = String::new();
                    if reader.read_line(&mut line).await.unwrap_or(0) == 0 {
                        return;
                    }
                    let req: Value = serde_json::from_str(line.trim()).expect("valid json req");
                    let id = req["id"].as_str().unwrap_or("").to_string();
                    let method = req["method"].as_str().unwrap_or("").to_string();
                    let _ = tx.send(req);

                    let resp = if method == "pane.report_agent_session"
                        && fail_flag.swap(false, Ordering::SeqCst)
                    {
                        serde_json::json!({
                            "id": id,
                            "error": {
                                "code": "resume_not_accepted",
                                "message": "pane authority required"
                            }
                        })
                    } else {
                        serde_json::json!({
                            "id": id,
                            "result": { "type": "ok" }
                        })
                    };
                    let mut out = serde_json::to_vec(&resp).unwrap();
                    out.push(b'\n');
                    let _ = write_half.write_all(&out).await;
                    let _ = write_half.flush().await;
                });
            }
        });

        (rx, handle)
    }

    #[tokio::test]
    async fn herdr_broker_reports_lifecycle_session_clear_and_release_over_unix_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("herdr.sock");
        let (mut rx, server) = spawn_mock_herdr_server(sock.clone(), false).await;

        let broker = HerdrBroker::new(HerdrConfig {
            pane_id: "w1:p3".into(),
            socket_path: sock,
            source: HERDR_SOURCE.into(),
            agent: HERDR_AGENT_NAME.into(),
            io_timeout: Duration::from_secs(1),
        });

        // 1. Initial idle (no persisted session yet).
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: None,
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen".into()],
            })
            .await;
        let r1 = rx.recv().await.unwrap();
        assert_eq!(r1["method"], "pane.report_agent");
        assert_eq!(r1["params"]["pane_id"], "w1:p3");
        assert_eq!(r1["params"]["source"], "agent-tui");
        assert_eq!(r1["params"]["agent"], "agent");
        assert_eq!(r1["params"]["state"], "idle");
        assert!(r1["params"].get("agent_session_id").is_none());
        assert!(r1["params"].get("resume_argv").is_none());
        let seq1 = r1["params"]["seq"].as_u64().unwrap();

        // 2. First prompt persisted while Working -> attaches session id + resume_argv.
        let s1 = BrokerSessionInfo {
            session_id: "20261226-120000-aaaaaa".into(),
            resume_argv: vec![
                "agent".into(),
                "--model".into(),
                "qwen".into(),
                "--resume".into(),
                "20261226-120000-aaaaaa".into(),
            ],
        };
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Working,
                message: None,
                session: Some(s1.clone()),
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen".into()],
            })
            .await;
        let r2 = rx.recv().await.unwrap();
        assert_eq!(r2["method"], "pane.report_agent");
        assert_eq!(r2["params"]["state"], "working");
        assert_eq!(r2["params"]["agent_session_id"], "20261226-120000-aaaaaa");
        assert_eq!(
            r2["params"]["resume_argv"],
            serde_json::json!([
                "agent",
                "--model",
                "qwen",
                "--resume",
                "20261226-120000-aaaaaa"
            ])
        );
        let seq2 = r2["params"]["seq"].as_u64().unwrap();
        assert!(seq2 > seq1);

        // 3. Blocked on question tool.
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Blocked,
                message: Some("Transport: Use Unix socket?\n".into()),
                session: Some(s1.clone()),
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen".into()],
            })
            .await;
        let r3 = rx.recv().await.unwrap();
        assert_eq!(r3["method"], "pane.report_agent");
        assert_eq!(r3["params"]["state"], "blocked");
        assert_eq!(r3["params"]["message"], "Transport: Use Unix socket?");
        let seq3 = r3["params"]["seq"].as_u64().unwrap();
        assert!(seq3 > seq2);

        // 4. Return to Idle.
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: Some(s1),
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen".into()],
            })
            .await;
        let r4 = rx.recv().await.unwrap();
        assert_eq!(r4["method"], "pane.report_agent");
        assert_eq!(r4["params"]["state"], "idle");
        let seq4 = r4["params"]["seq"].as_u64().unwrap();
        assert!(seq4 > seq3);

        // 5. Session switch while Idle -> uses `pane.report_agent_session` (no spurious state transition).
        let s2 = BrokerSessionInfo {
            session_id: "20261226-130000-bbbbbb".into(),
            resume_argv: vec![
                "agent".into(),
                "--model".into(),
                "qwen-vl".into(),
                "--resume".into(),
                "20261226-130000-bbbbbb".into(),
            ],
        };
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: Some(s2),
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen-vl".into()],
            })
            .await;
        let r5 = rx.recv().await.unwrap();
        assert_eq!(r5["method"], "pane.report_agent_session");
        assert_eq!(r5["params"]["agent_session_id"], "20261226-130000-bbbbbb");
        assert_eq!(
            r5["params"]["resume_argv"],
            serde_json::json!([
                "agent",
                "--model",
                "qwen-vl",
                "--resume",
                "20261226-130000-bbbbbb"
            ])
        );
        let seq5 = r5["params"]["seq"].as_u64().unwrap();
        assert!(seq5 > seq4);

        // 6. `/clear` while Idle -> replaces stale `--resume` with clean relaunch command.
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: None,
                relaunch_argv: vec!["agent".into(), "--model".into(), "qwen-vl".into()],
            })
            .await;
        let r6 = rx.recv().await.unwrap();
        assert_eq!(r6["method"], "pane.report_agent");
        assert_eq!(r6["params"]["state"], "idle");
        assert!(r6["params"].get("agent_session_id").is_none());
        assert_eq!(
            r6["params"]["resume_argv"],
            serde_json::json!(["agent", "--model", "qwen-vl"])
        );
        let seq6 = r6["params"]["seq"].as_u64().unwrap();
        assert!(seq6 > seq5);

        // 7. Release on clean quit.
        broker.release().await;
        let r7 = rx.recv().await.unwrap();
        assert_eq!(r7["method"], "pane.release_agent");
        assert_eq!(r7["params"]["pane_id"], "w1:p3");
        assert_eq!(r7["params"]["source"], "agent-tui");
        assert_eq!(r7["params"]["agent"], "agent");
        let seq7 = r7["params"]["seq"].as_u64().unwrap();
        assert!(seq7 > seq6);

        server.abort();
    }

    #[tokio::test]
    async fn herdr_broker_self_heals_resume_not_accepted_and_omits_invalid_resume_argv() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("herdr.sock");
        let (mut rx, server) = spawn_mock_herdr_server(sock.clone(), true).await;

        let broker = HerdrBroker::new(HerdrConfig {
            pane_id: "w2:p1".into(),
            socket_path: sock,
            source: HERDR_SOURCE.into(),
            agent: HERDR_AGENT_NAME.into(),
            io_timeout: Duration::from_secs(1),
        });

        // Claim pane with invalid resume_argv (apostrophe in path) -> state still reports cleanly without resume_argv.
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: Some(BrokerSessionInfo {
                    session_id: "s-bad".into(),
                    resume_argv: vec![
                        "agent".into(),
                        "--workspace".into(),
                        "/tmp/user's-repo".into(),
                        "--resume".into(),
                        "s-bad".into(),
                    ],
                }),
                relaunch_argv: vec!["agent".into()],
            })
            .await;
        let r1 = rx.recv().await.unwrap();
        assert_eq!(r1["method"], "pane.report_agent");
        assert_eq!(r1["params"]["agent_session_id"], "s-bad");
        assert!(r1["params"].get("resume_argv").is_none());

        // Switch session while Idle -> mock responds with `resume_not_accepted`, triggering automatic fallback to `pane.report_agent`.
        broker
            .report(&BrokerSnapshot {
                state: BrokerAgentState::Idle,
                message: None,
                session: Some(BrokerSessionInfo {
                    session_id: "s-good".into(),
                    resume_argv: vec!["agent".into(), "--resume".into(), "s-good".into()],
                }),
                relaunch_argv: vec!["agent".into()],
            })
            .await;
        let r2 = rx.recv().await.unwrap();
        assert_eq!(r2["method"], "pane.report_agent_session");
        let r3 = rx.recv().await.unwrap();
        assert_eq!(r3["method"], "pane.report_agent");
        assert_eq!(r3["params"]["state"], "idle");
        assert_eq!(r3["params"]["agent_session_id"], "s-good");
        assert_eq!(
            r3["params"]["resume_argv"],
            serde_json::json!(["agent", "--resume", "s-good"])
        );

        server.abort();
    }

    #[tokio::test]
    async fn herdr_broker_handles_missing_or_stalled_socket_within_timeout() {
        let dir = tempfile::tempdir().unwrap();
        let missing_sock = dir.path().join("does-not-exist.sock");

        let broker = HerdrBroker::new(HerdrConfig {
            pane_id: "w1:p1".into(),
            socket_path: missing_sock,
            source: HERDR_SOURCE.into(),
            agent: HERDR_AGENT_NAME.into(),
            io_timeout: Duration::from_millis(60),
        });

        let snap = BrokerSnapshot {
            state: BrokerAgentState::Idle,
            message: None,
            session: None,
            relaunch_argv: vec!["agent".into()],
        };
        broker.report(&snap).await;
        broker.release().await;

        // Also test a stalled socket that accepts connections but never replies.
        let stalled_sock = dir.path().join("stalled.sock");
        let listener = UnixListener::bind(&stalled_sock).unwrap();
        let stalled_server = tokio::spawn(async move {
            let mut held = Vec::new();
            while let Ok((stream, _)) = listener.accept().await {
                held.push(stream);
            }
        });

        let stalled_broker = HerdrBroker::new(HerdrConfig {
            pane_id: "w1:p1".into(),
            socket_path: stalled_sock,
            source: HERDR_SOURCE.into(),
            agent: HERDR_AGENT_NAME.into(),
            io_timeout: Duration::from_millis(60),
        });

        let started = std::time::Instant::now();
        stalled_broker.report(&snap).await;
        assert!(
            started.elapsed() < Duration::from_millis(500),
            "stalled broker report must honor short io_timeout"
        );
        stalled_server.abort();
    }
}
