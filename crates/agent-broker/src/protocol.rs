//! Shared control-plane NDJSON wire protocol types and framing helpers.
//!
//! Both the headless `agent` worker (`ControlBrokerClient`) and the broker-side server
//! (`ControlBroker`) share these definitions so wire schemas can never drift.
//!
//! Wire format: newline-delimited UTF-8 JSON (`\n` terminated, max [`MAX_CONTROL_LINE_BYTES`]
//! bytes per frame) over a persistent Unix domain socket.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt};

/// Current control-plane NDJSON wire protocol version.
pub const CONTROL_PROTOCOL_VERSION: u32 = 1;

/// Maximum inbound/outbound NDJSON frame size (1 MiB, ample for rich Markdown question contexts).
pub const MAX_CONTROL_LINE_BYTES: usize = 1024 * 1024;

/// Coarse worker lifecycle state reported over the control-plane protocol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WorkerState {
    Idle,
    Working,
    Blocked,
}

/// Semantic outcome reported by the model via `status_update` in non-interactive mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusKind {
    Completed,
    Blocked,
    Failed,
}

impl StatusKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Blocked => "blocked",
            Self::Failed => "failed",
        }
    }

    /// Whether this status corresponds to a successful one-shot exit code (`0`).
    pub fn is_success(self) -> bool {
        matches!(self, Self::Completed)
    }
}

/// A single clarifying question presented by the worker's `question` tool.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionItem {
    /// Very short tab label (recommended max 30 chars).
    pub header: String,
    /// Optional self-contained Markdown context (findings, trade-offs, snippets) shown above the question.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    /// Complete question presented to the user.
    pub question: String,
    /// Optional structured choices. Omit or pass empty for open-ended free-text questions.
    #[serde(default)]
    pub options: Vec<QuestionOption>,
    /// Optional hint displayed in the free-text box for open-ended questions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub placeholder: Option<String>,
    /// When true (and `options` is non-empty), allow selecting more than one choice.
    #[serde(default)]
    pub multiple: bool,
}

/// Structured option inside a [`QuestionItem`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOption {
    /// Concise display label (1–5 words).
    pub label: String,
    /// Explanation of the choice.
    pub description: String,
}

/// User/broker answer to a single [`QuestionItem`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionAnswer {
    pub header: String,
    /// Optional self-contained Markdown context preserved for transcript rendering and session replay.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context: Option<String>,
    pub question: String,
    pub selected: Vec<String>,
}

/// Structured error codes returned in [`WorkerMessage::CommandError`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CommandErrorCode {
    Busy,
    InvalidCommand,
    NoActiveQuestion,
}

/// Inbound command sent from the control-plane broker to a headless worker.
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

/// Outbound message sent from a headless worker to the control-plane broker.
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
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_id: Option<String>,
        questions: Vec<QuestionItem>,
    },
    StatusUpdate {
        seq: u64,
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_id: Option<String>,
        status: StatusKind,
        message: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    TurnError {
        seq: u64,
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_id: Option<String>,
        error: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    TurnCancelled {
        seq: u64,
        id: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        prompt_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        session_id: Option<String>,
    },
    CommandAck {
        request_id: String,
    },
    CommandError {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        request_id: Option<String>,
        code: CommandErrorCode,
        message: String,
    },
}

/// Outcome of reading a single bounded newline-delimited frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LineRead {
    Line(String),
    TooLong,
    Eof,
}

/// Serialize `value` as a single newline-terminated JSON line and flush.
pub async fn write_ndjson<W, T>(writer: &mut W, value: &T) -> std::io::Result<()>
where
    W: AsyncWriteExt + Unpin,
    T: Serialize,
{
    let mut payload = serde_json::to_vec(value)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    payload.push(b'\n');
    writer.write_all(&payload).await?;
    writer.flush().await
}

/// Read a single `\n`-delimited UTF-8 frame bounded to `max_bytes`.
///
/// If a frame exceeds `max_bytes`, the remainder of that line is drained so subsequent frames
/// stay cleanly aligned, and [`LineRead::TooLong`] is returned.
pub async fn read_bounded_line<R>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    max_bytes: usize,
) -> std::io::Result<LineRead>
where
    R: AsyncBufRead + Unpin,
{
    buf.clear();
    let mut limited = reader.take((max_bytes as u64).saturating_add(1));
    let n = limited.read_until(b'\n', buf).await?;
    if n == 0 {
        return Ok(LineRead::Eof);
    }
    if buf.len() > max_bytes {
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

/// Best-effort extraction of an `"id"` string field from a malformed JSON object.
pub fn extract_request_id(raw: &str) -> Option<String> {
    serde_json::from_str::<serde_json::Value>(raw)
        .ok()
        .and_then(|v| v.get("id")?.as_str().map(String::from))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::BufReader;

    #[test]
    fn roundtrip_worker_messages_and_broker_commands() {
        let msgs = vec![
            WorkerMessage::Hello {
                protocol_version: CONTROL_PROTOCOL_VERSION,
                worker_id: "w-1".into(),
                pid: 1234,
                workspace: PathBuf::from("/tmp/ws"),
                model: "qwen3-coder".into(),
                session_id: Some("sess-1".into()),
                state: WorkerState::Idle,
                seq: 1,
            },
            WorkerMessage::State {
                seq: 2,
                state: WorkerState::Working,
                session_id: Some("sess-1".into()),
            },
            WorkerMessage::Question {
                seq: 3,
                id: "q-1".into(),
                prompt_id: Some("p-1".into()),
                questions: vec![QuestionItem {
                    header: "Target".into(),
                    context: Some("Details".into()),
                    question: "Pick one?".into(),
                    options: vec![QuestionOption {
                        label: "A".into(),
                        description: "Option A".into(),
                    }],
                    placeholder: None,
                    multiple: false,
                }],
            },
            WorkerMessage::StatusUpdate {
                seq: 4,
                id: "su-1".into(),
                prompt_id: Some("p-1".into()),
                status: StatusKind::Completed,
                message: "Done".into(),
                session_id: Some("sess-1".into()),
            },
            WorkerMessage::TurnError {
                seq: 5,
                id: "err-1".into(),
                prompt_id: Some("p-2".into()),
                error: "boom".into(),
                session_id: None,
            },
            WorkerMessage::TurnCancelled {
                seq: 6,
                id: "cancel-1".into(),
                prompt_id: Some("p-3".into()),
                session_id: Some("sess-1".into()),
            },
            WorkerMessage::CommandAck {
                request_id: "req-1".into(),
            },
            WorkerMessage::CommandError {
                request_id: Some("req-2".into()),
                code: CommandErrorCode::Busy,
                message: "worker is busy".into(),
            },
        ];

        for msg in msgs {
            let json = serde_json::to_string(&msg).unwrap();
            let decoded: WorkerMessage = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, msg);
        }

        let cmds = vec![
            BrokerCommand::Prompt {
                id: Some("p-1".into()),
                prompt: "Hello".into(),
            },
            BrokerCommand::QuestionAnswer {
                id: "q-1".into(),
                answers: vec![QuestionAnswer {
                    header: "Target".into(),
                    context: None,
                    question: "Pick one?".into(),
                    selected: vec!["A".into()],
                }],
                dismissed: false,
            },
            BrokerCommand::Cancel {
                id: Some("c-1".into()),
            },
            BrokerCommand::Shutdown {
                id: Some("s-1".into()),
            },
            BrokerCommand::Ack { id: "su-1".into() },
        ];

        for cmd in cmds {
            let json = serde_json::to_string(&cmd).unwrap();
            let decoded: BrokerCommand = serde_json::from_str(&json).unwrap();
            assert_eq!(decoded, cmd);
        }
    }

    #[tokio::test]
    async fn read_bounded_line_drains_oversized_frames_cleanly() {
        let input = b"0123456789abcdef\nok\n";
        let mut reader = BufReader::new(&input[..]);
        let mut buf = Vec::new();

        let first = read_bounded_line(&mut reader, &mut buf, 8).await.unwrap();
        assert_eq!(first, LineRead::TooLong);

        let second = read_bounded_line(&mut reader, &mut buf, 8).await.unwrap();
        assert_eq!(second, LineRead::Line("ok\n".into()));

        let third = read_bounded_line(&mut reader, &mut buf, 8).await.unwrap();
        assert_eq!(third, LineRead::Eof);
    }
}
