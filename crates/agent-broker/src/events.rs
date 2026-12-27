//! Events and worker state snapshots emitted by [`crate::ControlBroker`].

use std::path::PathBuf;
use std::time::SystemTime;

use crate::protocol::{CommandErrorCode, QuestionItem, StatusKind, WorkerState};

/// Whether a tracked worker currently has an open Unix socket connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WorkerConnectionStatus {
    Connected,
    Disconnected,
}

/// Active blocking question currently waiting for a broker reply on a worker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingQuestion {
    pub id: String,
    pub prompt_id: Option<String>,
    pub questions: Vec<QuestionItem>,
}

/// Point-in-time snapshot of a tracked worker's metadata, connection status, and lifecycle state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkerSnapshot {
    pub worker_id: String,
    pub pid: u32,
    pub workspace: PathBuf,
    pub model: String,
    pub session_id: Option<String>,
    pub state: WorkerState,
    pub connection: WorkerConnectionStatus,
    pub last_seq: u64,
    pub pending_question: Option<PendingQuestion>,
    pub connected_at: SystemTime,
    pub disconnected_at: Option<SystemTime>,
}

impl WorkerSnapshot {
    /// Returns `true` if the worker currently has an active socket connection.
    pub fn is_connected(&self) -> bool {
        self.connection == WorkerConnectionStatus::Connected
    }
}

/// Reason a worker's socket connection ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DisconnectReason {
    /// Clean EOF from the peer (for example after `shutdown` or process exit).
    Eof,
    /// Socket read/write error.
    IoError(String),
    /// The broker itself is shutting down.
    BrokerShutdown,
}

/// Coarse control-plane events delivered on [`crate::EventStream`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BrokerEvent {
    /// A worker completed the `Hello` handshake.
    ///
    /// `reconnected` is `true` if `worker.worker_id` was already tracked in the registry (either
    /// reconnecting after a disconnect or replacing a stale socket from the same `pid`).
    WorkerConnected {
        worker: WorkerSnapshot,
        reconnected: bool,
    },

    /// A connected worker's socket closed. The worker remains in the registry with
    /// [`WorkerConnectionStatus::Disconnected`] until it reconnects or the caller invokes
    /// [`crate::BrokerHandle::forget_worker`].
    WorkerDisconnected {
        worker_id: String,
        last_state: WorkerState,
        reason: DisconnectReason,
    },

    /// A worker transitioned lifecycle state or updated its persisted `session_id`.
    WorkerStateChanged {
        worker_id: String,
        state: WorkerState,
        session_id: Option<String>,
        seq: u64,
    },

    /// A worker invoked the `question` tool and is now blocked awaiting [`crate::WorkerHandle::answer_question`]
    /// or [`crate::WorkerHandle::dismiss_question`].
    ///
    /// `replayed` is `true` if this broker instance already delivered a `Question` with the same
    /// `id` for this worker process (for example after a transient socket reconnect).
    Question {
        worker_id: String,
        id: String,
        prompt_id: Option<String>,
        questions: Vec<QuestionItem>,
        seq: u64,
        replayed: bool,
    },

    /// A worker ended its turn via `status_update`.
    ///
    /// Call [`crate::WorkerHandle::ack`] with `id` once your application has durably handled this
    /// outcome so the worker stops replaying it on reconnect.
    StatusUpdate {
        worker_id: String,
        id: String,
        prompt_id: Option<String>,
        status: StatusKind,
        message: String,
        session_id: Option<String>,
        seq: u64,
        replayed: bool,
    },

    /// A worker's turn failed with an error (LLM error, max-turns reached, idle nudge exhaustion, etc.).
    ///
    /// Call [`crate::WorkerHandle::ack`] with `id` once your application has durably handled this
    /// outcome.
    TurnError {
        worker_id: String,
        id: String,
        prompt_id: Option<String>,
        error: String,
        session_id: Option<String>,
        seq: u64,
        replayed: bool,
    },

    /// A worker's active turn was cancelled.
    ///
    /// Call [`crate::WorkerHandle::ack`] with `id` once your application has durably handled this
    /// outcome.
    TurnCancelled {
        worker_id: String,
        id: String,
        prompt_id: Option<String>,
        session_id: Option<String>,
        seq: u64,
        replayed: bool,
    },

    /// An unsolicited or uncorrelated `CommandError` received from a worker (for instance, an error
    /// with no matching in-flight RPC).
    CommandError {
        worker_id: String,
        request_id: Option<String>,
        code: CommandErrorCode,
        message: String,
    },

    /// Non-fatal protocol diagnostic (handshake timeout, version mismatch, malformed JSON,
    /// oversized frame, or rejected duplicate-PID `worker_id` collision).
    ProtocolWarning {
        worker_id: Option<String>,
        message: String,
    },
}
