//! Typed error definitions for [`crate::ControlBroker`], [`crate::BrokerHandle`], and
//! [`crate::WorkerHandle`].

use std::path::PathBuf;

use thiserror::Error;

use crate::protocol::CommandErrorCode;

/// Errors returned by control-plane broker operations.
#[derive(Debug, Error)]
pub enum BrokerError {
    /// Underlying filesystem or Unix socket I/O failure.
    #[error("broker I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Another active process is already listening on the configured Unix socket path.
    #[error("control broker socket '{}' is already in use by a live listener", .0.display())]
    SocketInUse(PathBuf),

    /// No worker with the requested `worker_id` is registered.
    #[error("worker '{0}' not found")]
    WorkerNotFound(String),

    /// The worker is tracked in the registry, but its socket connection is currently closed.
    #[error("worker '{0}' is disconnected")]
    WorkerDisconnected(String),

    /// The worker explicitly rejected the command with a structured protocol error.
    #[error("worker '{worker_id}' rejected command ({code:?}): {message}")]
    CommandRejected {
        worker_id: String,
        code: CommandErrorCode,
        message: String,
    },

    /// Timed out waiting for the worker's `CommandAck` or `CommandError`.
    #[error("timed out waiting for command '{request_id}' acknowledgement from worker '{worker_id}'")]
    CommandTimeout {
        worker_id: String,
        request_id: String,
    },

    /// Caller passed an invalid argument (e.g. empty prompt, empty question/outcome ID, or
    /// duplicate in-flight request ID).
    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    /// The broker server has been shut down.
    #[error("control broker is closed")]
    Closed,
}

impl BrokerError {
    /// Returns `true` if the worker rejected the command because it is busy.
    pub fn is_busy(&self) -> bool {
        matches!(
            self,
            Self::CommandRejected {
                code: CommandErrorCode::Busy,
                ..
            }
        )
    }

    /// Returns `true` if the worker rejected a question answer because no matching question is active.
    pub fn is_no_active_question(&self) -> bool {
        matches!(
            self,
            Self::CommandRejected {
                code: CommandErrorCode::NoActiveQuestion,
                ..
            }
        )
    }

    /// Returns `true` if the worker rejected the command as invalid.
    pub fn is_invalid_command(&self) -> bool {
        matches!(
            self,
            Self::CommandRejected {
                code: CommandErrorCode::InvalidCommand,
                ..
            }
        )
    }
}
