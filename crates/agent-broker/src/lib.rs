//! Control-plane Unix socket broker server and shared NDJSON wire protocol for driving
//! headless `agent --non-interactive --broker-socket <PATH>` workers.
//!
//! # Quick Start
//!
//! ```no_run
//! use std::time::Duration;
//! use agent_broker::{BrokerConfig, BrokerEvent, ControlBroker};
//!
//! # #[tokio::main]
//! # async fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let (broker, mut events) = ControlBroker::bind(BrokerConfig::new("/tmp/agent-broker.sock")).await?;
//! let handle = broker.handle();
//!
//! while let Some(event) = events.recv().await {
//!     match event {
//!         BrokerEvent::WorkerConnected { worker, .. } => {
//!             let prompt_id = handle.prompt(&worker.worker_id, "Run cargo test").await?;
//!             println!("submitted {prompt_id} to {}", worker.worker_id);
//!         }
//!         BrokerEvent::StatusUpdate { worker_id, id, status, message, .. } => {
//!             println!("[{worker_id}] {status:?}: {message}");
//!             handle.ack(&worker_id, id).await?;
//!         }
//!         BrokerEvent::Question { worker_id, id, questions, .. } => {
//!             println!("[{worker_id}] question {id}: {} item(s)", questions.len());
//!             handle.dismiss_question(&worker_id, id).await?;
//!         }
//!         _ => {}
//!     }
//! }
//!
//! broker.shutdown(Duration::from_secs(1)).await;
//! # Ok(())
//! # }
//! ```

pub mod config;
pub mod error;
pub mod events;
pub mod protocol;
pub mod server;

pub use config::{
    BrokerConfig, DEFAULT_COMMAND_TIMEOUT, DEFAULT_EVENT_CHANNEL_CAPACITY,
    DEFAULT_HANDSHAKE_TIMEOUT, DEFAULT_SOCKET_PERMISSIONS,
};
pub use error::BrokerError;
pub use events::{
    BrokerEvent, DisconnectReason, PendingQuestion, WorkerConnectionStatus, WorkerSnapshot,
};
pub use protocol::{
    BrokerCommand, CONTROL_PROTOCOL_VERSION, CommandErrorCode, MAX_CONTROL_LINE_BYTES,
    QuestionAnswer, QuestionItem, QuestionOption, StatusKind, WorkerMessage, WorkerState,
};
pub use server::{BrokerHandle, ControlBroker, EventStream, WorkerHandle};
