//! Configuration for [`crate::ControlBroker`].

use std::path::PathBuf;
use std::time::Duration;

/// Default maximum time a newly accepted Unix socket connection has to send `Hello`.
pub const DEFAULT_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(5);

/// Default maximum time to wait for a worker's `CommandAck` / `CommandError` response.
pub const DEFAULT_COMMAND_TIMEOUT: Duration = Duration::from_secs(5);

/// Default bounded capacity of the [`crate::EventStream`] channel.
pub const DEFAULT_EVENT_CHANNEL_CAPACITY: usize = 1024;

/// Default Unix socket file mode (`0600`, owner read/write only).
pub const DEFAULT_SOCKET_PERMISSIONS: u32 = 0o600;

/// Configuration for binding and running a [`crate::ControlBroker`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokerConfig {
    /// Filesystem path of the Unix domain socket to bind.
    pub socket_path: PathBuf,
    /// Optional Unix permissions mode applied after binding (default: `Some(0o600)`).
    pub socket_permissions: Option<u32>,
    /// When `true` (default), probe an existing socket file at `socket_path` on bind:
    /// unlink it if no listener responds (`ECONNREFUSED`), or fail with
    /// [`crate::BrokerError::SocketInUse`] if a live broker is listening.
    pub remove_stale_socket: bool,
    /// When `true` (default), unlink `socket_path` when the broker shuts down or is dropped.
    pub unlink_on_drop: bool,
    /// Timeout for newly accepted connections to complete the `Hello` handshake.
    pub handshake_timeout: Duration,
    /// Timeout for command RPCs (`prompt`, `answer_question`, `dismiss_question`, `cancel`, `shutdown`).
    pub command_timeout: Duration,
    /// Capacity of the bounded [`crate::EventStream`] channel.
    pub event_channel_capacity: usize,
}

impl BrokerConfig {
    /// Create a configuration with safe defaults for `socket_path`.
    pub fn new(socket_path: impl Into<PathBuf>) -> Self {
        Self {
            socket_path: socket_path.into(),
            socket_permissions: Some(DEFAULT_SOCKET_PERMISSIONS),
            remove_stale_socket: true,
            unlink_on_drop: true,
            handshake_timeout: DEFAULT_HANDSHAKE_TIMEOUT,
            command_timeout: DEFAULT_COMMAND_TIMEOUT,
            event_channel_capacity: DEFAULT_EVENT_CHANNEL_CAPACITY,
        }
    }

    pub fn with_socket_permissions(mut self, mode: Option<u32>) -> Self {
        self.socket_permissions = mode;
        self
    }

    pub fn with_remove_stale_socket(mut self, remove: bool) -> Self {
        self.remove_stale_socket = remove;
        self
    }

    pub fn with_unlink_on_drop(mut self, unlink: bool) -> Self {
        self.unlink_on_drop = unlink;
        self
    }

    pub fn with_handshake_timeout(mut self, timeout: Duration) -> Self {
        self.handshake_timeout = timeout;
        self
    }

    pub fn with_command_timeout(mut self, timeout: Duration) -> Self {
        self.command_timeout = timeout;
        self
    }

    pub fn with_event_channel_capacity(mut self, capacity: usize) -> Self {
        self.event_channel_capacity = capacity.max(1);
        self
    }
}
