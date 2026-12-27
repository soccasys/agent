//! Control-plane Unix socket broker server, worker registry, and command handles.

use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use tokio::io::BufReader;
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::{mpsc, oneshot};
use tokio::task::JoinHandle;
use tokio_util::sync::CancellationToken;

use crate::config::BrokerConfig;
use crate::error::BrokerError;
use crate::events::{
    BrokerEvent, DisconnectReason, PendingQuestion, WorkerConnectionStatus, WorkerSnapshot,
};
use crate::protocol::{
    BrokerCommand, CONTROL_PROTOCOL_VERSION, LineRead, MAX_CONTROL_LINE_BYTES, QuestionAnswer,
    WorkerMessage, WorkerState, read_bounded_line, write_ndjson,
};

const MAX_SEEN_IDS_PER_WORKER: usize = 4096;
const STALE_SOCKET_PROBE_TIMEOUT: Duration = Duration::from_millis(500);

/// Receiver for coarse [`BrokerEvent`]s emitted by [`ControlBroker`].
pub struct EventStream {
    rx: mpsc::Receiver<BrokerEvent>,
}

impl EventStream {
    /// Wait for the next [`BrokerEvent`], returning `None` once the broker has shut down and all
    /// buffered events have been drained.
    pub async fn recv(&mut self) -> Option<BrokerEvent> {
        self.rx.recv().await
    }

    /// Attempt to receive the next [`BrokerEvent`] without blocking.
    pub fn try_recv(&mut self) -> Result<BrokerEvent, mpsc::error::TryRecvError> {
        self.rx.try_recv()
    }
}

/// Owning handle to a running control-plane Unix socket broker server.
///
/// Dropping [`ControlBroker`] cancels the accept loop and all worker connection tasks, and
/// unlinks the Unix socket file when [`BrokerConfig::unlink_on_drop`] is `true`. Prefer calling
/// [`ControlBroker::shutdown`] for graceful, bounded teardown.
pub struct ControlBroker {
    socket_path: PathBuf,
    unlink_on_drop: bool,
    unlinked: bool,
    handle: BrokerHandle,
    shutdown: CancellationToken,
    accept_task: Option<JoinHandle<()>>,
}

impl ControlBroker {
    /// Bind the Unix domain socket described by `config`, start accepting headless `agent`
    /// workers, and return `(ControlBroker, EventStream)`.
    pub async fn bind(config: BrokerConfig) -> Result<(Self, EventStream), BrokerError> {
        let listener = bind_unix_listener(&config).await?;
        Ok(Self::from_listener(listener, config))
    }

    /// Start a broker server using a pre-bound [`UnixListener`].
    pub fn from_listener(listener: UnixListener, config: BrokerConfig) -> (Self, EventStream) {
        let (event_tx, event_rx) = mpsc::channel(config.event_channel_capacity.max(1));
        let shutdown = CancellationToken::new();

        let shared = Arc::new(BrokerShared {
            registry: Mutex::new(Registry::default()),
            next_conn_id: AtomicU64::new(1),
            next_req_id: AtomicU64::new(1),
            command_timeout: config.command_timeout,
            handshake_timeout: config.handshake_timeout,
            shutdown: shutdown.clone(),
        });

        let accept_shared = Arc::clone(&shared);
        let accept_event_tx = event_tx.clone();
        let accept_shutdown = shutdown.clone();
        let accept_task = tokio::spawn(async move {
            run_accept_loop(listener, accept_shared, accept_event_tx, accept_shutdown).await;
        });

        let handle = BrokerHandle { shared };
        let broker = Self {
            socket_path: config.socket_path,
            unlink_on_drop: config.unlink_on_drop,
            unlinked: false,
            handle,
            shutdown,
            accept_task: Some(accept_task),
        };
        (broker, EventStream { rx: event_rx })
    }

    /// Return a cheaply cloneable [`BrokerHandle`] for querying workers and sending commands.
    pub fn handle(&self) -> BrokerHandle {
        self.handle.clone()
    }

    /// Configured filesystem path of the broker's Unix domain socket.
    pub fn socket_path(&self) -> &Path {
        &self.socket_path
    }

    /// Stop accepting new workers, close active worker connections, wait up to `timeout` for
    /// background tasks to finish, and unlink the Unix socket file if configured.
    pub async fn shutdown(mut self, timeout: Duration) {
        self.shutdown.cancel();
        if let Some(mut task) = self.accept_task.take()
            && tokio::time::timeout(timeout, &mut task).await.is_err()
        {
            task.abort();
        }
        self.cleanup_socket();
    }

    fn cleanup_socket(&mut self) {
        if self.unlink_on_drop && !self.unlinked {
            self.unlinked = true;
            if let Ok(meta) = std::fs::symlink_metadata(&self.socket_path)
                && is_unix_socket(&meta)
            {
                let _ = std::fs::remove_file(&self.socket_path);
            }
        }
    }
}

impl Drop for ControlBroker {
    fn drop(&mut self) {
        self.shutdown.cancel();
        if let Some(task) = self.accept_task.take() {
            task.abort();
        }
        self.cleanup_socket();
    }
}

/// Cloneable, thread-safe handle to query registered workers and dispatch control commands.
#[derive(Clone)]
pub struct BrokerHandle {
    shared: Arc<BrokerShared>,
}

impl BrokerHandle {
    /// Snapshot all tracked workers (both connected and disconnected), sorted by `worker_id`.
    pub fn workers(&self) -> Vec<WorkerSnapshot> {
        let reg = self.shared.registry.lock().unwrap();
        let mut out: Vec<WorkerSnapshot> =
            reg.workers.values().map(|e| e.snapshot.clone()).collect();
        out.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        out
    }

    /// Snapshot only currently connected workers, sorted by `worker_id`.
    pub fn connected_workers(&self) -> Vec<WorkerSnapshot> {
        let reg = self.shared.registry.lock().unwrap();
        let mut out: Vec<WorkerSnapshot> = reg
            .workers
            .values()
            .filter(|e| e.active_conn.is_some())
            .map(|e| e.snapshot.clone())
            .collect();
        out.sort_by(|a, b| a.worker_id.cmp(&b.worker_id));
        out
    }

    /// Snapshot a single worker by `worker_id`, if tracked.
    pub fn worker_snapshot(&self, worker_id: &str) -> Option<WorkerSnapshot> {
        let reg = self.shared.registry.lock().unwrap();
        reg.workers.get(worker_id).map(|e| e.snapshot.clone())
    }

    /// Obtain a [`WorkerHandle`] bound to `worker_id` if that worker is present in the registry.
    pub fn worker(&self, worker_id: &str) -> Option<WorkerHandle> {
        let reg = self.shared.registry.lock().unwrap();
        if reg.workers.contains_key(worker_id) {
            Some(WorkerHandle {
                worker_id: worker_id.to_string(),
                shared: Arc::clone(&self.shared),
            })
        } else {
            None
        }
    }

    /// Remove a **disconnected** worker entry from the registry.
    ///
    /// Returns `true` if the worker was found and removed, or `false` if it does not exist or is
    /// currently connected.
    pub fn forget_worker(&self, worker_id: &str) -> bool {
        let mut reg = self.shared.registry.lock().unwrap();
        if reg
            .workers
            .get(worker_id)
            .is_some_and(|e| e.active_conn.is_none())
        {
            reg.workers.remove(worker_id);
            true
        } else {
            false
        }
    }

    /// Submit a prompt to `worker_id` with an auto-generated `prompt_id`, awaiting worker
    /// acceptance (`CommandAck`) or structured rejection (`CommandError`).
    ///
    /// Returns the generated `prompt_id` so callers can correlate subsequent `Question`,
    /// `StatusUpdate`, `TurnError`, and `TurnCancelled` events.
    pub async fn prompt(
        &self,
        worker_id: &str,
        prompt: impl Into<String>,
    ) -> Result<String, BrokerError> {
        let id = self.shared.next_request_id("prompt");
        self.prompt_with_id(worker_id, id.clone(), prompt).await?;
        Ok(id)
    }

    /// Submit a prompt to `worker_id` with a caller-supplied `prompt_id`, awaiting worker
    /// acceptance (`CommandAck`) or structured rejection (`CommandError`).
    pub async fn prompt_with_id(
        &self,
        worker_id: &str,
        prompt_id: impl Into<String>,
        prompt: impl Into<String>,
    ) -> Result<(), BrokerError> {
        let prompt_id = prompt_id.into();
        if prompt_id.trim().is_empty() {
            return Err(BrokerError::InvalidArgument(
                "prompt_id must not be empty".to_string(),
            ));
        }
        let prompt = prompt.into();
        if prompt.trim().is_empty() {
            return Err(BrokerError::InvalidArgument(
                "prompt must not be empty".to_string(),
            ));
        }
        self.shared
            .send_rpc(
                worker_id,
                prompt_id.clone(),
                BrokerCommand::Prompt {
                    id: Some(prompt_id),
                    prompt,
                },
                RpcKind::Standard,
            )
            .await
    }

    /// Answer an active blocking `Question` on `worker_id`, awaiting worker acceptance or
    /// `NoActiveQuestion` rejection.
    pub async fn answer_question(
        &self,
        worker_id: &str,
        question_id: impl Into<String>,
        answers: Vec<QuestionAnswer>,
    ) -> Result<(), BrokerError> {
        let question_id = question_id.into();
        if question_id.trim().is_empty() {
            return Err(BrokerError::InvalidArgument(
                "question_id must not be empty".to_string(),
            ));
        }
        self.shared
            .send_rpc(
                worker_id,
                question_id.clone(),
                BrokerCommand::QuestionAnswer {
                    id: question_id,
                    answers,
                    dismissed: false,
                },
                RpcKind::Standard,
            )
            .await
    }

    /// Dismiss an active blocking `Question` on `worker_id`, awaiting worker acceptance or
    /// `NoActiveQuestion` rejection.
    pub async fn dismiss_question(
        &self,
        worker_id: &str,
        question_id: impl Into<String>,
    ) -> Result<(), BrokerError> {
        let question_id = question_id.into();
        if question_id.trim().is_empty() {
            return Err(BrokerError::InvalidArgument(
                "question_id must not be empty".to_string(),
            ));
        }
        self.shared
            .send_rpc(
                worker_id,
                question_id.clone(),
                BrokerCommand::QuestionAnswer {
                    id: question_id,
                    answers: Vec::new(),
                    dismissed: true,
                },
                RpcKind::Standard,
            )
            .await
    }

    /// Cancel any active turn, tool execution, or blocking question on `worker_id`.
    pub async fn cancel(&self, worker_id: &str) -> Result<(), BrokerError> {
        let req_id = self.shared.next_request_id("cancel");
        self.shared
            .send_rpc(
                worker_id,
                req_id.clone(),
                BrokerCommand::Cancel { id: Some(req_id) },
                RpcKind::Standard,
            )
            .await
    }

    /// Acknowledge a turn-ending `StatusUpdate`, `TurnError`, or `TurnCancelled` outcome so the
    /// worker stops replaying it across reconnects.
    ///
    /// Resolves once the `Ack` frame has been written and flushed to the worker's Unix socket.
    pub async fn ack(
        &self,
        worker_id: &str,
        outcome_id: impl Into<String>,
    ) -> Result<(), BrokerError> {
        let outcome_id = outcome_id.into();
        if outcome_id.trim().is_empty() {
            return Err(BrokerError::InvalidArgument(
                "outcome_id must not be empty".to_string(),
            ));
        }
        self.shared
            .send_write_only(worker_id, BrokerCommand::Ack { id: outcome_id })
            .await
    }

    /// Request a clean shutdown of `worker_id` (aborts any active turn, flushes its session log,
    /// and exits `0`).
    pub async fn shutdown_worker(&self, worker_id: &str) -> Result<(), BrokerError> {
        let req_id = self.shared.next_request_id("shutdown");
        self.shared
            .send_rpc(
                worker_id,
                req_id.clone(),
                BrokerCommand::Shutdown { id: Some(req_id) },
                RpcKind::Shutdown,
            )
            .await
    }

    /// Concurrently send `Shutdown` to every currently connected worker and return per-worker
    /// results.
    pub async fn shutdown_all_workers(&self) -> Vec<(String, Result<(), BrokerError>)> {
        let ids: Vec<String> = self
            .connected_workers()
            .into_iter()
            .map(|w| w.worker_id)
            .collect();
        let mut tasks = Vec::with_capacity(ids.len());
        for id in ids {
            let handle = self.clone();
            tasks.push(tokio::spawn(async move {
                let res = handle.shutdown_worker(&id).await;
                (id, res)
            }));
        }
        let mut results = Vec::with_capacity(tasks.len());
        for task in tasks {
            if let Ok(item) = task.await {
                results.push(item);
            }
        }
        results
    }
}

/// Cloneable handle scoped to a specific `worker_id`.
#[derive(Clone)]
pub struct WorkerHandle {
    worker_id: String,
    shared: Arc<BrokerShared>,
}

impl WorkerHandle {
    pub fn worker_id(&self) -> &str {
        &self.worker_id
    }

    pub fn snapshot(&self) -> Option<WorkerSnapshot> {
        let reg = self.shared.registry.lock().unwrap();
        reg.workers.get(&self.worker_id).map(|e| e.snapshot.clone())
    }

    pub fn is_connected(&self) -> bool {
        let reg = self.shared.registry.lock().unwrap();
        reg.workers
            .get(&self.worker_id)
            .is_some_and(|e| e.active_conn.is_some())
    }

    pub async fn prompt(&self, prompt: impl Into<String>) -> Result<String, BrokerError> {
        self.as_broker_handle().prompt(&self.worker_id, prompt).await
    }

    pub async fn prompt_with_id(
        &self,
        prompt_id: impl Into<String>,
        prompt: impl Into<String>,
    ) -> Result<(), BrokerError> {
        self.as_broker_handle()
            .prompt_with_id(&self.worker_id, prompt_id, prompt)
            .await
    }

    pub async fn answer_question(
        &self,
        question_id: impl Into<String>,
        answers: Vec<QuestionAnswer>,
    ) -> Result<(), BrokerError> {
        self.as_broker_handle()
            .answer_question(&self.worker_id, question_id, answers)
            .await
    }

    pub async fn dismiss_question(
        &self,
        question_id: impl Into<String>,
    ) -> Result<(), BrokerError> {
        self.as_broker_handle()
            .dismiss_question(&self.worker_id, question_id)
            .await
    }

    pub async fn cancel(&self) -> Result<(), BrokerError> {
        self.as_broker_handle().cancel(&self.worker_id).await
    }

    pub async fn ack(&self, outcome_id: impl Into<String>) -> Result<(), BrokerError> {
        self.as_broker_handle()
            .ack(&self.worker_id, outcome_id)
            .await
    }

    pub async fn shutdown(&self) -> Result<(), BrokerError> {
        self.as_broker_handle().shutdown_worker(&self.worker_id).await
    }

    fn as_broker_handle(&self) -> BrokerHandle {
        BrokerHandle {
            shared: Arc::clone(&self.shared),
        }
    }
}

struct BrokerShared {
    registry: Mutex<Registry>,
    next_conn_id: AtomicU64,
    next_req_id: AtomicU64,
    command_timeout: Duration,
    handshake_timeout: Duration,
    shutdown: CancellationToken,
}

impl BrokerShared {
    fn next_conn_id(&self) -> u64 {
        self.next_conn_id.fetch_add(1, Ordering::Relaxed)
    }

    fn next_request_id(&self, prefix: &str) -> String {
        let n = self.next_req_id.fetch_add(1, Ordering::Relaxed);
        format!("{prefix}-{n}")
    }

    fn lookup_sender(
        &self,
        worker_id: &str,
    ) -> Result<mpsc::UnboundedSender<OutboundCommand>, BrokerError> {
        if self.shutdown.is_cancelled() {
            return Err(BrokerError::Closed);
        }
        let reg = self.registry.lock().unwrap();
        let Some(entry) = reg.workers.get(worker_id) else {
            return Err(BrokerError::WorkerNotFound(worker_id.to_string()));
        };
        let Some(conn) = &entry.active_conn else {
            return Err(BrokerError::WorkerDisconnected(worker_id.to_string()));
        };
        Ok(conn.cmd_tx.clone())
    }

    async fn send_rpc(
        &self,
        worker_id: &str,
        request_id: String,
        command: BrokerCommand,
        kind: RpcKind,
    ) -> Result<(), BrokerError> {
        let cmd_tx = self.lookup_sender(worker_id)?;
        let (reply_tx, reply_rx) = oneshot::channel();
        cmd_tx
            .send(OutboundCommand {
                command,
                completion: OutboundCompletion::Rpc {
                    request_id: request_id.clone(),
                    kind,
                    reply_tx,
                },
            })
            .map_err(|_| BrokerError::WorkerDisconnected(worker_id.to_string()))?;

        match tokio::time::timeout(self.command_timeout, reply_rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => {
                if kind == RpcKind::Shutdown {
                    Ok(())
                } else if self.shutdown.is_cancelled() {
                    Err(BrokerError::Closed)
                } else {
                    Err(BrokerError::WorkerDisconnected(worker_id.to_string()))
                }
            }
            Err(_) => Err(BrokerError::CommandTimeout {
                worker_id: worker_id.to_string(),
                request_id,
            }),
        }
    }

    async fn send_write_only(
        &self,
        worker_id: &str,
        command: BrokerCommand,
    ) -> Result<(), BrokerError> {
        let cmd_tx = self.lookup_sender(worker_id)?;
        let (reply_tx, reply_rx) = oneshot::channel();
        cmd_tx
            .send(OutboundCommand {
                command,
                completion: OutboundCompletion::WriteFlushed(reply_tx),
            })
            .map_err(|_| BrokerError::WorkerDisconnected(worker_id.to_string()))?;

        match tokio::time::timeout(self.command_timeout, reply_rx).await {
            Ok(Ok(res)) => res,
            Ok(Err(_)) => {
                if self.shutdown.is_cancelled() {
                    Err(BrokerError::Closed)
                } else {
                    Err(BrokerError::WorkerDisconnected(worker_id.to_string()))
                }
            }
            Err(_) => Err(BrokerError::CommandTimeout {
                worker_id: worker_id.to_string(),
                request_id: "ack".to_string(),
            }),
        }
    }
}

#[derive(Default)]
struct Registry {
    workers: HashMap<String, WorkerEntry>,
}

struct WorkerEntry {
    snapshot: WorkerSnapshot,
    active_conn: Option<ActiveConnection>,
    seen_ids: SeenIdSet,
}

struct ActiveConnection {
    conn_id: u64,
    cmd_tx: mpsc::UnboundedSender<OutboundCommand>,
    cancel: CancellationToken,
}

#[derive(Debug, Default)]
struct SeenIdSet {
    set: HashSet<String>,
    order: VecDeque<String>,
}

impl SeenIdSet {
    fn mark_and_check_replayed(&mut self, id: &str) -> bool {
        if self.set.contains(id) {
            return true;
        }
        if self.order.len() >= MAX_SEEN_IDS_PER_WORKER
            && let Some(oldest) = self.order.pop_front()
        {
            self.set.remove(&oldest);
        }
        self.set.insert(id.to_string());
        self.order.push_back(id.to_string());
        false
    }

    fn clear(&mut self) {
        self.set.clear();
        self.order.clear();
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RpcKind {
    Standard,
    Shutdown,
}

struct PendingRpc {
    kind: RpcKind,
    reply_tx: oneshot::Sender<Result<(), BrokerError>>,
}

enum OutboundCompletion {
    Rpc {
        request_id: String,
        kind: RpcKind,
        reply_tx: oneshot::Sender<Result<(), BrokerError>>,
    },
    WriteFlushed(oneshot::Sender<Result<(), BrokerError>>),
}

struct OutboundCommand {
    command: BrokerCommand,
    completion: OutboundCompletion,
}

async fn bind_unix_listener(config: &BrokerConfig) -> Result<UnixListener, BrokerError> {
    let path = &config.socket_path;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)?;
    }

    if config.remove_stale_socket
        && let Ok(meta) = std::fs::symlink_metadata(path)
        && is_unix_socket(&meta)
    {
        match tokio::time::timeout(STALE_SOCKET_PROBE_TIMEOUT, UnixStream::connect(path)).await {
            Ok(Ok(stream)) => {
                drop(stream);
                return Err(BrokerError::SocketInUse(path.clone()));
            }
            Ok(Err(err)) if err.kind() == std::io::ErrorKind::ConnectionRefused => {
                let _ = std::fs::remove_file(path);
            }
            Ok(Err(err)) if err.kind() == std::io::ErrorKind::NotFound => {}
            Err(_) => {
                return Err(BrokerError::SocketInUse(path.clone()));
            }
            Ok(Err(_)) => {}
        }
    }

    let listener = UnixListener::bind(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::AddrInUse {
            BrokerError::SocketInUse(path.clone())
        } else {
            BrokerError::Io(err)
        }
    })?;

    #[cfg(unix)]
    if let Some(mode) = config.socket_permissions {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(mode))?;
    }

    Ok(listener)
}

#[cfg(unix)]
fn is_unix_socket(meta: &std::fs::Metadata) -> bool {
    use std::os::unix::fs::FileTypeExt;
    meta.file_type().is_socket()
}

#[cfg(not(unix))]
fn is_unix_socket(_meta: &std::fs::Metadata) -> bool {
    false
}

async fn run_accept_loop(
    listener: UnixListener,
    shared: Arc<BrokerShared>,
    event_tx: mpsc::Sender<BrokerEvent>,
    shutdown: CancellationToken,
) {
    let mut conn_tasks: Vec<JoinHandle<()>> = Vec::new();
    loop {
        tokio::select! {
            biased;
            _ = shutdown.cancelled() => break,
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, _addr)) => {
                        conn_tasks.retain(|h| !h.is_finished());
                        let task_shared = Arc::clone(&shared);
                        let task_events = event_tx.clone();
                        conn_tasks.push(tokio::spawn(async move {
                            handle_connection(stream, task_shared, task_events).await;
                        }));
                    }
                    Err(err) => {
                        let _ = emit_event(
                            &event_tx,
                            &shutdown,
                            BrokerEvent::ProtocolWarning {
                                worker_id: None,
                                message: format!("unix listener accept error: {err}"),
                            },
                        )
                        .await;
                        tokio::time::sleep(Duration::from_millis(50)).await;
                    }
                }
            }
        }
    }

    for mut task in conn_tasks {
        let _ = tokio::time::timeout(Duration::from_millis(300), &mut task).await;
        if !task.is_finished() {
            task.abort();
        }
    }
}

struct HelloFields {
    protocol_version: u32,
    worker_id: String,
    pid: u32,
    workspace: PathBuf,
    model: String,
    session_id: Option<String>,
    state: WorkerState,
    seq: u64,
}

enum RegistrationOutcome {
    Accepted {
        snapshot: Box<WorkerSnapshot>,
        reconnected: bool,
    },
    PidCollision {
        existing_pid: u32,
    },
}

async fn handle_connection(
    stream: UnixStream,
    shared: Arc<BrokerShared>,
    event_tx: mpsc::Sender<BrokerEvent>,
) {
    let (read_half, mut write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut line_buf = Vec::new();

    // 1. Handshake: expect `WorkerMessage::Hello` within `handshake_timeout`.
    let hello = match read_hello(&mut reader, &mut line_buf, &shared, &event_tx).await {
        Some(h) => h,
        None => return,
    };

    if hello.protocol_version != CONTROL_PROTOCOL_VERSION {
        let _ = emit_event(
            &event_tx,
            &shared.shutdown,
            BrokerEvent::ProtocolWarning {
                worker_id: Some(hello.worker_id),
                message: format!(
                    "unsupported protocol_version {} (expected {})",
                    hello.protocol_version, CONTROL_PROTOCOL_VERSION
                ),
            },
        )
        .await;
        return;
    }

    if hello.worker_id.trim().is_empty() {
        let _ = emit_event(
            &event_tx,
            &shared.shutdown,
            BrokerEvent::ProtocolWarning {
                worker_id: None,
                message: "rejected worker hello with empty worker_id".to_string(),
            },
        )
        .await;
        return;
    }

    let conn_id = shared.next_conn_id();
    let conn_cancel = shared.shutdown.child_token();
    let (cmd_tx, mut cmd_rx) = mpsc::unbounded_channel::<OutboundCommand>();
    let worker_id = hello.worker_id.clone();

    let reg_outcome = register_worker(
        &shared,
        hello,
        conn_id,
        cmd_tx,
        conn_cancel.clone(),
    );

    let (snapshot, reconnected) = match reg_outcome {
        RegistrationOutcome::Accepted {
            snapshot,
            reconnected,
        } => (*snapshot, reconnected),
        RegistrationOutcome::PidCollision { existing_pid } => {
            let _ = emit_event(
                &event_tx,
                &shared.shutdown,
                BrokerEvent::ProtocolWarning {
                    worker_id: Some(worker_id.clone()),
                    message: format!(
                        "rejected duplicate connection for worker_id '{worker_id}': already connected by pid {existing_pid}"
                    ),
                },
            )
            .await;
            return;
        }
    };

    if !emit_event(
        &event_tx,
        &conn_cancel,
        BrokerEvent::WorkerConnected {
            worker: snapshot,
            reconnected,
        },
    )
    .await
    {
        unregister_if_active(&shared, &worker_id, conn_id);
        return;
    }

    // 2. Active bidirectional NDJSON session.
    let mut pending_rpcs: HashMap<String, PendingRpc> = HashMap::new();
    enum LoopExit {
        Eof,
        IoError(String),
        Cancelled,
    }

    let exit = loop {
        tokio::select! {
            biased;
            _ = conn_cancel.cancelled() => {
                break LoopExit::Cancelled;
            }
            cmd = cmd_rx.recv() => {
                let Some(outbound) = cmd else {
                    break LoopExit::Cancelled;
                };
                match outbound.completion {
                    OutboundCompletion::Rpc { request_id, kind, reply_tx } => {
                        if pending_rpcs.contains_key(&request_id) {
                            let _ = reply_tx.send(Err(BrokerError::InvalidArgument(format!(
                                "duplicate in-flight request id '{request_id}'"
                            ))));
                            continue;
                        }
                        if let Err(err) = write_ndjson(&mut write_half, &outbound.command).await {
                            let _ = reply_tx.send(Err(BrokerError::WorkerDisconnected(worker_id.clone())));
                            break LoopExit::IoError(err.to_string());
                        }
                        pending_rpcs.insert(request_id, PendingRpc { kind, reply_tx });
                    }
                    OutboundCompletion::WriteFlushed(reply_tx) => {
                        match write_ndjson(&mut write_half, &outbound.command).await {
                            Ok(()) => {
                                let _ = reply_tx.send(Ok(()));
                            }
                            Err(err) => {
                                let _ = reply_tx.send(Err(BrokerError::WorkerDisconnected(worker_id.clone())));
                                break LoopExit::IoError(err.to_string());
                            }
                        }
                    }
                }
            }
            read_res = read_bounded_line(&mut reader, &mut line_buf, MAX_CONTROL_LINE_BYTES) => {
                match read_res {
                    Ok(LineRead::Eof) => break LoopExit::Eof,
                    Ok(LineRead::TooLong) => {
                        let _ = emit_event(
                            &event_tx,
                            &conn_cancel,
                            BrokerEvent::ProtocolWarning {
                                worker_id: Some(worker_id.clone()),
                                message: format!(
                                    "worker frame exceeded maximum size of {MAX_CONTROL_LINE_BYTES} bytes"
                                ),
                            },
                        )
                        .await;
                    }
                    Ok(LineRead::Line(text)) => {
                        let trimmed = text.trim();
                        if trimmed.is_empty() {
                            continue;
                        }
                        match serde_json::from_str::<WorkerMessage>(trimmed) {
                            Ok(msg) => {
                                if let Some(ev) = process_worker_message(
                                    &shared,
                                    &worker_id,
                                    msg,
                                    &mut pending_rpcs,
                                ) {
                                    let _ = emit_event(&event_tx, &conn_cancel, ev).await;
                                }
                            }
                            Err(err) => {
                                let _ = emit_event(
                                    &event_tx,
                                    &conn_cancel,
                                    BrokerEvent::ProtocolWarning {
                                        worker_id: Some(worker_id.clone()),
                                        message: format!("invalid worker message JSON: {err}"),
                                    },
                                )
                                .await;
                            }
                        }
                    }
                    Err(err) => break LoopExit::IoError(err.to_string()),
                }
            }
        }
    };

    // 3. Resolve any still-pending RPCs cleanly.
    let broker_shutting_down = shared.shutdown.is_cancelled();
    for (_, pending) in pending_rpcs.drain() {
        let res = match (&exit, pending.kind) {
            (LoopExit::Eof, RpcKind::Shutdown) => Ok(()),
            (LoopExit::Cancelled, _) if broker_shutting_down => Err(BrokerError::Closed),
            _ => Err(BrokerError::WorkerDisconnected(worker_id.clone())),
        };
        let _ = pending.reply_tx.send(res);
    }

    // 4. Mark disconnected ONLY if this connection is still the active connection for `worker_id`.
    if let Some(last_state) = unregister_if_active(&shared, &worker_id, conn_id) {
        let reason = match exit {
            LoopExit::Eof => DisconnectReason::Eof,
            LoopExit::IoError(msg) => DisconnectReason::IoError(msg),
            LoopExit::Cancelled => DisconnectReason::BrokerShutdown,
        };
        // Best-effort emit (even on shutdown, try_send lets consumers observing close see it if room exists).
        let _ = event_tx.try_send(BrokerEvent::WorkerDisconnected {
            worker_id,
            last_state,
            reason,
        });
    }
}

async fn read_hello<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    line_buf: &mut Vec<u8>,
    shared: &BrokerShared,
    event_tx: &mpsc::Sender<BrokerEvent>,
) -> Option<HelloFields> {
    let deadline = tokio::time::Instant::now() + shared.handshake_timeout;
    loop {
        let read_fut = read_bounded_line(reader, line_buf, MAX_CONTROL_LINE_BYTES);
        let res = tokio::select! {
            biased;
            _ = shared.shutdown.cancelled() => return None,
            r = tokio::time::timeout_at(deadline, read_fut) => r,
        };
        match res {
            Err(_) => {
                let _ = emit_event(
                    event_tx,
                    &shared.shutdown,
                    BrokerEvent::ProtocolWarning {
                        worker_id: None,
                        message: format!(
                            "worker connection timed out after {:?} waiting for hello handshake",
                            shared.handshake_timeout
                        ),
                    },
                )
                .await;
                return None;
            }
            Ok(Err(err)) => {
                let _ = emit_event(
                    event_tx,
                    &shared.shutdown,
                    BrokerEvent::ProtocolWarning {
                        worker_id: None,
                        message: format!("worker handshake I/O error: {err}"),
                    },
                )
                .await;
                return None;
            }
            Ok(Ok(LineRead::Eof)) => return None,
            Ok(Ok(LineRead::TooLong)) => {
                let _ = emit_event(
                    event_tx,
                    &shared.shutdown,
                    BrokerEvent::ProtocolWarning {
                        worker_id: None,
                        message: format!(
                            "worker handshake frame exceeded maximum size of {MAX_CONTROL_LINE_BYTES} bytes"
                        ),
                    },
                )
                .await;
                return None;
            }
            Ok(Ok(LineRead::Line(text))) => {
                let trimmed = text.trim();
                if trimmed.is_empty() {
                    continue;
                }
                match serde_json::from_str::<WorkerMessage>(trimmed) {
                    Ok(WorkerMessage::Hello {
                        protocol_version,
                        worker_id,
                        pid,
                        workspace,
                        model,
                        session_id,
                        state,
                        seq,
                    }) => {
                        return Some(HelloFields {
                            protocol_version,
                            worker_id,
                            pid,
                            workspace,
                            model,
                            session_id,
                            state,
                            seq,
                        });
                    }
                    Ok(other) => {
                        let _ = emit_event(
                            event_tx,
                            &shared.shutdown,
                            BrokerEvent::ProtocolWarning {
                                worker_id: None,
                                message: format!(
                                    "expected hello as first frame from worker, got {other:?}"
                                ),
                            },
                        )
                        .await;
                        return None;
                    }
                    Err(err) => {
                        let _ = emit_event(
                            event_tx,
                            &shared.shutdown,
                            BrokerEvent::ProtocolWarning {
                                worker_id: None,
                                message: format!("invalid worker handshake JSON: {err}"),
                            },
                        )
                        .await;
                        return None;
                    }
                }
            }
        }
    }
}

fn register_worker(
    shared: &BrokerShared,
    hello: HelloFields,
    conn_id: u64,
    cmd_tx: mpsc::UnboundedSender<OutboundCommand>,
    conn_cancel: CancellationToken,
) -> RegistrationOutcome {
    let now = SystemTime::now();
    let mut reg = shared.registry.lock().unwrap();
    if let Some(entry) = reg.workers.get_mut(&hello.worker_id) {
        if let Some(old_conn) = &entry.active_conn {
            if entry.snapshot.pid != hello.pid {
                return RegistrationOutcome::PidCollision {
                    existing_pid: entry.snapshot.pid,
                };
            }
            // Same PID reconnecting while old socket is still open: replace cleanly.
            old_conn.cancel.cancel();
        } else if entry.snapshot.pid != hello.pid {
            // Worker restarted as a new OS process after disconnecting: reset replay tracking.
            entry.seen_ids.clear();
            entry.snapshot.pending_question = None;
        }

        entry.snapshot.pid = hello.pid;
        entry.snapshot.workspace = hello.workspace;
        entry.snapshot.model = hello.model;
        entry.snapshot.session_id = hello.session_id;
        entry.snapshot.state = hello.state;
        entry.snapshot.connection = WorkerConnectionStatus::Connected;
        entry.snapshot.last_seq = entry.snapshot.last_seq.max(hello.seq);
        if hello.state != WorkerState::Blocked {
            entry.snapshot.pending_question = None;
        }
        entry.snapshot.connected_at = now;
        entry.snapshot.disconnected_at = None;
        entry.active_conn = Some(ActiveConnection {
            conn_id,
            cmd_tx,
            cancel: conn_cancel,
        });

        RegistrationOutcome::Accepted {
            snapshot: Box::new(entry.snapshot.clone()),
            reconnected: true,
        }
    } else {
        let snapshot = WorkerSnapshot {
            worker_id: hello.worker_id.clone(),
            pid: hello.pid,
            workspace: hello.workspace,
            model: hello.model,
            session_id: hello.session_id,
            state: hello.state,
            connection: WorkerConnectionStatus::Connected,
            last_seq: hello.seq,
            pending_question: None,
            connected_at: now,
            disconnected_at: None,
        };
        reg.workers.insert(
            hello.worker_id,
            WorkerEntry {
                snapshot: snapshot.clone(),
                active_conn: Some(ActiveConnection {
                    conn_id,
                    cmd_tx,
                    cancel: conn_cancel,
                }),
                seen_ids: SeenIdSet::default(),
            },
        );
        RegistrationOutcome::Accepted {
            snapshot: Box::new(snapshot),
            reconnected: false,
        }
    }
}

fn unregister_if_active(
    shared: &BrokerShared,
    worker_id: &str,
    conn_id: u64,
) -> Option<WorkerState> {
    let mut reg = shared.registry.lock().unwrap();
    let entry = reg.workers.get_mut(worker_id)?;
    if entry.active_conn.as_ref().is_some_and(|c| c.conn_id == conn_id) {
        entry.active_conn = None;
        entry.snapshot.connection = WorkerConnectionStatus::Disconnected;
        entry.snapshot.disconnected_at = Some(SystemTime::now());
        Some(entry.snapshot.state)
    } else {
        None
    }
}

fn process_worker_message(
    shared: &BrokerShared,
    worker_id: &str,
    msg: WorkerMessage,
    pending_rpcs: &mut HashMap<String, PendingRpc>,
) -> Option<BrokerEvent> {
    match msg {
        WorkerMessage::CommandAck { request_id } => {
            if let Some(pending) = pending_rpcs.remove(&request_id) {
                let _ = pending.reply_tx.send(Ok(()));
            }
            None
        }
        WorkerMessage::CommandError {
            request_id,
            code,
            message,
        } => {
            if let Some(ref rid) = request_id
                && let Some(pending) = pending_rpcs.remove(rid)
            {
                let _ = pending.reply_tx.send(Err(BrokerError::CommandRejected {
                    worker_id: worker_id.to_string(),
                    code,
                    message,
                }));
                return None;
            }
            Some(BrokerEvent::CommandError {
                worker_id: worker_id.to_string(),
                request_id,
                code,
                message,
            })
        }
        WorkerMessage::State {
            seq,
            state,
            session_id,
        } => {
            let mut reg = shared.registry.lock().unwrap();
            if let Some(entry) = reg.workers.get_mut(worker_id) {
                entry.snapshot.last_seq = entry.snapshot.last_seq.max(seq);
                entry.snapshot.state = state;
                if session_id.is_some() {
                    entry.snapshot.session_id = session_id.clone();
                }
                if state != WorkerState::Blocked {
                    entry.snapshot.pending_question = None;
                }
            }
            Some(BrokerEvent::WorkerStateChanged {
                worker_id: worker_id.to_string(),
                state,
                session_id,
                seq,
            })
        }
        WorkerMessage::Question {
            seq,
            id,
            prompt_id,
            questions,
        } => {
            let replayed = {
                let mut reg = shared.registry.lock().unwrap();
                if let Some(entry) = reg.workers.get_mut(worker_id) {
                    entry.snapshot.last_seq = entry.snapshot.last_seq.max(seq);
                    entry.snapshot.state = WorkerState::Blocked;
                    entry.snapshot.pending_question = Some(PendingQuestion {
                        id: id.clone(),
                        prompt_id: prompt_id.clone(),
                        questions: questions.clone(),
                    });
                    entry.seen_ids.mark_and_check_replayed(&id)
                } else {
                    false
                }
            };
            Some(BrokerEvent::Question {
                worker_id: worker_id.to_string(),
                id,
                prompt_id,
                questions,
                seq,
                replayed,
            })
        }
        WorkerMessage::StatusUpdate {
            seq,
            id,
            prompt_id,
            status,
            message,
            session_id,
        } => {
            let replayed = {
                let mut reg = shared.registry.lock().unwrap();
                if let Some(entry) = reg.workers.get_mut(worker_id) {
                    entry.snapshot.last_seq = entry.snapshot.last_seq.max(seq);
                    if session_id.is_some() {
                        entry.snapshot.session_id = session_id.clone();
                    }
                    entry.snapshot.pending_question = None;
                    entry.seen_ids.mark_and_check_replayed(&id)
                } else {
                    false
                }
            };
            Some(BrokerEvent::StatusUpdate {
                worker_id: worker_id.to_string(),
                id,
                prompt_id,
                status,
                message,
                session_id,
                seq,
                replayed,
            })
        }
        WorkerMessage::TurnError {
            seq,
            id,
            prompt_id,
            error,
            session_id,
        } => {
            let replayed = {
                let mut reg = shared.registry.lock().unwrap();
                if let Some(entry) = reg.workers.get_mut(worker_id) {
                    entry.snapshot.last_seq = entry.snapshot.last_seq.max(seq);
                    if session_id.is_some() {
                        entry.snapshot.session_id = session_id.clone();
                    }
                    entry.snapshot.pending_question = None;
                    entry.seen_ids.mark_and_check_replayed(&id)
                } else {
                    false
                }
            };
            Some(BrokerEvent::TurnError {
                worker_id: worker_id.to_string(),
                id,
                prompt_id,
                error,
                session_id,
                seq,
                replayed,
            })
        }
        WorkerMessage::TurnCancelled {
            seq,
            id,
            prompt_id,
            session_id,
        } => {
            let replayed = {
                let mut reg = shared.registry.lock().unwrap();
                if let Some(entry) = reg.workers.get_mut(worker_id) {
                    entry.snapshot.last_seq = entry.snapshot.last_seq.max(seq);
                    if session_id.is_some() {
                        entry.snapshot.session_id = session_id.clone();
                    }
                    entry.snapshot.pending_question = None;
                    entry.seen_ids.mark_and_check_replayed(&id)
                } else {
                    false
                }
            };
            Some(BrokerEvent::TurnCancelled {
                worker_id: worker_id.to_string(),
                id,
                prompt_id,
                session_id,
                seq,
                replayed,
            })
        }
        WorkerMessage::Hello { .. } => Some(BrokerEvent::ProtocolWarning {
            worker_id: Some(worker_id.to_string()),
            message: "received unexpected duplicate hello on established connection".to_string(),
        }),
    }
}

async fn emit_event(
    event_tx: &mpsc::Sender<BrokerEvent>,
    cancel: &CancellationToken,
    event: BrokerEvent,
) -> bool {
    tokio::select! {
        biased;
        _ = cancel.cancelled() => false,
        res = event_tx.send(event) => res.is_ok(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::protocol::{CommandErrorCode, QuestionItem, StatusKind};
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt};

    async fn connect_raw(path: &Path) -> (BufReader<tokio::net::unix::OwnedReadHalf>, tokio::net::unix::OwnedWriteHalf) {
        let stream = UnixStream::connect(path).await.unwrap();
        let (r, w) = stream.into_split();
        (BufReader::new(r), w)
    }

    async fn send_worker_msg(
        w: &mut tokio::net::unix::OwnedWriteHalf,
        msg: &WorkerMessage,
    ) {
        write_ndjson(w, msg).await.unwrap();
    }

    async fn read_broker_cmd(
        r: &mut BufReader<tokio::net::unix::OwnedReadHalf>,
    ) -> BrokerCommand {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(2), r.read_line(&mut line))
            .await
            .expect("timed out reading broker command")
            .unwrap();
        assert!(n > 0, "unexpected EOF reading broker command");
        serde_json::from_str(line.trim()).unwrap()
    }

    async fn next_event(events: &mut EventStream) -> BrokerEvent {
        tokio::time::timeout(Duration::from_secs(2), events.recv())
            .await
            .expect("timed out waiting for broker event")
            .expect("event stream closed unexpectedly")
    }

    fn hello_msg(worker_id: &str, pid: u32, state: WorkerState, seq: u64) -> WorkerMessage {
        WorkerMessage::Hello {
            protocol_version: CONTROL_PROTOCOL_VERSION,
            worker_id: worker_id.into(),
            pid,
            workspace: PathBuf::from("/tmp/repo"),
            model: "qwen3-coder".into(),
            session_id: None,
            state,
            seq,
        }
    }

    #[tokio::test]
    async fn bind_cleans_stale_socket_and_rejects_live_socket() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("broker.sock");

        // Create a stale socket file by binding and dropping a listener without unlinking.
        {
            let _stale = UnixListener::bind(&sock).unwrap();
        }
        assert!(sock.exists());

        // Broker should probe, detect ECONNREFUSED, unlink stale socket, and bind cleanly.
        let (broker, _events) = ControlBroker::bind(BrokerConfig::new(&sock)).await.unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&sock).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        // A second broker trying to bind the same live socket must fail with SocketInUse.
        let second = ControlBroker::bind(BrokerConfig::new(&sock)).await;
        assert!(matches!(second, Err(BrokerError::SocketInUse(_))));

        broker.shutdown(Duration::from_millis(500)).await;
        assert!(!sock.exists(), "socket should be unlinked on shutdown");
    }

    #[tokio::test]
    async fn full_lifecycle_prompt_question_status_ack_and_shutdown() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("broker.sock");
        let (broker, mut events) = ControlBroker::bind(BrokerConfig::new(&sock)).await.unwrap();
        let handle = broker.handle();

        let (mut r, mut w) = connect_raw(&sock).await;
        send_worker_msg(&mut w, &hello_msg("w-1", 1001, WorkerState::Idle, 1)).await;

        let ev = next_event(&mut events).await;
        assert!(matches!(
            ev,
            BrokerEvent::WorkerConnected {
                ref worker,
                reconnected: false
            } if worker.worker_id == "w-1" && worker.pid == 1001 && worker.is_connected()
        ));

        let worker = handle.worker("w-1").unwrap();
        assert_eq!(handle.connected_workers().len(), 1);

        // Prompt RPC: broker sends Prompt, worker replies CommandAck + State(Working).
        let prompt_task = {
            let w_handle = worker.clone();
            tokio::spawn(async move { w_handle.prompt("Fix tests").await })
        };
        let cmd = read_broker_cmd(&mut r).await;
        let prompt_id = match cmd {
            BrokerCommand::Prompt { id: Some(id), prompt } => {
                assert_eq!(prompt, "Fix tests");
                id
            }
            other => panic!("expected Prompt, got {other:?}"),
        };
        send_worker_msg(
            &mut w,
            &WorkerMessage::CommandAck {
                request_id: prompt_id.clone(),
            },
        )
        .await;
        let returned_id = prompt_task.await.unwrap().unwrap();
        assert_eq!(returned_id, prompt_id);

        // Worker emits Question with prompt_id correlation.
        send_worker_msg(
            &mut w,
            &WorkerMessage::Question {
                seq: 2,
                id: "q-1".into(),
                prompt_id: Some(prompt_id.clone()),
                questions: vec![QuestionItem {
                    header: "Target".into(),
                    context: None,
                    question: "Which crate?".into(),
                    options: vec![],
                    placeholder: None,
                    multiple: false,
                }],
            },
        )
        .await;
        let q_ev = next_event(&mut events).await;
        assert!(matches!(
            q_ev,
            BrokerEvent::Question {
                ref worker_id,
                ref id,
                prompt_id: Some(ref pid),
                replayed: false,
                ..
            } if worker_id == "w-1" && id == "q-1" && pid == &prompt_id
        ));
        assert!(worker.snapshot().unwrap().pending_question.is_some());

        // Answer question -> worker ACKs.
        let answer_task = {
            let w_handle = worker.clone();
            tokio::spawn(async move {
                w_handle
                    .answer_question(
                        "q-1",
                        vec![QuestionAnswer {
                            header: "Target".into(),
                            context: None,
                            question: "Which crate?".into(),
                            selected: vec!["core".into()],
                        }],
                    )
                    .await
            })
        };
        let ans_cmd = read_broker_cmd(&mut r).await;
        assert!(matches!(
            ans_cmd,
            BrokerCommand::QuestionAnswer {
                ref id,
                dismissed: false,
                ..
            } if id == "q-1"
        ));
        send_worker_msg(
            &mut w,
            &WorkerMessage::CommandAck {
                request_id: "q-1".into(),
            },
        )
        .await;
        answer_task.await.unwrap().unwrap();

        // Worker emits StatusUpdate -> broker explicitly ACKs.
        send_worker_msg(
            &mut w,
            &WorkerMessage::StatusUpdate {
                seq: 3,
                id: "su-1".into(),
                prompt_id: Some(prompt_id.clone()),
                status: StatusKind::Completed,
                message: "All green".into(),
                session_id: Some("sess-1".into()),
            },
        )
        .await;
        let su_ev = next_event(&mut events).await;
        assert!(matches!(
            su_ev,
            BrokerEvent::StatusUpdate {
                ref id,
                prompt_id: Some(ref pid),
                status: StatusKind::Completed,
                replayed: false,
                ..
            } if id == "su-1" && pid == &prompt_id
        ));

        worker.ack("su-1").await.unwrap();
        let ack_cmd = read_broker_cmd(&mut r).await;
        assert_eq!(ack_cmd, BrokerCommand::Ack { id: "su-1".into() });

        // Shutdown worker.
        let shut_task = {
            let w_handle = worker.clone();
            tokio::spawn(async move { w_handle.shutdown().await })
        };
        let shut_cmd = read_broker_cmd(&mut r).await;
        let shut_id = match shut_cmd {
            BrokerCommand::Shutdown { id: Some(id) } => id,
            other => panic!("expected Shutdown, got {other:?}"),
        };
        send_worker_msg(&mut w, &WorkerMessage::CommandAck { request_id: shut_id }).await;
        drop(r);
        drop(w);
        shut_task.await.unwrap().unwrap();

        let disc = next_event(&mut events).await;
        assert!(matches!(
            disc,
            BrokerEvent::WorkerDisconnected {
                ref worker_id,
                reason: DisconnectReason::Eof,
                ..
            } if worker_id == "w-1"
        ));
        assert!(!worker.is_connected());
        assert!(handle.forget_worker("w-1"));
        assert!(handle.worker("w-1").is_none());

        broker.shutdown(Duration::from_millis(500)).await;
    }

    #[tokio::test]
    async fn reconnect_replay_flag_and_pid_collision_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("broker.sock");
        let (broker, mut events) = ControlBroker::bind(BrokerConfig::new(&sock)).await.unwrap();
        let handle = broker.handle();

        // Worker pid 2001 connects and emits Question q-1 + StatusUpdate su-1.
        let (_r1, mut w1) = connect_raw(&sock).await;
        send_worker_msg(&mut w1, &hello_msg("w-dup", 2001, WorkerState::Idle, 1)).await;
        let _ = next_event(&mut events).await;

        // A DIFFERENT pid (9999) trying to steal the active worker_id must be rejected.
        let (mut r_bad, mut w_bad) = connect_raw(&sock).await;
        send_worker_msg(&mut w_bad, &hello_msg("w-dup", 9999, WorkerState::Idle, 1)).await;
        let warn = next_event(&mut events).await;
        assert!(matches!(
            warn,
            BrokerEvent::ProtocolWarning {
                worker_id: Some(ref id),
                ..
            } if id == "w-dup"
        ));
        let mut eof_line = String::new();
        assert_eq!(r_bad.read_line(&mut eof_line).await.unwrap(), 0);
        assert_eq!(handle.worker_snapshot("w-dup").unwrap().pid, 2001);

        // Emit StatusUpdate su-1 on conn 1.
        send_worker_msg(
            &mut w1,
            &WorkerMessage::StatusUpdate {
                seq: 2,
                id: "su-1".into(),
                prompt_id: Some("p-1".into()),
                status: StatusKind::Completed,
                message: "Done".into(),
                session_id: None,
            },
        )
        .await;
        let first_su = next_event(&mut events).await;
        assert!(matches!(
            first_su,
            BrokerEvent::StatusUpdate {
                ref id,
                replayed: false,
                ..
            } if id == "su-1"
        ));

        // SAME pid (2001) reconnects while old socket is still open (replaces cleanly without
        // clobbering state), then replays unacked su-1 -> flagged replayed: true!
        let (_r2, mut w2) = connect_raw(&sock).await;
        send_worker_msg(&mut w2, &hello_msg("w-dup", 2001, WorkerState::Idle, 3)).await;
        let reconn = next_event(&mut events).await;
        assert!(matches!(
            reconn,
            BrokerEvent::WorkerConnected {
                ref worker,
                reconnected: true
            } if worker.worker_id == "w-dup" && worker.pid == 2001
        ));

        // Drop old socket now: must NOT mark worker disconnected!
        drop(w1);
        tokio::time::sleep(Duration::from_millis(30)).await;
        assert!(handle.worker_snapshot("w-dup").unwrap().is_connected());

        // Replayed su-1 arrives on conn 2.
        send_worker_msg(
            &mut w2,
            &WorkerMessage::StatusUpdate {
                seq: 2,
                id: "su-1".into(),
                prompt_id: Some("p-1".into()),
                status: StatusKind::Completed,
                message: "Done".into(),
                session_id: None,
            },
        )
        .await;
        let second_su = next_event(&mut events).await;
        assert!(matches!(
            second_su,
            BrokerEvent::StatusUpdate {
                ref id,
                replayed: true,
                ..
            } if id == "su-1"
        ));

        // Disconnect pid 2001, then restart as a NEW pid (3001) -> seen_ids resets so "su-1" is NOT replayed!
        drop(w2);
        let disc = next_event(&mut events).await;
        assert!(matches!(disc, BrokerEvent::WorkerDisconnected { .. }));

        let (_r3, mut w3) = connect_raw(&sock).await;
        send_worker_msg(&mut w3, &hello_msg("w-dup", 3001, WorkerState::Idle, 1)).await;
        let restart_conn = next_event(&mut events).await;
        assert!(matches!(
            restart_conn,
            BrokerEvent::WorkerConnected {
                ref worker,
                reconnected: true
            } if worker.pid == 3001
        ));
        send_worker_msg(
            &mut w3,
            &WorkerMessage::StatusUpdate {
                seq: 2,
                id: "su-1".into(),
                prompt_id: None,
                status: StatusKind::Completed,
                message: "Fresh".into(),
                session_id: None,
            },
        )
        .await;
        let fresh_su = next_event(&mut events).await;
        assert!(matches!(
            fresh_su,
            BrokerEvent::StatusUpdate {
                ref id,
                replayed: false,
                ..
            } if id == "su-1"
        ));

        broker.shutdown(Duration::from_millis(500)).await;
    }

    #[tokio::test]
    async fn command_rejection_and_handshake_timeout_and_version_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("broker.sock");
        let cfg = BrokerConfig::new(&sock)
            .with_handshake_timeout(Duration::from_millis(100))
            .with_command_timeout(Duration::from_millis(500));
        let (broker, mut events) = ControlBroker::bind(cfg).await.unwrap();
        let handle = broker.handle();

        // 1. Silent peer times out during handshake.
        let (_r_silent, _w_silent) = connect_raw(&sock).await;
        let timeout_warn = next_event(&mut events).await;
        assert!(matches!(
            timeout_warn,
            BrokerEvent::ProtocolWarning { worker_id: None, .. }
        ));

        // 2. Wrong protocol version is rejected cleanly.
        let (mut r_ver, mut w_ver) = connect_raw(&sock).await;
        send_worker_msg(
            &mut w_ver,
            &WorkerMessage::Hello {
                protocol_version: 99,
                worker_id: "w-old".into(),
                pid: 42,
                workspace: PathBuf::from("/tmp"),
                model: "m".into(),
                session_id: None,
                state: WorkerState::Idle,
                seq: 1,
            },
        )
        .await;
        let ver_warn = next_event(&mut events).await;
        assert!(matches!(
            ver_warn,
            BrokerEvent::ProtocolWarning {
                worker_id: Some(ref id),
                ..
            } if id == "w-old"
        ));
        let mut line = String::new();
        assert_eq!(r_ver.read_line(&mut line).await.unwrap(), 0);

        // 3. CommandError with matching request_id surfaces as BrokerError::CommandRejected.
        let (mut r, mut w) = connect_raw(&sock).await;
        send_worker_msg(&mut w, &hello_msg("w-busy", 500, WorkerState::Working, 1)).await;
        let _ = next_event(&mut events).await;

        let rpc_task = {
            let h = handle.clone();
            tokio::spawn(async move { h.prompt_with_id("w-busy", "p-busy", "hi").await })
        };
        let _ = read_broker_cmd(&mut r).await;
        send_worker_msg(
            &mut w,
            &WorkerMessage::CommandError {
                request_id: Some("p-busy".into()),
                code: CommandErrorCode::Busy,
                message: "worker is busy".into(),
            },
        )
        .await;
        let err = rpc_task.await.unwrap().unwrap_err();
        assert!(err.is_busy());

        // 4. Malformed frame does not crash worker connection; TurnCancelled flows cleanly.
        w.write_all(b"{not-valid-json}\n").await.unwrap();
        w.flush().await.unwrap();
        let bad_warn = next_event(&mut events).await;
        assert!(matches!(
            bad_warn,
            BrokerEvent::ProtocolWarning {
                worker_id: Some(ref id),
                ..
            } if id == "w-busy"
        ));

        send_worker_msg(
            &mut w,
            &WorkerMessage::TurnCancelled {
                seq: 2,
                id: "cancel-1".into(),
                prompt_id: Some("p-0".into()),
                session_id: None,
            },
        )
        .await;
        let cancel_ev = next_event(&mut events).await;
        assert!(matches!(
            cancel_ev,
            BrokerEvent::TurnCancelled {
                ref worker_id,
                ref id,
                prompt_id: Some(ref pid),
                replayed: false,
                ..
            } if worker_id == "w-busy" && id == "cancel-1" && pid == "p-0"
        ));

        broker.shutdown(Duration::from_millis(500)).await;
    }

    #[tokio::test]
    async fn multi_worker_shutdown_all_timeouts_disconnect_errors_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("broker.sock");
        let cfg = BrokerConfig::new(&sock).with_command_timeout(Duration::from_millis(120));
        let (broker, mut events) = ControlBroker::bind(cfg).await.unwrap();
        let handle = broker.handle();

        // Validation & missing-worker errors.
        assert!(matches!(
            handle.prompt("missing", "hi").await,
            Err(BrokerError::WorkerNotFound(_))
        ));
        assert!(matches!(
            handle.prompt("missing", "   ").await,
            Err(BrokerError::InvalidArgument(_))
        ));
        assert!(matches!(
            handle.prompt_with_id("missing", "", "hi").await,
            Err(BrokerError::InvalidArgument(_))
        ));
        assert!(matches!(
            handle.ack("missing", "").await,
            Err(BrokerError::InvalidArgument(_))
        ));

        // Connect two workers ("w-b" then "w-a") and verify sorted listing + forget guard.
        let (mut rb, mut wb) = connect_raw(&sock).await;
        send_worker_msg(&mut wb, &hello_msg("w-b", 200, WorkerState::Idle, 1)).await;
        let _ = next_event(&mut events).await;

        let (mut ra, mut wa) = connect_raw(&sock).await;
        send_worker_msg(&mut wa, &hello_msg("w-a", 100, WorkerState::Idle, 1)).await;
        let _ = next_event(&mut events).await;

        let ids: Vec<String> = handle.workers().into_iter().map(|w| w.worker_id).collect();
        assert_eq!(ids, vec!["w-a", "w-b"]);
        assert!(
            !handle.forget_worker("w-a"),
            "cannot forget a currently connected worker"
        );

        // Unresponsive worker triggers CommandTimeout.
        let timeout_err = handle.prompt("w-a", "Slow").await.unwrap_err();
        assert!(matches!(timeout_err, BrokerError::CommandTimeout { .. }));
        let _ = read_broker_cmd(&mut ra).await;

        // Disconnecting mid-RPC immediately returns WorkerDisconnected without waiting for timeout.
        let rpc_task = {
            let h = handle.clone();
            tokio::spawn(async move { h.prompt("w-b", "Drop me").await })
        };
        let _ = read_broker_cmd(&mut rb).await;
        drop(rb);
        drop(wb);
        let disc_err = rpc_task.await.unwrap().unwrap_err();
        assert!(matches!(disc_err, BrokerError::WorkerDisconnected(_)));
        let _ = next_event(&mut events).await; // WorkerDisconnected

        // Calling prompt on disconnected worker returns WorkerDisconnected immediately.
        assert!(matches!(
            handle.prompt("w-b", "Again").await,
            Err(BrokerError::WorkerDisconnected(_))
        ));

        // shutdown_all_workers shuts down remaining connected worker ("w-a").
        let shut_task = {
            let h = handle.clone();
            tokio::spawn(async move { h.shutdown_all_workers().await })
        };
        let shut_cmd = read_broker_cmd(&mut ra).await;
        let shut_id = match shut_cmd {
            BrokerCommand::Shutdown { id: Some(id) } => id,
            other => panic!("expected Shutdown, got {other:?}"),
        };
        send_worker_msg(&mut wa, &WorkerMessage::CommandAck { request_id: shut_id }).await;
        let results = shut_task.await.unwrap();
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, "w-a");
        assert!(results[0].1.is_ok());

        broker.shutdown(Duration::from_millis(500)).await;
    }

    #[tokio::test]
    async fn bind_never_unlinks_regular_non_socket_file() {
        let dir = tempfile::tempdir().unwrap();
        let regular_file = dir.path().join("important.txt");
        std::fs::write(&regular_file, "do not delete").unwrap();

        let err = ControlBroker::bind(BrokerConfig::new(&regular_file))
            .await
            .err()
            .expect("binding over a regular file must fail");
        assert!(matches!(
            err,
            BrokerError::SocketInUse(_) | BrokerError::Io(_)
        ));
        assert_eq!(
            std::fs::read_to_string(&regular_file).unwrap(),
            "do not delete"
        );
    }
}
