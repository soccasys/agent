pub mod control;
pub mod herdr;

use std::path::Path;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use tokio::sync::{oneshot, watch};
use tokio::task::JoinHandle;

use crate::config::CliArgs;

/// Default plain command name reported for session restoration.
pub const DEFAULT_PROGRAM_NAME: &str = "agent";

/// Default bounded shutdown flush timeout when releasing a broker claim on user quit.
pub const DEFAULT_BROKER_SHUTDOWN_TIMEOUT: Duration = Duration::from_millis(400);

/// Coarse semantic lifecycle state reported to an enclosing terminal broker / multiplexer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BrokerAgentState {
    /// Ready for user input.
    Idle,
    /// Actively streaming LLM output, running tools, exploring, compacting, or switching models.
    Working,
    /// Waiting on a user decision (interactive `question` prompt or mandatory model selection).
    Blocked,
}

/// Session-restore descriptor for an active, durably persisted conversation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokerSessionInfo {
    /// Stable persisted session identifier (present only once durably written to disk).
    pub session_id: String,
    /// Command argv that reopens this exact session in the pane's working directory.
    /// First element is a plain command name on `PATH` (e.g. `"agent"`).
    pub resume_argv: Vec<String>,
}

/// Complete, idempotent lifecycle snapshot derived from the active TUI / agent state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BrokerSnapshot {
    pub state: BrokerAgentState,
    /// Optional concise human-readable reason (for example, the active question prompt when `Blocked`).
    pub message: Option<String>,
    /// Present when the active session is durably persisted and resumable.
    pub session: Option<BrokerSessionInfo>,
    /// Command argv that relaunches the agent cleanly without `--resume` (used when a previously
    /// persisted session is cleared via `/clear`).
    pub relaunch_argv: Vec<String>,
}

/// Pluggable host broker / multiplexer integration interface.
///
/// Implementations (such as [`herdr::HerdrBroker`]) translate domain-neutral [`BrokerSnapshot`]
/// transitions into the host broker's native IPC protocol. All methods are best-effort, bounded by
/// short timeouts, and must never panic or stall the TUI event loop.
#[async_trait]
pub trait AgentBroker: Send + Sync {
    /// Short identifier for diagnostics/tests (e.g. `"herdr"`, `"noop"`).
    fn name(&self) -> &'static str;

    /// Report the latest lifecycle snapshot (state and optional session restore info).
    async fn report(&self, snapshot: &BrokerSnapshot);

    /// Release this agent's claim on the host pane/container on explicit user exit.
    async fn release(&self);
}

/// Zero-overhead broker implementation used when running outside a supported host broker.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoopBroker;

#[async_trait]
impl AgentBroker for NoopBroker {
    fn name(&self) -> &'static str {
        "noop"
    }

    async fn report(&self, _snapshot: &BrokerSnapshot) {}

    async fn release(&self) {}
}

/// Auto-detect an active enclosing host broker from the live process environment.
///
/// Returns `None` when no supported host broker environment is detected. Future broker/container
/// backends can be added here alongside Herdr without changing the TUI or agent loop.
pub fn detect_broker() -> Option<Arc<dyn AgentBroker>> {
    detect_broker_with_env(|k| std::env::var(k).ok())
}

/// Deterministic broker detection with injectable environment lookup (for unit tests).
pub fn detect_broker_with_env<F>(env: F) -> Option<Arc<dyn AgentBroker>>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(cfg) = herdr::HerdrConfig::from_env(&env) {
        return Some(Arc::new(herdr::HerdrBroker::new(cfg)));
    }
    None
}

/// Preserved launch arguments used to build deterministic session-resume and relaunch commands.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResumeCommandSpec {
    /// Plain command name on `PATH` (never a path with separators).
    pub program: String,
    /// Stable CLI flags to preserve across restart (excluding `--model`, `--resume`, and secrets).
    pub base_args: Vec<String>,
}

impl Default for ResumeCommandSpec {
    fn default() -> Self {
        Self {
            program: DEFAULT_PROGRAM_NAME.to_string(),
            base_args: Vec::new(),
        }
    }
}

impl ResumeCommandSpec {
    /// Capture non-secret launch flags from `CliArgs` so a broker-restored session preserves the
    /// user's invocation flags and active workspace.
    pub fn from_launch(cli: &CliArgs, launch_cwd: &Path, active_workspace: &Path) -> Self {
        let mut base_args = Vec::new();

        if let Some(path) = &cli.config {
            push_opt_path(&mut base_args, "--config", path);
        }
        if let Some(url) = &cli.base_url {
            push_opt_str(&mut base_args, "--base-url", url);
        }
        // Intentionally omit `--api-key` so secrets are never written into broker session files.
        if let Some(vision) = cli.vision {
            base_args.push(format!("--vision={vision}"));
        }

        let canonical_cwd = std::fs::canonicalize(launch_cwd).ok();
        let workspace_differs = canonical_cwd
            .as_deref()
            .map(|c| c != active_workspace)
            .unwrap_or(true);
        if cli.workspace.is_some() || workspace_differs {
            push_opt_path(&mut base_args, "--workspace", active_workspace);
        }

        if let Some(prompt) = &cli.system_prompt {
            push_opt_str(&mut base_args, "--system-prompt", prompt);
        }
        if let Some(temp) = cli.temperature {
            base_args.push("--temperature".to_string());
            base_args.push(temp.to_string());
        }
        if let Some(max_tokens) = cli.max_tokens {
            base_args.push("--max-tokens".to_string());
            base_args.push(max_tokens.to_string());
        }
        if let Some(max_turns) = cli.max_turns {
            base_args.push("--max-turns".to_string());
            base_args.push(max_turns.to_string());
        }
        if let Some(max_ctx) = cli.max_context_tokens {
            base_args.push("--max-context-tokens".to_string());
            base_args.push(max_ctx.to_string());
        }
        if let Some(sub_turns) = cli.subagent_max_turns {
            base_args.push("--subagent-max-turns".to_string());
            base_args.push(sub_turns.to_string());
        }
        if let Some(proxy) = &cli.webfetch_proxy {
            push_opt_str(&mut base_args, "--webfetch-proxy", proxy);
        }
        for domain in &cli.webfetch_allowed_domains {
            push_opt_str(&mut base_args, "--webfetch-allow-domain", domain);
        }
        if let Some(allow_net) = cli.allow_network {
            base_args.push(format!("--allow-network={allow_net}"));
        }
        for ro in &cli.ro_binds {
            push_opt_path(&mut base_args, "--ro-bind", ro);
        }
        for extra_path in &cli.extra_paths {
            push_opt_str(&mut base_args, "--extra-path", extra_path);
        }
        for extra_env in &cli.extra_envs {
            push_opt_str(&mut base_args, "--extra-env", extra_env);
        }
        if let Some(git_name) = &cli.git_name {
            push_opt_str(&mut base_args, "--git-name", git_name);
        }
        if let Some(git_email) = &cli.git_email {
            push_opt_str(&mut base_args, "--git-email", git_email);
        }
        for dir in &cli.skills_dirs {
            push_opt_path(&mut base_args, "--skills-dir", dir);
        }
        if let Some(expanded) = cli.reasoning_expanded {
            base_args.push(format!("--reasoning-expanded={expanded}"));
        }
        if let Some(sessions_dir) = &cli.sessions_dir {
            push_opt_path(&mut base_args, "--sessions-dir", sessions_dir);
        }
        if cli.no_save {
            base_args.push("--no-save".to_string());
        }

        Self {
            program: DEFAULT_PROGRAM_NAME.to_string(),
            base_args,
        }
    }

    /// Build the command argv that resumes `session_id` using the current `active_model`.
    pub fn build_resume_argv(&self, session_id: &str, active_model: Option<&str>) -> Vec<String> {
        let mut argv = self.build_relaunch_argv(active_model);
        // Never combine `--no-save` with `--resume` (rejected by config validation).
        argv.retain(|arg| arg != "--no-save");
        argv.push("--resume".to_string());
        argv.push(session_id.to_string());
        argv
    }

    /// Build the command argv that relaunches `agent` cleanly without `--resume`.
    pub fn build_relaunch_argv(&self, active_model: Option<&str>) -> Vec<String> {
        let mut argv = Vec::with_capacity(1 + self.base_args.len() + 4);
        argv.push(self.program.clone());
        argv.extend(self.base_args.iter().cloned());
        if let Some(model) = active_model.map(str::trim).filter(|m| !m.is_empty()) {
            argv.push("--model".to_string());
            argv.push(model.to_string());
        }
        argv
    }
}

fn push_opt_str(args: &mut Vec<String>, flag: &str, value: &str) {
    args.push(flag.to_string());
    args.push(value.to_string());
}

fn push_opt_path(args: &mut Vec<String>, flag: &str, path: &Path) {
    args.push(flag.to_string());
    args.push(path.display().to_string());
}

/// Non-blocking, latest-wins coalescing handle driving an [`AgentBroker`] on a background task.
///
/// - Calling [`BrokerHandle::publish`] never blocks the TUI event loop and deduplicates identical
///   consecutive snapshots before waking the worker.
/// - While a broker IPC call is in flight, multiple queued transitions automatically collapse so
///   only the newest snapshot is sent.
/// - [`BrokerHandle::shutdown`] serializes `release()` strictly after any in-flight `report()` so
///   exit cleanup can never race ahead of a status update.
pub struct BrokerHandle {
    latest_tx: Option<watch::Sender<Option<BrokerSnapshot>>>,
    shutdown_tx: Option<oneshot::Sender<bool>>,
    task: Option<JoinHandle<()>>,
    last_published: Option<BrokerSnapshot>,
}

impl BrokerHandle {
    /// Inert handle that spawns no background task and performs no I/O.
    pub fn noop() -> Self {
        Self {
            latest_tx: None,
            shutdown_tx: None,
            task: None,
            last_published: None,
        }
    }

    /// Spawn a dedicated sequential background worker for `broker`.
    pub fn spawn(broker: Arc<dyn AgentBroker>) -> Self {
        let (latest_tx, mut latest_rx) = watch::channel::<Option<BrokerSnapshot>>(None);
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<bool>();

        let task = tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    res = &mut shutdown_rx => {
                        let should_release = res.unwrap_or(false);
                        if should_release {
                            broker.release().await;
                        }
                        break;
                    }
                    changed = latest_rx.changed() => {
                        if changed.is_err() {
                            break;
                        }
                        let snapshot = latest_rx.borrow_and_update().clone();
                        if let Some(snap) = snapshot {
                            broker.report(&snap).await;
                        }
                    }
                }
            }
        });

        Self {
            latest_tx: Some(latest_tx),
            shutdown_tx: Some(shutdown_tx),
            task: Some(task),
            last_published: None,
        }
    }

    /// Returns `true` when this handle is connected to a live host broker worker.
    pub fn is_active(&self) -> bool {
        self.latest_tx.is_some()
    }

    /// Queue `snapshot` for background delivery if it differs from the last published snapshot.
    pub fn publish(&mut self, snapshot: BrokerSnapshot) {
        let Some(tx) = &self.latest_tx else {
            return;
        };
        if self.last_published.as_ref() == Some(&snapshot) {
            return;
        }
        self.last_published = Some(snapshot.clone());
        let _ = tx.send_replace(Some(snapshot));
    }

    /// Stop the background worker and, when `release` is `true`, flush [`AgentBroker::release`]
    /// bounded by `timeout`.
    ///
    /// Pass `release = true` on explicit user quit (`/quit`, `Ctrl+C`/`Ctrl+D`) and `release = false`
    /// on external termination signals (`SIGTERM`/`SIGHUP`) so a host broker shutting down for
    /// restart retains its saved session-restore command.
    pub async fn shutdown(mut self, release: bool, timeout: Duration) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(release);
        }
        if let Some(mut handle) = self.task.take()
            && tokio::time::timeout(timeout, &mut handle).await.is_err()
        {
            handle.abort();
        }
    }
}

impl Drop for BrokerHandle {
    fn drop(&mut self) {
        if let Some(handle) = self.task.take() {
            handle.abort();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use clap::Parser;
    use tokio::sync::Notify;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum RecordedCall {
        Report(BrokerSnapshot),
        Release,
    }

    struct MockBroker {
        calls: Mutex<Vec<RecordedCall>>,
        first_started: Notify,
        allow_first_finish: Notify,
        block_first: std::sync::atomic::AtomicBool,
    }

    impl MockBroker {
        fn new(block_first: bool) -> Self {
            Self {
                calls: Mutex::new(Vec::new()),
                first_started: Notify::new(),
                allow_first_finish: Notify::new(),
                block_first: std::sync::atomic::AtomicBool::new(block_first),
            }
        }

        fn calls(&self) -> Vec<RecordedCall> {
            self.calls.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl AgentBroker for MockBroker {
        fn name(&self) -> &'static str {
            "mock"
        }

        async fn report(&self, snapshot: &BrokerSnapshot) {
            if self
                .block_first
                .swap(false, std::sync::atomic::Ordering::SeqCst)
            {
                self.first_started.notify_one();
                self.allow_first_finish.notified().await;
            }
            self.calls
                .lock()
                .unwrap()
                .push(RecordedCall::Report(snapshot.clone()));
        }

        async fn release(&self) {
            self.calls.lock().unwrap().push(RecordedCall::Release);
        }
    }

    #[test]
    fn detect_broker_with_env_requires_herdr_env_pane_and_socket() {
        assert!(detect_broker_with_env(|_| None).is_none());

        let missing_socket = |k: &str| match k {
            "HERDR_ENV" => Some("1".into()),
            "HERDR_PANE_ID" => Some("w1:p1".into()),
            _ => None,
        };
        assert!(detect_broker_with_env(missing_socket).is_none());

        let wrong_flag = |k: &str| match k {
            "HERDR_ENV" => Some("0".into()),
            "HERDR_PANE_ID" => Some("w1:p1".into()),
            "HERDR_SOCKET_PATH" => Some("/tmp/herdr.sock".into()),
            _ => None,
        };
        assert!(detect_broker_with_env(wrong_flag).is_none());

        let valid = |k: &str| match k {
            "HERDR_ENV" => Some("1".into()),
            "HERDR_PANE_ID" => Some("w1:p2".into()),
            "HERDR_SOCKET_PATH" => Some("/tmp/herdr.sock".into()),
            _ => None,
        };
        let broker = detect_broker_with_env(valid).expect("should detect herdr");
        assert_eq!(broker.name(), "herdr");
    }

    #[test]
    fn resume_command_spec_preserves_flags_omits_secrets_and_roundtrips_through_clap() {
        let dir = tempfile::tempdir().unwrap();
        let ws = std::fs::canonicalize(dir.path()).unwrap();
        let other = tempfile::tempdir().unwrap();
        let other_ws = std::fs::canonicalize(other.path()).unwrap();

        let cli = CliArgs::try_parse_from([
            "agent",
            "--config",
            "/tmp/my-agent.toml",
            "--base-url",
            "http://127.0.0.1:8000/v1",
            "--api-key",
            "super-secret-token",
            "--model",
            "old-model",
            "--vision=true",
            "--allow-network=false",
            "--reasoning-expanded=true",
            "--max-turns",
            "12",
            "--ro-bind",
            "/opt/sdk",
            "--extra-path",
            "/opt/sdk/bin",
            "--skills-dir",
            "/opt/skills",
            "--sessions-dir",
            "/tmp/sessions",
        ])
        .unwrap();

        let spec = ResumeCommandSpec::from_launch(&cli, &ws, &other_ws);
        let argv = spec.build_resume_argv("20261226-120000-abcdef", Some("new-model"));

        assert_eq!(argv[0], "agent");
        assert!(
            !argv.iter().any(|a| a.contains("super-secret-token") || a == "--api-key"),
            "api key must never appear in resume_argv: {argv:?}"
        );
        assert!(argv.contains(&"--workspace".to_string()));
        assert!(argv.contains(&other_ws.display().to_string()));

        let reparsed = CliArgs::try_parse_from(&argv).expect("resume_argv must parse cleanly");
        assert_eq!(reparsed.config, Some(PathBuf::from("/tmp/my-agent.toml")));
        assert_eq!(
            reparsed.base_url.as_deref(),
            Some("http://127.0.0.1:8000/v1")
        );
        assert_eq!(reparsed.api_key, None);
        assert_eq!(reparsed.model.as_deref(), Some("new-model"));
        assert_eq!(reparsed.vision, Some(true));
        assert_eq!(reparsed.allow_network, Some(false));
        assert_eq!(reparsed.reasoning_expanded, Some(true));
        assert_eq!(reparsed.max_turns, Some(12));
        assert_eq!(reparsed.ro_binds, vec![PathBuf::from("/opt/sdk")]);
        assert_eq!(reparsed.extra_paths, vec!["/opt/sdk/bin".to_string()]);
        assert_eq!(reparsed.skills_dirs, vec![PathBuf::from("/opt/skills")]);
        assert_eq!(reparsed.sessions_dir, Some(PathBuf::from("/tmp/sessions")));
        assert_eq!(reparsed.workspace, Some(other_ws));
        assert_eq!(
            reparsed.resume.as_deref(),
            Some("20261226-120000-abcdef")
        );
    }

    #[test]
    fn resume_command_spec_omits_workspace_when_unchanged_and_not_explicit() {
        let dir = tempfile::tempdir().unwrap();
        let ws = std::fs::canonicalize(dir.path()).unwrap();
        let cli = CliArgs::try_parse_from(["agent"]).unwrap();

        let spec = ResumeCommandSpec::from_launch(&cli, &ws, &ws);
        let argv = spec.build_resume_argv("20261226-120000-112233", Some("qwen"));
        assert_eq!(
            argv,
            vec!["agent", "--model", "qwen", "--resume", "20261226-120000-112233"]
        );

        let relaunch = spec.build_relaunch_argv(Some("qwen"));
        assert_eq!(relaunch, vec!["agent", "--model", "qwen"]);
    }

    #[tokio::test]
    async fn broker_handle_deduplicates_coalesces_bursts_and_serializes_release() {
        let mock = Arc::new(MockBroker::new(true));
        let mut handle = BrokerHandle::spawn(Arc::clone(&mock) as Arc<dyn AgentBroker>);

        let s_idle = BrokerSnapshot {
            state: BrokerAgentState::Idle,
            message: None,
            session: None,
            relaunch_argv: vec!["agent".into()],
        };
        let s_working = BrokerSnapshot {
            state: BrokerAgentState::Working,
            message: None,
            session: None,
            relaunch_argv: vec!["agent".into()],
        };
        let s_blocked = BrokerSnapshot {
            state: BrokerAgentState::Blocked,
            message: Some("Pick option".into()),
            session: None,
            relaunch_argv: vec!["agent".into()],
        };

        handle.publish(s_idle.clone());
        // Wait until first report is in flight.
        mock.first_started.notified().await;

        // Publish duplicate + burst while first report is blocked: intermediate `Working` must coalesce.
        handle.publish(s_idle.clone());
        handle.publish(s_working);
        handle.publish(s_blocked.clone());
        handle.publish(s_blocked.clone());

        // Let the first report finish, then yield so the latest coalesced snapshot runs.
        mock.allow_first_finish.notify_one();
        tokio::time::sleep(Duration::from_millis(30)).await;

        handle.shutdown(true, Duration::from_millis(500)).await;

        assert_eq!(
            mock.calls(),
            vec![
                RecordedCall::Report(s_idle),
                RecordedCall::Report(s_blocked),
                RecordedCall::Release,
            ]
        );
    }

    #[tokio::test]
    async fn broker_handle_shutdown_without_release_skips_release_call() {
        let mock = Arc::new(MockBroker::new(false));
        let mut handle = BrokerHandle::spawn(Arc::clone(&mock) as Arc<dyn AgentBroker>);

        let snap = BrokerSnapshot {
            state: BrokerAgentState::Idle,
            message: None,
            session: None,
            relaunch_argv: vec!["agent".into()],
        };
        handle.publish(snap.clone());
        tokio::time::sleep(Duration::from_millis(20)).await;

        handle.shutdown(false, Duration::from_millis(200)).await;

        assert_eq!(mock.calls(), vec![RecordedCall::Report(snap)]);
    }
}
