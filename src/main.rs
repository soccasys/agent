use std::io::{IsTerminal, Read};
use std::sync::Arc;

use anyhow::Context;
use clap::Parser;
use tokio_util::sync::CancellationToken;

use agent::agent::AgentOptions;
use agent::broker::control::{
    ControlBrokerClient, UnixControlConfig, WorkerIdentity, WorkerState,
};
use agent::broker::{ResumeCommandSpec, detect_broker};
use agent::config::{AppConfig, CliArgs, CliCommand, ResumeTarget};
use agent::fs_tools::WorkspaceFsTools;
use agent::headless::{HeadlessLaunchConfig, run_headless};
use agent::learn::{
    LessonWriter, build_learn_initial_prompt, build_learn_system_prompt, build_session_digest,
    digest_char_budget, list_existing_lesson_slugs,
};
use agent::llm::{ModelResolution, OpenAiClient, resolve_or_list_models};
use agent::sandbox::{BashToolArgs, SandboxError, SandboxHost, ToolExecutionOutput, ToolExecutor};
use agent::sandbox::worker::{WORKER_ARG, run_worker_and_exit};
use agent::session::{
    JsonlSessionStore, NoopSessionStore, SessionStore, format_bytes_compact, format_utc_compact,
};
use agent::skills::SkillRegistry;
use agent::status::DEFAULT_IDLE_NUDGE_LIMIT;
use agent::tui::follow::run_follow_tui;
use agent::tui::sessions::{SessionsTuiOutcome, run_sessions_tui};
use agent::tui::{TerminalGuard, TuiLaunchConfig, run_tui};
use agent::webfetch::{HostWebFetcher, WebFetcher};

fn main() -> anyhow::Result<()> {
    // CRITICAL: Intercept the hidden Linux namespace worker BEFORE starting Tokio or spawning
    // any background threads, because unshare(CLONE_NEWUSER) requires a single-threaded process.
    if std::env::args_os().nth(1).is_some_and(|a| a == WORKER_ARG) {
        run_worker_and_exit();
    }

    let cli = CliArgs::parse();
    let launch_cwd = std::env::current_dir().unwrap_or_default();
    let mut cfg = AppConfig::load(&cli).context("failed to load configuration")?;
    let initial_workspace = cfg.workspace.clone();

    // Handle offline session management flags immediately without contacting vLLM or entering TUI.
    if let Some(del_id) = cli.delete_session.as_deref() {
        let store = JsonlSessionStore::new(&cfg.session);
        let id = del_id.trim();
        store
            .delete_session(&cfg.workspace, id)
            .with_context(|| format!("failed to delete session '{id}'"))?;
        println!("Deleted session {id}");
        return Ok(());
    }
    if cli.list_sessions {
        let store = JsonlSessionStore::new(&cfg.session);
        let sessions = store
            .list_sessions(&cfg.workspace)
            .context("failed to list saved sessions")?;
        if sessions.is_empty() {
            println!("No saved sessions for {}.", cfg.workspace.display());
            return Ok(());
        }
        println!("Saved sessions for {}:", cfg.workspace.display());
        for s in sessions {
            let status = if s.active {
                " [active]"
            } else if s.interrupted {
                " [interrupted]"
            } else {
                ""
            };
            let turns = if s.turn_count == 1 {
                "1 turn".to_string()
            } else {
                format!("{} turns", s.turn_count)
            };
            println!(
                "  {}  {}  {:>8}{}  {}",
                s.id,
                format_utc_compact(s.updated_at),
                turns,
                status,
                s.title
            );
        }
        return Ok(());
    }

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize tokio runtime")?;

    // Handle `agent sessions` subcommand completely offline unless the user chooses to resume a session.
    let mut handoff_guard: Option<TerminalGuard> = None;
    if let Some(CliCommand::Sessions {
        current,
        list,
        follow,
    }) = &cli.command
    {
        let current = *current;
        let list = *list;
        let follow = follow.clone();
        let store = JsonlSessionStore::new(&cfg.session);
        if let Some(follow_id) = follow {
            let id = follow_id.trim().to_string();
            let session_dir = store
                .find_session_dir(&cfg.workspace, &id)
                .with_context(|| format!("failed to locate session '{id}'"))?;
            rt.block_on(run_follow_tui(
                session_dir,
                id,
                cfg.workspace.display().to_string(),
                cfg.ui.reasoning_expanded,
                None,
            ))?;
            return Ok(());
        }
        if list {
            let sessions = if current {
                store
                    .list_sessions(&cfg.workspace)
                    .context("failed to list saved sessions")?
            } else {
                store
                    .list_all_sessions()
                    .context("failed to list all saved sessions")?
            };
            if sessions.is_empty() {
                if current {
                    println!("No saved sessions for {}.", cfg.workspace.display());
                } else {
                    println!("No saved sessions found.");
                }
                return Ok(());
            }
            if current {
                println!("Saved sessions for {}:", cfg.workspace.display());
            } else {
                println!("Saved sessions across all workspaces:");
            }
            for s in sessions {
                let status = if s.active {
                    " [active]"
                } else if !s.workspace_exists {
                    " [missing workspace]"
                } else if s.interrupted {
                    " [interrupted]"
                } else {
                    ""
                };
                let turns = if s.turn_count == 1 {
                    "1 turn".to_string()
                } else {
                    format!("{} turns", s.turn_count)
                };
                println!(
                    "  {}  {}  {:>8}  {:>9}{}  {}  —  {}",
                    s.id,
                    format_utc_compact(s.updated_at),
                    turns,
                    format_bytes_compact(s.size_bytes),
                    status,
                    s.workspace.display(),
                    s.title
                );
            }
            return Ok(());
        }

        let store_arc: Arc<dyn SessionStore> = Arc::new(store);
        let (outcome, returned_guard) = rt.block_on(run_sessions_tui(
            store_arc,
            cfg.workspace.clone(),
            current,
        ))?;
        match outcome {
            SessionsTuiOutcome::Quit => return Ok(()),
            SessionsTuiOutcome::Follow {
                workspace,
                session_id,
            } => {
                let follow_store = JsonlSessionStore::new(&cfg.session);
                let session_dir = follow_store
                    .find_session_dir(&workspace, &session_id)
                    .with_context(|| format!("failed to locate session '{session_id}'"))?;
                rt.block_on(run_follow_tui(
                    session_dir,
                    session_id,
                    workspace.display().to_string(),
                    cfg.ui.reasoning_expanded,
                    returned_guard,
                ))?;
                return Ok(());
            }
            SessionsTuiOutcome::Learn {
                workspace,
                session_id,
            } => {
                let target_ws = std::fs::canonicalize(&workspace).unwrap_or(workspace);
                rt.block_on(run_learn_mode(
                    cfg,
                    target_ws,
                    Some(session_id),
                    None,
                    returned_guard,
                ))?;
                return Ok(());
            }
            SessionsTuiOutcome::Resume {
                workspace,
                session_id,
            } => {
                let canonical = std::fs::canonicalize(&workspace).with_context(|| {
                    format!(
                        "cannot resume session '{session_id}': workspace '{}' does not exist",
                        workspace.display()
                    )
                })?;
                if !canonical.is_dir() {
                    anyhow::bail!(
                        "cannot resume session '{session_id}': workspace '{}' is not a directory",
                        canonical.display()
                    );
                }
                cfg.workspace = canonical;
                cfg.resume = Some(ResumeTarget::Id(session_id));
                cfg.session.enabled = true;
                handoff_guard = returned_guard;
            }
        }
    }

    // Handle `agent learn [SESSION_ID] [FOCUS_PROMPT]` read-only session retrospective mode.
    if let Some(CliCommand::Learn {
        session_id,
        focus,
        focus_flag,
    }) = &cli.command
    {
        let target_id = session_id.as_deref().map(str::trim).map(String::from);
        let focus_prompt = focus_flag
            .as_deref()
            .or(focus.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);
        let preferred_ws = cfg.workspace.clone();
        rt.block_on(run_learn_mode(
            cfg,
            preferred_ws,
            target_id,
            focus_prompt,
            None,
        ))?;
        return Ok(());
    }

    // Resolve optional piped stdin prompt in non-interactive mode (empty /dev/null stdin => None).
    let non_interactive_prompt = if cfg.non_interactive {
        if let Some(p) = cfg.initial_prompt.take() {
            Some(p)
        } else if !std::io::stdin().is_terminal() {
            let mut buf = String::new();
            std::io::stdin()
                .read_to_string(&mut buf)
                .context("failed to read prompt from stdin")?;
            let trimmed = buf.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            }
        } else {
            None
        }
    } else {
        None
    };

    if cfg.non_interactive && cfg.broker.socket.is_none() && non_interactive_prompt.is_none() {
        anyhow::bail!(
            "--non-interactive without --broker-socket (or AGENT_BROKER_SOCKET) requires an initial prompt (--prompt, positional PROMPT, or piped stdin)"
        );
    }

    let final_workspace = cfg.workspace.clone();
    let resume_spec = ResumeCommandSpec::from_launch(&cli, &launch_cwd, &final_workspace);
    let broker = detect_broker();
    if cfg.sandbox.git_name.is_none() || cfg.sandbox.git_email.is_none() {
        let (detected_name, detected_email) =
            agent::sandbox::detect_host_git_identity(&cfg.workspace);
        if cfg.sandbox.git_name.is_none() {
            cfg.sandbox.git_name = detected_name;
        }
        if cfg.sandbox.git_email.is_none() {
            cfg.sandbox.git_email = detected_email;
        }
    }
    let session_store: Arc<dyn SessionStore> = if cfg.session.enabled {
        let store = JsonlSessionStore::new(&cfg.session);
        let _ = store.prune_sessions(&cfg.workspace);
        Arc::new(store)
    } else {
        Arc::new(NoopSessionStore)
    };

    let skills = Arc::new(SkillRegistry::discover(
        &cfg.workspace,
        cfg.skills.user_dir.as_deref(),
        &cfg.skills.extra_dirs,
    ));
    cfg.sandbox.ro_bind_targets = skills.sandbox_ro_mounts();

    let exit_summary = rt.block_on(async move {
        let llm_client = Arc::new(
            OpenAiClient::new(cfg.llm.base_url.clone(), cfg.llm.api_key.clone())
                .context("failed to initialize LLM HTTP client")?,
        );

        // When resuming without an explicit --model, prefer the saved session's model if still served.
        let preferred_model = if cfg.llm.model.is_none()
            && let Some(target) = &cfg.resume
        {
            session_store.list_sessions(&cfg.workspace).ok().and_then(|items| {
                let matched = match target {
                    ResumeTarget::Latest => items.into_iter().find(|s| !s.active),
                    ResumeTarget::Id(id) => items.into_iter().find(|s| s.id == *id),
                };
                matched.map(|s| s.model).filter(|m| !m.trim().is_empty())
            })
        } else {
            None
        };

        let resolution = resolve_or_list_models(
            llm_client.as_ref(),
            cfg.llm.model.as_deref(),
            preferred_model.as_deref(),
            &cfg.llm.base_url,
            cfg.llm.vision.is_none(),
        )
        .await
        .context("failed to resolve model from LLM server")?;

        let (initial_model_id, initial_max_model_len, initial_supports_vision, initial_models) =
            match resolution {
                ModelResolution::Resolved(info) => (
                    info.id,
                    info.max_model_len,
                    info.supports_vision,
                    None,
                ),
                ModelResolution::Choose(models) => {
                    if cfg.non_interactive {
                        let ids: Vec<&str> = models.iter().map(|m| m.id.as_str()).collect();
                        anyhow::bail!(
                            "multiple models served by {}; specify one explicitly with --model (available: {})",
                            cfg.llm.base_url,
                            ids.join(", ")
                        );
                    }
                    (String::new(), None, None, Some(models))
                }
            };

        let sandbox = SandboxHost::new(cfg.workspace.clone(), cfg.sandbox.clone())
            .context("failed to initialize native Linux sandbox")?;
        let ro_sandbox = Arc::new(sandbox.into_readonly());
        let bash = Arc::new(sandbox);

        let fs_tools = Arc::new(WorkspaceFsTools::new(
            cfg.workspace.clone(),
            Arc::clone(&skills),
        ));

        let vision_enabled = cfg
            .llm
            .vision
            .or(initial_supports_vision)
            .unwrap_or(false);
        cfg.webfetch.vision_enabled = vision_enabled;
        cfg.webfetch.image_limits = agent::images::ImageLimits::for_webfetch(
            cfg.agent.image_limits.max_output_bytes,
            cfg.agent.image_limits.max_input_bytes,
            cfg.agent.image_limits.max_dimension,
        );

        let webfetch: Option<Arc<dyn WebFetcher>> = if cfg.webfetch.enabled {
            let fetcher = HostWebFetcher::new(cfg.webfetch.clone())
                .map_err(anyhow::Error::msg)
                .context("failed to initialize webfetch client")?;
            Some(Arc::new(fetcher))
        } else {
            None
        };

        let max_context_tokens = cfg.agent.max_context_tokens.or(initial_max_model_len);

        let auto_title = cfg.session.auto_title
            && cfg.session.enabled
            && (!cfg.non_interactive || cfg.broker.socket.is_some());
        let agent_opts = AgentOptions {
            model: initial_model_id,
            system_prompt: cfg.llm.system_prompt,
            temperature: cfg.llm.temperature,
            max_tokens: cfg.llm.max_tokens,
            max_turns: cfg.agent.max_turns,
            allow_network: cfg.sandbox.allow_network,
            max_context_tokens,
            compact_threshold_ratio: cfg.agent.compact_threshold_ratio,
            subagent_max_turns: cfg.agent.subagent_max_turns,
            vision_enabled,
            image_limits: cfg.agent.image_limits,
            max_images_in_context: cfg.agent.max_images_in_context,
            non_interactive: cfg.non_interactive,
            idle_nudge_limit: DEFAULT_IDLE_NUDGE_LIMIT,
            auto_title,
            title_model: cfg.session.title_model.clone(),
            learn_mode: false,
            retry_policy: agent::llm::RetryPolicy::default(),
        };

        // Resolve and lock any requested `--resume` session before entering the alternate screen
        // when the model is already resolved; otherwise defer until the startup picker selects one
        // so image hydration matches the chosen model's vision capability.
        let (resumed_session, pending_resume) = if initial_models.is_some() {
            (None, cfg.resume.clone())
        } else {
            let opened = match &cfg.resume {
                None => None,
                Some(ResumeTarget::Latest) => Some(
                    session_store
                        .open_latest_session(
                            &cfg.workspace,
                            &agent_opts.system_prompt,
                            vision_enabled,
                        )
                        .context("failed to resume latest session")?,
                ),
                Some(ResumeTarget::Id(id)) => Some(
                    session_store
                        .open_session(
                            &cfg.workspace,
                            id,
                            &agent_opts.system_prompt,
                            vision_enabled,
                        )
                        .with_context(|| format!("failed to resume session '{id}'"))?,
                ),
            };
            (opened, None)
        };

        if cfg.non_interactive {
            let shutdown_signal = CancellationToken::new();
            let sig_tok = shutdown_signal.clone();
            tokio::spawn(async move {
                let mut sigterm =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).ok();
                let mut sighup =
                    tokio::signal::unix::signal(tokio::signal::unix::SignalKind::hangup()).ok();
                tokio::select! {
                    _ = tokio::signal::ctrl_c() => {}
                    _ = async {
                        match &mut sigterm {
                            Some(s) => { s.recv().await; }
                            None => std::future::pending::<()>().await,
                        }
                    } => {}
                    _ = async {
                        match &mut sighup {
                            Some(s) => { s.recv().await; }
                            None => std::future::pending::<()>().await,
                        }
                    } => {}
                }
                sig_tok.cancel();
            });

            let control_broker = if let Some(sock_path) = cfg.broker.socket {
                let worker_id = cfg
                    .broker
                    .worker_id
                    .unwrap_or_else(|| format!("agent-{}", std::process::id()));
                let identity = WorkerIdentity {
                    worker_id,
                    pid: std::process::id(),
                    workspace: cfg.workspace.clone(),
                    model: agent_opts.model.clone(),
                };
                let initial_state = if non_interactive_prompt.is_some() {
                    WorkerState::Working
                } else {
                    WorkerState::Idle
                };
                let initial_session_id = resumed_session.as_ref().map(|(l, _)| l.id.clone());
                Some(
                    ControlBrokerClient::connect_unix(
                        UnixControlConfig::new(sock_path),
                        identity,
                        initial_state,
                        initial_session_id,
                        shutdown_signal.clone(),
                    )
                    .await?,
                )
            } else {
                None
            };

            let outcome = run_headless(HeadlessLaunchConfig {
                llm: llm_client,
                bash,
                ro_bash: Some(ro_sandbox),
                fs_tools: Some(fs_tools),
                webfetch,
                skills,
                agent_opts,
                workspace: cfg.workspace,
                session_store,
                resumed_session,
                initial_prompt: non_interactive_prompt,
                control_broker,
                passive_broker: broker,
                resume_spec,
                log_to_stderr: true,
                shutdown_signal,
            })
            .await?;

            return Ok::<_, anyhow::Error>((
                outcome.saved_session_id,
                outcome.final_output,
                outcome.exit_code,
            ));
        }

        let workspace_display = cfg.workspace.display().to_string();
        let tui_exit = run_tui(TuiLaunchConfig {
            llm: llm_client,
            bash,
            ro_bash: Some(ro_sandbox),
            fs_tools: Some(fs_tools),
            webfetch,
            skills,
            lesson_writer: None,
            initial_submission: None,
            agent_opts,
            vision_override: cfg.llm.vision,
            max_context_override: cfg.agent.max_context_tokens,
            initial_models,
            pending_resume,
            base_url: cfg.llm.base_url,
            workspace: cfg.workspace,
            workspace_display,
            reasoning_expanded: cfg.ui.reasoning_expanded,
            session_store,
            resumed_session,
            broker,
            resume_spec,
            terminal_guard: handoff_guard,
        })
        .await?;
        Ok((tui_exit.saved_session_id, None, 0))
    })?;

    let (saved_session_id, final_output, exit_code) = exit_summary;
    if let Some(output) = final_output {
        println!("{output}");
    }
    if let Some(id) = saved_session_id {
        if final_workspace != initial_workspace {
            eprintln!(
                "Resume with: agent --workspace {} --resume {id}",
                shell_quote_path(&final_workspace)
            );
        } else {
            eprintln!("Resume with: agent --resume {id}");
        }
    }
    if exit_code != 0 {
        std::process::exit(exit_code);
    }
    Ok(())
}

struct NoopToolExecutor;

#[async_trait::async_trait]
impl ToolExecutor for NoopToolExecutor {
    async fn execute_bash(
        &self,
        _args: BashToolArgs,
        _cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput, SandboxError> {
        Err(SandboxError::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "bash is disabled in read-only `agent learn` mode",
        )))
    }
}

async fn run_learn_mode(
    cfg: AppConfig,
    preferred_workspace: std::path::PathBuf,
    session_id: Option<String>,
    focus_prompt: Option<String>,
    terminal_guard: Option<TerminalGuard>,
) -> anyhow::Result<()> {
    let store = JsonlSessionStore::new(&cfg.session);
    let session_dir = match session_id {
        Some(id) => store
            .find_session_dir(&preferred_workspace, &id)
            .with_context(|| format!("failed to locate session '{id}'"))?,
        None => {
            let latest = store
                .list_sessions(&preferred_workspace)
                .context("failed to list saved sessions for workspace")?
                .into_iter()
                .next()
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "no saved sessions found for {}",
                        preferred_workspace.display()
                    )
                })?;
            store
                .find_session_dir(&preferred_workspace, &latest.id)
                .with_context(|| format!("failed to locate latest session '{}'", latest.id))?
        }
    };

    // Initial read-only peek to learn saved model & workspace before model discovery.
    let probe_digest = build_session_digest(&session_dir, digest_char_budget(cfg.agent.max_context_tokens))
        .context("failed to read session log for `agent learn`")?;
    let preferred_model = if cfg.llm.model.is_none() && !probe_digest.model.trim().is_empty() {
        Some(probe_digest.model.clone())
    } else {
        None
    };

    let llm_client = Arc::new(
        OpenAiClient::new(cfg.llm.base_url.clone(), cfg.llm.api_key.clone())
            .context("failed to initialize LLM HTTP client")?,
    );
    let resolution = resolve_or_list_models(
        llm_client.as_ref(),
        cfg.llm.model.as_deref(),
        preferred_model.as_deref(),
        &cfg.llm.base_url,
        false, // Learn mode does not use vision tools; skip /tokenize vision probe.
    )
    .await
    .context("failed to resolve model from LLM server")?;

    let (initial_model_id, initial_max_model_len, initial_models) = match resolution {
        ModelResolution::Resolved(info) => (info.id, info.max_model_len, None),
        ModelResolution::Choose(models) => (String::new(), None, Some(models)),
    };

    let max_context_tokens = cfg.agent.max_context_tokens.or(initial_max_model_len);
    let budget = digest_char_budget(max_context_tokens);
    let digest = if budget != digest_char_budget(cfg.agent.max_context_tokens) {
        build_session_digest(&session_dir, budget)
            .context("failed to build budgeted session digest for `agent learn`")?
    } else {
        probe_digest
    };

    let skill_workspace = if digest.workspace.is_dir() {
        digest.workspace.clone()
    } else {
        preferred_workspace.clone()
    };
    let skills = Arc::new(SkillRegistry::discover(
        &skill_workspace,
        cfg.skills.user_dir.as_deref(),
        &cfg.skills.extra_dirs,
    ));

    let existing_slugs = list_existing_lesson_slugs(&cfg.lessons.dir);
    let learn_system_prompt =
        build_learn_system_prompt(&skills, &cfg.lessons.dir, &existing_slugs);
    let initial_submission = build_learn_initial_prompt(&digest, focus_prompt.as_deref());
    let lesson_writer = Arc::new(LessonWriter::new(
        cfg.lessons.dir.clone(),
        digest.session_id.clone(),
        digest.workspace.clone(),
    ));

    let agent_opts = AgentOptions {
        model: initial_model_id,
        system_prompt: learn_system_prompt,
        temperature: cfg.llm.temperature,
        max_tokens: cfg.llm.max_tokens,
        max_turns: cfg.agent.max_turns,
        allow_network: false,
        max_context_tokens,
        compact_threshold_ratio: cfg.agent.compact_threshold_ratio,
        subagent_max_turns: None,
        vision_enabled: false,
        image_limits: cfg.agent.image_limits,
        max_images_in_context: cfg.agent.max_images_in_context,
        non_interactive: false,
        idle_nudge_limit: DEFAULT_IDLE_NUDGE_LIMIT,
        auto_title: false,
        title_model: None,
        learn_mode: true,
        retry_policy: agent::llm::RetryPolicy::default(),
    };

    let workspace_display = format!("learn:{}", digest.session_id);
    let _ = run_tui(TuiLaunchConfig {
        llm: llm_client,
        bash: Arc::new(NoopToolExecutor),
        ro_bash: None,
        fs_tools: None,
        webfetch: None,
        skills,
        lesson_writer: Some(lesson_writer),
        initial_submission: Some(initial_submission),
        agent_opts,
        vision_override: Some(false),
        max_context_override: cfg.agent.max_context_tokens,
        initial_models,
        pending_resume: None,
        base_url: cfg.llm.base_url,
        workspace: skill_workspace,
        workspace_display,
        reasoning_expanded: cfg.ui.reasoning_expanded,
        session_store: Arc::new(NoopSessionStore),
        resumed_session: None,
        broker: None,
        resume_spec: ResumeCommandSpec::default(),
        terminal_guard,
    })
    .await?;

    Ok(())
}

fn shell_quote_path(path: &std::path::Path) -> String {
    let s = path.display().to_string();
    if s.bytes()
        .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'-' | b'_' | b'.' | b'+' | b':'))
    {
        s
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}
