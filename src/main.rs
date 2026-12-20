use std::sync::Arc;

use anyhow::Context;
use clap::Parser;

use agent::agent::AgentOptions;
use agent::config::{AppConfig, CliArgs};
use agent::llm::{OpenAiClient, resolve_model};
use agent::sandbox::SandboxHost;
use agent::sandbox::worker::{WORKER_ARG, run_worker_and_exit};
use agent::skills::SkillRegistry;
use agent::tui::run_tui;

fn main() -> anyhow::Result<()> {
    // CRITICAL: Intercept the hidden Linux namespace worker BEFORE starting Tokio or spawning
    // any background threads, because unshare(CLONE_NEWUSER) requires a single-threaded process.
    if std::env::args_os().nth(1).is_some_and(|a| a == WORKER_ARG) {
        run_worker_and_exit();
    }

    let cli = CliArgs::parse();
    let mut cfg = AppConfig::load(&cli).context("failed to load configuration")?;

    let skills = Arc::new(SkillRegistry::discover(
        &cfg.workspace,
        cfg.skills.user_dir.as_deref(),
        &cfg.skills.extra_dirs,
    ));
    cfg.sandbox.ro_bind_targets = skills.sandbox_ro_mounts();

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .context("failed to initialize tokio runtime")?;

    rt.block_on(async move {
        let llm_client = Arc::new(
            OpenAiClient::new(cfg.llm.base_url.clone(), cfg.llm.api_key.clone())
                .context("failed to initialize LLM HTTP client")?,
        );

        let model = resolve_model(
            llm_client.as_ref(),
            cfg.llm.model.as_deref(),
            &cfg.llm.base_url,
        )
        .await
        .context("failed to resolve model from LLM server")?;

        let sandbox = Arc::new(
            SandboxHost::new(cfg.workspace.clone(), cfg.sandbox.clone())
                .context("failed to initialize native Linux sandbox")?,
        );

        let agent_opts = AgentOptions {
            model,
            system_prompt: cfg.llm.system_prompt,
            temperature: cfg.llm.temperature,
            max_tokens: cfg.llm.max_tokens,
            max_turns: cfg.agent.max_turns,
            allow_network: cfg.sandbox.allow_network,
        };

        run_tui(
            llm_client,
            sandbox,
            skills,
            agent_opts,
            cfg.llm.base_url,
            cfg.workspace.display().to_string(),
            cfg.ui.reasoning_expanded,
        )
        .await
    })
}
