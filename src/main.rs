use std::sync::Arc;

use anyhow::Context;
use clap::Parser;

use agent::agent::AgentOptions;
use agent::config::{AppConfig, CliArgs};
use agent::fs_tools::WorkspaceFsTools;
use agent::llm::{OpenAiClient, resolve_model_info};
use agent::sandbox::SandboxHost;
use agent::sandbox::worker::{WORKER_ARG, run_worker_and_exit};
use agent::skills::SkillRegistry;
use agent::tui::{TuiLaunchConfig, run_tui};
use agent::webfetch::{HostWebFetcher, WebFetcher};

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

        let model_info = resolve_model_info(
            llm_client.as_ref(),
            cfg.llm.model.as_deref(),
            &cfg.llm.base_url,
        )
        .await
        .context("failed to resolve model from LLM server")?;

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
            .or(model_info.supports_vision)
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

        let max_context_tokens = cfg.agent.max_context_tokens.or(model_info.max_model_len);

        let agent_opts = AgentOptions {
            model: model_info.id,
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
        };

        run_tui(TuiLaunchConfig {
            llm: llm_client,
            bash,
            ro_bash: ro_sandbox,
            fs_tools,
            webfetch,
            skills,
            agent_opts,
            base_url: cfg.llm.base_url,
            workspace_display: cfg.workspace.display().to_string(),
            reasoning_expanded: cfg.ui.reasoning_expanded,
        })
        .await
    })
}
