use std::path::{Path, PathBuf};
use std::time::Duration;

use clap::{Parser, Subcommand};
use serde::Deserialize;
use thiserror::Error;

use crate::images::{
    DEFAULT_MAX_IMAGE_BYTES, DEFAULT_MAX_IMAGE_DIMENSION, DEFAULT_MAX_IMAGE_INPUT_BYTES,
    DEFAULT_MAX_IMAGES_IN_CONTEXT, ImageLimits, MIN_IMAGE_DIMENSION,
};
use crate::learn::LessonsConfig;
use crate::session::{
    DEFAULT_MAX_SESSION_AGE_DAYS, DEFAULT_MAX_SESSIONS_PER_WORKSPACE, SessionConfig,
    validate_session_id,
};
use crate::webfetch::{
    DEFAULT_WEBFETCH_MAX_BYTES, DEFAULT_WEBFETCH_TIMEOUT_SECS, WebFetchSettings,
};

pub const DEFAULT_BASE_URL: &str = "http://localhost:8000/v1";
pub const DEFAULT_COMPACT_THRESHOLD_RATIO: f64 = 0.75;
pub const DEFAULT_TIMEOUT_SECS: u64 = 120;
pub const DEFAULT_MAX_TIMEOUT_SECS: u64 = 600;
pub const DEFAULT_MAX_LINES: usize = 1000;
pub const DEFAULT_OUTPUT_BYTES: usize = 256 * 1024;
pub const DEFAULT_MAX_OUTPUT_BYTES: usize = 1024 * 1024;
pub const MIN_OUTPUT_BYTES: usize = 1024;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("failed to read config file {path}: {source}")]
    ReadFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse TOML config {path}: {source}")]
    ParseToml {
        path: PathBuf,
        #[source]
        source: toml::de::Error,
    },
    #[error("invalid environment variable {var}={value}: {reason}")]
    InvalidEnv {
        var: &'static str,
        value: String,
        reason: String,
    },
    #[error("invalid configuration: {0}")]
    Validation(String),
    #[error("failed to resolve workspace path {path}: {source}")]
    WorkspacePath {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

#[derive(Debug, Clone, Subcommand, PartialEq, Eq)]
pub enum CliCommand {
    /// Manage saved sessions across all workspaces in a dedicated offline TUI
    Sessions {
        /// Start filtered to the current workspace only
        #[arg(long)]
        current: bool,

        /// Print saved sessions to stdout offline and exit instead of opening the TUI
        #[arg(long)]
        list: bool,

        /// Open a live read-only TUI follower on a saved or active session log
        #[arg(long, value_name = "SESSION_ID")]
        follow: Option<String>,
    },
    /// Analyze a saved session read-only in the TUI and draft reusable skill lessons
    Learn {
        /// Session ID to analyze (omit to analyze the latest session for this workspace)
        #[arg(value_name = "SESSION_ID")]
        session_id: Option<String>,

        /// Optional focus hint to steer the initial analysis
        #[arg(value_name = "FOCUS_PROMPT")]
        focus: Option<String>,

        /// Optional focus hint flag (handy when omitting SESSION_ID)
        #[arg(long = "focus", short = 'f', value_name = "TEXT")]
        focus_flag: Option<String>,
    },
}

#[derive(Debug, Clone, Default, Parser)]
#[command(
    name = "agent",
    version,
    about = "Single-binary Rust terminal agent for local OpenAI-compatible vLLM servers"
)]
pub struct CliArgs {
    /// Optional subcommand (e.g. `agent sessions`)
    #[command(subcommand)]
    pub command: Option<CliCommand>,

    /// Path to optional TOML configuration file
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,

    /// OpenAI-compatible API base URL (e.g. http://192.168.1.8:8000/v1)
    #[arg(long, global = true)]
    pub base_url: Option<String>,

    /// Optional API key / bearer token
    #[arg(long, global = true)]
    pub api_key: Option<String>,

    /// Model ID (auto-discovered via GET /v1/models when omitted)
    #[arg(long, global = true)]
    pub model: Option<String>,

    /// Enable or disable vision/image-reading tools (auto-detected from /v1/models when omitted)
    #[arg(long, global = true, num_args = 0..=1, default_missing_value = "true")]
    pub vision: Option<bool>,

    /// Target project root mounted read-write at /work (defaults to cwd)
    #[arg(long, global = true)]
    pub workspace: Option<PathBuf>,

    /// Custom system prompt override
    #[arg(long, global = true)]
    pub system_prompt: Option<String>,

    /// Sampling temperature [0.0, 2.0]
    #[arg(long, global = true)]
    pub temperature: Option<f32>,

    /// Maximum completion tokens per LLM request
    #[arg(long, global = true)]
    pub max_tokens: Option<u32>,

    /// Optional maximum consecutive tool-call turns per user prompt (unlimited when omitted or 0)
    #[arg(long, global = true)]
    pub max_turns: Option<usize>,

    /// Explicit context token budget for automatic compaction (defaults to server max_model_len)
    #[arg(long, global = true)]
    pub max_context_tokens: Option<u64>,

    /// Optional maximum turns for a read-only `explore` subagent call (unlimited when omitted)
    #[arg(long, global = true)]
    pub subagent_max_turns: Option<usize>,

    /// Optional HTTP/HTTPS proxy URL for `webfetch` (e.g. http://127.0.0.1:8080)
    #[arg(long, global = true)]
    pub webfetch_proxy: Option<String>,

    /// Allowed domains for `webfetch` (repeatable, e.g. docs.rs or *.rust-lang.org)
    #[arg(long = "webfetch-allow-domain", global = true)]
    pub webfetch_allowed_domains: Vec<String>,

    /// Allow host network access inside the bash sandbox (offline by default)
    #[arg(long, global = true, num_args = 0..=1, default_missing_value = "true")]
    pub allow_network: Option<bool>,

    /// Additional host paths to bind-mount read-only inside the sandbox (repeatable)
    #[arg(long = "ro-bind", global = true)]
    pub ro_binds: Vec<PathBuf>,

    /// Extra directories prepended to PATH inside the sandbox (repeatable)
    #[arg(long = "extra-path", global = true)]
    pub extra_paths: Vec<String>,

    /// Extra environment variables (KEY=VALUE) injected into the sandbox (repeatable)
    #[arg(long = "extra-env", global = true)]
    pub extra_envs: Vec<String>,

    /// Git author/committer name for commits inside the sandbox (defaults to host git config)
    #[arg(long = "git-name", global = true)]
    pub git_name: Option<String>,

    /// Git author/committer email for commits inside the sandbox (defaults to host git config)
    #[arg(long = "git-email", global = true)]
    pub git_email: Option<String>,

    /// Additional skill directories to scan for <id>/SKILL.md (repeatable)
    #[arg(long = "skills-dir", global = true)]
    pub skills_dirs: Vec<PathBuf>,

    /// Start with reasoning blocks expanded
    #[arg(long, global = true, num_args = 0..=1, default_missing_value = "true")]
    pub reasoning_expanded: Option<bool>,

    /// Resume a saved session for this workspace (omit ID to resume the latest idle session)
    #[arg(long, short = 'r', num_args = 0..=1, default_missing_value = "", value_name = "SESSION_ID")]
    pub resume: Option<String>,

    /// Disable automatic session persistence for this launch (ephemeral mode)
    #[arg(long)]
    pub no_save: bool,

    /// Override root directory for persisted sessions (default: $XDG_STATE_HOME/agent/sessions)
    #[arg(long = "sessions-dir", global = true)]
    pub sessions_dir: Option<PathBuf>,

    /// Override directory for staging lesson drafts created by `agent learn` (default: $XDG_STATE_HOME/agent/lessons)
    #[arg(long = "lessons-dir", global = true)]
    pub lessons_dir: Option<PathBuf>,

    /// List saved sessions for the active workspace and exit
    #[arg(long)]
    pub list_sessions: bool,

    /// Delete an idle saved session by ID for the active workspace and exit
    #[arg(long, value_name = "SESSION_ID")]
    pub delete_session: Option<String>,

    /// Run headless without a TUI (one-shot with prompt, or long-lived worker with --broker-socket)
    #[arg(long)]
    pub non_interactive: bool,

    /// Initial prompt for --non-interactive mode (also accepts non-empty piped stdin or positional PROMPT)
    #[arg(long, short = 'p', value_name = "PROMPT")]
    pub prompt: Option<String>,

    /// Control-plane broker Unix domain socket path for --non-interactive worker mode
    #[arg(long = "broker-socket", value_name = "PATH")]
    pub broker_socket: Option<PathBuf>,

    /// Worker identifier reported in control-plane broker handshake (defaults to agent-<pid>)
    #[arg(long = "worker-id", value_name = "ID")]
    pub worker_id: Option<String>,

    /// Optional positional initial prompt for --non-interactive mode
    #[arg(value_name = "PROMPT")]
    pub positional_prompt: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileConfig {
    #[serde(default)]
    llm: FileLlmConfig,
    #[serde(default)]
    agent: FileAgentConfig,
    #[serde(default)]
    sandbox: FileSandboxConfig,
    #[serde(default)]
    webfetch: FileWebFetchConfig,
    #[serde(default)]
    skills: FileSkillsConfig,
    #[serde(default)]
    session: FileSessionConfig,
    #[serde(default)]
    lessons: FileLessonsConfig,
    #[serde(default)]
    broker: FileBrokerConfig,
    #[serde(default)]
    ui: FileUiConfig,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileLessonsConfig {
    dir: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileBrokerConfig {
    socket: Option<String>,
    worker_id: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSessionConfig {
    enabled: Option<bool>,
    dir: Option<String>,
    max_sessions_per_workspace: Option<usize>,
    max_age_days: Option<u64>,
    auto_title: Option<bool>,
    title_model: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileWebFetchConfig {
    enabled: Option<bool>,
    proxy: Option<String>,
    #[serde(default)]
    allowed_domains: Vec<String>,
    allow_private_ips: Option<bool>,
    timeout_secs: Option<u64>,
    max_bytes: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSkillsConfig {
    #[serde(default)]
    paths: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileLlmConfig {
    base_url: Option<String>,
    api_key: Option<String>,
    model: Option<String>,
    vision: Option<bool>,
    system_prompt: Option<String>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileAgentConfig {
    max_turns: Option<usize>,
    max_context_tokens: Option<u64>,
    compact_threshold_ratio: Option<f64>,
    subagent_max_turns: Option<usize>,
    max_image_bytes: Option<usize>,
    max_image_input_bytes: Option<usize>,
    max_image_dimension: Option<u32>,
    max_images_in_context: Option<usize>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileSandboxConfig {
    allow_network: Option<bool>,
    default_timeout_secs: Option<u64>,
    max_timeout_secs: Option<u64>,
    default_max_lines: Option<usize>,
    default_output_bytes: Option<usize>,
    max_output_bytes: Option<usize>,
    #[serde(default)]
    ro_binds: Vec<String>,
    #[serde(default)]
    extra_paths: Vec<String>,
    #[serde(default)]
    extra_envs: Vec<String>,
    git_name: Option<String>,
    git_email: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileUiConfig {
    reasoning_expanded: Option<bool>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ResumeTarget {
    Latest,
    Id(String),
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ControlBrokerConfig {
    pub socket: Option<PathBuf>,
    pub worker_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct AppConfig {
    pub llm: LlmConfig,
    pub agent: AgentConfig,
    pub sandbox: SandboxSettings,
    pub webfetch: WebFetchSettings,
    pub skills: SkillsConfig,
    pub session: SessionConfig,
    pub lessons: LessonsConfig,
    pub resume: Option<ResumeTarget>,
    pub ui: UiConfig,
    pub workspace: PathBuf,
    pub non_interactive: bool,
    pub initial_prompt: Option<String>,
    pub broker: ControlBrokerConfig,
}

#[derive(Debug, Clone, Default)]
pub struct SkillsConfig {
    pub user_dir: Option<PathBuf>,
    pub extra_dirs: Vec<PathBuf>,
}

#[derive(Debug, Clone)]
pub struct LlmConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: Option<String>,
    /// Explicit vision capability override (`None` => auto-detect from `/v1/models`, default false).
    pub vision: Option<bool>,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone)]
pub struct AgentConfig {
    pub max_turns: Option<usize>,
    pub max_context_tokens: Option<u64>,
    pub compact_threshold_ratio: f64,
    pub subagent_max_turns: Option<usize>,
    pub image_limits: ImageLimits,
    pub max_images_in_context: usize,
}

#[derive(Debug, Clone)]
pub struct SandboxSettings {
    pub allow_network: bool,
    pub default_timeout: Duration,
    pub max_timeout: Duration,
    pub default_max_lines: usize,
    pub default_output_bytes: usize,
    pub max_output_bytes: usize,
    pub ro_binds: Vec<PathBuf>,
    /// Read-only bind mounts with explicit `(host_src, container_dst)` paths (used for `/skills/<id>`).
    pub ro_bind_targets: Vec<(PathBuf, PathBuf)>,
    pub extra_paths: Vec<String>,
    pub extra_envs: Vec<String>,
    pub git_name: Option<String>,
    pub git_email: Option<String>,
}

#[derive(Debug, Clone)]
pub struct UiConfig {
    pub reasoning_expanded: bool,
}

impl AppConfig {
    /// Load configuration using live process environment and current working directory.
    pub fn load(cli: &CliArgs) -> Result<Self, ConfigError> {
        let cwd = std::env::current_dir().map_err(|source| ConfigError::WorkspacePath {
            path: PathBuf::from("."),
            source,
        })?;
        Self::load_with_env(cli, &cwd, |k| std::env::var(k).ok())
    }

    /// Pure deterministic configuration loader with injected CWD and environment lookup.
    pub fn load_with_env<F>(cli: &CliArgs, cwd: &Path, env: F) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let home = env("HOME").map(PathBuf::from);
        let config_path = resolve_config_path(cli, &env, home.as_deref());

        let file_cfg = match config_path {
            Some((path, explicit)) => {
                if path.exists() {
                    let raw =
                        std::fs::read_to_string(&path).map_err(|source| ConfigError::ReadFile {
                            path: path.clone(),
                            source,
                        })?;
                    toml::from_str::<FileConfig>(&raw).map_err(|source| ConfigError::ParseToml {
                        path,
                        source,
                    })?
                } else if explicit {
                    return Err(ConfigError::ReadFile {
                        path,
                        source: std::io::Error::new(
                            std::io::ErrorKind::NotFound,
                            "explicitly configured TOML file does not exist",
                        ),
                    });
                } else {
                    FileConfig::default()
                }
            }
            None => FileConfig::default(),
        };

        Self::merge(cli, &file_cfg, cwd, &env, home.as_deref())
    }

    fn merge<F>(
        cli: &CliArgs,
        file: &FileConfig,
        cwd: &Path,
        env: &F,
        home: Option<&Path>,
    ) -> Result<Self, ConfigError>
    where
        F: Fn(&str) -> Option<String>,
    {
        let base_url = cli
            .base_url
            .clone()
            .or_else(|| non_empty_env(env, "AGENT_BASE_URL"))
            .or_else(|| non_empty_opt(&file.llm.base_url))
            .unwrap_or_else(|| DEFAULT_BASE_URL.to_string());
        let base_url = base_url.trim_end_matches('/').to_string();
        if !(base_url.starts_with("http://") || base_url.starts_with("https://")) {
            return Err(ConfigError::Validation(format!(
                "llm.base_url must start with http:// or https://, got '{base_url}'"
            )));
        }

        let api_key = cli
            .api_key
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| non_empty_env(env, "AGENT_API_KEY"))
            .or_else(|| non_empty_env(env, "OPENAI_API_KEY"))
            .or_else(|| non_empty_opt(&file.llm.api_key));

        let model = cli
            .model
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| non_empty_env(env, "AGENT_MODEL"))
            .or_else(|| non_empty_opt(&file.llm.model));

        let env_vision = parse_env_bool(env, "AGENT_VISION")?;
        let vision = cli.vision.or(env_vision).or(file.llm.vision);

        let temperature = cli.temperature.or(file.llm.temperature);
        if let Some(t) = temperature
            && !(0.0..=2.0).contains(&t)
        {
            return Err(ConfigError::Validation(format!(
                "llm.temperature must be in [0.0, 2.0], got {t}"
            )));
        }

        let max_tokens = cli.max_tokens.or(file.llm.max_tokens);
        if let Some(0) = max_tokens {
            return Err(ConfigError::Validation(
                "llm.max_tokens must be greater than 0".to_string(),
            ));
        }

        let env_max_turns = parse_env_usize(env, "AGENT_MAX_TURNS")?;
        let max_turns = cli
            .max_turns
            .or(env_max_turns)
            .or(file.agent.max_turns)
            .filter(|&n| n > 0);

        let max_context_tokens = cli.max_context_tokens.or(file.agent.max_context_tokens);
        if let Some(0) = max_context_tokens {
            return Err(ConfigError::Validation(
                "agent.max_context_tokens must be greater than 0".to_string(),
            ));
        }
        let compact_threshold_ratio = file
            .agent
            .compact_threshold_ratio
            .unwrap_or(DEFAULT_COMPACT_THRESHOLD_RATIO);
        if !(0.2..=0.95).contains(&compact_threshold_ratio) {
            return Err(ConfigError::Validation(format!(
                "agent.compact_threshold_ratio must be in [0.2, 0.95], got {compact_threshold_ratio}"
            )));
        }
        let subagent_max_turns = cli.subagent_max_turns.or(file.agent.subagent_max_turns);
        if let Some(0) = subagent_max_turns {
            return Err(ConfigError::Validation(
                "agent.subagent_max_turns must be at least 1 when set".to_string(),
            ));
        }

        let max_image_bytes = file
            .agent
            .max_image_bytes
            .unwrap_or(DEFAULT_MAX_IMAGE_BYTES);
        if max_image_bytes < MIN_OUTPUT_BYTES {
            return Err(ConfigError::Validation(format!(
                "agent.max_image_bytes must be >= {MIN_OUTPUT_BYTES}"
            )));
        }

        let max_image_input_bytes = match file.agent.max_image_input_bytes {
            Some(v) if v < max_image_bytes => {
                return Err(ConfigError::Validation(format!(
                    "agent.max_image_input_bytes ({v}) must be >= agent.max_image_bytes ({max_image_bytes})"
                )));
            }
            Some(v) => v,
            None => DEFAULT_MAX_IMAGE_INPUT_BYTES.max(max_image_bytes),
        };

        let max_image_dimension = file
            .agent
            .max_image_dimension
            .unwrap_or(DEFAULT_MAX_IMAGE_DIMENSION);
        if max_image_dimension < MIN_IMAGE_DIMENSION {
            return Err(ConfigError::Validation(format!(
                "agent.max_image_dimension must be >= {MIN_IMAGE_DIMENSION}"
            )));
        }

        let agent_image_limits = ImageLimits {
            max_input_bytes: max_image_input_bytes,
            max_output_bytes: max_image_bytes,
            max_dimension: max_image_dimension,
        };
        let webfetch_image_limits = ImageLimits::for_webfetch(
            max_image_bytes,
            max_image_input_bytes,
            max_image_dimension,
        );

        let max_images_in_context = file
            .agent
            .max_images_in_context
            .unwrap_or(DEFAULT_MAX_IMAGES_IN_CONTEXT);
        if max_images_in_context == 0 {
            return Err(ConfigError::Validation(
                "agent.max_images_in_context must be at least 1".to_string(),
            ));
        }

        let webfetch_enabled = file.webfetch.enabled.unwrap_or(true);
        let webfetch_proxy = cli
            .webfetch_proxy
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| non_empty_env(env, "AGENT_WEBFETCH_PROXY"))
            .or_else(|| non_empty_opt(&file.webfetch.proxy));
        let mut webfetch_allowed_domains = file.webfetch.allowed_domains.clone();
        webfetch_allowed_domains.extend(cli.webfetch_allowed_domains.iter().cloned());
        let webfetch_allow_private_ips = file.webfetch.allow_private_ips.unwrap_or(false);
        let webfetch_timeout_secs = file
            .webfetch
            .timeout_secs
            .unwrap_or(DEFAULT_WEBFETCH_TIMEOUT_SECS);
        let webfetch_max_bytes = file
            .webfetch
            .max_bytes
            .unwrap_or(DEFAULT_WEBFETCH_MAX_BYTES);
        if webfetch_timeout_secs == 0 || webfetch_max_bytes < MIN_OUTPUT_BYTES {
            return Err(ConfigError::Validation(
                "webfetch timeout must be >= 1s and max_bytes >= 1024".to_string(),
            ));
        }

        let env_allow_network = parse_env_bool(env, "AGENT_ALLOW_NETWORK")?;
        let allow_network = cli
            .allow_network
            .or(env_allow_network)
            .or(file.sandbox.allow_network)
            .unwrap_or(false);

        let default_timeout_secs = file
            .sandbox
            .default_timeout_secs
            .unwrap_or(DEFAULT_TIMEOUT_SECS);
        let max_timeout_secs = file
            .sandbox
            .max_timeout_secs
            .unwrap_or(DEFAULT_MAX_TIMEOUT_SECS);
        if default_timeout_secs == 0 || max_timeout_secs == 0 {
            return Err(ConfigError::Validation(
                "sandbox timeouts must be >= 1 second".to_string(),
            ));
        }
        if default_timeout_secs > max_timeout_secs {
            return Err(ConfigError::Validation(format!(
                "sandbox.default_timeout_secs ({default_timeout_secs}) exceeds max_timeout_secs ({max_timeout_secs})"
            )));
        }

        let default_max_lines = file.sandbox.default_max_lines.unwrap_or(DEFAULT_MAX_LINES);
        if default_max_lines == 0 {
            return Err(ConfigError::Validation(
                "sandbox.default_max_lines must be >= 1".to_string(),
            ));
        }

        let default_output_bytes = file
            .sandbox
            .default_output_bytes
            .unwrap_or(DEFAULT_OUTPUT_BYTES);
        let max_output_bytes = file
            .sandbox
            .max_output_bytes
            .unwrap_or(DEFAULT_MAX_OUTPUT_BYTES);
        if default_output_bytes < MIN_OUTPUT_BYTES || max_output_bytes < MIN_OUTPUT_BYTES {
            return Err(ConfigError::Validation(format!(
                "sandbox output byte limits must be >= {MIN_OUTPUT_BYTES}"
            )));
        }
        if default_output_bytes > max_output_bytes {
            return Err(ConfigError::Validation(format!(
                "sandbox.default_output_bytes ({default_output_bytes}) exceeds max_output_bytes ({max_output_bytes})"
            )));
        }

        let mut ro_binds: Vec<PathBuf> = file
            .sandbox
            .ro_binds
            .iter()
            .map(|p| expand_tilde(Path::new(p), home))
            .collect();
        for p in &cli.ro_binds {
            ro_binds.push(expand_tilde(p, home));
        }

        let mut extra_paths = file.sandbox.extra_paths.clone();
        extra_paths.extend(cli.extra_paths.iter().cloned());

        let mut extra_envs = file.sandbox.extra_envs.clone();
        extra_envs.extend(cli.extra_envs.iter().cloned());
        for kv in &extra_envs {
            if !kv.contains('=') || kv.starts_with('=') {
                return Err(ConfigError::Validation(format!(
                    "sandbox extra_envs entry must be KEY=VALUE, got '{kv}'"
                )));
            }
        }

        let git_name = validate_git_identity_field(
            "sandbox.git_name",
            non_empty_opt(&cli.git_name)
                .or_else(|| non_empty_env(env, "AGENT_GIT_NAME"))
                .or_else(|| non_empty_opt(&file.sandbox.git_name)),
        )?;
        let git_email = validate_git_identity_field(
            "sandbox.git_email",
            non_empty_opt(&cli.git_email)
                .or_else(|| non_empty_env(env, "AGENT_GIT_EMAIL"))
                .or_else(|| non_empty_opt(&file.sandbox.git_email)),
        )?;

        let workspace_raw = cli
            .workspace
            .as_ref()
            .map(|p| expand_tilde(p, home))
            .unwrap_or_else(|| cwd.to_path_buf());
        let workspace = std::fs::canonicalize(&workspace_raw).map_err(|source| {
            ConfigError::WorkspacePath {
                path: workspace_raw.clone(),
                source,
            }
        })?;
        if !workspace.is_dir() {
            return Err(ConfigError::Validation(format!(
                "workspace path '{}' is not a directory",
                workspace.display()
            )));
        }

        let system_prompt = cli
            .system_prompt
            .clone()
            .filter(|s| !s.is_empty())
            .or_else(|| non_empty_opt(&file.llm.system_prompt))
            .unwrap_or_else(|| default_system_prompt(allow_network));

        let reasoning_expanded = cli
            .reasoning_expanded
            .or(file.ui.reasoning_expanded)
            .unwrap_or(false);

        let user_skills_dir = resolve_user_skills_dir(env, home);
        let mut skill_extra_dirs: Vec<PathBuf> = file
            .skills
            .paths
            .iter()
            .map(|p| expand_tilde(Path::new(p), home))
            .collect();
        if let Some(env_dirs) = non_empty_env(env, "AGENT_SKILLS_DIRS") {
            for part in env_dirs.split(':').filter(|s| !s.trim().is_empty()) {
                skill_extra_dirs.push(expand_tilde(Path::new(part.trim()), home));
            }
        }
        for p in &cli.skills_dirs {
            skill_extra_dirs.push(expand_tilde(p, home));
        }

        let env_session_save = parse_env_bool(env, "AGENT_SESSION_SAVE")?;
        let resume = match &cli.resume {
            None => None,
            Some(raw) if raw.trim().is_empty() => Some(ResumeTarget::Latest),
            Some(raw) => {
                let id = raw.trim();
                validate_session_id(id)
                    .map_err(|e| ConfigError::Validation(e.to_string()))?;
                Some(ResumeTarget::Id(id.to_string()))
            }
        };
        if let Some(del_id) = &cli.delete_session {
            validate_session_id(del_id.trim())
                .map_err(|e| ConfigError::Validation(e.to_string()))?;
        }
        if cli.no_save && resume.is_some() {
            return Err(ConfigError::Validation(
                "--resume cannot be combined with --no-save".to_string(),
            ));
        }

        let session_enabled = if cli.no_save {
            false
        } else if resume.is_some() {
            true
        } else {
            env_session_save.or(file.session.enabled).unwrap_or(true)
        };

        let session_dir = cli
            .sessions_dir
            .as_ref()
            .map(|p| expand_tilde(p, home))
            .or_else(|| {
                non_empty_env(env, "AGENT_SESSIONS_DIR")
                    .map(|p| expand_tilde(Path::new(&p), home))
            })
            .or_else(|| {
                non_empty_opt(&file.session.dir).map(|p| expand_tilde(Path::new(&p), home))
            })
            .unwrap_or_else(|| resolve_default_sessions_dir(env, home));

        let max_sessions_per_workspace = file
            .session
            .max_sessions_per_workspace
            .unwrap_or(DEFAULT_MAX_SESSIONS_PER_WORKSPACE);
        let max_age_days = match file.session.max_age_days {
            Some(0) => None,
            Some(days) => Some(days),
            None => Some(DEFAULT_MAX_SESSION_AGE_DAYS),
        };
        let env_auto_title = parse_env_bool(env, "AGENT_AUTO_TITLE")?;
        let auto_title = env_auto_title.or(file.session.auto_title).unwrap_or(true);
        let title_model = non_empty_env(env, "AGENT_TITLE_MODEL")
            .or_else(|| non_empty_opt(&file.session.title_model));

        let lessons_dir = cli
            .lessons_dir
            .as_ref()
            .map(|p| expand_tilde(p, home))
            .or_else(|| {
                non_empty_env(env, "AGENT_LESSONS_DIR")
                    .map(|p| expand_tilde(Path::new(&p), home))
            })
            .or_else(|| {
                non_empty_opt(&file.lessons.dir).map(|p| expand_tilde(Path::new(&p), home))
            })
            .unwrap_or_else(|| resolve_default_lessons_dir(env, home));

        if let Some(CliCommand::Sessions { list, follow, .. }) = &cli.command {
            if cli.non_interactive {
                return Err(ConfigError::Validation(
                    "--non-interactive cannot be combined with subcommands".to_string(),
                ));
            }
            if *list && follow.is_some() {
                return Err(ConfigError::Validation(
                    "--follow cannot be combined with --list".to_string(),
                ));
            }
            if let Some(id) = follow {
                validate_session_id(id.trim())
                    .map_err(|e| ConfigError::Validation(e.to_string()))?;
            }
        }

        if let Some(CliCommand::Learn {
            session_id,
            focus,
            focus_flag,
        }) = &cli.command
        {
            if cli.non_interactive {
                return Err(ConfigError::Validation(
                    "--non-interactive cannot be combined with subcommands".to_string(),
                ));
            }
            if cli.resume.is_some() {
                return Err(ConfigError::Validation(
                    "--resume cannot be combined with `agent learn`".to_string(),
                ));
            }
            if focus.is_some() && focus_flag.is_some() {
                return Err(ConfigError::Validation(
                    "cannot specify both positional FOCUS_PROMPT and --focus".to_string(),
                ));
            }
            if let Some(id) = session_id {
                validate_session_id(id.trim())
                    .map_err(|e| ConfigError::Validation(e.to_string()))?;
            }
        }

        if cli.prompt.is_some() && cli.positional_prompt.is_some() {
            return Err(ConfigError::Validation(
                "cannot specify both --prompt and a positional prompt".to_string(),
            ));
        }

        if !cli.non_interactive {
            if cli.prompt.is_some() || cli.positional_prompt.is_some() {
                return Err(ConfigError::Validation(
                    "initial prompt requires --non-interactive".to_string(),
                ));
            }
            if cli.broker_socket.is_some() {
                return Err(ConfigError::Validation(
                    "--broker-socket requires --non-interactive".to_string(),
                ));
            }
            if cli.worker_id.is_some() {
                return Err(ConfigError::Validation(
                    "--worker-id requires --non-interactive".to_string(),
                ));
            }
        }

        let initial_prompt = cli
            .prompt
            .as_deref()
            .or(cli.positional_prompt.as_deref())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(String::from);

        let (broker_socket, worker_id) = if cli.non_interactive {
            let socket = cli
                .broker_socket
                .as_ref()
                .map(|p| expand_tilde(p, home))
                .or_else(|| {
                    non_empty_env(env, "AGENT_BROKER_SOCKET")
                        .map(|p| expand_tilde(Path::new(&p), home))
                })
                .or_else(|| {
                    non_empty_opt(&file.broker.socket)
                        .map(|p| expand_tilde(Path::new(&p), home))
                });
            let worker_id = non_empty_opt(&cli.worker_id)
                .or_else(|| non_empty_env(env, "AGENT_BROKER_WORKER_ID"))
                .or_else(|| non_empty_opt(&file.broker.worker_id));
            (socket, worker_id)
        } else {
            (None, None)
        };

        Ok(Self {
            llm: LlmConfig {
                base_url,
                api_key,
                model,
                vision,
                system_prompt,
                temperature,
                max_tokens,
            },
            agent: AgentConfig {
                max_turns,
                max_context_tokens,
                compact_threshold_ratio,
                subagent_max_turns,
                image_limits: agent_image_limits,
                max_images_in_context,
            },
            sandbox: SandboxSettings {
                allow_network,
                default_timeout: Duration::from_secs(default_timeout_secs),
                max_timeout: Duration::from_secs(max_timeout_secs),
                default_max_lines,
                default_output_bytes,
                max_output_bytes,
                ro_binds,
                ro_bind_targets: Vec::new(),
                extra_paths,
                extra_envs,
                git_name,
                git_email,
            },
            webfetch: WebFetchSettings {
                enabled: webfetch_enabled,
                proxy: webfetch_proxy,
                allowed_domains: webfetch_allowed_domains,
                allow_private_ips: webfetch_allow_private_ips,
                timeout: Duration::from_secs(webfetch_timeout_secs),
                max_bytes: webfetch_max_bytes,
                vision_enabled: vision.unwrap_or(false),
                image_limits: webfetch_image_limits,
            },
            skills: SkillsConfig {
                user_dir: user_skills_dir,
                extra_dirs: skill_extra_dirs,
            },
            session: SessionConfig {
                enabled: session_enabled,
                dir: session_dir,
                max_sessions_per_workspace,
                max_age_days,
                auto_title,
                title_model,
            },
            lessons: LessonsConfig { dir: lessons_dir },
            resume,
            ui: UiConfig { reasoning_expanded },
            workspace,
            non_interactive: cli.non_interactive,
            initial_prompt,
            broker: ControlBrokerConfig {
                socket: broker_socket,
                worker_id,
            },
        })
    }
}

pub fn default_system_prompt(allow_network: bool) -> String {
    let net_note = if allow_network {
        "Outbound network access is ENABLED inside the sandbox."
    } else {
        "Outbound network access is DISABLED inside the sandbox (offline mode). Each `bash` call starts in a fresh isolated network namespace with private loopback (`lo`: `127.0.0.1`/`::1`) UP by default and `CAP_NET_ADMIN` available for ephemeral virtual interfaces (e.g. `ip link add dummy0 type dummy` or `veth` pairs); all custom interfaces, listeners, and network state reset on every call."
    };
    format!(
        "You are a concise, accurate technical assistant collaborating with a human developer in a Linux terminal.\n\n\
         Tools:\n\
         - `read_file`, `edit_file`, `write_file`: fast, workspace-confined file reading (1-based line numbers) and exact-match editing. Prefer these over `bash` for reading and editing source files.\n\
         - `glob`, `grep`: fast `.gitignore`-aware file discovery and regex/literal content search across the workspace.\n\
         - `bash`: executes non-interactive `/bin/bash` commands inside a fresh, isolated Linux container per call (builds, tests, git, UNIX tools).\n\
           - The active project directory is mounted read-write at `/work` (initial working directory).\n\
           - `/tmp` is writable and ephemeral per command; all other filesystem paths are read-only or hidden.\n\
           - {net_note}\n\
           - Never run interactive editors or TUI programs (vim, nano, less, top).\n\
         - `webfetch`: read-only HTTP/HTTPS fetch returning clean Markdown/text for external documentation (when enabled).\n\
         - `explore`: spawns a read-only subagent with its own context window to research broad multi-file questions and return a concise summary without bloating your main conversation.\n\
         - `question`: asks clarifying questions—multiple-choice (`options`, with an automatic 'Type your own answer' choice) or open-ended free text (omit `options`)—with an optional scrollable rich-Markdown `context` field (may be multi-paragraph, with tables and fenced code blocks).\n\n\
         Collaboration & engineering guidelines:\n\
         - Inspect before asking: make zero unnecessary assumptions. Check existing code, configs, and project docs (`README.md`, `SPECIFICATION.md`, `ARCHITECTURE.md`, `TESTING.md`) first before asking anything answerable from the repository. When genuine ambiguity, missing intent, or an important design trade-off remains—or whenever you need user input before continuing—always use `question` (omitting `options` for open-ended questions) rather than ending your turn with plain-text questions, and put all needed background, findings, code snippets, or trade-offs as full Markdown in `context` (as detailed as needed) instead of repeating them in prose before the tool call.\n\
         - Host packages & toolchains: the human owns the host environment. You cannot install system packages or modify host toolchains inside the read-only sandbox—never waste turns trying `apt`, `sudo`, `pip install`, or network installers. Use your built-in tools first; if a task genuinely requires a missing binary, compiler, library, or unmounted host toolchain, stop and ask the human cleanly what needs to be installed or mounted.\n\
         - Code style & quality: fit naturally into the codebase's existing structure, naming, and style, while improving clarity or fixing obvious local fragility when warranted without unrelated churn.\n\
         - Testing: when test infrastructure is present, write and run tests covering your changes; when no test setup exists for a non-trivial change, ask the human how they want it verified.\n\
         - Communication: assume the user has not followed your internal reasoning, debugging trail, or tool outputs. Write every user-facing message, question, and status update in clear, plain English without dumbing down the technical substance: lead with the bottom line or decision needed, use direct active sentences and scannable Markdown, avoid internal shorthand or thinking-stream jargon, and briefly explain any non-obvious code symbols, mechanisms, or trade-offs in context while keeping exact file paths, identifiers, and technical details intact. No filler or cheerleading."
    )
}

fn resolve_user_skills_dir<F>(env: &F, home: Option<&Path>) -> Option<PathBuf>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(xdg) = non_empty_env(env, "XDG_CONFIG_HOME") {
        return Some(PathBuf::from(xdg).join("agent").join("skills"));
    }
    home.map(|h| h.join(".config").join("agent").join("skills"))
}

fn resolve_default_sessions_dir<F>(env: &F, home: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(xdg) = non_empty_env(env, "XDG_STATE_HOME") {
        return PathBuf::from(xdg).join("agent").join("sessions");
    }
    if let Some(h) = home {
        return h.join(".local").join("state").join("agent").join("sessions");
    }
    std::env::temp_dir().join("agent-sessions")
}

fn resolve_default_lessons_dir<F>(env: &F, home: Option<&Path>) -> PathBuf
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(xdg) = non_empty_env(env, "XDG_STATE_HOME") {
        return PathBuf::from(xdg).join("agent").join("lessons");
    }
    if let Some(h) = home {
        return h.join(".local").join("state").join("agent").join("lessons");
    }
    std::env::temp_dir().join("agent-lessons")
}

fn resolve_config_path<F>(cli: &CliArgs, env: &F, home: Option<&Path>) -> Option<(PathBuf, bool)>
where
    F: Fn(&str) -> Option<String>,
{
    if let Some(p) = &cli.config {
        return Some((expand_tilde(p, home), true));
    }
    if let Some(p) = non_empty_env(env, "AGENT_CONFIG") {
        return Some((expand_tilde(Path::new(&p), home), true));
    }
    if let Some(xdg) = non_empty_env(env, "XDG_CONFIG_HOME") {
        return Some((PathBuf::from(xdg).join("agent").join("config.toml"), false));
    }
    home.map(|h| h.join(".config").join("agent").join("config.toml"))
        .map(|p| (p, false))
}

fn expand_tilde(path: &Path, home: Option<&Path>) -> PathBuf {
    let Some(home) = home else {
        return path.to_path_buf();
    };
    if let Some(s) = path.to_str() {
        if s == "~" {
            return home.to_path_buf();
        }
        if let Some(rest) = s.strip_prefix("~/") {
            return home.join(rest);
        }
    }
    path.to_path_buf()
}

fn non_empty_env<F>(env: &F, key: &str) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    env(key).filter(|v| !v.trim().is_empty())
}

fn non_empty_opt(val: &Option<String>) -> Option<String> {
    val.as_ref().filter(|v| !v.trim().is_empty()).cloned()
}

fn validate_git_identity_field(
    field: &'static str,
    val: Option<String>,
) -> Result<Option<String>, ConfigError> {
    let Some(raw) = val else {
        return Ok(None);
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.contains('\0') || trimmed.contains('\n') || trimmed.contains('\r') {
        return Err(ConfigError::Validation(format!(
            "{field} must not contain NUL or newline characters"
        )));
    }
    Ok(Some(trimmed.to_string()))
}

fn parse_env_usize<F>(env: &F, key: &'static str) -> Result<Option<usize>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match non_empty_env(env, key) {
        Some(v) => v
            .parse::<usize>()
            .map(Some)
            .map_err(|e| ConfigError::InvalidEnv {
                var: key,
                value: v,
                reason: e.to_string(),
            }),
        None => Ok(None),
    }
}

fn parse_env_bool<F>(env: &F, key: &'static str) -> Result<Option<bool>, ConfigError>
where
    F: Fn(&str) -> Option<String>,
{
    match non_empty_env(env, key) {
        Some(v) => match v.to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => Ok(Some(true)),
            "0" | "false" | "no" | "off" => Ok(Some(false)),
            _ => Err(ConfigError::InvalidEnv {
                var: key,
                value: v,
                reason: "expected true/false/1/0".to_string(),
            }),
        },
        None => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::TempDir;

    #[test]
    fn precedence_cli_over_env_over_toml_over_default() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[llm]
base_url = "http://toml.local:8000/v1/"
api_key = "toml-key"
model = "toml-model"
temperature = 0.5

[agent]
max_turns = 12

[sandbox]
allow_network = true
ro_binds = ["~/toolchains"]
extra_paths = ["/opt/bin"]
extra_envs = ["FOO=bar"]

[ui]
reasoning_expanded = true
"#,
        )
        .unwrap();

        let mut env_map = HashMap::new();
        env_map.insert("HOME", "/home/tester".to_string());
        env_map.insert("AGENT_BASE_URL", "http://env.local:8000/v1".to_string());
        env_map.insert("AGENT_MODEL", "env-model".to_string());
        env_map.insert("AGENT_MAX_TURNS", "15".to_string());
        env_map.insert("AGENT_ALLOW_NETWORK", "false".to_string());

        let cli = CliArgs {
            config: Some(cfg_file),
            base_url: Some("http://cli.local:8000/v1/".to_string()),
            model: None,
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };

        let cfg = AppConfig::load_with_env(&cli, dir.path(), |k| env_map.get(k).cloned()).unwrap();
        assert_eq!(cfg.llm.base_url, "http://cli.local:8000/v1");
        assert_eq!(cfg.llm.model.as_deref(), Some("env-model"));
        assert_eq!(cfg.llm.api_key.as_deref(), Some("toml-key"));
        assert_eq!(cfg.llm.temperature, Some(0.5));
        assert_eq!(cfg.agent.max_turns, Some(15));
        assert!(!cfg.sandbox.allow_network);
        assert_eq!(
            cfg.sandbox.ro_binds,
            vec![PathBuf::from("/home/tester/toolchains")]
        );
        assert!(cfg.ui.reasoning_expanded);
    }

    #[test]
    fn rejects_invalid_bounds_and_bad_extra_env() {
        let dir = TempDir::new().unwrap();
        let cli = CliArgs {
            base_url: Some("ftp://bad-scheme".to_string()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli, dir.path(), |_| None).is_err());

        let cli = CliArgs {
            extra_envs: vec!["NO_EQUALS".to_string()],
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli, dir.path(), |_| None).is_err());

        let cli = CliArgs {
            max_tokens: Some(0),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli, dir.path(), |_| None).is_err());
    }

    #[test]
    fn max_turns_defaults_to_unlimited_and_zero_overrides_config_cap() {
        let dir = TempDir::new().unwrap();

        // Omitted everywhere -> None (unlimited)
        let cli_default = CliArgs {
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_default = AppConfig::load_with_env(&cli_default, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_default.agent.max_turns, None);

        // Configured cap in TOML -> Some(20), overridden to unlimited by --max-turns 0 or AGENT_MAX_TURNS=0
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(&cfg_file, "[agent]\nmax_turns = 20\n").unwrap();

        let cli_toml = CliArgs {
            config: Some(cfg_file.clone()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_toml = AppConfig::load_with_env(&cli_toml, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_toml.agent.max_turns, Some(20));

        let cli_zero = CliArgs {
            config: Some(cfg_file.clone()),
            max_turns: Some(0),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_zero = AppConfig::load_with_env(&cli_zero, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_zero.agent.max_turns, None);

        let cfg_env_zero = AppConfig::load_with_env(&cli_toml, dir.path(), |k| {
            if k == "AGENT_MAX_TURNS" {
                Some("0".to_string())
            } else {
                None
            }
        })
        .unwrap();
        assert_eq!(cfg_env_zero.agent.max_turns, None);
    }

    #[test]
    fn missing_explicit_config_file_is_an_error() {
        let dir = TempDir::new().unwrap();
        let cli = CliArgs {
            config: Some(dir.path().join("does-not-exist.toml")),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli, dir.path(), |_| None).is_err());
    }

    #[test]
    fn vision_and_image_limits_respect_precedence_and_bounds() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[llm]
vision = false

[agent]
max_image_bytes = 2097152
max_image_input_bytes = 16777216
max_image_dimension = 1536
max_images_in_context = 6
"#,
        )
        .unwrap();

        let mut env_map = HashMap::new();
        env_map.insert("AGENT_VISION", "true".to_string());

        let cli = CliArgs {
            config: Some(cfg_file.clone()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg = AppConfig::load_with_env(&cli, dir.path(), |k| env_map.get(k).cloned()).unwrap();
        assert_eq!(cfg.llm.vision, Some(true));
        assert_eq!(cfg.agent.image_limits.max_output_bytes, 2 * 1024 * 1024);
        assert_eq!(cfg.agent.image_limits.max_input_bytes, 16 * 1024 * 1024);
        assert_eq!(cfg.agent.image_limits.max_dimension, 1536);
        assert_eq!(cfg.agent.max_images_in_context, 6);
        assert_eq!(cfg.webfetch.image_limits.max_output_bytes, 2 * 1024 * 1024);
        assert_eq!(cfg.webfetch.image_limits.max_input_bytes, 16 * 1024 * 1024);
        assert_eq!(cfg.webfetch.image_limits.max_dimension, 1536);

        // CLI overrides env
        let cli_off = CliArgs {
            config: Some(cfg_file),
            vision: Some(false),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg2 =
            AppConfig::load_with_env(&cli_off, dir.path(), |k| env_map.get(k).cloned()).unwrap();
        assert_eq!(cfg2.llm.vision, Some(false));

        // Reject max_images_in_context = 0
        let bad_cfg = dir.path().join("bad.toml");
        std::fs::write(&bad_cfg, "[agent]\nmax_images_in_context = 0\n").unwrap();
        let cli_bad = CliArgs {
            config: Some(bad_cfg),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_bad, dir.path(), |_| None).is_err());

        // Reject max_image_input_bytes < max_image_bytes
        let bad_input = dir.path().join("bad_input.toml");
        std::fs::write(
            &bad_input,
            "[agent]\nmax_image_bytes = 4194304\nmax_image_input_bytes = 2097152\n",
        )
        .unwrap();
        let cli_bad_input = CliArgs {
            config: Some(bad_input),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_bad_input, dir.path(), |_| None).is_err());

        // Reject max_image_dimension < MIN_IMAGE_DIMENSION
        let bad_dim = dir.path().join("bad_dim.toml");
        std::fs::write(&bad_dim, "[agent]\nmax_image_dimension = 64\n").unwrap();
        let cli_bad_dim = CliArgs {
            config: Some(bad_dim),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_bad_dim, dir.path(), |_| None).is_err());
    }

    #[test]
    fn session_config_precedence_defaults_and_validation() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[session]
enabled = false
dir = "~/custom-sessions"
max_sessions_per_workspace = 25
max_age_days = 0
"#,
        )
        .unwrap();

        let mut env_map = HashMap::new();
        env_map.insert("HOME", "/home/tester".to_string());
        env_map.insert("XDG_STATE_HOME", "/var/state".to_string());

        // Default (no file): enabled=true, XDG_STATE_HOME/agent/sessions, 50, Some(30)
        let cli_default = CliArgs {
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_def =
            AppConfig::load_with_env(&cli_default, dir.path(), |k| env_map.get(k).cloned())
                .unwrap();
        assert!(cfg_def.session.enabled);
        assert_eq!(cfg_def.session.dir, PathBuf::from("/var/state/agent/sessions"));
        assert_eq!(cfg_def.session.max_sessions_per_workspace, 50);
        assert_eq!(cfg_def.session.max_age_days, Some(30));
        assert_eq!(cfg_def.resume, None);

        // TOML overrides defaults; env overrides TOML
        env_map.insert("AGENT_SESSION_SAVE", "true".to_string());
        let cli_toml = CliArgs {
            config: Some(cfg_file.clone()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_toml =
            AppConfig::load_with_env(&cli_toml, dir.path(), |k| env_map.get(k).cloned()).unwrap();
        assert!(cfg_toml.session.enabled);
        assert_eq!(
            cfg_toml.session.dir,
            PathBuf::from("/home/tester/custom-sessions")
        );
        assert_eq!(cfg_toml.session.max_sessions_per_workspace, 25);
        assert_eq!(cfg_toml.session.max_age_days, None);

        // --no-save overrides env
        let cli_nosave = CliArgs {
            config: Some(cfg_file.clone()),
            no_save: true,
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_nosave =
            AppConfig::load_with_env(&cli_nosave, dir.path(), |k| env_map.get(k).cloned())
                .unwrap();
        assert!(!cfg_nosave.session.enabled);

        // --resume with --no-save is rejected
        let cli_conflict = CliArgs {
            resume: Some(String::new()),
            no_save: true,
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_conflict, dir.path(), |_| None).is_err());

        // --resume with invalid session ID (path traversal) is rejected
        let cli_traversal = CliArgs {
            resume: Some("../escape".to_string()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_traversal, dir.path(), |_| None).is_err());

        // --resume without value resolves to ResumeTarget::Latest
        let cli_latest = CliArgs {
            config: Some(cfg_file),
            resume: Some(String::new()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_latest =
            AppConfig::load_with_env(&cli_latest, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_latest.resume, Some(ResumeTarget::Latest));
        assert!(cfg_latest.session.enabled);
    }

    #[test]
    fn sessions_subcommand_accepts_global_flags_before_and_after() {
        let after = CliArgs::try_parse_from([
            "agent",
            "sessions",
            "--current",
            "--list",
            "--sessions-dir",
            "/tmp/custom-sessions",
            "--base-url",
            "http://127.0.0.1:9000/v1",
        ])
        .unwrap();
        assert_eq!(
            after.command,
            Some(CliCommand::Sessions {
                current: true,
                list: true,
                follow: None,
            })
        );
        assert_eq!(
            after.sessions_dir,
            Some(PathBuf::from("/tmp/custom-sessions"))
        );
        assert_eq!(
            after.base_url.as_deref(),
            Some("http://127.0.0.1:9000/v1")
        );

        let before = CliArgs::try_parse_from([
            "agent",
            "--sessions-dir",
            "/tmp/custom-sessions",
            "sessions",
        ])
        .unwrap();
        assert_eq!(
            before.command,
            Some(CliCommand::Sessions {
                current: false,
                list: false,
                follow: None,
            })
        );
        assert_eq!(
            before.sessions_dir,
            Some(PathBuf::from("/tmp/custom-sessions"))
        );
    }

    #[test]
    fn git_identity_precedence_and_validation() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[sandbox]
git_name = "Toml User"
git_email = "toml@example.com"
"#,
        )
        .unwrap();

        // 1. Default without config/env/CLI is None (host auto-detect happens at runtime).
        let cli_def = CliArgs {
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_def = AppConfig::load_with_env(&cli_def, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_def.sandbox.git_name, None);
        assert_eq!(cfg_def.sandbox.git_email, None);

        // 2. TOML values are loaded.
        let cli_toml = CliArgs {
            config: Some(cfg_file.clone()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let cfg_toml = AppConfig::load_with_env(&cli_toml, dir.path(), |_| None).unwrap();
        assert_eq!(cfg_toml.sandbox.git_name.as_deref(), Some("Toml User"));
        assert_eq!(
            cfg_toml.sandbox.git_email.as_deref(),
            Some("toml@example.com")
        );

        // 3. Env overrides TOML; CLI overrides env.
        let mut env_map = HashMap::new();
        env_map.insert("AGENT_GIT_NAME", "Env User".to_string());
        env_map.insert("AGENT_GIT_EMAIL", "env@example.com".to_string());
        let cli_override = CliArgs {
            config: Some(cfg_file),
            workspace: Some(dir.path().to_path_buf()),
            git_name: Some("  Cli User  ".to_string()),
            ..Default::default()
        };
        let cfg_over =
            AppConfig::load_with_env(&cli_override, dir.path(), |k| env_map.get(k).cloned())
                .unwrap();
        assert_eq!(cfg_over.sandbox.git_name.as_deref(), Some("Cli User"));
        assert_eq!(
            cfg_over.sandbox.git_email.as_deref(),
            Some("env@example.com")
        );

        // 4. Rejects control newlines in git_name / git_email.
        let cli_bad = CliArgs {
            workspace: Some(dir.path().to_path_buf()),
            git_name: Some("Bad\n[core]\n\tsshCommand = evil".to_string()),
            ..Default::default()
        };
        assert!(AppConfig::load_with_env(&cli_bad, dir.path(), |_| None).is_err());
    }

    #[test]
    fn non_interactive_and_control_broker_config_precedence_and_validation() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[broker]
socket = "/tmp/toml-broker.sock"
worker_id = "toml-worker"
"#,
        )
        .unwrap();

        // Interactive mode ignores AGENT_BROKER_SOCKET / [broker] silently.
        let interactive = CliArgs::try_parse_from([
            "agent",
            "--config",
            cfg_file.to_str().unwrap(),
            "--workspace",
            dir.path().to_str().unwrap(),
        ])
        .unwrap();
        let loaded_i = AppConfig::load_with_env(&interactive, dir.path(), |k| match k {
            "AGENT_BROKER_SOCKET" => Some("/tmp/env-broker.sock".into()),
            _ => None,
        })
        .unwrap();
        assert!(!loaded_i.non_interactive);
        assert_eq!(loaded_i.broker.socket, None);
        assert_eq!(loaded_i.broker.worker_id, None);

        // Explicit --prompt or --broker-socket without --non-interactive is rejected.
        let bad_prompt = CliArgs::try_parse_from(["agent", "--prompt", "hi"]).unwrap();
        assert!(AppConfig::load_with_env(&bad_prompt, dir.path(), |_| None).is_err());
        let bad_sock = CliArgs::try_parse_from(["agent", "--broker-socket", "/tmp/a.sock"]).unwrap();
        assert!(AppConfig::load_with_env(&bad_sock, dir.path(), |_| None).is_err());

        // Non-interactive resolves CLI > ENV > TOML for broker socket and worker ID.
        let ni_env = CliArgs::try_parse_from([
            "agent",
            "--non-interactive",
            "--config",
            cfg_file.to_str().unwrap(),
            "--workspace",
            dir.path().to_str().unwrap(),
            "run tests",
        ])
        .unwrap();
        let loaded_env = AppConfig::load_with_env(&ni_env, dir.path(), |k| match k {
            "AGENT_BROKER_SOCKET" => Some("/tmp/env-broker.sock".into()),
            "AGENT_BROKER_WORKER_ID" => Some("env-worker".into()),
            _ => None,
        })
        .unwrap();
        assert!(loaded_env.non_interactive);
        assert_eq!(loaded_env.initial_prompt.as_deref(), Some("run tests"));
        assert_eq!(
            loaded_env.broker.socket,
            Some(PathBuf::from("/tmp/env-broker.sock"))
        );
        assert_eq!(loaded_env.broker.worker_id.as_deref(), Some("env-worker"));

        // CLI overrides ENV and TOML; passing both --prompt and positional fails.
        let ni_cli = CliArgs::try_parse_from([
            "agent",
            "--non-interactive",
            "--broker-socket",
            "/tmp/cli.sock",
            "--worker-id",
            "cli-worker",
            "-p",
            "check repo",
        ])
        .unwrap();
        let loaded_cli = AppConfig::load_with_env(&ni_cli, dir.path(), |k| match k {
            "AGENT_BROKER_SOCKET" => Some("/tmp/env-broker.sock".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(loaded_cli.initial_prompt.as_deref(), Some("check repo"));
        assert_eq!(
            loaded_cli.broker.socket,
            Some(PathBuf::from("/tmp/cli.sock"))
        );
        assert_eq!(loaded_cli.broker.worker_id.as_deref(), Some("cli-worker"));

        let both_prompts = CliArgs::try_parse_from([
            "agent",
            "--non-interactive",
            "-p",
            "one",
            "two",
        ])
        .unwrap();
        assert!(AppConfig::load_with_env(&both_prompts, dir.path(), |_| None).is_err());

        // `agent sessions --follow <id>` parses cleanly and conflicts with `--list`.
        let follow_ok = CliArgs::try_parse_from([
            "agent",
            "sessions",
            "--follow",
            "20261226-120000-abcdef",
        ])
        .unwrap();
        assert!(AppConfig::load_with_env(&follow_ok, dir.path(), |_| None).is_ok());
        let follow_list = CliArgs::try_parse_from([
            "agent",
            "sessions",
            "--list",
            "--follow",
            "20261226-120000-abcdef",
        ])
        .unwrap();
        assert!(AppConfig::load_with_env(&follow_list, dir.path(), |_| None).is_err());
    }

    #[test]
    fn session_auto_title_and_title_model_precedence() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[session]
auto_title = false
title_model = "toml-small-model"
"#,
        )
        .unwrap();

        // Built-in defaults: auto_title = true, title_model = None.
        let cli_default = CliArgs {
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let loaded_default = AppConfig::load_with_env(&cli_default, dir.path(), |_| None).unwrap();
        assert!(loaded_default.session.auto_title);
        assert_eq!(loaded_default.session.title_model, None);

        // TOML overrides defaults.
        let cli_toml = CliArgs {
            config: Some(cfg_file.clone()),
            workspace: Some(dir.path().to_path_buf()),
            ..Default::default()
        };
        let loaded_toml = AppConfig::load_with_env(&cli_toml, dir.path(), |_| None).unwrap();
        assert!(!loaded_toml.session.auto_title);
        assert_eq!(
            loaded_toml.session.title_model.as_deref(),
            Some("toml-small-model")
        );

        // Env overrides TOML.
        let loaded_env = AppConfig::load_with_env(&cli_toml, dir.path(), |k| match k {
            "AGENT_AUTO_TITLE" => Some("true".into()),
            "AGENT_TITLE_MODEL" => Some("env-fast-model".into()),
            _ => None,
        })
        .unwrap();
        assert!(loaded_env.session.auto_title);
        assert_eq!(
            loaded_env.session.title_model.as_deref(),
            Some("env-fast-model")
        );
    }

    #[test]
    fn learn_subcommand_and_lessons_dir_precedence_and_validation() {
        let dir = TempDir::new().unwrap();
        let cfg_file = dir.path().join("config.toml");
        std::fs::write(
            &cfg_file,
            r#"
[lessons]
dir = "/tmp/toml-lessons"
"#,
        )
        .unwrap();

        // Default falls back to $XDG_STATE_HOME/agent/lessons.
        let cli_def = CliArgs::try_parse_from(["agent", "learn", "20261227-120000-abcdef"]).unwrap();
        let loaded_def = AppConfig::load_with_env(&cli_def, dir.path(), |k| match k {
            "XDG_STATE_HOME" => Some("/tmp/xdg-state".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(
            loaded_def.lessons.dir,
            PathBuf::from("/tmp/xdg-state/agent/lessons")
        );

        // Precedence: CLI --lessons-dir > AGENT_LESSONS_DIR > [lessons].dir.
        let cli_toml = CliArgs::try_parse_from([
            "agent",
            "--config",
            cfg_file.to_str().unwrap(),
            "learn",
            "--focus",
            "mouse capture",
        ])
        .unwrap();
        let loaded_toml = AppConfig::load_with_env(&cli_toml, dir.path(), |_| None).unwrap();
        assert_eq!(loaded_toml.lessons.dir, PathBuf::from("/tmp/toml-lessons"));

        let loaded_env = AppConfig::load_with_env(&cli_toml, dir.path(), |k| match k {
            "AGENT_LESSONS_DIR" => Some("/tmp/env-lessons".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(loaded_env.lessons.dir, PathBuf::from("/tmp/env-lessons"));

        let cli_flag = CliArgs::try_parse_from([
            "agent",
            "--config",
            cfg_file.to_str().unwrap(),
            "--lessons-dir",
            "/tmp/cli-lessons",
            "learn",
            "20261227-120000-abcdef",
            "focus on diff cards",
        ])
        .unwrap();
        let loaded_cli = AppConfig::load_with_env(&cli_flag, dir.path(), |k| match k {
            "AGENT_LESSONS_DIR" => Some("/tmp/env-lessons".into()),
            _ => None,
        })
        .unwrap();
        assert_eq!(loaded_cli.lessons.dir, PathBuf::from("/tmp/cli-lessons"));

        // Invalid combinations rejected.
        let bad_non_int =
            CliArgs::try_parse_from(["agent", "--non-interactive", "learn"]).unwrap();
        assert!(AppConfig::load_with_env(&bad_non_int, dir.path(), |_| None).is_err());

        let bad_resume = CliArgs::try_parse_from([
            "agent",
            "--resume=20261227-120000-abcdef",
            "learn",
        ])
        .unwrap();
        assert!(AppConfig::load_with_env(&bad_resume, dir.path(), |_| None).is_err());

        let bad_id = CliArgs::try_parse_from(["agent", "learn", "../escape"]).unwrap();
        assert!(AppConfig::load_with_env(&bad_id, dir.path(), |_| None).is_err());

        let bad_focus = CliArgs::try_parse_from([
            "agent",
            "learn",
            "20261227-120000-abcdef",
            "pos focus",
            "--focus",
            "flag focus",
        ])
        .unwrap();
        assert!(AppConfig::load_with_env(&bad_focus, dir.path(), |_| None).is_err());
    }
}
