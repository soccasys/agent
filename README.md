# agent

A lightweight, single-binary Linux terminal agent written in Rust that connects to a local OpenAI-compatible vLLM server, renders streaming reasoning and rich Markdown inside a `ratatui` TUI, and executes autonomous `bash` commands inside a zero-dependency native Linux namespace sandbox.

## Highlights

- **Local vLLM / Ollama / LiteLLM Ready:** Connects to any OpenAI-compatible Chat Completions endpoint (e.g., `http://192.168.1.8:8000/v1`) with automatic single-model discovery, interactive startup model selection when multiple models are offered, mid-conversation `/model` switching, and bounded automatic retries with exponential backoff for transient stream/transport drops and gateway errors (`408`/`429`/`502`/`503`/`504`).
- **Rich Streaming Markdown TUI:** Built with `ratatui`, `pulldown-cmark`, and `syntect` for responsive, flicker-free rendering of headings, lists, tables, and syntax-highlighted fenced code blocks as tokens stream in.
- **Collapsible Reasoning Traces:** Streams model thinking (`reasoning`, `reasoning_content`, or `<think>...</think>`) into a distinct dimmed, collapsible block separate from the final Markdown answer.
- **Zero-Dependency Native Linux Sandbox:** Runs each `bash` tool call in a fresh unprivileged Linux namespace container (`pivot_root` + minimal `/dev` via `nix`, no Docker/Podman/bwrap required) with only the project directory writable at `/work`, system directories and container root read-only, `$HOME` hidden, and network isolated by default.
- **Safe Autonomy & Guardrails:** Auto-runs sandboxed commands with configurable timeouts, output byte/line truncation, max agentic turns, OSC 52 + desktop clipboard copy, and instant `Esc`/`Ctrl+C` cancellation.
- **Interactive `question` Tool:** Lets the model pause and ask clarifying questions directly in the TUI—either multiple-choice (single-select, multi-select, or batched with descriptions, quick number selection, and an automatic `"Type your own answer"` free-form option) or open-ended free text (auto-focused with optional `placeholder` and multi-line `Shift+Enter` / paste support), with optional self-contained Markdown `context` rendered above each question and preserved in the transcript summary.
- **Skills Support & Session Retrospectives (`agent learn`):** Discovers `<id>/SKILL.md` skills from `<workspace>/.agent/skills`, `~/.config/agent/skills`, and explicit `--skills-dir` / `skills.paths` directories, exposes them via both the `skill` tool and `/<skill-id>` slash commands, and bind-mounts companion files read-only at `/skills/<id>` inside the sandbox. Run `agent learn [SESSION_ID] [FOCUS_PROMPT]` (or press `l` in `agent sessions`) to open an ephemeral, read-only interactive retrospective over any saved or active session (`events.jsonl`) with only `save_lesson`, `skill`, and `question` tools—proposing lessons and saving ready-to-promote `<slug>.md` skill drafts under `$XDG_STATE_HOME/agent/lessons` upon approval.
- **Workspace File, Image & Search Tools:** Fast, workspace-jailed `read_file`, `edit_file` (with colored unified diff cards in the TUI), `write_file`, `.gitignore`-aware `glob`, `grep`, and vision-gated `read_image` (PNG/JPEG/WebP/GIF for workspace and `/skills/<id>` files).
- **Safe `webfetch` & Read-Only `explore` Subagent:** Read-only HTML-to-Markdown `webfetch` (plus validated raster image fetching when vision is enabled, with SSRF private-IP protection, optional external proxy, and domain allowlist) keeps `bash` offline; `explore` spawns an isolated read-only subagent (`read_file`, `read_image` when vision is enabled, `glob`, `grep`, read-only `bash`, `report_findings`) with live step progress, context usage, and `tok/s` updates on its card.
- **Resumable Sessions & Dedicated Session Manager TUI:** Persists full-fidelity conversation history and TUI transcripts automatically (zero-dependency append-only JSONL + sidecar image blobs under `$XDG_STATE_HOME/agent/sessions`, invisible to the sandbox; opt out via `--no-save`). Manage sessions across all workspaces offline in a dedicated TUI via `agent sessions` (search, scope/sort, rename titles, multi-select bulk delete, orphan/retention prune, and direct cross-workspace resume), or resume directly via `agent --resume [id]` and the in-TUI `/sessions` modal.
- **Context Compaction, Image Retention & Loop Protection:** Automatic read-only tool output deduplication, rolling in-context image retention cap (`agent.max_images_in_context`) with image stripping on compaction, auto-compaction (derived from vLLM `max_model_len` or `agent.max_context_tokens`) plus manual `/compact` (including a lightweight reminder of previously loaded skills so the agent can reload them on demand), streaming repetition detection, and 3× identical tool-call loop breaking.
- **Host Broker Integration (Herdr):** Pluggable `AgentBroker` abstraction with built-in [Herdr](https://herdr.dev) Unix socket support (`HERDR_ENV=1`, `HERDR_PANE_ID`, `HERDR_SOCKET_PATH`) reporting `idle`/`working`/`blocked` lifecycle states, automatic session-restore commands once turns are persisted (preserving active `--model` and non-secret launch flags), and clean pane release on explicit quit—with zero overhead outside a supported host broker.
- **Non-Interactive Mode, Structured Control Broker & Read-Only Session Follower:** Run headless via `--non-interactive` either one-shot (`-p` / positional prompt / piped `stdin`) or as a persistent worker connected to a custom Unix-socket control-plane broker (`--broker-socket` / `AGENT_BROKER_SOCKET`) supporting inbound `prompt`, `question_answer`, `cancel`, `ack`, and `shutdown`, coarse outbound lifecycle/`question`/`status_update` events, automatic reconnect with idempotent replay, and a lock-free read-only live TUI follower (`agent sessions --follow <id>` or `f` inside `agent sessions`).

## Quick Start

### Prerequisites

- Linux (`x86_64` or `aarch64`) with unprivileged user namespaces enabled (`unshare -Urmpf true`).
- Rust toolchain (`cargo` / `rustc`, Rust 2024 edition).
- A running OpenAI-compatible LLM server such as vLLM (e.g., `http://192.168.1.8:8000/v1`).

### Build & Run

```bash
cargo build --release
./target/release/agent --base-url http://192.168.1.8:8000/v1
```

Or run directly during development:

```bash
cargo run -- --base-url http://192.168.1.8:8000/v1
```

To expose host toolchains (such as Cargo/Rustup) read-only inside the sandbox:

```bash
cargo run -- \
  --base-url http://192.168.1.8:8000/v1 \
  --ro-bind ~/.cargo \
  --ro-bind ~/.rustup \
  --extra-path "$HOME/.cargo/bin"
```

To share an existing skills directory (for example `~/.config/opencode/skills`):

```bash
cargo run -- \
  --base-url http://192.168.1.8:8000/v1 \
  --skills-dir ~/.config/opencode/skills
```

To run non-interactively (one-shot or connected to a structured control-plane broker) and follow a live session log read-only:

```bash
agent --non-interactive --prompt "Run cargo test and summarize failures"
echo "Audit Cargo.toml dependencies" | agent --non-interactive
agent --non-interactive --broker-socket /run/user/1000/broker.sock --worker-id repo-1
agent sessions --follow <session-id>   # lock-free read-only live TUI follower
```

To browse and manage saved sessions across all workspaces (or resume/inspect/delete offline):

```bash
agent sessions                  # launch dedicated offline session manager TUI across all workspaces
agent sessions --current        # open session manager pre-filtered to the current workspace
agent sessions --list           # list saved sessions across all workspaces offline and exit
agent --resume                  # resume latest idle session in this workspace
agent --resume <session-id>     # resume a specific session
agent --list-sessions           # list workspace sessions offline
agent --delete-session <id>     # delete an idle session offline
agent --no-save                 # run an ephemeral session without writing to disk
```

### Run Tests

```bash
# Offline unit, mock SSE, headless TUI, and native Linux sandbox suites
cargo test

# Lint check
cargo clippy --all-targets -- -D warnings

# Opt-in live vLLM smoke test (defaults to http://192.168.1.8:8000/v1)
cargo test --test live_vllm_smoke -- --ignored --nocapture
```

## Usage Reference

### Primary CLI Flags

| Flag | Description |
| :--- | :--- |
| `--config <PATH>` | Path to optional TOML config file (default: `$XDG_CONFIG_HOME/agent/config.toml` or `~/.config/agent/config.toml`) |
| `--base-url <URL>` | OpenAI-compatible API base URL (default: `http://localhost:8000/v1`) |
| `--api-key <KEY>` | Optional API key / bearer token (`AGENT_API_KEY` / `OPENAI_API_KEY`) |
| `--model <ID>` | Explicit model ID (auto-discovered via `GET /v1/models` when omitted) |
| `--vision [true\|false]` | Enable or disable vision/image-reading tools (`AGENT_VISION`; auto-detected via `/v1/models` or vLLM `/tokenize` probe when omitted, defaults to `false`) |
| `--workspace <DIR>` | Project root mounted read-write at `/work` (default: current directory) |
| `--system-prompt <TEXT>` | Custom system prompt override |
| `--temperature <FLOAT>` | Sampling temperature in `[0.0, 2.0]` |
| `--max-tokens <INT>` | Maximum completion tokens per request |
| `--max-turns <INT>` | Optional max consecutive tool-call turns per prompt (unlimited when omitted or `0`) |
| `--max-context-tokens <INT>` | Context token budget for auto-compaction (defaults to vLLM `max_model_len`) |
| `--subagent-max-turns <INT>` | Optional turn limit for a read-only `explore` subagent call (unlimited by default) |
| `--webfetch-proxy <URL>` | Optional HTTP/HTTPS proxy URL for `webfetch` (`AGENT_WEBFETCH_PROXY`) |
| `--webfetch-allow-domain <HOST>` | Restrict `webfetch` to matching domains/wildcards (repeatable, e.g. `docs.rs`, `*.rust-lang.org`) |
| `--allow-network [true\|false]` | Opt in to host network access inside the sandbox (default: `false`) |
| `--ro-bind <PATH>` | Additional host path mounted read-only inside the sandbox (repeatable) |
| `--extra-path <DIR>` | Extra directory prepended to container `PATH` (repeatable) |
| `--extra-env <KEY=VALUE>` | Extra environment variable injected into container (repeatable) |
| `--git-name <NAME>` | Git author/committer name inside the sandbox (`AGENT_GIT_NAME`; defaults to host `git config user.name` for the workspace) |
| `--git-email <EMAIL>` | Git author/committer email inside the sandbox (`AGENT_GIT_EMAIL`; defaults to host `git config user.email` for the workspace) |
| `--skills-dir <PATH>` | Additional skills directory to scan for `<id>/SKILL.md` (repeatable; also `AGENT_SKILLS_DIRS` or TOML `skills.paths`) |
| `--reasoning-expanded [true\|false]` | Start with reasoning blocks expanded (default: `false`) |
| `--resume [SESSION_ID]`, `-r` | Resume a saved session for this workspace (omit ID to resume the latest idle session) |
| `--no-save` | Disable automatic session persistence for this launch (ephemeral mode) |
| `--sessions-dir <PATH>` | Override session storage root (`AGENT_SESSIONS_DIR`; default: `$XDG_STATE_HOME/agent/sessions`) |
| `--lessons-dir <PATH>` | Override staging lesson drafts directory for `agent learn` (`AGENT_LESSONS_DIR`; default: `$XDG_STATE_HOME/agent/lessons`) |
| `--list-sessions` | List saved sessions for the active workspace offline and exit |
| `--delete-session <SESSION_ID>` | Delete an idle saved session for the active workspace offline and exit |
| `--non-interactive` | Run headless without a TUI (one-shot with prompt, or persistent worker with `--broker-socket`) |
| `--prompt <TEXT>`, `-p` | Initial prompt for `--non-interactive` mode (also accepts positional `PROMPT` or non-empty piped `stdin`) |
| `--broker-socket <PATH>` | Control-plane broker Unix domain socket path for `--non-interactive` worker mode (`AGENT_BROKER_SOCKET`) |
| `--worker-id <ID>` | Worker identifier reported in control-plane `hello` handshake (`AGENT_BROKER_WORKER_ID`; default: `agent-<pid>`) |
| `sessions [--current] [--list] [--follow <ID>]` | Subcommand: open the dedicated offline session manager TUI across all workspaces (`--current` filters to active workspace; `--list` prints plain text and exits; `--follow <ID>` opens the lock-free read-only live TUI follower) |
| `learn [SESSION_ID] [FOCUS_PROMPT] [--focus <TEXT>]` | Subcommand: open an ephemeral, read-only interactive TUI retrospective over a saved or active session (latest workspace session when omitted) with `save_lesson`, `skill`, and `question` tools to draft reusable skills |

### Configuration File & Environment Variables

Settings resolve in strict precedence: **CLI flags > environment variables > TOML config file > built-in defaults**.

By default, `agent` checks `$XDG_CONFIG_HOME/agent/config.toml` and falls back to `~/.config/agent/config.toml` (override with `--config <PATH>` or `AGENT_CONFIG`). Unknown keys are rejected at startup.

Example `~/.config/agent/config.toml`:

```toml
[llm]
base_url = "http://192.168.1.8:8000/v1"
# model = ""                # omit to auto-discover via GET /v1/models
# vision = true             # omit to auto-detect from /v1/models (defaults to false)
# api_key = ""
# system_prompt = ""
# temperature = 0.2
# max_tokens = 8192

[agent]
# max_turns = 20                 # optional; omit or set to 0 for unlimited turns
# max_context_tokens = 262144  # omit to use vLLM's advertised max_model_len
compact_threshold_ratio = 0.75
# subagent_max_turns = 15      # optional; omit for unlimited explore turns
max_image_bytes = 5242880      # 5 MiB target payload size (larger images auto-resize)
max_image_input_bytes = 52428800  # 50 MiB raw file cap for read_image (webfetch caps at 20 MiB)
max_image_dimension = 2048     # longest-edge pixel cap before auto-downscaling
max_images_in_context = 4      # rolling cap of active images kept in history

[sandbox]
allow_network = false
default_timeout_secs = 120
max_timeout_secs = 600
default_max_lines = 1000
default_output_bytes = 262144
max_output_bytes = 1048576
ro_binds = ["~/.cargo", "~/.rustup"]
extra_paths = ["/home/user/.cargo/bin"]
extra_envs = []
# git_name = "Your Name"       # omit to auto-detect from host `git config user.name`
# git_email = "you@example.com" # omit to auto-detect from host `git config user.email`

[webfetch]
enabled = true
# proxy = "http://127.0.0.1:8080"
allowed_domains = []        # empty => all public domains; e.g. ["docs.rs", "*.rust-lang.org"]
allow_private_ips = false   # SSRF guard blocks loopback & LAN IPs by default
timeout_secs = 20
max_bytes = 262144

[skills]
paths = ["~/.config/opencode/skills"]

[session]
enabled = true                          # set false or pass --no-save for ephemeral sessions
# dir = "~/.local/state/agent/sessions" # default: $XDG_STATE_HOME/agent/sessions
max_sessions_per_workspace = 50         # auto-prune oldest idle sessions (0 = unlimited)
max_age_days = 30                       # auto-prune idle sessions older than N days (0 = unlimited)
auto_title = true                       # background session titles after Turn 1, Turn 3 & compaction
# title_model = ""                      # optional dedicated model for auto-titling (defaults to active model)

[lessons]
# dir = "~/.local/state/agent/lessons"  # default: $XDG_STATE_HOME/agent/lessons (`agent learn` drafts)

[broker]
# socket = "/run/user/1000/broker.sock"   # control-plane Unix socket (used only with --non-interactive)
# worker_id = "repo-worker-1"             # optional worker identifier for broker handshake

[ui]
reasoning_expanded = false
```

Supported environment variables: `AGENT_CONFIG`, `AGENT_BASE_URL`, `AGENT_API_KEY` (falls back to `OPENAI_API_KEY`), `AGENT_MODEL`, `AGENT_VISION`, `AGENT_ALLOW_NETWORK`, `AGENT_GIT_NAME`, `AGENT_GIT_EMAIL`, `AGENT_MAX_TURNS`, `AGENT_WEBFETCH_PROXY`, `AGENT_SKILLS_DIRS` (colon-separated), `AGENT_SESSION_SAVE`, `AGENT_SESSIONS_DIR`, `AGENT_AUTO_TITLE`, `AGENT_TITLE_MODEL`, `AGENT_LESSONS_DIR`, `AGENT_BROKER_SOCKET`, and `AGENT_BROKER_WORKER_ID`. When launched inside a Herdr-managed pane (`HERDR_ENV=1`, `HERDR_PANE_ID`, `HERDR_SOCKET_PATH`), `agent` automatically reports passive lifecycle state and session-restore commands over the local Herdr Unix socket.

### TUI Keybindings & Slash Commands

- **Submit / Newline:** `Enter` sends prompt; `Shift+Enter`, `Alt+Enter`, or `Ctrl+J` inserts a newline; bracketed paste preserves newlines.
- **Cancel / Quit:** `Esc` or `Ctrl+C` cancels an active turn immediately; `Ctrl+C` (idle) or `Ctrl+D` (idle, empty composer) exits cleanly.
- **Collapse / Expand:** `Ctrl+T` toggles all reasoning blocks; `Ctrl+O` toggles all tool/diff/explore cards; single-click anywhere inside a diff card (`edit_file`/`write_file`), `bash` card, `explore` card, reasoning block, or compaction result (collapsed by default; click-only) to expand/collapse individually (while click-and-drag across any card still selects and copies text).
- **Scroll:** `PageUp` / `PageDown`, `Shift+Up` / `Shift+Down`, mouse wheel, `Ctrl+Home` / `Ctrl+End` (smart auto-follow pauses on scroll-up and resumes at bottom).
- **Selection & Clipboard:** Click-and-drag (or double-click a word) in the transcript to highlight and automatically copy selected text; `Ctrl+Y` copies the active selection (or the latest assistant Markdown response when nothing is selected); `/copy` copies the latest response. Copies via both OSC 52 and local `wl-copy`/`xclip`/`xsel` when available.
- **Question Prompts:** When the agent invokes the `question` tool, open-ended questions focus free-text input immediately (`Shift+Enter`/`Alt+Enter`/`Ctrl+J` inserts newlines, `Enter` submits, `Esc` dismisses); choice-based questions use `↑`/`↓` (or `j`/`k`) to navigate, `1`–`9` for quick jump/select, `Space` to toggle multi-select items, and `Enter` to confirm or open `"Type your own answer"`. Use `Tab`/`Shift+Tab` to switch batched questions, `PgUp`/`PgDn` or mouse wheel to scroll long Markdown `context`, and `Ctrl+C` to cancel the turn.
- **Direct Sandbox Commands (`!<command>`):** Prefixing a prompt with `!` highlights the composer in sandbox shell mode (`! bash · sandbox (offline|net)`). Press `Enter` to execute that single command inside the Linux sandbox (with live `ToolCall` output and `Esc`/`Ctrl+C` abort) and return immediately to normal conversation mode without calling the LLM; output is persisted to the session and automatically included in the next prompt you send.
- **Slash Commands, Autocomplete & Modals:** Typing `/` at the start of a prompt opens a floating autocomplete popup listing matching built-in commands and discovered `/<skill-id>` skills (`↑`/`↓` select, `Tab` complete, `Enter` run built-in or insert partial skill, `Esc` dismiss). Built-in commands: `/help` opens a scrollable floating help dialog (`Esc` to close), `/model [id]` opens a searchable floating model picker (`Type to filter`, `↑`/`↓`, `Enter` to switch, `Ctrl+R` to refresh, `Esc` to clear filter or close) or switches directly to `<id>` (also shown automatically on startup when multiple models are available and none is selected), `/skills` opens an interactive floating skill picker (`↑`/`↓`, `Enter` to insert `/<id> `, `Esc` to close), and `/sessions` (or `/resume`) opens an interactive floating session browser (`↑`/`↓`, `Enter` to switch into an idle session, `d`/`Delete` + confirm to delete, `Esc` to close) without polluting the transcript; also `/title [text]` (show or manually rename the current session title, locking out future auto-titling), `/continue` (resume an interrupted turn directly), `/<skill-id> [prompt]`, `/compact`, `/clear` (starts a fresh session non-destructively), `/copy`, `/quit` (or `/exit`).
- **Session Manager TUI (`agent sessions`):** Navigate with `↑`/`↓` (`j`/`k`), `PgUp`/`PgDn`, `g`/`G`, or mouse; `/` live-filters by title/ID/workspace/model; `w` toggles all workspaces vs current workspace; `s` cycles sort (`recent`, `size`, `workspace`, `turns`); `Enter` resumes an idle session directly in its workspace; `f` opens the lock-free read-only live follower on any session (including `[active]` headless workers); `l` launches read-only `agent learn` retrospective mode on any session; `r` renames the session title inline; `Space` / `a` / `c` manage multi-selection; `d`/`Delete` deletes selected/highlighted sessions with confirmation; `p` prunes orphaned (missing-workspace) and expired idle sessions with confirmation; `R`/`F5` refreshes; `q`/`Esc` exits.

## Documentation

- [`SPECIFICATION.md`](SPECIFICATION.md) — Product motivation, core design principles, functional & non-functional requirements, and explicit non-goals.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Layered architecture, module responsibilities, async event flow, native Linux sandbox mechanics, persistent session storage & crash repair, streaming Markdown pipeline, and configuration/tool schemas.
- [`TESTING.md`](TESTING.md) — Verification strategy, testing pyramid, automated test suites, eleven non-negotiable Core Invariants, and manual QA checklist.

## Project Layout

```text
.
├── .github/
│   └── workflows/
│       ├── ci.yml               # Linux CI: unprivileged userns check, cargo test --locked, clippy
│       └── release.yml          # Tagged v* builds (Linux x86_64 & aarch64), SHA256SUMS, draft GitHub Release
├── Cargo.toml
├── LICENSE
├── crates/
│   └── agent-broker/            # Reusable lightweight control-plane broker server & shared NDJSON protocol crate
│       ├── Cargo.toml
│       ├── README.md
│       └── src/
│           ├── lib.rs           # Top-level exports & usage docs
│           ├── protocol.rs      # Shared wire types (BrokerCommand, WorkerMessage, Question*, StatusKind) & framing
│           ├── config.rs        # BrokerConfig (socket path, 0600 perms, stale cleanup, timeouts)
│           ├── error.rs         # Typed BrokerError (SocketInUse, CommandRejected, CommandTimeout, etc.)
│           ├── events.rs        # BrokerEvent, WorkerSnapshot, PendingQuestion, DisconnectReason
│           └── server.rs        # ControlBroker, BrokerHandle, WorkerHandle, EventStream & multi-worker registry
├── src/
│   ├── main.rs                  # Pre-Tokio __sandbox_worker dispatch & CLI/TUI bootstrap
│   ├── lib.rs                   # Library module exports
│   ├── config.rs                # Layered config (CLI > env > TOML > defaults) & validation
│   ├── llm.rs                   # OpenAI-compatible HTTP/SSE client, model discovery, <think> splitter, RetryPolicy
│   ├── agent.rs                 # Agentic turn loop, tool dispatch, compaction, loop guards
│   ├── headless.rs              # Non-interactive runner (one-shot & control-plane broker worker)
│   ├── status.rs                # Non-interactive turn-ending `status_update` tool schema & validation
│   ├── broker/
│   │   ├── mod.rs               # Passive AgentBroker trait, BrokerHandle coalescer, ResumeCommandSpec
│   │   ├── herdr.rs             # Herdr passive Unix socket NDJSON backend (state, session restore, release)
│   │   └── control.rs           # Bidirectional control-plane Unix socket NDJSON client with reconnect/replay
│   ├── compaction.rs            # Read-only tool dedup, streaming/tool-loop detection, compaction helpers
│   ├── explore.rs               # Read-only `explore` subagent runner (`report_findings` + live progress)
│   ├── fs_tools.rs              # Workspace-jailed `read_file`, `read_image`, `edit_file` (diffs), `write_file`, `glob`, `grep`
│   ├── images.rs                # PNG/JPEG/WebP/GIF magic-byte inspection, auto-resizing (`image`), base64 encoding, `read_image` schema
│   ├── learn.rs                 # Read-only `agent learn` session digest builder & confined `save_lesson` draft writer
│   ├── webfetch.rs              # Read-only HTTP/HTTPS fetcher (Markdown + vision-gated images) with SSRF guard, proxy, allowlist
│   ├── markdown.rs              # pulldown-cmark + syntect renderer, table formatter, block cache
│   ├── question.rs              # Interactive `question` tool schema, QuestionPrompter trait, answer formatting
│   ├── session.rs               # Append-only JSONL + sidecar blob SessionStore, flock locking, crash repair, SessionLogFollower
│   ├── skills.rs                # Skill discovery (<id>/SKILL.md), catalog/content formatting, `skill` tool schema
│   ├── theme.rs                 # Minimalist dark true-color palette shared by Markdown & TUI
│   ├── sandbox/
│   │   ├── mod.rs               # SandboxHost bounded runner, timeouts, middle/head truncation
│   │   └── worker.rs            # Single-threaded Linux namespace worker (nix + pivot_root)
│   └── tui/
│       ├── mod.rs               # Terminal lifecycle guard, crossterm/tokio event loop, OSC 52
│       ├── app.rs               # Pure AppState, composer, scroll state, modals, slash commands
│       ├── follow.rs            # Lock-free read-only live TUI session log follower (`agent sessions --follow`)
│       ├── layout.rs            # CSS-inspired box-model tokens, responsive gutters, semantic vertical gaps
│       ├── render.rs            # Virtualized ratatui transcript, composer, modals, status bar
│       └── sessions.rs          # Dedicated offline cross-workspace session manager TUI (`agent sessions`)
└── tests/
    ├── llm_sse_integration.rs   # Local mock HTTP/SSE server & model discovery integration tests
    ├── non_interactive.rs       # End-to-end Unix control-plane broker worker, follower & CLI fail-fast tests
    ├── sandbox_isolation.rs     # Real Linux kernel namespace confinement & teardown tests
    ├── session_persistence.rs   # Offline CLI (--list-sessions/--delete-session/--resume), lock & crash recovery tests
    ├── tui_headless.rs          # Headless ratatui TestBackend rendering & interaction tests
    └── live_vllm_smoke.rs       # Opt-in (#[ignore]) end-to-end live vLLM + sandbox smoke test
```

## License

[MIT License](LICENSE) — Copyright (c) 2026 Socca Systems.
