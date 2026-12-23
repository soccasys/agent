# Specification (What & Why)

> **Status:** v0.5.0 contract — implemented in Rust and verified against the suites in [`TESTING.md`](TESTING.md).

## 1. Problem Statement & Motivation

Running a local coding or shell-capable LLM agent against a self-hosted vLLM server typically forces an uncomfortable trade-off:

- **Unsafe or noisy execution:** Lightweight CLI agents often run shell commands directly on the host with full access to `$HOME`, SSH keys, and system files—forcing either dangerous blind trust or constant per-command approval fatigue.
- **Heavy runtime dependencies:** Sandboxed agents commonly depend on Docker daemons, Podman, Python/Node runtimes, or sprawling multi-agent frameworks just to run basic shell commands safely.
- **Poor terminal reading experience:** Streaming raw tokens straight to stdout breaks Markdown layout, mixes verbose model reasoning (`<think>` / `reasoning_content`) into the final answer, and makes long agentic sessions hard to inspect.

**Thesis:** `agent` is a single-binary Linux terminal agent written in Rust that connects directly to an OpenAI-compatible vLLM endpoint (such as `http://192.168.1.8:8000/v1`), streams internal reasoning and nicely formatted Markdown inside a responsive `ratatui` TUI, and executes autonomous `bash` commands inside a zero-dependency native Linux container where only the active project directory is writable.

## 2. Core Design Principles

1. **Zero-Dependency Native Sandboxing:** Sandbox isolation must rely solely on native Linux kernel primitives invoked by the binary itself—requiring no root privileges, no Docker/Podman daemon, and no external helper binaries.
2. **Safe Autonomy Over Prompt Fatigue:** Instead of interrupting the user to approve every command, the sandbox enforces tight filesystem, network, time, and output boundaries so the agent can iterate freely while the user retains instant abort control.
3. **Calm, High-Fidelity Streaming TUI:** The terminal interface must stay responsive and flicker-free under rapid token streams and long-running commands, visually separating reasoning traces, Markdown answers, and tool executions.
4. **Local-First, OpenAI-Compatible Simplicity:** Optimize ergonomics for a local vLLM server (including automatic model discovery and thinking-token support) while staying compatible with standard OpenAI Chat Completions streaming APIs.
5. **Strict Scope Discipline:** Keep `agent` intentionally focused—lean, crash-resilient local sessions (zero external database daemons, opt-out via `--no-save`), a compact auditable set of built-in workspace/sandbox/UX tools (zero MCP or LSP bloat), and transparent layered configuration—so every boundary is straightforward to audit and verify.

## 3. Functional Requirements

### 3.1 Configuration, Startup & Model Discovery

- **FR-1 (Layered Configuration Precedence):** The application must resolve settings in strict descending precedence: CLI flags > environment variables > optional user TOML configuration file > built-in defaults.
- **FR-2 (LLM Connection Settings):** Users must be able to configure the OpenAI-compatible API base URL (e.g., `http://192.168.1.8:8000/v1`), an optional API key / bearer token, model identifier, custom system prompt, and core sampling parameters (such as temperature and max completion tokens).
- **FR-3 (Automatic Model Discovery & Interactive Selection):** When no model identifier is explicitly provided, `agent` must query the configured endpoint's model listing API (`GET /v1/models`) at startup.
  - *The "Why":* Single-model vLLM servers typically serve a long repository identifier (e.g., `nvidia/Qwen3.8-Flash-Next-FP4-Local`), while multi-model endpoints (such as Ollama or locally hosted LiteLLM gateways) expose several models and benefit from interactive selection and mid-conversation switching without restarting.
  - *The "What":* If the server returns zero models and none was configured, `agent` fails fast with an actionable error. If exactly one model is returned, `agent` selects it automatically and displays it in the status bar. If multiple models are returned and `--resume` is active with a `saved_model` still offered by the endpoint, `agent` auto-selects that saved model; otherwise `agent` enters the TUI directly into the searchable floating model picker (`ActiveModal::Models`, where `Esc`/`Ctrl+C` exits cleanly without creating a session). Mid-conversation, `/model` opens the same searchable modal (`Ctrl+R` refreshes `GET /v1/models`) and `/model <id>` switches directly, dynamically updating `max_context_tokens` and `vision_enabled` (rebuilding tools, updating `webfetch`/`explore`, and stripping existing in-memory images on vision → text-only transitions unless capabilities were explicitly pinned).
- **FR-4 (Workspace & Sandbox Configuration):** Users must be able to specify the target project root directory (defaulting to the current working directory at launch) and configure sandbox options: opt-in host network access, additional read-only host bind mounts, extra `PATH` entries, extra environment variables, and execution limits (timeout, output line cap, output byte cap, max agentic turns).

### 3.2 LLM Communication & Agentic Loop

```mermaid
stateDiagram-v2
    [*] --> Idle : startup
    Idle --> StreamingLLM : submit prompt
    StreamingLLM --> ExecutingTool : tool call
    StreamingLLM --> AwaitingQuestion : question tool
    StreamingLLM --> Idle : final answer
    StreamingLLM --> Error : transport error
    ExecutingTool --> StreamingLLM : tool result
    ExecutingTool --> Idle : max turns reached
    AwaitingQuestion --> StreamingLLM : user answers or dismisses
    StreamingLLM --> Cancelling : Esc or Ctrl+C
    ExecutingTool --> Cancelling : Esc or Ctrl+C
    AwaitingQuestion --> Cancelling : Ctrl+C
    Cancelling --> Idle : aborted cleanly
    Error --> Idle : inline error shown
```

- **FR-5 (Persistent, Crash-Resilient Sessions & Explicit Resume):** Conversation history and full TUI transcript state are persisted automatically by default (with `--no-save` / `AGENT_SESSION_SAVE=false` / `[session] enabled = false` opt-out for ephemeral sessions) outside the workspace so session files never pollute version control or become accessible inside the Linux sandbox.
  - *The "Why":* Long autonomous coding sessions are vulnerable to SSH disconnects, terminal closes, OOMs, or server restarts; losing 15 iterations of progress and visual diffs forces expensive rework, while silent auto-resume risks acting on stale context when starting a new task.
  - *The "What":*
    - **Lazy Creation & Retention:** A new session directory is created only on the first submitted prompt (never writing empty sessions). Oldest idle sessions are pruned lazily on startup against configurable per-workspace count (`max_sessions_per_workspace`, default `50`) and age (`max_age_days`, default `30`) caps.
    - **Explicit Resume & Full Fidelity:** Plain `agent` always starts a fresh session. Users explicitly resume via CLI (`agent --resume` / `-r` for the latest idle session in the active workspace, or `agent --resume <id>`) or interactively via the `/sessions` modal, restoring both LLM history and complete visual transcript fidelity (reasoning traces, unified diff cards, bash outputs, explore cards, Q&A summaries, skill badges, notices, and telemetry). Exiting a persisted session prints a one-line `Resume with: agent --resume <id>` hint after terminal restoration.
    - **Crash Recovery & `/continue`:** Progress is checkpointed incrementally (on prompt submission, per-step context usage `StepUsage` before tool batches or early cancel/error exits, before a tool batch, after every individual tool completion, after final replies, and on compaction). Reloading a session interrupted mid-write or mid-tool-batch repairs incomplete batches with synthetic interrupted tool results so history stays structurally valid, restores accurate context occupancy without mutating earlier assistant footers, displays an inline resume notice, remains `Idle`, and lets the user explicitly resume the agentic loop via `/continue` (or send a new steering prompt).
    - **Isolation, Locking & Drift Guardrails:** Session files use private (`0700`/`0600`) permissions and exclusive advisory locks so two processes cannot write to the same session simultaneously. Cross-workspace `--resume <id>` fails fast. Resuming with a different model, updated skills, or `--vision=false` refreshes the system prompt, strips persisted images when vision is disabled, and surfaces inline drift notices. Offline `--list-sessions`, `--delete-session <id>`, and the dedicated `agent sessions` subcommand (`--current`, `--list`, or full-screen offline TUI across all workspaces with live `/` search, workspace scope toggle, sorting, inline title renaming, multi-select bulk deletion, orphan/retention pruning, and direct cross-workspace resume) manage sessions without requiring a running LLM server.
- **FR-6 (Streaming Chat Completions):** Assistant responses must stream incrementally over the OpenAI-compatible Chat Completions streaming API, simultaneously decoding:
  - Standard assistant `content` deltas.
  - Reasoning/thinking deltas, supporting both structured reasoning fields (`reasoning_content` / `reasoning`) and inline `<think>...</think>` tag fallback when a server does not split reasoning fields.
  - Incremental `tool_calls` deltas (call ID, tool name, and streamed JSON arguments).
- **FR-7 (Autonomous Tool Loop):** When the model completes a turn with one or more `bash` tool calls, `agent` automatically executes each tool call in order inside the sandbox without prompting the user for confirmation, appends the structured tool result message to conversation history, and initiates the next streaming LLM request.
  - *The "Why":* Confirmation dialogs interrupt flow and train users to mash "approve". Because v1 restricts writes strictly to the project directory and blocks network by default, immediate sandboxed execution provides fast iteration without exposing the rest of the machine.
  - *The "What":* Tool execution begins immediately, displays live progress in the transcript, and loops back to the LLM until the model produces a final non-tool response or a guardrail triggers.
- **FR-8 (Optional Max Agentic Turn Guardrail):** Each user prompt runs with unlimited tool-calling iterations by default (relying on repetition/tool-loop guards, auto-compaction, and instant `Esc`/`Ctrl+C` cancellation), with an optional positive `max_turns` cap (`--max-turns`, `AGENT_MAX_TURNS`, `agent.max_turns`; `0` disables a configured cap). If a configured limit is exceeded, the loop stops cleanly, informs the user inline, and returns to `Idle` so the user can inspect progress or send a follow-up prompt.
- **FR-9 (Instant Cancellation):** Pressing `Esc` or `Ctrl+C` during `StreamingLLM` or `ExecutingTool` must immediately abort the active HTTP stream or terminate the entire sandboxed process tree, record the turn as cancelled in the transcript, commit any already-completed tools in a multi-tool batch alongside synthetic cancelled tool results so disk state, TUI transcript, and conversation history remain consistent and structurally valid, and return to `Idle` without closing the TUI.
- **FR-10 (Graceful Error Recovery):** Connection refusals, timeouts, non-2xx HTTP responses, mid-stream disconnects, or malformed tool-call JSON must be surfaced clearly inline in the transcript without crashing the TUI or losing prior conversation history.

### 3.3 Native Sandboxed `bash` Tool

- **FR-11 (Tool Contract):** `agent` exposes a built-in `bash` tool for executing non-interactive `/bin/bash` commands inside the Linux container (complementing workspace-jailed file/search tools in `FR-27`). It accepts:
  - `command` (required string): shell command to execute.
  - `timeout` (optional integer, seconds): overrides the default execution timeout up to a configured hard maximum.
  - `max_lines` (optional integer): overrides the default output line truncation limit.
  - `output_limit` (optional integer, bytes): overrides the default output byte cap up to a configured hard maximum.
- **FR-12 (Fresh Unprivileged Container Per Invocation):** Every `bash` invocation runs inside a newly created, unprivileged native Linux container with no external runtime dependency.
  - *The "Why":* Reusing a container across commands introduces hidden state in `/tmp`, background daemons, and modified environment variables that make failures hard to reproduce.
  - *The "What":* Each call starts from a clean container state, executes `/bin/bash -c <command>` with working directory `/work`, and tears down all processes and temporary mounts upon exit.
- **FR-13 (Filesystem Isolation Boundary):** Inside the container:
  - The configured project root is bind-mounted at `/work` with read-write permissions.
  - An ephemeral in-memory `/tmp` is mounted writable for the duration of that single command.
  - Essential host system directories (`/bin`, `/sbin`, `/lib`, `/lib64`, `/usr`, `/etc`) are bind-mounted strictly **read-only** (preserving merged-`/usr` symlinks), with `/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin` in the default container `PATH`.
  - Optional user-configured host directories (such as local language toolchains in `~/.cargo` or `~/.rustup`) may be bind-mounted **read-only** when explicitly configured, along with optional `PATH` additions.
  - All other host paths—including the user's `$HOME`, credentials, SSH keys, and unrelated repositories—are absent and inaccessible from inside the container.
- **FR-14 (Offline-By-Default Network Isolation):** By default, each sandboxed container runs in a fresh isolated network namespace with no external or host network access (preventing unintended data exfiltration or surprise network calls), while bringing the container-local loopback interface (`lo`: `127.0.0.1`/`::1`) `UP` automatically and preserving `CAP_NET_ADMIN` inside the isolated namespace so local client/server tests and ephemeral virtual interfaces (`dummy`/`veth`) work out of the box and reset cleanly on every call. Users may explicitly opt in to host network access via a CLI flag or configuration setting when a workflow requires outbound connectivity (e.g., fetching dependencies).
- **FR-15 (Execution Limits, Process Cleanup & Output Truncation):**
  - Every command enforces a wall-clock timeout (default: 120 seconds) and a combined stdout/stderr volume limit (default: 256 KiB).
  - Exceeding the timeout, exceeding the byte cap, or cancelling the turn must terminate the entire sandboxed process tree (including any spawned subshells or background jobs).
  - Combined output exceeding the byte cap is terminated and truncated to the leading lines (e.g., first 50 lines) with an explicit error notice and guidance for the model.
  - Output within the byte cap that exceeds `max_lines` (default: 1,000 lines) is middle-truncated, preserving leading and trailing lines with a clear `[TRUNCATED N LINES]` marker so the LLM context window stays clean.
  - Non-zero exit codes are returned to the LLM as structured tool output (exit status + captured output) rather than crashing the agent loop, enabling the model to diagnose and fix failures.

### 3.4 Streaming Markdown & Reasoning Presentation

- **FR-16 (Rich Incremental Markdown Rendering):** Assistant `content` must be rendered incrementally in real time with clean terminal typography supporting:
  - Headings (visually weighted by level), paragraphs, and horizontal rules.
  - Inline emphasis: bold, italic, strikethrough, inline code, and formatted links.
  - Ordered and unordered lists (including nested indentation) and blockquotes.
  - Fenced code blocks with language-aware syntax highlighting and distinct framing/background styling.
  - Markdown tables with aligned columns, borders, and wrapping/truncation that respects terminal width.
- **FR-17 (Streaming Stability for Incomplete Markdown):** Partial Markdown syntax received mid-stream (unclosed code fences, incomplete emphasis delimiters, half-transmitted table rows) must render legibly without flickering, garbled control characters, or panics, and settle cleanly into final rendered output as tokens complete.
- **FR-18 (Collapsible Reasoning Block):** Model reasoning tokens must stream into a visually distinct, dimmed section above the corresponding assistant response.
  - *The "Why":* Reasoning models (such as Qwen3-family models served on vLLM) often produce hundreds or thousands of thinking tokens per turn; mixing them with the final answer degrades readability, while hiding them completely removes visibility into what the model is doing.
  - *The "What":* Reasoning blocks clearly indicate active thinking while streaming (with elapsed thinking time or line count) and can be expanded or collapsed via a dedicated keybind without altering underlying conversation history.
- **FR-19 (Tool Execution Visibility):** Each `bash` invocation must render as a distinct transcript block showing the exact command string, a live execution status indicator while running, exit status and duration upon completion, and a concise/collapsible preview of captured output.
- **FR-20 (Status Bar & Per-Step Telemetry):** The TUI must display persistent status and composer telemetry showing the active workspace path, model name, sandbox network mode (`offline` or `net`), vision mode (`vision` when enabled), current agent state (`idle`, `thinking`, `streaming`, `preparing <tool>` when streaming tool-call arguments—falling back to `streaming` before the tool name arrives and immediately finalizing active reasoning blocks, `running bash`, `fetching`, `exploring`, `compacting` during both manual `/compact` and automatic compaction, `switching model`, `awaiting question`), and live per-step context/throughput metrics:
  - *Status Bar:* Updates after every completed LLM step inside a turn (before tool batches run) with exact latest-step context occupancy (`prompt_tokens + completion_tokens`), a matching context window percentage when `max_context_tokens` / `max_model_len` is known, and the latest step's decode throughput in `tok/s` (guarded against tiny/sub-100ms tool-call steps by requiring `≥ 8` completion tokens and `≥ 100ms`, carrying forward the prior `tok/s` otherwise). Stale context telemetry clears immediately upon manual `/compact` or auto-compaction (both live and on `--resume`), and subagent `explore` calls never perturb the main status bar.
  - *Assistant Message Footer:* Records the turn-wide elapsed duration and turn-average decode `tok/s` on completion.

### 3.5 TUI Interaction, Navigation & Commands

- **FR-21 (Multi-Line Input Composer):** Provide a dedicated multi-line prompt input box supporting cursor movement, word/line editing, bracketed paste (preserving pasted newlines without prematurely submitting), explicit newline insertion (`Shift+Enter` or `Alt+Enter`), and submission (`Enter`).
- **FR-22 (Transcript Viewport & Smart Auto-Follow):** The conversation transcript must support smooth vertical scrolling via keyboard (`Up`/`Down`, `PageUp`/`PageDown`, `Home`/`End`) and mouse wheel. Auto-follow keeps the latest streamed line visible by default, automatically pauses when the user scrolls upward to inspect earlier messages, and resumes when scrolling back to the bottom or invoking a jump-to-bottom action.
- **FR-23 (Transcript Text Selection & Clipboard Copy):** Users must be able to click-and-drag (including multi-line and reverse drag) or double-click a word directly in the transcript viewport to highlight text and automatically copy it to the system clipboard on release, in addition to an explicit keybind (`Ctrl+Y`) and `/copy` command for copying the active selection or latest assistant Markdown response (with visual status confirmation).
- **FR-24 (Slash Commands & Autocomplete Popup):** The input composer must recognize built-in slash commands and display a compact floating autocomplete popup anchored directly above the composer whenever a single-line prompt starts with `/` (without whitespace), listing matching built-in commands (including alias matching for `/resume` and `/exit`) and discovered `/<skill-id>` skills ranked with prefix matches first (`↑`/`↓` navigates, `Tab` completes into the composer with a trailing space for argument-taking commands, `Enter` executes built-ins immediately or completes partial skills to `/<skill-id> `, `Esc` dismisses the popup before clearing input):
  - `/help`: Open a scrollable floating modal dialog displaying categorized slash commands, keyboard shortcuts, and mouse/selection controls over a dimmed backdrop scrim without appending to the session transcript (`Esc` closes the modal).
  - `/model [id]`: When `Idle`, open the searchable floating model picker (`GET /v1/models`, live type-to-filter, `↑`/`↓` navigation, `Enter` to switch, `Ctrl+R` to refresh, `Esc` to clear filter or close) or switch directly to `<id>`, refreshing unpinned context limits and vision capabilities dynamically.
  - `/skills`: Open a scrollable floating skill-picker modal listing discovered skills (`/<id>`, name, description) over a dimmed backdrop scrim (`↑`/`↓` navigates, `Enter` inserts `/<id> ` into the composer and closes, `Esc` closes; displays discovery paths read-only when no skills are configured) without appending to the session transcript.
  - `/sessions` (or `/resume`): When `Idle` and persistence is enabled, open a scrollable floating session browser listing saved sessions for the active workspace (ID, timestamp, turn count, `(current)` / `(active)` / `(interrupted)` badges, prompt snippet) over a dimmed backdrop scrim (`↑`/`↓` navigates, `Enter` switches to an idle session, `d`/`Delete` with confirmation deletes an idle session, `Esc` closes).
  - `/continue`: When `Idle`, resume an interrupted or mid-batch-cancelled turn directly from the pending `User` or `Tool` message in conversation history without injecting a duplicate user message.
  - `/<skill-id> [prompt]`: Inject the matching skill directly into the turn alongside an optional prompt.
  - `/compact`: Manually summarize and compact conversation history (preserving scrollable pre-compaction transcript blocks).
  - `/clear`: Reset in-memory conversation history, clear the transcript viewport, and start a fresh session ID non-destructively (leaving the previous session saved on disk).
  - `/copy`: Copy the latest assistant response to the system clipboard.
  - `!<command>`: Prefixing a prompt with `!` highlights the composer in sandbox shell mode (`! bash · sandbox (offline|net)`); pressing `Enter` executes that single command directly inside the native Linux sandbox (reusing the `ToolCall` card, output caps, and `Esc`/`Ctrl+C` abort), reverts the composer immediately to normal conversation mode without triggering an LLM turn, persists the result in the active session (`UserShellCommand`), and buffers the structured output (`<user_shell_command>`) to prepend into the next submitted user prompt so strict `user`/`assistant` role alternation holds across all backends.
  - `/quit` (or `/exit`): Terminate any active work cleanly and exit the TUI.
- **FR-25 (Interactive `question` Tool):** In interactive TUI sessions, the agent exposes a built-in `question` tool allowing the model to ask one or more structured clarifying questions (`header`, `question`, `options: [{ label, description }]`, optional `multiple: bool`).
  - *The "Why":* Rather than guessing ambiguous requirements or burying multiple questions inside long prose, structured prompts let the user resolve key choices in seconds.
  - *The "What":* When invoked, the agent loop suspends and displays an interactive question panel in the TUI with single-select or multi-select controls, tab switching for batched questions, an automatically appended `"Type your own answer"` free-form entry, `Esc` to dismiss without answering, and `Ctrl+C` to cancel the turn. Submitted answers are rendered as a compact Q&A summary card in the transcript and returned to the LLM as the tool result.
- **FR-26 (Skills Discovery, Invocation & Read-Only Sandbox Mounting):** `agent` discovers reusable `<id>/SKILL.md` skills (YAML frontmatter `name` and required `description`, plus Markdown instructions and optional companion files) from `~/.config/agent/skills` (or `$XDG_CONFIG_HOME/agent/skills`), optional user-configured extra directories (`skills.paths`, `AGENT_SKILLS_DIRS`, `--skills-dir`), and `<workspace>/.agent/skills` (workspace overrides on ID collision).
  - *The "Why":* Skills keep the base system prompt lean while giving the agent reusable domain workflows and companion reference files without exposing `$HOME` inside the sandbox.
  - *The "What":* When skills exist, a lightweight `<available_skills>` catalog is appended to the system prompt, the `skill({ id })` tool loads full instructions on demand, `/skills` lists discovered skills, `/<skill-id> [prompt]` injects a skill directly into a user turn, and each discovered skill directory is automatically bind-mounted strictly read-only at `/skills/<id>` inside the `bash` container. Malformed skills emit non-fatal startup warnings.
- **FR-27 (Workspace-Jailed File & Search Tools):** Provide fast pure-Rust `read_file` (1-based line numbers, also supports read-only `/skills/<id>/...`), `edit_file` (exact-match uniqueness enforcement + colored unified diff card in the TUI), `write_file`, and `.gitignore`-aware `glob` and `grep` strictly confined to the canonicalized workspace root (rejecting `..` and symlink escapes).
- **FR-28 (Safe `webfetch` With Proxy, Domain Allowlist & Image Fetch):** Provide a host-side read-only `webfetch` tool converting HTML to clean Markdown/text with timeout and byte caps while keeping `bash` offline; when vision is enabled, `webfetch` also fetches validated raster images (PNG, JPEG, WebP, GIF) up to the configured image byte cap. Block loopback, link-local, and RFC1918/ULA private IPs across all redirect hops by default (`webfetch.allow_private_ips = false`), and support an optional external proxy (`webfetch.proxy` / `AGENT_WEBFETCH_PROXY` / `--webfetch-proxy`) plus a built-in domain allowlist (`webfetch.allowed_domains` / `--webfetch-allow-domain`). While in flight, display live `Fetching <url>` status in the composer caption, and render completed fetches in the transcript with full credential-redacted URLs (wrapping cleanly across lines, and always splitting HTTP redirects onto two lines as `<requested>` + `→ <final>`).
- **FR-29 (Read-Only `explore` Subagent):** Expose `explore(mission, files?)` spawning a read-only subagent with its own context window (unlimited turns by default, with an optional `subagent_max_turns` cap), access to `read_file`, `read_image` (when vision is enabled), `glob`, `grep`, read-only `bash` (`/work` mounted read-only in the Linux sandbox), and `report_findings` (falling back to final assistant text if omitted), streaming live step progress and per-step/final subagent context size (`%`) and decode `tok/s` into the parent TUI `ExploreCard` (persisted across `--resume`, independent of the main status bar) and sharing `CancellationToken` abort semantics.
- **FR-30 (Context Compaction, Image Retention & Loop Protection):** Automatically deduplicate superseded identical read-only tool outputs (`read_file`, `read_image`, `glob`, `grep`, `webfetch`) and enforce a configurable rolling cap on active images in conversation history (`agent.max_images_in_context`, default `4`); strip image payloads before auto-compaction (when prompt tokens cross `compact_threshold_ratio × max_context_tokens`, auto-derived from vLLM `max_model_len`) or manual `/compact`, inheriting configured/server sampling parameters (avoiding reasoning-model budget starvation), displaying live `Compacting context…` status, avoiding consecutive `user` messages, diagnosing empty/truncated summaries clearly, and skipping repeated auto-compaction retries for the remainder of the current turn after a failure; abort runaway streaming repetition loops (including during compaction) and break 3× consecutive identical tool-call loops with corrective warnings in both the main agent and `explore` subagent.
- **FR-31 (Vision-Gated Image Reading Tools):** For models that support image inputs, enable visual inspection of workspace and `/skills/<id>/...` images via a dedicated `read_image` tool (and remote image URLs via `webfetch`).
  - *The "Why":* Sending image payloads to text-only models triggers HTTP 400 errors, while exposing `read_image` to non-vision models wastes turns; gating capability cleanly protects text-only sessions while giving multimodal models safe, bounded visual inspection.
  - *The "What":* Auto-detect vision support via `GET /v1/models` multimodal metadata or a zero-inference vLLM `POST /tokenize` multimodal probe (defaulting to disabled when neither determines support), with explicit override (`llm.vision`, `AGENT_VISION`, `--vision`). Supported formats (PNG, JPEG, WebP, GIF) are validated by magic bytes, protected by raw input size (`agent.max_image_input_bytes`, default 50 MiB local / 20 MiB remote) and decompression-bomb pixel ceilings, automatically downscaled/re-encoded when exceeding `agent.max_image_bytes` (default 5 MiB) or `agent.max_image_dimension` (default 2048 px), and confined to the same workspace/skills path jail and `webfetch` SSRF/allowlist boundaries.

### 3.6 UI/UX Standards & Guidelines

- **Layout Stability:** Panels (transcript viewport, input composer, status bar) must adapt cleanly to terminal resize events (`SIGWINCH`) without overlapping text, clipped borders, or panic on small terminal dimensions (graceful minimum-size fallback message).
- **Clear Visual Hierarchy:** User prompts, assistant reasoning, assistant Markdown answers, `bash` tool cards, and error/cancellation banners must be visually distinguishable using consistent styling that remains readable on both dark and light ANSI-capable terminals.
- **Terminal Hygiene:** Raw mode, alternate screen, bracketed paste, and mouse capture must always be cleanly restored on normal exit, signal termination (`SIGINT`/`SIGTERM`/`SIGHUP`), or unexpected panic so the user's shell is never left corrupted.

## 4. Non-Functional Requirements

- **NFR-1 (Platform & Packaging):** Targets Linux (`x86_64` and `aarch64`) with unprivileged user namespace support enabled in the kernel. Ships as a single self-contained Rust binary with zero runtime dependency on Docker, Podman, bubblewrap, or scripting runtimes.
- **NFR-2 (UI Responsiveness):** Input handling, viewport scrolling, reasoning collapse/expand toggles, and cancellation keypresses must remain responsive (< 50 ms input-to-render latency; ≥ 30 FPS under active streaming) regardless of LLM network latency or CPU-bound sandboxed `bash` commands.
- **NFR-3 (Bounded Memory & Context Protection):** Tool output capture must never buffer unbounded memory in the host process (enforced strictly at the configured byte cap). Rendered transcript layout must handle multi-thousand-line sessions smoothly without noticeable lag during streaming or scrolling.
- **NFR-4 (Clean Process & Resource Teardown):** No orphaned container processes, child subshells, or leaked temporary root mount directories may remain after a tool call finishes, times out, is cancelled, or the application exits.
- **NFR-5 (Security & Privacy Boundary):** `agent` must never send telemetry. Inside the default offline sandbox, `bash` commands must have no network access, must be unable to modify any host file outside `/work` and ephemeral `/tmp`, and must not see unmounted host paths such as `$HOME`. Pure-Rust file/search tools must reject path traversal and symlink escapes outside the canonicalized workspace (or read-only `/skills/<id>` roots). Host-side `webfetch` requests are strictly read-only, block loopback/private/link-local IPs across all redirect hops by default (SSRF guard), support domain allowlisting and external proxies, and can be disabled entirely via `webfetch.enabled = false`.
- **NFR-6 (Deterministic Automated Testability):** Core agent state transitions, OpenAI SSE/reasoning/tool-call stream decoding, Markdown-to-styled-lines conversion, configuration precedence, and Linux sandbox isolation must all be testable headlessly without requiring an interactive terminal or a live remote vLLM server.

## 5. Explicit Non-Goals

The following capabilities are **deliberately out of scope** to keep the implementation lean, auditable, and focused:

- **External Database Daemons & Cloud Session Sync:** Sessions use local, zero-dependency append-only files per workspace; remote sync, multi-machine replication, and external database servers are out of scope.
- **External Tool Protocols (MCP) & LSP Integration:** No Model Context Protocol (MCP) server orchestration or language server (`rust-analyzer`/`gopls`) lifecycle management.
- **Per-Command Confirmation Prompts:** No interactive Allow/Deny modal or command allowlist engine; safety relies on the native container boundary and instant user abort.
- **Multi-Agent Orchestration & Planning:** No background agent schedulers, task trackers, or multi-persona workflows.
- **External Container Backends:** No Docker, Podman, or `bubblewrap` wrapper backends.
- **Non-Linux OS Support:** macOS and Windows are out of scope because the sandbox directly uses Linux kernel namespaces.
- **Non-OpenAI Wire Protocols & Non-Tool Multimodal Inputs:** No native Ollama/Anthropic protocols, user-prompt image attachment commands/drag-drop, audio/video inputs, or voice interfaces (multimodal support is scoped to model-invoked `read_image` and `webfetch` image tools).
- **Interactive PTY Commands Inside `bash`:** Full-screen interactive programs (`vim`, `nano`, `less`, `htop`, interactive password prompts) are unsupported inside the `bash` tool.
- **LLM Hosting & Lifecycle Management:** `agent` is strictly a client; launching, configuring, or managing vLLM servers is out of scope.
