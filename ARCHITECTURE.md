# Architecture (How)

> **Status:** Implemented v0.1.0 architecture matching [`SPECIFICATION.md`](SPECIFICATION.md).

## Document Overview

- **1. High-Level Layered Architecture:** Primary boundaries, dependency direction, and process layout.
- **2. Core Standards, Conventions & Units:** Approved crate boundaries, canonical units, Unicode width rules, and error/async conventions.
- **3. Async Runtime & Event Flow:** Concurrency topology separating TUI rendering, LLM streaming, and sandbox execution.
- **4. LLM Transport & Agentic Loop Pipeline:** OpenAI-compatible SSE decoding, reasoning extraction, tool-call assembly, and cancellation-safe history invariants.
- **5. Native Linux Sandbox (`bash` Tool):** Single-threaded self-re-exec worker, namespace setup, `pivot_root` filesystem layout, bounded I/O, and atomic process-tree teardown.
- **6. Streaming Markdown & TUI Rendering Pipeline:** `pulldown-cmark` + `syntect` conversion, incomplete-fence stabilization, width-keyed block caching, and OSC 52 clipboard output.
- **7. Configuration & Wire Schemas:** Layered precedence, TOML schema, environment variables, CLI surface, and `bash` tool JSON contract.

---

## 1. High-Level Layered Architecture

The target architecture enforces a strict separation between **pure domain/presentation logic** and **I/O / OS side effects**. The `agent` orchestration loop and TUI state transitions depend on abstract traits rather than concrete HTTP sockets, Linux syscalls, or terminal devices—making nearly every subsystem deterministically testable without a live TTY or vLLM server.

```mermaid
flowchart TD
    Main["CLI Bootstrap & Worker Dispatch"] --> Config["Config Loader<br/>(CLI > Env > TOML > Defaults)"]
    Main -->|"__sandbox_worker<br/>(pre-Tokio, single-threaded)"| Worker["Linux Namespace Worker<br/>(nix syscalls + pivot_root)"]
    Main -->|"normal launch"| TUI["TUI Shell<br/>(ratatui + crossterm + OSC 52)"]

    TUI --> Markdown["Markdown & Highlight Engine<br/>(pulldown-cmark + syntect + cache)"]
    TUI <-->|"mpsc commands / events"| Agent["Agent Orchestration Core<br/>(Turn Loop & History State)"]

    Agent -->|"LlmClient trait"| LLM["OpenAI-Compatible SSE Client<br/>(reqwest)"]
    Agent -->|"ToolExecutor trait"| SandboxHost["Sandbox Host Runner<br/>(spawn /proc/self/exe + limits)"]

    SandboxHost -.->|"pipe JSON spec + SIGKILL"| Worker
```

### Module Responsibilities

| Module Path | Responsibility | Forbidden Dependencies |
| :--- | :--- | :--- |
| `src/main.rs` | Intercept hidden sandbox worker entrypoint (`__sandbox_worker`) **before** starting Tokio; otherwise load config, resolve model, install terminal panic hook, start TUI + agent tasks. | Must not initialize threads or Tokio before worker dispatch. |
| `src/config.rs` | Merge CLI flags, env vars, optional TOML file, and defaults; validate bounds and paths. | No TUI, no HTTP, no syscalls. |
| `src/llm.rs` | `LlmClient` trait + `OpenAiClient` (`reqwest`) for `GET /v1/models` and streaming `POST /v1/chat/completions`, `SseFramer`, `ThinkTagSplitter`, `ToolCallAssembler`. | No TUI, no sandbox. |
| `src/agent.rs` | Conversation history, turn state machine, streaming delta/reasoning/tool-call orchestration (`bash` + `question`), turn-limit and cancellation-safe atomic history commits. | No direct `reqwest`, `ratatui`, or `nix` calls. |
| `src/question.rs` | `QuestionPrompter` trait, `question` tool OpenAI JSON schema, argument validation, and structured answer formatting for the LLM. | No TUI, no HTTP, no sandbox. |
| `src/skills.rs` | `SkillRegistry` discovery (`<id>/SKILL.md` frontmatter parser + companion file listing), `<available_skills>` catalog, `skill` tool schema, and `/skills/<id>` read-only sandbox mount pairs. | No TUI, no HTTP, no syscalls. |
| `src/sandbox/mod.rs` & `src/sandbox/worker.rs` | `ToolExecutor` trait, `SandboxHost` bounded process runner, and single-threaded Linux namespace worker (`unshare`, `fork`, `pivot_root`, minimal `/dev`, `execve`). | No TUI, no HTTP. |
| `src/markdown.rs` | Pure conversion from Markdown text + terminal width into cached `ratatui::text::Line<'static>` with `syntect` highlighting, incomplete-fence stabilization, and table wrapping. | No async runtime, no I/O, no terminal control. |
| `src/tui/` (`mod.rs`, `app.rs`, `render.rs`) | `AppState`, `ratatui` widget rendering, virtualized scroll viewport with smart auto-follow, multi-line composer, slash commands, terminal RAII restoration, and OSC 52 clipboard emission. | No direct HTTP or Linux container syscalls. |

---

## 2. Core Standards, Conventions & Units

Pinning down cross-module technical conventions prevents subtle integration bugs:

- **Single-Purpose Crate Boundaries:**
  - Async runtime & cancellation: `tokio`, `tokio-util` (`CancellationToken`).
  - HTTP & SSE: `reqwest` (streaming byte chunks parsed by an internal minimal SSE framer rather than a rigid vendor SDK, ensuring lossless access to non-standard vLLM fields such as `reasoning_content`).
  - Serialization & config: `serde`, `serde_json`, `toml`.
  - CLI parsing: `clap` (derive API).
  - Terminal UI: `ratatui`, `crossterm`.
  - Markdown & syntax highlighting: `pulldown-cmark`, `syntect` (with bundled default syntax/theme sets), `unicode-width`.
  - Linux kernel APIs: `nix` (idiomatic safe wrappers around `unshare`, `mount`, `umount2`, `pivot_root`, `sethostname`, `prctl`, `fork`, `waitpid`, `execve`).
  - Error handling: `thiserror` for typed module errors; `anyhow` strictly at the top-level binary boundary.
- **Canonical Units:**
  - Timeouts and durations are stored internally as `std::time::Duration`; serialized config keys use explicit integer seconds (e.g., `timeout_secs`).
  - Byte caps use `usize` in binary IEC units (`256 * 1024` = 256 KiB).
  - Terminal column widths and wrapping **must** use `unicode-width` cell widths—never UTF-8 byte lengths (`str::len`) or scalar counts (`chars().count()`).
- **Encoding & Resilience:**
  - Arbitrary `bash` stdout/stderr bytes are decoded with `String::from_utf8_lossy` after byte-cap enforcement; binary output must never trigger UTF-8 panics.
  - All panics in TUI mode pass through a custom panic hook that restores terminal raw mode, alternate screen, mouse capture, and bracketed paste before printing the panic payload.

---

## 3. Async Runtime & Event Flow

To guarantee `< 50 ms` UI responsiveness (NFR-2) while streaming tokens or executing CPU-heavy sandbox commands, the TUI event loop never blocks on network or subprocess I/O.

```mermaid
sequenceDiagram
    participant User as Terminal (crossterm)
    participant TUI as TUI Loop (ratatui)
    participant Agent as Agent Task (tokio)
    participant vLLM as vLLM HTTP/SSE
    participant Box as Sandbox Process

    User->>TUI: Submit prompt (Enter)
    TUI->>Agent: UiCommand::SubmitPrompt(text)
    Agent->>vLLM: POST /chat/completions (stream: true)
    loop SSE Chunks
        vLLM-->>Agent: delta (reasoning / content / tool_calls)
        Agent-->>TUI: AgentEvent::ReasoningDelta / ContentDelta
        Note over TUI: Coalesce deltas; redraw at <= 33ms tick
    end
    Agent-->>TUI: AgentEvent::ToolStarted { id, command }
    Agent->>Box: Spawn /proc/self/exe __sandbox_worker
    Box-->>Agent: Bounded stdout/stderr + exit status
    Agent-->>TUI: AgentEvent::ToolFinished { id, status, duration, preview }
    Agent->>vLLM: Follow-up POST with tool result
    vLLM-->>Agent: Final content deltas + usage
    Agent-->>TUI: AgentEvent::TurnCompleted { usage, elapsed }
```

### Channel & Cancellation Contract

- **`UiCommand` (TUI -> Agent, bounded `mpsc`):** `SubmitPrompt(String)`, `CancelTurn`, `ClearHistory`, `Shutdown`.
- **`AgentEvent` (Agent -> TUI, bounded `mpsc`):** `TurnStarted`, `ReasoningDelta(String)`, `ContentDelta(String)`, `ToolStarted { call_id, command }`, `ToolFinished { call_id, status, exit_code, duration, output_preview, truncated }`, `TurnUsage { prompt_tokens, completion_tokens, duration }`, `TurnCancelled`, `TurnError(String)`, `TurnFinished`.
- **Render Coalescing:** Incoming `ReasoningDelta` / `ContentDelta` events append to the active transcript block and flip a `dirty` flag. A frame timer (~30–60 FPS, e.g., 33 ms tick) triggers layout + `Terminal::draw` only when `dirty` is set or user input/resize arrived, preventing CPU thrashing when a local vLLM server streams >150 tokens/sec.
- **Cooperative Cancellation:** Each active user turn owns a fresh `CancellationToken`. Pressing `Esc` or `Ctrl+C` during an active turn sends `UiCommand::CancelTurn` (and directly triggers the shared token) so both `reqwest` stream polling and the sandbox process supervisor abort immediately without waiting for network timeouts.

---

## 4. LLM Transport & Agentic Loop Pipeline

### 4.1 Model Discovery (`GET /v1/models`)

When `model` is unset in CLI/env/TOML:
1. Issue `GET <base_url>/models` (with optional `Authorization: Bearer <api_key>` header and short startup timeout, e.g., 10 s).
2. Parse `{ "data": [{ "id": "..." }] }`.
3. If `data.len() == 1`, adopt `data[0].id`.
4. If `data.is_empty()` or `data.len() > 1`, fail before entering TUI alternate screen with an actionable message listing the discovered IDs and showing `--model <id>`.

### 4.2 Streaming SSE, Reasoning & Tool-Call Decoding

vLLM endpoints may emit reasoning either via structured delta fields (`delta.reasoning_content` or `delta.reasoning`) or inline inside `delta.content` wrapped in `<think>...</think>` tags. The stream decoder normalizes both into distinct `ReasoningDelta` and `ContentDelta` events:

1. **SSE Line Framer:** Incrementally buffers raw UTF-8 bytes from `reqwest::Response::bytes_stream()`, splits on `\n` / `\r\n`, ignores comments (`:`) and empty keep-alives, strips `data: `, terminates cleanly on `[DONE]`, and parses JSON chunks.
2. **Reasoning Splitter State Machine:**
   - If `delta.reasoning_content` or `delta.reasoning` is present, emit `ReasoningDelta` directly and disable inline `<think>` parsing for the remainder of the stream.
   - Otherwise on `delta.content`, run a 3-state streaming tag matcher (`Start` -> `InThink` -> `ContentOnly`): `<think>` is only recognized at the start of assistant content (ignoring leading whitespace) and transitions permanently to `ContentOnly` once `</think>` closes or once any non-tag content begins. This handles split tags across arbitrary token boundaries (e.g., `"<thi"` + `"nk>"`) while ensuring literal `<think>` mentions inside Markdown prose or code blocks are never misrouted into reasoning. On stream end, flush any buffered prefix.
3. **Tool-Call Assembler:** OpenAI streaming sends tool calls incrementally keyed by `delta.tool_calls[i].index` (`id`, `function.name`, and partial `function.arguments` fragments). The assembler accumulates fragments per index into `Vec<ToolCall>` and validates JSON arguments only once `finish_reason == "tool_calls"` (or stream end).
   - If a tool call has malformed JSON arguments or an unknown tool name, the agent does **not** crash; it records a structured error tool result for that `tool_call_id` so the model can self-correct on the next turn.
4. **Usage Telemetry:** Requests set `"stream_options": { "include_usage": true }` so vLLM emits a final usage chunk (`prompt_tokens`, `completion_tokens`). Throughput is computed as:
   $$\text{tokens/sec} = \frac{\text{completion\_tokens}}{\Delta t_{\text{stream}}}$$
   where $\Delta t_{\text{stream}}$ is elapsed wall time from first token received (or request start if single chunk) to stream completion.

### 4.3 History Consistency & Cancellation Semantics

OpenAI Chat Completions APIs reject conversation histories where an assistant message contains `tool_calls` without matching subsequent `role: "tool"` messages (or trailing corrupted turns).

- **Atomic Turn Commit:** Before invoking `bash`, the assistant message (including its `tool_calls`) is staged alongside pending tool results.
- **On Normal Completion:** Assistant message + all matching `role: "tool"` results are committed in order, and the loop increments `iteration += 1` (stopping cleanly if `iteration >= max_turns`).
- **On Cancellation (`Esc` / `Ctrl+C`) or Transport Error:**
  - If cancelled during `StreamingLLM`: discard partial `tool_calls`; retain any already-streamed visible text in the TUI with a `[Cancelled]` marker (and either omit the aborted incomplete turn from future LLM context or commit a clean assistant message with no dangling `tool_calls`).
  - If cancelled during `ExecutingTool`: synthesize a `"Command cancelled by user"` tool result for the aborted call and any remaining unexecuted `tool_calls` from that same assistant turn—or roll back the uncompleted assistant tool-call turn cleanly—guaranteeing the conversation array sent on the next user prompt always satisfies OpenAI's message-pairing rules.
  - **Chosen strategy:** Roll back uncommitted in-flight `tool_calls` from the LLM message array while keeping the visual transcript entry marked `[Cancelled]` in the TUI. That prevents confusing the model with half-finished tool trajectories while preserving full user visibility.

---

## 5. Native Linux Sandbox (`bash` Tool)

The sandbox implements `FR-11` through `FR-15` using native Linux kernel namespaces with zero external runtime dependencies.

### 5.1 Why Pre-Tokio Single-Threaded Self-Re-Exec?

On Linux, `unshare(CLONE_NEWUSER)` fails with `EINVAL` if the calling process has more than one OS thread (which is always true once Tokio initializes its thread pool). Furthermore, `unshare(CLONE_NEWPID)` does not move the calling process into the new PID namespace—only its **first forked child** becomes PID 1 inside that namespace.

To handle both constraints cleanly and safely:
1. The host `SandboxHost` spawns `/proc/self/exe __sandbox_worker` using `tokio::process::Command`.
2. In `main()`—**before** building any Tokio runtime or spawning background threads—the binary checks `std::env::args_os().nth(1) == Some("__sandbox_worker")`. If matched, it enters the synchronous, strictly single-threaded `sandbox::worker::run()` path and never returns to TUI code.
3. The worker configuration (`SandboxSpec` JSON: workspace path, command string, read-only binds, network flag, extra `PATH`, extra env, temp root path) is written by the parent into a dedicated pipe (stdin before redirection), avoiding `/proc/<pid>/cmdline` exposure and Linux `MAX_ARG_STRLEN` (128 KiB) limits on long scripts.

### 5.2 Worker Isolation Sequence

```mermaid
flowchart TD
    A["Parent creates TempDir mountpoint<br/>and spawns /proc/self/exe __sandbox_worker"] --> B["Worker (single-threaded):<br/>read SandboxSpec JSON from stdin pipe<br/>PR_SET_PDEATHSIG(SIGKILL)"]
    B --> C["unshare(CLONE_NEWUSER | CLONE_NEWNS |<br/>CLONE_NEWPID | CLONE_NEWUTS | [CLONE_NEWNET])"]
    C --> D["Write /proc/self/setgroups='deny'<br/>uid_map='0 host_uid 1', gid_map='0 host_gid 1'"]
    D --> E["fork()"]
    E -->|"Parent (Supervisor)"| F["waitpid(pid1)<br/>Forward SIGTERM/SIGKILL to PID 1<br/>Propagate exit code"]
    E -->|"Child (PID 1 in new PID ns)"| G["PR_SET_PDEATHSIG(SIGKILL)<br/>sethostname('agent-sandbox')<br/>mount(MS_PRIVATE | MS_REC) on /"]
    G --> H["Mount tmpfs on new_root<br/>Bind RO: /bin,/lib,/lib64,/usr,/etc + extra RO binds<br/>Bind RW: workspace -> /work<br/>Mount tmpfs /tmp, proc /proc, minimal /dev"]
    H --> I["pivot_root(new_root, .old_root)<br/>chdir('/work')<br/>umount2('/.old_root', MNT_DETACH) + rmdir<br/>Remount / read-only"]
    I --> J["Redirect stdin -> /dev/null<br/>Sanitize env (HOME=/tmp, PATH)<br/>execve('/bin/bash', ['bash', '-c', cmd])"]
```

### 5.3 Filesystem & Mount Hardening Details

- **Read-Only Bind Remounting in Unprivileged User Namespaces:** On modern Linux kernels, remounting a bind mount read-only (`MS_BIND | MS_REMOUNT | MS_RDONLY`) fails with `EPERM` if locked mount flags from the host mount (such as `MS_NOSUID`, `MS_NODEV`, `MS_NOEXEC`, `MS_NOATIME`, `MS_RELATIME`) are stripped. The worker inspects existing mount flags via `statvfs` (`f_flag`) and preserves them when adding `MS_RDONLY`.
- **Container Root Lockdown:** After `pivot_root` and detaching `/.old_root`, the container root `/` itself is remounted `MS_REMOUNT | MS_RDONLY`. Thus **only** `/work` (project root, RW) and `/tmp` (ephemeral `tmpfs`, size-capped e.g. `size=256M,nosuid,nodev`) accept writes; attempts to write anywhere else (`/etc`, `/usr`, `/root`, `/`) fail with `EROFS`.
- **Minimal `/dev`:** Instead of exposing host `/dev` (which reveals block devices and host TTYs), the worker mounts a small `tmpfs` on `/dev` (`mode=0755,size=64k`) and bind-mounts only safe device nodes (`/dev/null`, `/dev/zero`, `/dev/full`, `/dev/random`, `/dev/urandom`, `/dev/tty`), plus symlinks `/dev/fd -> /proc/self/fd`, `/dev/stdin -> /proc/self/fd/0`, `/dev/stdout -> /proc/self/fd/1`, `/dev/stderr -> /proc/self/fd/2`.
- **Optional Read-Only Host Mounts:** Configured `ro_binds` (e.g., `~/.cargo` or `~/.rustup`) are canonicalized on the host, validated to exist, bind-mounted at matching paths inside `new_root`, and remounted strictly read-only. They are never mounted over `/work`.
- **Network Isolation:** Unless `allow_network = true`, `CLONE_NEWNET` creates a fresh network namespace with no external interfaces—every outbound socket attempt fails immediately with `ENETUNREACH`.
- **Atomic Process-Tree & TempDir Cleanup:**
  - Because the bash process runs as **PID 1** of a private PID namespace, sending `SIGKILL` to PID 1 causes the Linux kernel to **atomically terminate every descendant process and background subshell** in that namespace—guaranteeing zero orphan processes on timeout, byte-cap breach, or `Esc`/`Ctrl+C`.
  - Because `new_root` lives inside a private mount namespace, its `tmpfs` vanishes automatically when the namespace exits, and the host parent's RAII `TempDir` removes the empty host mountpoint directory on drop—guaranteeing zero `/tmp` leaks.

### 5.4 Bounded Output Capture & Truncation

- **Host-Side Bounded Reader:** The parent reads merged stdout/stderr asynchronously into a `Vec<u8>` capped strictly at `output_limit` bytes (default `262_144` / 256 KiB; configurable hard ceiling e.g. 1 MiB). As soon as incoming bytes exceed `output_limit`, the parent kills the worker process immediately, stops reading, decodes lossy UTF-8, and truncates to the first 50 lines with an explicit `OUTPUT LIMIT EXCEEDED` diagnostic for the LLM.
- **Line-Count Middle Truncation:** If total bytes stay within `output_limit` but line count $N > \text{max\_lines}$ (default `1000`), output is middle-truncated by keeping the leading $\max(0, \text{max\_lines} - 50)$ lines and the trailing `50` lines separated by `\n\n... [ TRUNCATED (N - max_lines) LINES ] ...\n\n`.

---

## 6. Streaming Markdown & TUI Rendering Pipeline

### 6.1 Incremental Markdown + Syntax Highlighting

Re-parsing and syntax-highlighting the entire conversation on every token would scale poorly ($O(T \cdot L)$). Instead, the transcript is modeled as an ordered list of discrete `TranscriptBlock` entries (`UserPrompt`, `Reasoning`, `AssistantMarkdown`, `ToolCall`, `SystemNotice`), each owning a width-keyed render cache:

```mermaid
flowchart LR
    Raw["Raw Markdown Buffer"] --> Pre["Streaming Stabilizer<br/>(auto-close open code fences)"]
    Pre --> Parse["pulldown-cmark Event Stream<br/>(Tables, Strikethrough, Lists, Code)"]
    Parse --> Highlight["syntect Highlighter<br/>(lazy SyntaxSet / ThemeSet)"]
    Highlight --> Layout["Unicode-Width Line Wrapper<br/>& Table Column Formatter"]
    Layout --> Cache["BlockRenderCache<br/>(keyed by width + collapsed state)"]
    Cache --> Slice["Viewport Virtualizer<br/>O(H) slice draw in ratatui"]
```

- **Complexity Bounds:**
  - Completed blocks: $O(1)$ cache hit per frame; invalidated only on terminal resize (`width` change) or collapse/expand toggle.
  - Active streaming block: re-rendered at most once per frame tick (coalesced at ~30–60 FPS), scanning only the active block rather than the full session history.
  - Frame draw: $O(H)$ where $H$ is visible viewport height, slicing only visible `Line`s from the virtualized line index.
- **Incomplete Markdown Stabilization:** Before passing an actively streaming Markdown buffer to `pulldown-cmark`, a lightweight scanner counts unmatched fenced code delimiters (`` ``` `` or `~~~`). If a fence is currently open, a synthetic closing fence is appended to a temporary view so `pulldown-cmark` + `syntect` highlight the code block cleanly in real time instead of dumping raw backticks.
- **Tables & Wrapping:** Table cells are collected per table, column widths are computed using `unicode_width::UnicodeWidthStr::width` and shrunk proportionally when total width exceeds `viewport_width`, and cell contents wrap onto multiple visual lines with minimalist header rules (`─┼─`) and light vertical column separators (`│`).
- **Palette & Visual Hierarchy (`src/theme.rs`):** Calm obsidian canvas (`BG_CANVAS`) with 2-column horizontal breathing margins, borderless elevated charcoal surfaces (`BG_SURFACE`) with vertical left accent bars (`┃` / `▎`) for user prompts, `bash` tool cards (showing tail output with `(N earlier lines)`), fenced code blocks (no right-side border for clean mouse copying), and the composer box; violet headings, mint-green borderless inline code, warm amber bold emphasis, and subtle per-turn assistant footer telemetry.
- **Reasoning Blocks:** Rendered with a muted italic style and thin left accent bar (`▎`). Collapsed state displays a compact single-line summary (`▸ Thought · 1.8s · 42 lines (Ctrl+T)`); expanded state renders the muted wrapped text beneath `▾ Thought`.

### 6.2 Layout, Scroll & Clipboard

- **TUI Layout (vertical stack):**
  1. **Transcript Viewport** (`Min(3)`): Virtualized scrollable list of rendered block lines, with subtle scrollbar indicator.
  2. **Composer Box** (`Length(3..=8)` dynamically growing with input lines): Multi-line text area with cursor, bracketed paste support, and mode placeholder.
  3. **Status Bar** (`Length(1)`): Model ID, state badge (`IDLE` / `THINKING` / `STREAMING` / `BASH`), sandbox badge (`OFFLINE` / `NET`), and latest turn telemetry (`tokens`, `tok/s`, `elapsed`).
- **Smart Auto-Follow:** Tracks `follow_bottom: bool` (default `true`). Any upward scroll (`Up`, `PageUp`, mouse wheel up) sets `follow_bottom = false`. Scrolling down to `max_scroll` or pressing `End` re-enables `follow_bottom = true`.
- **Minimum Terminal Size Guard:** If terminal dimensions drop below a usable floor (e.g., `width < 40 || height < 10`), render a clean centered resize notice instead of panicking on underflowed `Rect` areas.
- **Transcript Text Selection & Clipboard (`FR-23`):** Mouse press/drag/release and double-click events inside the transcript `Rect` map screen coordinates into logical transcript coordinates (`TranscriptPos { line, col }`), highlight the selected range directly on the `ratatui` cell buffer, extract Unicode-width-aligned text with trailing whitespace trimmed, and auto-copy on release (also re-copyable via `Ctrl+Y` and cleared via `Esc` or typing). Clipboard writes emit terminal OSC 52 (`\x1b]52;c;<base64>\x07`) for SSH/modern terminals and additionally invoke local desktop clipboard tools (`wl-copy`, `xclip -selection clipboard`, or `xsel --clipboard --input`) asynchronously on a background thread when `WAYLAND_DISPLAY` / `DISPLAY` is present, requiring zero native X11/Wayland build dependencies.

---

## 7. Configuration & Wire Schemas

### 7.1 Precedence Order

Settings resolve strictly from highest to lowest priority:
1. **CLI flags** (e.g., `--base-url`, `--model`, `--workspace`, `--allow-network`, `--config`)
2. **Environment variables** (`AGENT_*`, plus standard `OPENAI_API_KEY` fallback for `api_key`)
3. **Optional TOML configuration file** (`--config <path>`, else `$XDG_CONFIG_HOME/agent/config.toml`, else `~/.config/agent/config.toml`)
4. **Built-in defaults**

### 7.2 Planned TOML Configuration Schema

```toml
[llm]
base_url = "http://192.168.1.8:8000/v1" # Required if not set via CLI/env
api_key = ""                            # Optional bearer token
model = ""                              # Empty => auto-discover via GET /v1/models
system_prompt = ""                      # Empty => built-in concise sandbox-aware prompt
temperature = 0.2                       # Optional float [0.0, 2.0]
max_tokens = 8192                       # Optional completion cap

[agent]
max_turns = 20                          # Max consecutive tool-call loops per user prompt

[sandbox]
allow_network = false                   # false => CLONE_NEWNET offline sandbox
default_timeout_secs = 120              # Default per-command timeout
max_timeout_secs = 600                  # Hard ceiling on model-requested timeout
default_max_lines = 1000                # Default line truncation cap
default_output_bytes = 262144           # 256 KiB default output cap
max_output_bytes = 1048576              # 1 MiB hard ceiling on model-requested cap
ro_binds = []                           # Optional host paths mounted read-only (e.g. ["~/.cargo", "~/.rustup"])
extra_paths = []                        # Optional PATH prefixes inside container (e.g. ["/home/user/.cargo/bin"])
extra_envs = []                         # Optional "KEY=VALUE" entries injected into container env

[skills]
paths = []                              # Optional extra skill directories (e.g. ["~/.config/opencode/skills"])

[ui]
reasoning_expanded = false              # Initial expand/collapse state for reasoning blocks
```

### 7.3 Planned Environment Variables

| Variable | Maps To | Notes |
| :--- | :--- | :--- |
| `AGENT_CONFIG` | Config file path | Overridden by `--config` |
| `AGENT_BASE_URL` | `llm.base_url` | OpenAI-compatible base URL |
| `AGENT_API_KEY` | `llm.api_key` | Falls back to `OPENAI_API_KEY` if unset |
| `AGENT_MODEL` | `llm.model` | Explicit model ID (bypasses auto-discovery) |
| `AGENT_ALLOW_NETWORK` | `sandbox.allow_network` | `true`/`1` enables host networking inside sandbox |
| `AGENT_MAX_TURNS` | `agent.max_turns` | Positive integer |
| `AGENT_SKILLS_DIRS` | `skills.paths` | Colon-separated extra skill directories (`~/` supported) |

### 7.4 `bash` Tool JSON Schema (Sent to vLLM)

```json
{
  "type": "function",
  "function": {
    "name": "bash",
    "description": "Execute a non-interactive /bin/bash command inside an isolated Linux container with the project directory mounted read-write at /work and everything else read-only.",
    "parameters": {
      "type": "object",
      "required": ["command"],
      "properties": {
        "command": {
          "type": "string",
          "description": "Non-interactive bash command to execute in /work."
        },
        "timeout": {
          "type": "integer",
          "minimum": 1,
          "description": "Optional execution timeout in seconds."
        },
        "max_lines": {
          "type": "integer",
          "minimum": 1,
          "description": "Optional maximum output lines returned before middle truncation."
        },
        "output_limit": {
          "type": "integer",
          "minimum": 1024,
          "description": "Optional maximum captured output bytes."
        }
      },
      "additionalProperties": false
    }
  }
}
```
