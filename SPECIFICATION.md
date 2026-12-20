# Specification (What & Why)

> **Status:** v0.1.0 contract — implemented in Rust and verified against the suites in [`TESTING.md`](TESTING.md).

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
5. **Strict v1 Scope Discipline:** Keep v1 intentionally focused—ephemeral in-memory sessions, one hardened `bash` tool, and transparent layered configuration—so every boundary is straightforward to audit and verify.

## 3. Functional Requirements

### 3.1 Configuration, Startup & Model Discovery

- **FR-1 (Layered Configuration Precedence):** The application must resolve settings in strict descending precedence: CLI flags > environment variables > optional user TOML configuration file > built-in defaults.
- **FR-2 (LLM Connection Settings):** Users must be able to configure the OpenAI-compatible API base URL (e.g., `http://192.168.1.8:8000/v1`), an optional API key / bearer token, model identifier, custom system prompt, and core sampling parameters (such as temperature and max completion tokens).
- **FR-3 (Automatic Model Discovery):** When no model identifier is explicitly provided, `agent` must query the configured endpoint's model listing API (`GET /v1/models`) at startup.
  - *The "Why":* Local vLLM instances typically serve a single model with a long repository identifier (e.g., `nvidia/Qwen3.8-Flash-Next-FP4-Local`); forcing users to type it on every launch adds friction.
  - *The "What":* If the server returns exactly one model, `agent` selects it automatically and displays it in the status bar. If zero or multiple models are returned and none was configured, `agent` fails fast with an actionable error listing the discovered model IDs.
- **FR-4 (Workspace & Sandbox Configuration):** Users must be able to specify the target project root directory (defaulting to the current working directory at launch) and configure sandbox options: opt-in host network access, additional read-only host bind mounts, extra `PATH` entries, extra environment variables, and execution limits (timeout, output line cap, output byte cap, max agentic turns).

### 3.2 LLM Communication & Agentic Loop

```mermaid
stateDiagram-v2
    [*] --> Idle : Startup & model resolved
    Idle --> StreamingLLM : User submits prompt
    StreamingLLM --> ExecutingTool : Model emits bash tool call(s)
    StreamingLLM --> Idle : Final assistant message complete
    StreamingLLM --> Error : Network / HTTP / stream error
    ExecutingTool --> StreamingLLM : Tool result appended (turns < max)
    ExecutingTool --> Idle : Max agentic turns reached
    StreamingLLM --> Cancelling : User presses Esc / Ctrl+C
    ExecutingTool --> Cancelling : User presses Esc / Ctrl+C
    Cancelling --> Idle : Request aborted / container killed
    Error --> Idle : Error displayed inline; session stays active
```

- **FR-5 (Ephemeral In-Memory Session):** Conversation history (system prompt, user turns, assistant reasoning, assistant content, tool calls, and tool outputs) is maintained exclusively in memory for the lifetime of the running TUI process and discarded upon exit.
- **FR-6 (Streaming Chat Completions):** Assistant responses must stream incrementally over the OpenAI-compatible Chat Completions streaming API, simultaneously decoding:
  - Standard assistant `content` deltas.
  - Reasoning/thinking deltas, supporting both structured reasoning fields (`reasoning_content` / `reasoning`) and inline `<think>...</think>` tag fallback when a server does not split reasoning fields.
  - Incremental `tool_calls` deltas (call ID, tool name, and streamed JSON arguments).
- **FR-7 (Autonomous Tool Loop):** When the model completes a turn with one or more `bash` tool calls, `agent` automatically executes each tool call in order inside the sandbox without prompting the user for confirmation, appends the structured tool result message to conversation history, and initiates the next streaming LLM request.
  - *The "Why":* Confirmation dialogs interrupt flow and train users to mash "approve". Because v1 restricts writes strictly to the project directory and blocks network by default, immediate sandboxed execution provides fast iteration without exposing the rest of the machine.
  - *The "What":* Tool execution begins immediately, displays live progress in the transcript, and loops back to the LLM until the model produces a final non-tool response or a guardrail triggers.
- **FR-8 (Max Agentic Turn Guardrail):** Each user prompt must enforce a configurable maximum number of consecutive tool-calling iterations (default: 20). If exceeded, the loop stops cleanly, informs the user inline, and returns to `Idle` so the user can inspect progress or send a follow-up prompt.
- **FR-9 (Instant Cancellation):** Pressing `Esc` or `Ctrl+C` during `StreamingLLM` or `ExecutingTool` must immediately abort the active HTTP stream or terminate the entire sandboxed process tree, record the turn as cancelled in the transcript, preserve consistent prior conversation history, and return to `Idle` without closing the TUI.
- **FR-10 (Graceful Error Recovery):** Connection refusals, timeouts, non-2xx HTTP responses, mid-stream disconnects, or malformed tool-call JSON must be surfaced clearly inline in the transcript without crashing the TUI or losing prior conversation history.

### 3.3 Native Sandboxed `bash` Tool

- **FR-11 (Tool Contract):** v1 exposes a single built-in tool named `bash` for executing non-interactive `/bin/bash` commands. It accepts:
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
  - Essential host system directories (`/bin`, `/lib`, `/lib64`, `/usr`, `/etc`) are bind-mounted strictly **read-only**.
  - Optional user-configured host directories (such as local language toolchains in `~/.cargo` or `~/.rustup`) may be bind-mounted **read-only** when explicitly configured, along with optional `PATH` additions.
  - All other host paths—including the user's `$HOME`, credentials, SSH keys, and unrelated repositories—are absent and inaccessible from inside the container.
- **FR-14 (Offline-By-Default Network Isolation):** By default, the sandboxed container has no external network access (preventing unintended data exfiltration or surprise network calls). Users may explicitly opt in to host network access via a CLI flag or configuration setting when a workflow requires outbound connectivity (e.g., fetching dependencies).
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
- **FR-20 (Status Bar & Turn Telemetry):** The TUI must display a persistent status bar showing the active model name, endpoint connectivity state, sandbox network mode (`offline` or `network`), current agent state (`idle`, `thinking`, `streaming`, `running bash`), and per-turn/session telemetry (elapsed duration, prompt/completion token counts when reported by the server, and streaming throughput in tokens/sec).

### 3.5 TUI Interaction, Navigation & Commands

- **FR-21 (Multi-Line Input Composer):** Provide a dedicated multi-line prompt input box supporting cursor movement, word/line editing, bracketed paste (preserving pasted newlines without prematurely submitting), explicit newline insertion (`Shift+Enter` or `Alt+Enter`), and submission (`Enter`).
- **FR-22 (Transcript Viewport & Smart Auto-Follow):** The conversation transcript must support smooth vertical scrolling via keyboard (`Up`/`Down`, `PageUp`/`PageDown`, `Home`/`End`) and mouse wheel. Auto-follow keeps the latest streamed line visible by default, automatically pauses when the user scrolls upward to inspect earlier messages, and resumes when scrolling back to the bottom or invoking a jump-to-bottom action.
- **FR-23 (Transcript Text Selection & Clipboard Copy):** Users must be able to click-and-drag (including multi-line and reverse drag) or double-click a word directly in the transcript viewport to highlight text and automatically copy it to the system clipboard on release, in addition to an explicit keybind (`Ctrl+Y`) and `/copy` command for copying the active selection or latest assistant Markdown response (with visual status confirmation).
- **FR-24 (Slash Commands):** The input composer must recognize built-in slash commands:
  - `/help`: Display available slash commands and keyboard shortcuts.
  - `/clear`: Reset in-memory conversation history and clear the transcript viewport.
  - `/copy`: Copy the latest assistant response to the system clipboard.
  - `/quit` (or `/exit`): Terminate any active work cleanly and exit the TUI.
- **FR-25 (Interactive `question` Tool):** In interactive TUI sessions, the agent exposes a built-in `question` tool allowing the model to ask one or more structured clarifying questions (`header`, `question`, `options: [{ label, description }]`, optional `multiple: bool`).
  - *The "Why":* Rather than guessing ambiguous requirements or burying multiple questions inside long prose, structured prompts let the user resolve key choices in seconds.
  - *The "What":* When invoked, the agent loop suspends and displays an interactive question panel in the TUI with single-select or multi-select controls, tab switching for batched questions, an automatically appended `"Type your own answer"` free-form entry, `Esc` to dismiss without answering, and `Ctrl+C` to cancel the turn. Submitted answers are rendered as a compact Q&A summary card in the transcript and returned to the LLM as the tool result.
- **FR-26 (Skills Discovery, Invocation & Read-Only Sandbox Mounting):** `agent` discovers reusable `<id>/SKILL.md` skills (YAML frontmatter `name` and required `description`, plus Markdown instructions and optional companion files) from `~/.config/agent/skills` (or `$XDG_CONFIG_HOME/agent/skills`), optional user-configured extra directories (`skills.paths`, `AGENT_SKILLS_DIRS`, `--skills-dir`), and `<workspace>/.agent/skills` (workspace overrides on ID collision).
  - *The "Why":* Skills keep the base system prompt lean while giving the agent reusable domain workflows and companion reference files without exposing `$HOME` inside the sandbox.
  - *The "What":* When skills exist, a lightweight `<available_skills>` catalog is appended to the system prompt, the `skill({ id })` tool loads full instructions on demand, `/skills` lists discovered skills, `/<skill-id> [prompt]` injects a skill directly into a user turn, and each discovered skill directory is automatically bind-mounted strictly read-only at `/skills/<id>` inside the `bash` container. Malformed skills emit non-fatal startup warnings.

### 3.6 UI/UX Standards & Guidelines

- **Layout Stability:** Panels (transcript viewport, input composer, status bar) must adapt cleanly to terminal resize events (`SIGWINCH`) without overlapping text, clipped borders, or panic on small terminal dimensions (graceful minimum-size fallback message).
- **Clear Visual Hierarchy:** User prompts, assistant reasoning, assistant Markdown answers, `bash` tool cards, and error/cancellation banners must be visually distinguishable using consistent styling that remains readable on both dark and light ANSI-capable terminals.
- **Terminal Hygiene:** Raw mode, alternate screen, bracketed paste, and mouse capture must always be cleanly restored on normal exit, signal termination (`SIGINT`/`SIGTERM`), or unexpected panic so the user's shell is never left corrupted.

## 4. Non-Functional Requirements

- **NFR-1 (Platform & Packaging):** Targets Linux (`x86_64` and `aarch64`) with unprivileged user namespace support enabled in the kernel. Ships as a single self-contained Rust binary with zero runtime dependency on Docker, Podman, bubblewrap, or scripting runtimes.
- **NFR-2 (UI Responsiveness):** Input handling, viewport scrolling, reasoning collapse/expand toggles, and cancellation keypresses must remain responsive (< 50 ms input-to-render latency; ≥ 30 FPS under active streaming) regardless of LLM network latency or CPU-bound sandboxed `bash` commands.
- **NFR-3 (Bounded Memory & Context Protection):** Tool output capture must never buffer unbounded memory in the host process (enforced strictly at the configured byte cap). Rendered transcript layout must handle multi-thousand-line sessions smoothly without noticeable lag during streaming or scrolling.
- **NFR-4 (Clean Process & Resource Teardown):** No orphaned container processes, child subshells, or leaked temporary root mount directories may remain after a tool call finishes, times out, is cancelled, or the application exits.
- **NFR-5 (Security & Privacy Boundary):** `agent` must never send telemetry or initiate outbound network requests to any host other than the configured LLM endpoint. Inside the default offline sandbox, commands must be unable to modify any host file outside the configured project root or read unmounted host paths such as `$HOME`.
- **NFR-6 (Deterministic Automated Testability):** Core agent state transitions, OpenAI SSE/reasoning/tool-call stream decoding, Markdown-to-styled-lines conversion, configuration precedence, and Linux sandbox isolation must all be testable headlessly without requiring an interactive terminal or a live remote vLLM server.

## 5. Explicit Non-Goals (v1)

The following capabilities are **deliberately out of scope** for v1 to keep the implementation lean, auditable, and focused:

- **Persistent Sessions & History Storage:** No SQLite/JSONL history database, session picker, or cross-launch resume.
- **Additional Built-In Tools or MCP Support:** No dedicated file-read/edit tools, LSP integration, web search, or Model Context Protocol (MCP) client/server orchestration—`bash`, interactive `question`, and on-demand `skill` loading are the only built-in tools in v1.
- **Per-Command Confirmation Prompts:** No interactive Allow/Deny modal or command allowlist engine; safety relies on the native container boundary and instant user abort.
- **Multi-Agent Orchestration & Planning:** No background agent schedulers, task trackers, or multi-persona workflows.
- **External Container Backends:** No Docker, Podman, or `bubblewrap` wrapper backends.
- **Non-Linux OS Support:** macOS and Windows are out of scope because the sandbox directly uses Linux kernel namespaces.
- **Non-OpenAI Wire Protocols & Multimodal Inputs:** No native Ollama/Anthropic protocols, image/audio attachments, or voice interfaces.
- **Interactive PTY Commands Inside `bash`:** Full-screen interactive programs (`vim`, `nano`, `less`, `htop`, interactive password prompts) are unsupported inside the `bash` tool.
- **LLM Hosting & Lifecycle Management:** `agent` is strictly a client; launching, configuring, or managing vLLM servers is out of scope.
