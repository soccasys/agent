# Architecture (How)

> **Status:** Implemented v0.6.0 architecture matching [`SPECIFICATION.md`](SPECIFICATION.md).

## Document Overview

- **1. High-Level Layered Architecture:** Primary boundaries, dependency direction, and module responsibilities.
- **2. Core Standards, Conventions & Units:** Approved single-purpose crates, canonical units, Unicode width rules, and error/terminal conventions.
- **3. Async Runtime & Event Flow:** Concurrency topology separating TUI rendering, LLM streaming, interactive `question` suspension, session switching, and tool execution.
- **4. LLM Transport, Compaction & Loop Protection:** Model/context-length discovery, SSE/reasoning/tool-call decoding, deduplication, auto/manual compaction, repetition guards, and unified mid-batch cancellation.
- **5. Native Linux Sandbox (`bash` Tool & RO Explore Mode):** Pre-Tokio self-re-exec worker, namespace setup, `pivot_root` layout, `read_only_work`, `ro_bind_targets` (`/skills/<id>`), and atomic cleanup.
- **6. Workspace File/Search Tools, `webfetch`, `explore` Subagent & Skills:** Path-jailing against symlink escapes, multi-hop redirect SSRF protection, read-only subagent lifecycle, and skill discovery.
- **7. Persistent & Resumable Sessions (`src/session.rs`):** Single-writer append-only JSONL + sidecar image blobs, `flock` concurrency locking, `meta.json` O(1) indexing, crash/interruption repair, and retention pruning.
- **8. Streaming Markdown, TUI Rendering & Host Broker Integration:** `pulldown-cmark` + `syntect` block-cached rendering, diff/explore/question panels, `/help`/`/model`/`/skills`/`/sessions` floating modals, composer `/` autocomplete popup, minimalist theme, mouse text selection, dual clipboard output, and the pluggable `AgentBroker` / Herdr Unix socket lifecycle reporter.
- **9. Configuration & Tool Schemas:** Precedence order, TOML schema, environment variables, and built-in tool contract.

---

## 1. High-Level Layered Architecture

The architecture enforces a strict separation between **pure domain/presentation logic** and **I/O / OS side effects**. The `agent` orchestration loop and TUI state transitions depend on abstract traits (`LlmClient`, `ToolExecutor`, `WebFetcher`, `QuestionPrompter`, `SessionStore`, `SessionWriter`, `AgentBroker`) rather than concrete sockets, Linux syscalls, filesystem session logs, host multiplexers, or terminal devices—making every subsystem deterministically testable without a live TTY, host broker, or vLLM server.

```mermaid
flowchart TD
    Main["src/main.rs<br/>Bootstrap, Offline CLI & Worker Dispatch"] --> Config["src/config.rs<br/>CLI > Env > TOML > Defaults"]
    Main -->|"__sandbox_worker<br/>(pre-Tokio, single-threaded)"| Worker["src/sandbox/worker.rs<br/>nix namespaces + pivot_root"]
    Main -->|"--list-sessions / --delete-session / --resume"| Session["src/session.rs<br/>SessionStore: JSONL + Blobs + flock"]
    Main -->|"normal launch"| TUI["src/tui/<br/>ratatui + crossterm + selection"]

    TUI --> Markdown["src/markdown.rs & src/theme.rs<br/>pulldown-cmark + syntect + cache"]
    TUI -->|"AgentBroker (watch coalescer)"| Broker["src/broker/<br/>AgentBroker + Herdr Unix Socket"]
    TUI <-->|"mpsc cmds/events + oneshot question"| Agent["src/agent.rs & src/compaction.rs<br/>Turn Loop, Compaction, Loop Guards"]
    TUI -.->|"list / delete (/sessions)"| Session

    Agent -->|"SessionStore / SessionWriter<br/>(single writer)"| Session
    Agent -->|"LlmClient"| LLM["src/llm.rs<br/>OpenAI SSE + ModelInfo + Multimodal"]
    Agent -->|"ToolExecutor (RW / RO)"| SandboxHost["src/sandbox/mod.rs<br/>Bounded Runner + Limits"]
    Agent --> FsTools["src/fs_tools.rs, src/images.rs & src/skills.rs<br/>Jailed FS/Images/Search + Skills"]
    Agent -->|"WebFetcher"| WebFetch["src/webfetch.rs<br/>SSRF + Allowlist + Proxy + Images"]
    Agent --> Explore["src/explore.rs<br/>Read-Only Subagent"]

    Explore --> LLM
    Explore --> FsTools
    Explore -->|"RO ToolExecutor"| SandboxHost
    SandboxHost -.->|"stdin JSON spec + SIGKILL"| Worker
```

### Module Responsibilities

| Module Path | Responsibility | Forbidden Dependencies |
| :--- | :--- | :--- |
| `src/main.rs` | Intercept hidden sandbox worker entrypoint (`__sandbox_worker`) **before** starting Tokio; handle offline `--list-sessions` / `--delete-session` flags and the `agent sessions` subcommand (`--list`, `--follow <id>`, or dedicated offline TUI returning `Quit`, `Follow`, or `Resume { workspace, session_id }`); prune stale idle sessions; load config, discover skills, resolve model/context length & `--resume` session before alternate screen; dispatch either `run_headless` (`--non-interactive`) or `run_tui`, and print post-exit output/resume hint. | Must not initialize threads or Tokio before worker dispatch. |
| `src/config.rs` | Merge CLI flags (including `CliCommand::Sessions` with `--follow`, `--non-interactive`, `-p`/`--prompt`, `--broker-socket`, `--worker-id`), env vars (`AGENT_*`), optional TOML file (including `[session]` and `[broker]`), and defaults; expand `~/`; validate bounds, flag conflicts, and paths. | No TUI, no HTTP, no syscalls. |
| `src/llm.rs` | `LlmClient` trait + `OpenAiClient` (`reqwest`) for `GET /v1/models` (`ModelInfo` including `max_model_len` and `supports_vision`) and streaming `POST /v1/chat/completions` (`MessageContent::Text` / multipart `ContentPart::ImageUrl`), `SseFramer`, 3-state `ThinkTagSplitter`, `ToolCallAssembler`, and `RetryPolicy` / `LlmError::is_transient` / `sleep_with_cancel` transient stream retry helpers. | No TUI, no sandbox. |
| `src/agent.rs` | Conversation history, turn state machine (`run_submission`, `run_shell_command`, `continue_turn`, `switch_session`, `switch_model`), unified `AgentToolbox` dispatch (`bash`, `read_file`, `read_image`, `edit_file`, `write_file`, `glob`, `grep`, `webfetch`, `explore`, `question`, `status_update`, `skill`), non-interactive idle stop-nudge loop, buffered `!` shell command context coalescing, synthetic `role: "user"` image follow-ups, auto/manual compaction, loop guards, single-writer per-tool session checkpointing (emitting `SessionChanged { session_id, persisted: true }` on first durable flush), and unified mid-batch cancellation commits. | No direct `reqwest`, `ratatui`, or `nix` calls. |
| `src/headless.rs` | Non-interactive orchestrator (`run_headless`) for one-shot CLI runs and persistent control-plane broker workers: `BrokerQuestionPrompter`, busy-prompt rejection, `cancel`/`shutdown`/OS-signal handling, passive observer broker coexistence, and exit-code/stdout mapping. | No `ratatui`, no `crossterm`, no TTY. |
| `src/broker/` (`mod.rs`, `herdr.rs`, `control.rs`) | Passive observer `AgentBroker` trait, `NoopBroker`, non-blocking latest-wins coalescing `BrokerHandle`, `ResumeCommandSpec`, `HerdrBroker` Unix socket NDJSON reporter, **and** bidirectional control-plane `ControlBrokerClient` (`control.rs`: persistent Unix socket NDJSON, fail-fast initial connect, exponential-backoff reconnect, and idempotent replay of active `question` & unacked `status_update`/`turn_error`). | No TUI (`ratatui`), no HTTP, no sandbox syscalls. |
| `src/session.rs` | `SessionStore` & `SessionWriter` traits, `NoopSessionStore`, `JsonlSessionStore`, and lock-free `SessionLogFollower`: lazy per-session directory creation (`0700`/`0600`), exclusive non-blocking `flock`, append-only `events.jsonl` (`SESSION_SCHEMA_VERSION = 1`, including `ToolStatusUpdateFinished`, `TitleChanged`, and `UserShellCommand`), atomic `meta.json` sidecar, SHA-256 content-addressed image `blobs/`, cross-workspace `list_all_sessions` & `find_session_dir`, lock-safe `rename_session`, `plan_prune_sessions`, partial-line-buffered incremental tailing, crash/interruption reload repair, compaction replay, vision-gated blob hydration/stripping, and retention pruning. | No TUI (`ratatui`), no HTTP, no sandbox syscalls. |
| `src/compaction.rs` | Pure read-only tool output deduplication, rolling image retention pruning (`prune_images_in_history`), compaction image stripping (`strip_images_for_compaction`), strict-alternation compaction prompt framing (`append_compaction_instruction`), empty-summary diagnostics (`diagnose_empty_compaction_summary`), pre-compaction loaded-skill extraction & `<skill_content>` stripping (`extract_loaded_skill_ids`, `strip_skill_content_blocks`), streaming repetition detector, consecutive tool-call loop detector, deterministic compaction history builder (`build_compacted_history`), and compacted handoff extractor (`extract_compacted_message`). | No I/O, no TUI, no syscalls. |
| `src/fs_tools.rs` | Workspace-jailed `read_file` & `read_image` (also read-only `/skills/<id>/...`), `edit_file` (`similar` unified diffs), `write_file`, `.gitignore`-aware `glob` (`ignore` + `globset`), and `grep` (`regex`). | No TUI, no HTTP, no sandbox syscalls. |
| `src/images.rs` | Magic-byte validation & header dimension parsing (PNG, JPEG, WebP, GIF), decompression-bomb pixel guard, pure-Rust auto-resizing & re-encoding (`image`) with zero-decode fast path, bounded base64 `data:` URI encoding (`ImageAttachment`), and `read_image` tool schema. | No filesystem/network I/O, no TUI, no syscalls. |
| `src/webfetch.rs` | `WebFetcher` trait + `HostWebFetcher` (`reqwest` + `html2text`) with manual redirect-hop SSRF IP blocking, domain allowlist, optional external proxy, and vision-gated raster image fetching. | No TUI, no sandbox syscalls. |
| `src/explore.rs` | Read-only `explore` subagent runner (`read_file`, `read_image` when vision is enabled, `glob`, `grep`, RO `bash`, `report_findings`) with live progress callbacks, compaction, rolling image pruning, and loop guards. | No TUI, no direct syscalls. |
| `src/question.rs` | `QuestionPrompter` trait, `question` tool OpenAI JSON schema (supporting optional self-contained Markdown `context`, optional `options` for multiple-choice vs open-ended free text, optional `placeholder`, and `multiple`), argument validation, and concise structured answer formatting. | No TUI, no HTTP, no sandbox. |
| `src/status.rs` | Non-interactive turn-ending `status_update` tool schema (`StatusKind`: `completed` \| `blocked` \| `failed`, `StatusUpdateArgs`, `StatusUpdate`), validation, and `DEFAULT_IDLE_NUDGE_LIMIT`. | No TUI, no HTTP, no sandbox. |
| `src/skills.rs` | `SkillRegistry` discovery (`<id>/SKILL.md` frontmatter parser + companion file enumeration), `<available_skills>` catalog, `skill` tool schema, and `/skills/<id>` read-only sandbox mount pairs. | No TUI, no HTTP, no syscalls. |
| `src/learn.rs` | Read-only `agent learn` session retrospective: lock-free budgeted `build_session_digest` over `events.jsonl` (skipping reasoning/images, preserving errors/diffs/warnings), `LessonWriter` (`save_lesson` tool schema, strict `[a-z0-9_-]` slug validation, `0700`/`0600` + `O_NOFOLLOW`, YAML frontmatter + unified diff preview, prior-session overwrite guard), and learn-mode system/initial prompt builders. | No TUI (`ratatui`), no HTTP, no sandbox syscalls. |
| `src/sandbox/mod.rs` & `src/sandbox/worker.rs` | `ToolExecutor` trait, `SandboxHost` bounded runner (`into_readonly()` for RO `/work`), and single-threaded Linux namespace worker (`unshare`, `fork`, `pivot_root`, minimal `/dev`, `execve`). | No TUI, no HTTP. |
| `src/markdown.rs` & `src/theme.rs` | Shared minimalist dark true-color palette (`theme.rs`) and pure Markdown-to-`ratatui::Line` conversion (`pulldown-cmark` + `syntect`) with incomplete-fence stabilization, minimalist tables, and `BlockRenderCache`. | No async runtime, no I/O, no terminal control. |
| `src/tui/` (`mod.rs`, `app.rs`, `follow.rs`, `layout.rs`, `render.rs`, `sessions.rs`) | `AppState`, `ActiveModal` (`Help`, `Skills`, `Sessions`, `Models`), `SlashPopupState` (floating `/` autocomplete popup for built-ins + discovered skills), `QuestionPromptState`, lock-free read-only live session follower (`follow.rs`, `FrameLayout::compute_read_only`, `AppState::apply_session_record`), dedicated offline cross-workspace session manager (`SessionsApp` / `draw_sessions` / `run_sessions_tui` with `/` search, `w` scope, `s` sort, `r` inline rename, `f` read-only follow, `Space`/`a`/`d` multi-select bulk delete, `p` orphan/retention prune, `Enter` direct resume), CSS-inspired box-model tokens & responsive grid (`layout.rs`), virtualized `ratatui` viewport with smart auto-follow, mouse drag/double-click text selection, diff/explore/question/`status_update` panels, full-fidelity `restore_session` replay, slash commands (`/model`, `/sessions`, `/continue`, `/clear`, etc.), `SIGTERM`/`SIGHUP` + RAII terminal restoration, and OSC 52 + desktop clipboard delivery. | No direct HTTP or Linux container syscalls. |

---

## 2. Core Standards, Conventions & Units

- **Single-Purpose Crate Boundaries:**
  - Async runtime, cancellation & traits: `tokio`, `tokio-util` (`CancellationToken`), `futures-util`, `async-trait`.
  - HTTP, SSE & HTML conversion: `reqwest` (`rustls-tls`, streaming chunks parsed by internal `SseFramer`), `html2text`.
  - Serialization & config: `serde`, `serde_json`, `toml`.
  - CLI parsing: `clap` (derive API).
  - Workspace search & diffs: `ignore`, `globset`, `regex`, `similar`.
  - Image processing & encoding: `image` (pure-Rust `png`, `jpeg`, `webp`, `gif` features, no C deps), `base64`.
  - Terminal UI, Markdown & clipboard: `ratatui`, `crossterm`, `pulldown-cmark`, `syntect` (`default-fancy`, pure-Rust regex), `unicode-width`, `base64`.
  - Linux kernel APIs & temp mountpoints: `nix`, `libc`, `tempfile`.
  - Error handling: `thiserror` for typed module errors; `anyhow` strictly at the top-level binary boundary.
- **Canonical Units:**
  - Durations are stored internally as `std::time::Duration`; serialized config keys use explicit integer seconds (`timeout_secs`).
  - Byte caps use `usize` in binary IEC units (`256 * 1024` = 256 KiB).
  - Terminal column widths, wrapping, and mouse selection slicing **must** use `unicode-width` cell widths—never UTF-8 `.len()` or `.chars().count()`.
- **Encoding & Resilience:**
  - Arbitrary `bash` stdout/stderr bytes are decoded via `String::from_utf8_lossy` after byte-cap enforcement.
  - All TUI panics pass through an installed panic hook that restores raw mode, alternate screen, mouse capture, and bracketed paste before printing the panic payload.

---

## 3. Async Runtime & Event Flow

To guarantee `< 50 ms` UI responsiveness (`NFR-2`) while streaming tokens, executing sandbox commands, or running `explore` subagents, the TUI event loop never blocks on network or subprocess I/O.

```mermaid
sequenceDiagram
    participant User as Terminal (crossterm)
    participant TUI as TUI Loop (ratatui)
    participant Agent as Agent Task (tokio)
    participant vLLM as vLLM HTTP/SSE
    participant Tool as Tool / Subagent

    User->>TUI: Submit prompt (Enter)
    TUI->>Agent: UiCommand::SubmitPrompt(text)
    Agent->>vLLM: POST /chat/completions (stream: true)
    loop SSE Chunks
        vLLM-->>Agent: delta (reasoning / content / tool_calls / usage)
        Agent-->>TUI: AgentEvent::ReasoningDelta / ContentDelta / ToolCallPreparing
        Note over TUI: Coalesce deltas - redraw at <= 33ms tick
    end
    Agent-->>TUI: AgentEvent::StepUsage (live context size + guarded step tok/s)
    Agent->>Tool: Execute bash / fs / webfetch / explore / question
    Tool-->>Agent: Progress / ExploreUsage / Result (or oneshot QuestionResponse)
    Agent-->>TUI: ToolFinished / ToolActivity / Explore* / QuestionAnswered
    Agent->>vLLM: Follow-up POST with tool result
    vLLM-->>Agent: Final content deltas + usage
    Agent-->>TUI: AgentEvent::StepUsage + TurnUsage + TurnFinished
```

### Channel & Cancellation Contract

- **`UiCommand` (TUI -> Agent, bounded `mpsc`):** `SubmitPrompt(PromptSubmission)` (carrying user-visible `display_text`, expanded `llm_prompt`, and optional `preloaded_skill`), `RunShellCommand(String)`, `ContinueTurn`, `Compact`, `ClearHistory`, `SwitchSession(String)`, `SwitchModel { model, lookup_metadata, initial }`, `Shutdown`.
- **`PendingQuestion` (Agent -> TUI, bounded `mpsc` + `oneshot`):** Sent by `TuiQuestionPrompter::ask(...)`; suspends the agent loop until the TUI sends back `QuestionResponse` (`Answered`, `Dismissed`, or `Cancelled`) or the turn's `CancellationToken` fires.
- **`AgentEvent` (Agent -> TUI, bounded `mpsc`):** `TurnStarted`, `AssistantStepStarted`, `ReasoningDelta(String)`, `ContentDelta(String)`, `ToolCallPreparing { tool_name }`, `ToolStarted`, `ToolFinished`, `WebFetchStarted`, `ToolActivity { call_id, tool_name, summary, diff_preview, is_error }`, `ExploreStarted`, `ExploreProgress`, `ExploreUsage`, `ExploreFinished`, `QuestionAnswered`, `SkillLoaded`, `CompactionStarted { automatic }`, `ContextCompacted { before_messages, summary_chars, automatic, message }`, `LoopGuardWarning(String)`, `StepUsage`, `TurnUsage`, `MaxTurnsReached(usize)`, `TurnCancelled`, `TurnError(String)`, `TurnFinished`, `ShellCommandFinished`, `SessionRestored(Box<LoadedSession>)`, `SessionChanged { session_id, persisted }`, `ModelSwitched { model, max_context_tokens, vision_enabled, stripped_images, initial }`, `SessionWarning(String)`.
- **Telemetry Split (`StepUsage` vs. `TurnUsage`):** `StepUsage` fires immediately after each LLM round-trip with exact latest-step occupancy (`prompt_tokens + completion_tokens`) and guarded per-step decode speed (`≥ 8` completion tokens and `≥ 100ms`, carrying forward prior `tok/s` on tiny tool-call steps) to keep the status bar live without mutating assistant footers. `TurnUsage` fires once at turn completion to stamp turn-wide elapsed time and turn-average `tok/s` onto the final assistant message footer while preserving the latest guarded step `tok/s` in the status bar. `ContextCompacted` clears stale status-bar telemetry immediately.
- **Render Coalescing:** Incoming delta bursts drain eagerly and flip `state.dirty = true`; a 33 ms frame timer triggers redraws while user keyboard/paste/mouse/resize events redraw immediately.
- **Immediate Cancellation & Signal Hygiene:** The active turn's `CancellationToken` lives in an `Arc<Mutex<Option<CancellationToken>>>` shared between the TUI loop and the agent worker. Pressing `Esc` or `Ctrl+C` while busy cancels that token directly—without waiting behind queued `UiCommand` messages—immediately aborting `reqwest` streams, `webfetch`, `explore` subagents, `question` waits, and sandbox PID-1 trees. Both `SIGTERM` and `SIGHUP` (e.g. SSH disconnect / closed terminal) trigger graceful cancellation, worker shutdown, and RAII terminal restoration.

---

## 4. LLM Transport, Compaction & Loop Protection

### 4.1 Model, Context-Length & Vision Discovery (`GET /v1/models`)

`resolve_or_list_models` queries `GET <base_url>/models` to parse `{ "data": [{ "id": "...", "max_model_len": 262144, ... }] }`:
- When `model` is omitted: auto-selects if `data.len() == 1`; fails cleanly before entering alternate screen if `0` models exist. When `data.len() > 1`, auto-selects a resumed session's `saved_model` if still present on the endpoint, otherwise enters the TUI directly into the searchable `ActiveModal::Models` picker (`required: true`, where `Esc`/`Ctrl+C` exits cleanly without creating a session).
- Mid-conversation `/model` opens the same `ActiveModal::Models` dialog (`Ctrl+R` refreshes `GET /v1/models` asynchronously) and `/model <id>` switches directly; `Agent::switch_model` lazily runs `/tokenize` vision probing on the selected model when unpinned, rebuilds `tool_defs` and `effective_system_prompt`, updates `HostWebFetcher`'s atomic vision flag, refreshes unpinned `max_context_tokens`, and strips in-memory `image_url` parts when transitioning from a vision model to a text-only model.
- When `model` is explicit: performs a best-effort metadata lookup to learn `max_model_len` (for automatic compaction thresholds and status-bar context `%` display unless `agent.max_context_tokens` is configured explicitly) and optional `supports_vision` metadata (`capabilities.vision` / `capabilities.image_input`, `architecture.input_modalities` / `modality`, `input_modalities`, `modalities`, `vision`, `multimodal`).
- When `/v1/models` omits multimodal capability fields (as on vanilla vLLM servers), `resolve_model_info` runs a zero-inference `POST <root>/tokenize` probe comparing token counts for a tiny 32×32 PNG `image_url` message versus a text-only baseline: returns `Some(true)` only when `/tokenize` succeeds and expands vision tokens (`image_count > text_count`), `Some(false)` when `/tokenize` rejects the image (`400`/`422`) or drops it (`image_count <= text_count`), and `None` when `/tokenize` is unavailable (`404`/`405`).
- Effective vision enablement resolves as `cli.vision > AGENT_VISION > llm.vision > model_info.supports_vision.unwrap_or(false)`.

### 4.2 Streaming SSE, Reasoning, Multimodal Messages & Tool-Call Decoding

1. **SSE Line Framer (`SseFramer`):** Buffers raw bytes from `reqwest::Response::bytes_stream()`, handles arbitrary single-byte and mid-UTF-8 splits, ignores `:` keep-alives, strips `data: `, and terminates on `[DONE]`.
2. **3-State Reasoning Splitter (`ThinkTagSplitter`):**
   - If structured `delta.reasoning_content` or `delta.reasoning` arrives, emit `StreamDelta::Reasoning` and call `think_splitter.disable()` so the remainder of the stream stays permanently in `ContentOnly`.
   - Otherwise, run `Start` -> `InThink` -> `ContentOnly`: `<think>` is recognized **only** at the very start of assistant content (ignoring leading whitespace). Once `</think>` closes or non-tag content starts, the splitter locks permanently into `ContentOnly` so literal `<think>` mentions inside Markdown prose or code blocks are never misrouted into reasoning.
3. **Tool-Call Assembler (`ToolCallAssembler`):** Accumulates streamed `delta.tool_calls[i]` fragments (`id`, `function.name`, partial JSON `arguments`) keyed by index into ordered `Vec<ToolCall>`. Malformed JSON or unknown tool names produce structured `role: "tool"` errors rather than crashing.
4. **Multimodal Wire Delivery (`MessageContent`):** Plain text messages serialize unchanged as `"content": "..."` (`MessageContent::Text`). Because OpenAI Chat Completions and many vLLM Jinja chat templates reject or mishandle `image_url` parts inside `role: "tool"` messages, tool-returned images (`read_image` and image `webfetch`) return concise text metadata in `role: "tool"` and attach validated `data:<mime>;base64,...` `ContentPart::ImageUrl` blocks inside a single synthetic `role: "user"` message appended atomically immediately after all `role: "tool"` messages of that batch.
5. **Usage Telemetry:** Requests set `"stream_options": { "include_usage": true }`. Throughput is computed as:
   $$\text{tokens/sec} = \frac{\text{completion\_tokens}}{\Delta t_{\text{stream}}}$$
6. **Bounded Transient Stream Retries (`RetryPolicy`):** `LlmError::is_transient()` classifies mid-stream/transport HTTP errors and gateway/overload statuses (`408`, `429`, `502`, `503`, `504`) as retryable while excluding deterministic client/decode/cancellation errors. `Agent` (both main turns and context compaction) and `ExploreRunner` retry transient failures with exponential backoff (`DEFAULT_LLM_MAX_RETRIES = 3`, `2s` initial backoff doubling up to `16s`) using cancellation-aware `sleep_with_cancel`, discarding uncommitted partial streams without corrupting history, finalizing active TUI streaming blocks before showing retry warnings (`SessionWarning` / `ExploreUpdate::Status`), and reporting retry counts via `format_exhausted_error` if retries are exhausted.

### 4.3 Compaction, Deduplication, Image Retention & Loop Guardrails (`src/compaction.rs`)

Both `Agent` and `ExploreRunner` enforce five layered stability mechanisms:

1. **Read-Only Tool Deduplication:** Before every LLM call, `deduplicate_read_only_tool_outputs` scans history for duplicate `(tool_name, args)` pairs across pure read-only tools (`read_file`, `read_image`, `glob`, `grep`, `webfetch`) and replaces superseded older tool results with `[Output truncated: superseded by later identical call to <tool>]`. Stateful tools (`bash`, `edit_file`, `write_file`, `question`, `skill`, `explore`) are never deduplicated.
2. **Rolling Image Retention (`prune_images_in_history`):** Before every LLM call, deduplicates re-read identical image sources and keeps at most `agent.max_images_in_context` (default `4`) newest `ContentPart::ImageUrl` parts in history, replacing older image payloads with text placeholders while preserving each attachment's `[Tool image attachment: <source> (...)]` caption and collapsing text-only multipart messages back to `MessageContent::Text`.
3. **Context Compaction:** Triggered automatically when `last_prompt_tokens >= max_context_tokens * compact_threshold_ratio` (default `0.75`) or manually via `/compact`. Emits `AgentEvent::CompactionStarted { automatic }` (switching the TUI caption to `Compacting context…` for both manual and auto-compaction), strips all `ContentPart::ImageUrl` payloads via `strip_images_for_compaction`, appends `COMPACTION_SYSTEM_INSTRUCTION` without creating consecutive `role: "user"` messages (`append_compaction_instruction`), and issues a single **tool-free** (`tools: []`) summarization request inheriting the configured/server `temperature` and `max_tokens` (avoiding reasoning-model budget starvation and greedy thinking loops). Guards compaction streams with `detect_streaming_repetition`, diagnoses empty summaries via `diagnose_empty_compaction_summary` (`LlmError::CompactionFailed`) with per-turn auto-compaction failure cooldown, extracts any skills loaded in the pre-compaction window via `extract_loaded_skill_ids` (both successful `skill` tool calls and `/<skill-id>` `<skill_content>` user injections, filtered against the active `SkillRegistry` and naturally aging out across subsequent compactions if not reloaded; `/continue` active-request hints also strip raw `<skill_content>` blocks via `strip_skill_content_blocks`), and on success resets `messages` to `[system, user(compaction_handoff)]` via `build_compacted_history` (appending a lightweight `## Previously Loaded Skills` reload reminder whenever non-empty)—preserving Core Invariant #6 cleanly without requiring a session schema bump.
4. **Streaming Repetition Detection:** `detect_streaming_repetition` inspects at most the trailing 1,600 bytes on a valid char boundary for consecutive repeating patterns (length 16–40 repeated ≥ 6×, or length 41–200 repeated ≥ 4×), ignoring benign whitespace/table-divider characters (`-`, `=`, `─`, `|`). On trigger, aborts the stream and injects a corrective user warning.
5. **Consecutive Tool-Loop Detection (`ToolLoopDetector`):** Tracks canonical `(tool_name, args)` signatures per iteration; 3 identical consecutive batches intercept execution and inject a corrective warning without committing broken `tool_calls`.

### 4.4 History Consistency Under Cancellation & Interruption

Before executing a tool-call batch, `Agent` persists the `AssistantToolBatch` intent to the active `SessionWriter` and then executes each tool in order, flushing its individual `Tool*Finished` record immediately upon completion. If the user cancels mid-batch (`Esc` / `Ctrl+C`), any already-completed tools in that batch are retained and every aborted or remaining `tool_call_id` receives a synthetic `role: "tool"` result (`CANCELLED_TOOL_MESSAGE`)—committed identically to both `self.messages` and `events.jsonl`. If cancelled mid-stream before any tool batch starts, half-streamed assistant prose is never committed to `self.messages`. Consequently, `is_history_structurally_valid` holds unconditionally across live cancellation, compaction, errors, and post-crash reload (zero dangling `tool_calls` and zero disk/TUI/LLM split-brain).

---

## 5. Native Linux Sandbox (`bash` Tool & RO Explore Mode)

The sandbox implements `FR-11`–`FR-15` and read-only `explore` isolation using native Linux kernel namespaces with zero external runtime dependencies.

### 5.1 Pre-Tokio Single-Threaded Self-Re-Exec

On Linux, `unshare(CLONE_NEWUSER)` fails with `EINVAL` in multi-threaded processes, and `unshare(CLONE_NEWPID)` places only the **first forked child** at PID 1 of the new PID namespace. `src/main.rs` intercepts `argv[1] == "__sandbox_worker"` **before** building the Tokio runtime, reads `SandboxSpec` JSON from stdin (avoiding `/proc/<pid>/cmdline` exposure and `MAX_ARG_STRLEN` limits), sets `PR_SET_PDEATHSIG(SIGKILL)`, calls `unshare(...)`, maps UID/GID `0 -> host_uid/gid` (with `/proc/self/setgroups = deny`), and forks into PID 1.

```mermaid
flowchart TD
    A["Parent creates TempDir mountpoint<br/>and spawns /proc/self/exe __sandbox_worker"] --> B["Worker (single-threaded):<br/>read SandboxSpec JSON from stdin pipe<br/>PR_SET_PDEATHSIG(SIGKILL)"]
    B --> C["unshare(CLONE_NEWUSER | CLONE_NEWNS |<br/>CLONE_NEWPID | CLONE_NEWUTS | [CLONE_NEWNET])"]
    C --> D["Write /proc/self/setgroups='deny'<br/>uid_map='0 host_uid 1', gid_map='0 host_gid 1'"]
    D --> E["fork()"]
    E -->|"Supervisor"| F["waitpid(pid1)<br/>Propagate exit code"]
    E -->|"PID 1 in new PID ns"| G["PR_SET_PDEATHSIG(SIGKILL)<br/>sethostname('agent-sandbox')<br/>bring_up_loopback() if offline<br/>mount(MS_PRIVATE | MS_REC) on /"]
    G --> H["Mount tmpfs new_root + /tmp<br/>Bind RO: system dirs, ro_binds, /skills/id<br/>Bind /work (RW or RO if read_only_work)<br/>Mount /proc and minimal /dev"]
    H --> I["pivot_root(new_root, .old_root)<br/>chdir('/work'), umount2('/.old_root', MNT_DETACH)<br/>Remount / strictly read-only"]
    I --> J["Redirect stdin -> /dev/null<br/>Sanitize env (HOME=/tmp, PATH)<br/>execve('/bin/bash', ['bash', '-c', cmd])"]
```

### 5.2 Mount Hardening, `ro_bind_targets` & `read_only_work`

- **Locked Flag Preservation:** `remount_readonly` reads host mount flags via `libc::statvfs` (`ST_NOSUID`, `ST_NODEV`, `ST_NOEXEC`, `ST_NOATIME`, `ST_NODIRATIME`, `ST_RELATIME`) so `MS_BIND | MS_REMOUNT | MS_RDONLY` succeeds in unprivileged user namespaces.
- **Mount Ordering:** Ephemeral `/tmp` (`tmpfs`, `size=256m,mode=1777`) is mounted **before** `ro_binds` and `ro_bind_targets` so host directories under `/tmp` are never shadowed.
- **Merged-`/usr` Symlinks, `/sbin` `PATH`, Isolated Loopback & DNS:** System entries (`/usr`, `/etc`, `/bin`, `/sbin`, `/lib`, `/lib64`) preserve symlinks on merged-`/usr` distros (and default container `PATH` includes `/usr/local/bin:/usr/bin:/bin:/usr/local/sbin:/usr/sbin:/sbin` after any configured `extra_paths`); when `allow_network = false`, `bring_up_loopback()` sets `IFF_UP | IFF_RUNNING` on `lo` inside the private `CLONE_NEWNET` namespace via `ioctl(SIOCSIFFLAGS)` so `127.0.0.1`/`::1` and ephemeral `ip`-managed virtual interfaces (`dummy`/`veth`, reset on every call) work without exposing host networking; when `allow_network = true`, resolved `/etc/resolv.conf` contents are captured on the host before `pivot_root` and bind-mounted read-only so `systemd-resolved` symlinks into unmounted `/run` still resolve DNS.
- **Skill Mounts (`ro_bind_targets`):** Discovered skill host directories bind-mount strictly read-only at `/skills/<id>` (rejecting `..` and `/work` targets), exposing companion files while keeping `$HOME` hidden.
- **Read-Only Explore Mode (`read_only_work`):** `SandboxHost::into_readonly()` sets `read_only_work = true`, bind-mounting `/work` read-only for the `explore` subagent.
- **Minimal `/dev`, Container Root Lockdown, Git Identity & Atomic Cleanup:** `/dev` is a minimal `tmpfs` with only `null`, `zero`, `full`, `random`, `urandom`, `tty`, `fd/std*` symlinks, and `/dev/shm`. Container `/` is remounted `MS_RDONLY` after `pivot_root`. When `git_name` and/or `git_email` are configured (or auto-detected at startup via host `git -C <workspace> config --get user.name`/`user.email`), the worker writes a minimal escaped `/tmp/.gitconfig` containing only `[user]` `name`/`email` so `git commit` works while repo-local `.git/config` still takes precedence and host `~/.gitconfig` remains hidden. Killing PID 1 atomically destroys every descendant in the PID namespace, and the host parent's RAII `TempDir` removes the empty mountpoint on drop.
- **Bounded Output Capture:** Host reads merged stdout/stderr asynchronously up to `output_limit` bytes (default 256 KiB; hard ceiling 1 MiB); overflow kills the worker immediately and keeps the leading 50 lines. Outputs within the byte cap exceeding `max_lines` (default 1,000) are middle-truncated keeping leading `max_lines - 50` and trailing `50` lines.

---

## 6. Workspace Tools, `webfetch`, `explore` Subagent & Skills

### 6.1 Workspace-Jailed File & Search Tools (`src/fs_tools.rs`)

- **Path Confinement (`resolve_writable_path` / `resolve_readable_path`):**
  - Accepts relative paths or container-style `/work/...` paths transparently.
  - Rejects empty paths, NUL bytes, and lexical `..` escapes (`lexical_normalize`).
  - Inspects entries with `fs::symlink_metadata` (`lstat`) rather than `Path::exists()` so dangling symlinks and symlink loops are detected as existing entries and rejected rather than followed on creation.
  - For existing targets: `fs::canonicalize` must succeed and start with canonicalized `workspace` (defeating live, dangling, and looping symlink escapes).
  - For new files (`allow_missing = true`): walks upward with `lstat` to the deepest existing ancestor (including any symlink), canonicalizes it, and verifies containment inside `workspace` before re-appending new path segments; `write_file` also re-verifies canonicalized parent containment after `fs::create_dir_all`.
  - File I/O (`read_file`, `read_image`, `edit_file`, `write_file`, and `grep`) opens resolved canonical targets with `O_NOFOLLOW` on Unix to prevent post-check symlink swaps.
  - `read_file` and `read_image` additionally map `/skills/<id>/<rel>` strictly read-only inside that skill's canonical `host_dir`.
- **Operations:** `read_file` rejects NUL-containing binary files (pointing to `read_image` when image magic bytes are detected) and returns 1-based numbered slices; `read_image` (registered only when vision is enabled, offloaded via `spawn_blocking`) opens with `O_NOFOLLOW`, checks `file.metadata().len() <= max_image_input_bytes` (default 50 MiB) and bounds reads via `.take(max_image_input_bytes + 1)`, validates PNG/JPEG/WebP/GIF magic bytes and container header dimensions via `src/images.rs` (enforcing a 100 MP decompression-bomb guard), passes compliant images straight through on a zero-decode fast path, automatically downscales/re-encodes images exceeding `max_image_bytes` (default 5 MiB) or `max_image_dimension` (default 2048 px) using the pure-Rust `image` crate (reporting both original and resized dimensions), and emits a base64 `ImageAttachment`; `edit_file` requires exact unique matches (unless `replace_all: true`) and computes unified diffs via `similar::TextDiff`; `glob` and `grep` walk via `ignore::WalkBuilder` (respecting `.gitignore`, skipping `.git` and binary/oversized files), with `grep` checking `entry.file_type()` (`lstat`) and canonicalizing symlinks to ensure targets remain inside `workspace` before bounded `O_NOFOLLOW` reads.

### 6.2 Safe `webfetch` (`src/webfetch.rs`)

- Uses a `reqwest::Client` with `redirect::Policy::none()` and manually follows up to 5 HTTP redirect hops so every hop passes full validation:
  1. Scheme must be `http` or `https`.
  2. If `webfetch.allowed_domains` is non-empty, host must match an exact entry (`docs.rs`) or wildcard/subdomain entry (`*.rust-lang.org`, `.rust-lang.org`).
  3. Unless `allow_private_ips = true`, IP literals (always) and DNS-resolved `SocketAddr`s (when no external proxy is set) are rejected if loopback, RFC1918 private, link-local, CGNAT (`100.64.0.0/10`), multicast, unspecified, or IPv6 ULA (`fc00::/7`).
- Optional `webfetch.proxy` routes via `reqwest::Proxy::all(...)`. Text/HTML response bodies stream into a buffer strictly bounded by `max_bytes` (default 256 KiB); HTML responses convert via `html2text::from_read` into clean Markdown capped at 32,000 chars.
- Raster `image/*` responses (excluding `image/svg+xml`, which flows as UTF-8 text) are rejected immediately when vision is disabled; when vision is enabled, they stream up to the remote input cap (default 20 MiB, aborting on overflow), validate magic bytes and automatically downscale/re-encode oversized images to fit `agent.max_image_bytes` / `agent.max_image_dimension` via `src/images.rs` inside `spawn_blocking`, and return an `ImageAttachment`.
- Emits `AgentEvent::WebFetchStarted` with a credential-redacted display URL (`sanitize_url_for_display`, replacing `user:pass@` with `***@`) so the TUI composer caption shows live `Fetching <url>` progress; completed `ToolActivity` summaries preserve the full URL (wrapping cleanly on narrow viewports) and emit a two-line `<requested>\n→ <final>` target whenever HTTP redirects resolve to a different URL.

### 6.3 Read-Only `explore` Subagent (`src/explore.rs`)

- Spawns an isolated child turn loop sharing `LlmClient`, `WorkspaceFsTools`, and `ro_bash` (`SandboxHost::into_readonly()`), advertising only `read_file`, `read_image` (when vision is enabled), `glob`, `grep`, read-only `bash`, and `report_findings` (no write tools and no recursive `explore`).
- Runs with unlimited turns by default (relying on `report_findings`, plain-text exit, loop/repetition guards, compaction, and user abort), with an optional `subagent_max_turns` cap when tighter bounds are desired; also enforces read-only tool deduplication, auto-compaction, streaming repetition detection, and 3× tool-loop breaking.
- Emits non-blocking `ExploreProgress` and per-step `ExploreUsage` (subagent context occupancy + decode `tok/s`) updates into the parent TUI `ExploreCard` without affecting the main status bar, and terminates immediately on `report_findings` (falling back to final assistant text if omitted) or parent `CancellationToken` abort.

### 6.4 Skills Discovery & Injection (`src/skills.rs`)

- `SkillRegistry::discover` scans ascending precedence roots (later wins on ID collision):
  1. `$XDG_CONFIG_HOME/agent/skills` (or `~/.config/agent/skills`)
  2. Configured extra dirs (`skills.paths` -> `AGENT_SKILLS_DIRS` -> `--skills-dir`)
  3. `<workspace>/.agent/skills` (highest priority)
- Validates safe ASCII skill IDs (`[A-Za-z0-9_-]`), parses YAML frontmatter (`name`, required `description`, including multi-line `>`/`|` scalars), enumerates up to 50 companion files, and records non-fatal warnings for malformed skills.
- Exposes skills both via the `skill({ id })` tool (with JSON Schema `enum` constrained to discovered IDs) and via TUI `/<skill-id> [prompt]` direct injection into `<skill_content>` blocks referencing `Base directory: /skills/<id>`.

---

## 7. Persistent & Resumable Sessions (`src/session.rs`)

Session persistence is implemented in pure Rust with zero additional crates (using existing `serde_json`, `base64`, `libc::flock`, and internal zero-dependency FIPS 180-4 SHA-256 and UTC date formatting). It enforces **single-writer durability**, **sandbox invisibility**, **full TUI fidelity**, and **deterministic crash repair**.

### 7.1 On-Disk Layout, Permissions & Locking

Sessions live outside the project workspace at `$XDG_STATE_HOME/agent/sessions` (falling back to `~/.local/state/agent/sessions`, overridable via `--sessions-dir`, `AGENT_SESSIONS_DIR`, or `[session] dir`), partitioned by a deterministic 16-hex-char SHA-256 prefix of the canonicalized workspace path:

```mermaid
flowchart LR
    Agent["Agent Task<br/>(Single Writer)"] -->|"flush per step"| Events["events.jsonl (0600)<br/>append-only SessionRecord"]
    Agent -->|"atomic temp+rename"| Meta["meta.json (0600)<br/>O(1) picker index"]
    Agent -->|"externalize data: URI"| Blobs["blobs/&lt;sha256&gt; (0600)<br/>sidecar image bytes"]
    Agent -.->|"flock LOCK_EX|LOCK_NB"| Lock[".lock (0600)<br/>kernel-released on crash"]
    Events -->|"load_and_repair_session"| Loader["LoadedSession<br/>(repaired messages + TranscriptSnapshot)"]
    Blobs -->|"hydrate (vision) / strip (no-vision)"| Loader
    Loader -->|"restore_session"| TUI["AppState::blocks<br/>(1:1 full TUI fidelity)"]
```

- **Directory & File Permissions:** Session directories are created lazily on the **first submitted prompt** with `0700` permissions; all files (`events.jsonl`, `meta.json`, `.lock`, `blobs/<sha256>`) are created with `0600` permissions. Because the Linux sandbox only mounts `/work`, `/tmp`, read-only system paths, and `/skills/<id>`, session files are completely inaccessible from inside `bash` invocations.
- **Session IDs & Path Safety:** IDs follow `YYYYMMDD-HHMMSS-<6hex>` (lexicographically sortable UTC timestamp + 3 random bytes from `/dev/urandom`). `validate_session_id` strictly restricts IDs to `[A-Za-z0-9_-]` (≤ 128 chars), rejecting path traversal on `--resume` or `--delete-session`.
- **Advisory Exclusive Locking (`flock`):** Opening or initializing a session acquires `flock(LOCK_EX | LOCK_NB)` on `.lock`. Because `flock` is bound to the open file description, the Linux kernel releases it automatically even on `SIGKILL`. Concurrent `--resume <id>`, `/sessions` switching, `--delete-session`, and retention pruning all probe `.lock` non-blockingly and never touch an active session.
- **$O(1)$ Session Listing (`meta.json`):** `meta.json` tracks `{ schema_version, id, workspace, model, created_at, updated_at, turn_count, title, in_progress }` via atomic temp-file + `rename`, updated on `UserPrompt`, `TurnEnded`, and `Compacted`. Listing sessions reads `meta.json` in $O(1)$ per session (falling back to scanning `events.jsonl` only if `meta.json` is missing/corrupt) and derives `interrupted = !active && meta.in_progress`.

### 7.2 Schema, Single-Writer Checkpointing & Crash Repair

- **Single-Writer Boundary:** Only the `Agent` worker task writes `SessionRecord` lines (`SESSION_SCHEMA_VERSION = 1`). `UiCommand::SubmitPrompt(PromptSubmission)` carries user-visible `display_text`, expanded `llm_prompt`, and optional `preloaded_skill`, so every visual block (`User`, `Reasoning` + elapsed, `AssistantMarkdown` + telemetry footer, `ToolCall`, `ToolActivity` + diff, `ExploreCard`, `QuestionSummary`, `SkillLoaded`, `Compacted`, `Notice`, `StatusUpdate`) is captured without leaking `ratatui` types into `src/session.rs` or `src/agent.rs`.
- **Per-Tool Checkpoint Cadence:**
  1. `Header` written lazily alongside the first `UserPrompt`.
  2. `UserPrompt` flushed before calling the LLM.
  3. `AssistantReasoning` flushed when reasoning completes; `StepUsage` and `AssistantToolBatch` flushed **before** running any tool in the batch (and `StepUsage` flushes on early cancel/error after completed steps so `--resume` restores accurate context occupancy without touching earlier assistant footers).
  4. Each individual tool flushes its typed result record (`ToolBashFinished`, `ToolActivityFinished`, `ToolExploreFinished`, `ToolQuestionFinished`, `ToolSkillFinished`, or `ToolResultSynthetic`) immediately upon completion; `ToolBatchImages` externalizes base64 `data:` URIs to `blobs/<sha256>` and writes `blob://<sha256>;mime=<mime>` references.
  5. `AssistantFinal`, `TurnUsage`, `Compacted` (which also clears stale `last_usage` telemetry), `LoopGuardWarning`, `Notice`, and `TurnEnded` flush on completion/compaction/error.
- **Deterministic Reload & Repair (`load_and_repair_session`):**
  - Verifies `Header.schema_version == 1` and canonicalized `Header.workspace == current_workspace` (failing fast with `SessionError::WorkspaceMismatch` otherwise).
  - Discards a truncated/corrupt **final** JSONL line (emitting a warning and setting `interrupted = true`), while rejecting mid-file corruption.
  - Repairs any unfinished `AssistantToolBatch` by committing completed tool results and synthesizing `ChatMessage::tool_result(id, INTERRUPTED_TOOL_MESSAGE)` + interrupted TUI cards for missing `tool_call_id`s—guaranteeing `is_history_structurally_valid` holds unconditionally.
  - Replays `Compacted` records by keeping all earlier `TranscriptSnapshot` entries visible/scrollable in the TUI, emitting a collapsible `TranscriptSnapshot::Compacted` (reconstructed from the persisted `compacted_messages` via `extract_compacted_message` with zero schema changes), replacing `Agent::messages` with the compacted handoff, and refreshing `messages[0]` from the current `effective_system_prompt`.
  - Hydrates `blob://` image references back to `data:` URIs when `vision_enabled = true` (gracefully substituting text placeholders if a blob is missing), or strips all image payloads cleanly when `vision_enabled = false`—deferred to a single post-replay pass over surviving post-compaction messages so superseded pre-compaction blobs are never read from disk.
  - Computes `can_continue = messages.len() > 1 && matches!(messages.last().role, User | Tool)`, enabling `/continue` to resume directly from the pending turn without injecting a duplicate `Role::User` message.
- **Lazy Retention Pruning:** On normal startup when `session.enabled = true`, `JsonlSessionStore::prune_sessions` removes oldest idle sessions exceeding `session.max_sessions_per_workspace` (default `50`, `0` = unlimited) or older than `session.max_age_days` (default `30`, `0` = unlimited), always skipping currently locked sessions.

---

## 8. Streaming Markdown & TUI Rendering Pipeline

### 8.1 Incremental Markdown, Theme & Block Cache

The transcript is an ordered `Vec<TranscriptBlock>` (`User`, `Reasoning`, `AssistantMarkdown`, `ToolCall`, `ToolActivity`, `ExploreCard`, `QuestionSummary`, `SkillLoaded`, `Compacted`, `Notice`, `StatusUpdate`), each owning a `BlockRenderCache` keyed by `(width, collapsed/streaming, version)`:

```mermaid
flowchart LR
    Raw["Raw Markdown Buffer"] --> Pre["Streaming Stabilizer<br/>(auto-close open code fences)"]
    Pre --> Parse["pulldown-cmark Event Stream<br/>(Tables, Strikethrough, Lists, Code)"]
    Parse --> Highlight["syntect Highlighter<br/>(lazy SyntaxSet / ThemeSet)"]
    Highlight --> Layout["Unicode-Width Line Wrapper<br/>& Minimalist Table Formatter"]
    Layout --> Cache["BlockRenderCache<br/>(keyed by width + state + version)"]
    Cache --> Slice["Viewport Virtualizer<br/>O(H) slice draw in ratatui"]
```

- **Complexity Bounds, Viewport-Anchored Virtualization & Flicker-Free Rendering:** `draw_transcript` anchors the viewport by `TranscriptAnchor` (`(block_idx, row_in_block)` or bottom-anchored when `follow_bottom = true`) and renders/highlights **only** the ~5–30 blocks overlapping the visible viewport in $O(H)$—making startup, terminal resizes, and global `t`/`o` toggles instant (<2 ms) even across 20,000+ transcript blocks. Small/medium sessions (`<= 256` blocks) still run fast layout-only off-screen measurement (`render_lines_measured`, skipping `syntect`) for exact `last_total_lines`, while larger histories sum cached exact heights plus O(1) estimates in a tight integer loop. `BlockRenderCache` enforces an LRU eviction cap (`MAX_CACHED_RENDER_BLOCKS = 256`, retaining exact `measured_height` while freeing `Vec<Line<'static>>`) so render-cache memory stays bounded across deep scrollback, and `visible_rows` provides O(1) mouse hit-testing and text selection. `HardenedBackend` buffers each frame into a single `Vec<u8>` write wrapped in DEC Mode 2026 synchronized output, `TerminalGuard::enter` defers flushing until Frame 1 (and hands off seamlessly from `agent sessions` without leaving the alternate screen), and `render_tick` reconciles `terminal.size()` against the last rendered frame to heal any missed startup `SIGWINCH`.
- **Minimalist Theme (`src/theme.rs`):** Calm obsidian canvas (`BG_CANVAS`), borderless elevated charcoal surfaces (`BG_SURFACE`) with vertical left accent bars (`┃`/`▎`) for user prompts, `bash` cards (inline right-aligned timing/status when it fits + tail output with `(N earlier lines)`), colored unified diff cards (`DIFF_ADD_*`/`DIFF_DEL_*`), `explore` cards, fenced code blocks (no right-side border for clean mouse copy), composer box, and violet-accented interactive `question` panel; violet headings, borderless mint-green inline code, warm amber bold emphasis, minimalist `─┼─` tables, and per-turn assistant footer telemetry.

### 8.2 CSS-Inspired Layout & Box Model (`src/tui/layout.rs`)

All TUI margins, paddings, gutters, and block gaps live in `src/tui/layout.rs` as a single source of truth shared by both `render.rs` (drawing) and `app.rs` (block rendering and mouse hit-testing):

- **Full-Width Fluid Gutters (`PageGrid`):** Responsive outer horizontal margins (`OUTER_MARGIN_WIDE = 3` at `>= 100` cols, `OUTER_MARGIN_NARROW = 2` below). Transcript cards, composer card, question panel, and status bar inner content all share the exact same `content_rect` horizontal bounds; the vertical scrollbar sits in the rightmost column of the right outer gutter so cards never misalign with the composer.
- **Shared Text Rail & Symmetric Card Padding (`TEXT_RAIL_OFFSET = 2`, `CARD_PAD_RIGHT = 2`, `CARD_PAD_Y = 1`):** Every readable line aligns on `content_rect.x + 2` and wraps with `2` columns of right padding (`padding-inline: 2`). Surface cards (`User`, `ToolCall`, diff `ToolActivity`, `ExploreCard`, `QuestionSummary`, fenced code blocks, composer, question panel) place their accent bar (`┃`/`▎`) in the left 2-column gutter (`col 0..2`) and use `1`-row top/bottom padding (`padding-block: 1`); non-diff `ToolActivity` calls (`read_file`, `read_image`, `glob`, `grep`, `webfetch`) render as sleek 1-row `BG_SURFACE` strips with the same `▎` left bar, a fixed-width aligned verb column (`read`, `image`, `glob`, `grep`, `fetch`, `edit`, `write`), crisp target text, and right-aligned metadata (with green/red `+N -M` counters on `edit`/`write`); borderless prose, thoughts, skill badges, notices, and captions indent by 2 spaces (`RAIL_INDENT`) onto the exact same reading rail.
- **Semantic Vertical Margin Scale (`block_gap_lines`):**
  - `GAP_TIGHT` (`0` rows): consecutive compact surface tool strips (stacking into one cohesive activity list) and consecutive borderless canvas micro-steps (collapsed `Reasoning`, `SkillLoaded`).
  - `GAP_NORMAL` (`1` row): distinct blocks within a turn and transitions between surface strips and canvas text.
  - `GAP_SECTION` (`2` rows): major turn boundary before any `TranscriptBlock::User`.
- **Bottom Chrome Stack (`FrameLayout`):** 1-row top frame margin, virtualized transcript viewport (`Min(3)` — displaying an optically centered, compact `BG_SURFACE` empty-state card with non-redundant session facts `endpoint`, `context`, and `skills` when `blocks` is empty at startup or after `/clear`, disappearing on first prompt), 1-row gap, bottom panel—either the input-only symmetric composer card (`input_rows.clamp(1, 6) + 2`) with its 1-row `agent · model · offline/net · vision` caption immediately below on `BG_CANVAS` aligned to the text rail, OR the interactive `QuestionPromptState` panel (capped at 65% height)—followed by a 1-row breathing gap (collapsing to `0` below `13` terminal rows so the transcript never starves near `40×10`), and the 1-row full-bleed `BG_STATUS` bar.

### 8.3 Interactive Panels, Modal Dialogs, Scroll, Selection & Clipboard

- **Floating Modal Dialogs (`ActiveModal`):** `/help` (structured categorized reference), `/skills` (interactive skill picker that pre-fills `/<id> ` into the composer on `Enter`, or displays discovery paths read-only when empty), and `/sessions` / `/resume` (interactive workspace session browser showing ID, UTC timestamp, turn count, `(current)` / `(active)` / `(interrupted)` badges, and title, supporting `Enter` to switch into an idle session and `d`/`Delete` + inline `Enter`/`y` confirmation to delete an idle session) render as centered, borderless `BG_SURFACE` cards with a left `┃` accent bar (`ACCENT_BLUE` / `ACCENT_CODE` / `ACCENT_HEADING`) over a full-frame dimmed scrim without adding entries to `blocks` (keeping the session transcript and empty-state card clean). While open, modals suppress the underlying hardware cursor, trap typing/paste/clicks, scroll cleanly via `↑`/`↓`/`PgUp`/`PgDn`/`Home`/`End`/mouse wheel down to `40×10`, close strictly on `Esc` (cancelling an active delete confirmation first, and never canceling an active turn or underlying `question` prompt), and allow global `Ctrl+C` cancel/quit.
- **Smart Auto-Follow & Resize Guard:** Auto-follow pauses on upward scroll and resumes at bottom (`Ctrl+End`); viewports smaller than `40×10` render a centered resize notice without panicking.
- **Mouse Selection, Click-to-Expand Cards & Dual Clipboard (`FR-23`):** Uses button-event mouse tracking (`?1000h`/`?1002h`/`?1015h`/`?1006h`, omitting `?1003h` hover-motion floods) with burst mouse-event coalescing. Single-clicking anywhere inside a diff card (`edit_file`/`write_file`, up to 1,000 retained diff lines), `bash` output card, `explore` card, `Reasoning` block, or `Compacted` block toggles/cycles display state (`Compacted` starts collapsed as a quiet single-line canvas row, expands inline into a Markdown-rendered `BG_SURFACE` card on click, and stays click-only outside `Ctrl+O`) while keeping expanded card headers anchored in view and bringing collapsed headers back into view when collapsing from inside a tall card. Left click-drag (with edge auto-scroll) and double-click word selection map screen cells to `TranscriptPos { line, col }` using the same `block_gap_lines` scale as `draw_transcript`, highlight cells directly in `frame.buffer_mut()`, skip the shared 2-column left rail/border gutter on multi-line continuation lines, trim trailing padding spaces, and auto-copy on release (`Ctrl+Y` copies active selection or latest response; `Esc`/typing clears). Clipboard writes emit **OSC 52** (`\x1b]52;c;<base64>\x07`) and additionally pipe asynchronously (with null stdout/stderr) into `wl-copy`, `xclip -selection clipboard`, or `xsel --clipboard --input` on local desktop sessions.

### 8.4 Pluggable Host Broker Integration (`src/broker/`)

To integrate cleanly with terminal workspace managers and future agent containers without coupling the TUI or agent loop to a specific multiplexer, host reporting sits behind the `AgentBroker` trait (`src/broker/mod.rs`):

- **Domain-Neutral Snapshots (`AppState::broker_snapshot`):** After each TUI loop iteration (alongside `sync_terminal_title`), `AppState` derives a `BrokerSnapshot { state, message, session, relaunch_argv }`:
  - `Idle` → `BrokerAgentState::Idle` (or `Blocked("Select a model")` when the mandatory startup model picker is active).
  - `AwaitingQuestion` → `BrokerAgentState::Blocked` with the active question header/prompt as `message`.
  - All active execution states (`Thinking`, `Streaming`, `PreparingTool`, `RunningBash`, `FetchingWeb`, `Exploring`, `Compacting`, `SwitchingModel`) → `BrokerAgentState::Working`.
  - `session: Option<BrokerSessionInfo>` is populated **only** when `session_persisted == true` (set on `SessionRestored` or when `Agent::persist_record` emits `SessionChanged { persisted: true }` on the first durable write; cleared on `/clear`).
- **Non-Blocking Latest-Wins Worker (`BrokerHandle`):** When no broker is detected (`BrokerHandle::noop()`), zero tasks are spawned. When active, `BrokerHandle::spawn` drives the `AgentBroker` sequentially on a dedicated Tokio task fed by a `tokio::sync::watch` channel, deduplicating identical snapshots on the TUI thread, collapsing burst transitions while I/O is in flight, and strictly ordering `release()` after any in-flight `report()`.
- **Launch Flag Preservation (`ResumeCommandSpec`):** Captures non-secret CLI launch flags (`--config`, `--base-url`, `--vision`, `--workspace` when explicit or switched via `agent sessions`, `--allow-network`, `--ro-bind`, `--skills-dir`, `--sessions-dir`, etc.—never `--api-key`), dynamically injects the active `--model` (tracking mid-session `/model` switches) and `--resume <session_id>`, and provides a clean `relaunch_argv` (without `--resume`) to overwrite stale resume commands after `/clear`.
- **Herdr Backend (`src/broker/herdr.rs`):** Auto-detected strictly when `HERDR_ENV=1`, `HERDR_PANE_ID`, and `HERDR_SOCKET_PATH` are set. Speaks newline-delimited JSON directly over `tokio::net::UnixStream` (`DEFAULT_HERDR_IO_TIMEOUT = 300ms`, `source = "agent-tui"`, `agent = "agent"`, strictly monotonic microsecond-backed `seq`):
  - Sends `pane.report_agent` on initial claim, state/message changes, or `/clear` (replacing stale `--resume` with `relaunch_argv` without releasing pane authority).
  - Sends `pane.report_agent_session` when only the persisted session or model changes while holding the pane, automatically falling back to `pane.report_agent` if the server returns `resume_not_accepted`.
  - Validates `resume_argv` against Herdr's rules (plain command name, no `'` or control chars, `<= 64` args, `<= 8 KiB`), omitting `resume_argv` rather than rejecting the state update if an argument is unsafe.
  - Sends `pane.release_agent` (bounded by `400ms`) on explicit user quit (`AppAction::Quit`), while skipping release on `SIGTERM`/`SIGHUP` so a Herdr server restart preserves its stored session-restore command.
- **Extensibility:** Adding another host broker or container backend requires only implementing `AgentBroker` in a new submodule under `src/broker/` and registering its environment probe in `detect_broker_with_env`.

### 8.5 Non-Interactive Mode, Control-Plane Broker & Read-Only Session Follower (`src/headless.rs`, `src/broker/control.rs`, `src/tui/follow.rs`)

- **Passive Observer vs Control-Plane Separation:** `HerdrBroker` (`HERDR_ENV=1`) remains a passive lifecycle observer and never activates the non-interactive worker loop or `question` tool. Active control-plane orchestration is opted into explicitly via `--broker-socket <PATH>`, `AGENT_BROKER_SOCKET`, or `[broker].socket` (only active under `--non-interactive`).
- **Control-Plane NDJSON Wire Protocol (`crates/agent-broker` & `src/broker/control.rs`, `CONTROL_PROTOCOL_VERSION = 1`, max 1 MiB/line over persistent Unix socket):**
  - **Shared Workspace Crate (`agent-broker` at `crates/agent-broker/`):** Owns the canonical wire protocol (`agent_broker::protocol`), NDJSON framing helpers, and the broker-side server (`ControlBroker`, `BrokerHandle`, `WorkerHandle`, `EventStream`, `BrokerConfig`, `BrokerEvent`, `BrokerError`) with zero TUI/LLM/sandbox dependencies. Tracks workers across disconnects (`Connected` / `Disconnected` + `forget_worker`), replaces stale sockets on same-PID reconnect while rejecting cross-PID `worker_id` collisions, flags in-process reconnect replays via `replayed: bool` while leaving `ack(id)` explicit for durable callers, and safely cleans stale Unix sockets on bind.
  - **Worker -> Broker (`WorkerMessage`, tagged by `"type"`):**
    - `hello`: `{ protocol_version, worker_id, pid, workspace, model, session_id?, state, seq }` (sent immediately on initial connect and every reconnect).
    - `state`: `{ seq, state: "idle" | "working" | "blocked", session_id? }`.
    - `question`: `{ seq, id, prompt_id?, questions: [QuestionItem] }` (blocks until answered/dismissed/cancelled; re-sent idempotently on reconnect).
    - `status_update`: `{ seq, id, prompt_id?, status: "completed" | "blocked" | "failed", message, session_id? }` (buffered & re-sent on reconnect until `ack`ed or superseded by a new accepted `prompt`).
    - `turn_error`: `{ seq, id, prompt_id?, error, session_id? }` (buffered & re-sent on reconnect until `ack`ed or superseded).
    - `turn_cancelled`: `{ seq, id, prompt_id?, session_id? }` (buffered & re-sent on reconnect until `ack`ed or superseded).
    - `command_ack`: `{ request_id }` (positive acceptance confirmation for `prompt`, `question_answer`, `cancel`, and `shutdown` carrying a request ID).
    - `command_error`: `{ request_id?, code: "busy" | "invalid_command" | "no_active_question", message }`.
  - **Broker -> Worker (`BrokerCommand`, tagged by `"type"`):**
    - `prompt`: `{ id?, prompt }` (rejected immediately with `busy` if not `idle`).
    - `question_answer`: `{ id, answers?, dismissed? }` (resolves matching active `question`, or returns `no_active_question`).
    - `cancel`: `{ id? }` (cancels active turn/tool/question via `CancellationToken`, emits `turn_cancelled`, and returns to `idle`).
    - `ack`: `{ id }` (clears buffered `status_update` / `turn_error` / `turn_cancelled` redelivery state).
    - `shutdown`: `{ id? }` (acknowledges, aborts any active turn, flushes JSONL session cleanly, exits `0`).
- **Headless Turn State Machine (`src/headless.rs`, `src/agent.rs`, `src/status.rs`):**
  - Exposes `status_update` exclusively in `--non-interactive` mode (always turn-ending, persisted as `SessionRecord::ToolStatusUpdateFinished`) and exposes `question` only when a control-plane broker is attached (`BrokerQuestionPrompter`).
  - Plain-text responses without tool calls trigger a consecutive idle stop-nudge (capped at `DEFAULT_IDLE_NUDGE_LIMIT = 5`, reset on any tool call or new turn), failing with `TurnError` upon exhaustion.
- **Lock-Free Read-Only Session Log Follower (`src/session.rs` `SessionLogFollower`, `src/tui/follow.rs`):**
  - Opens `<session_dir>/events.jsonl` read-only without acquiring `.lock`, probes `SessionLock::is_locked` for live `[active]`/`[idle]` status, reads line 1 (`Header`) + `meta.json` and seeks directly to the recent tail window (`DEFAULT_FOLLOW_INITIAL_TAIL_BYTES = 1 MiB`) on large logs, scans complete `\n`-terminated lines in strict O(N) via direct tag-dispatched deserialization (skipping unused LLM-only fields with zero-allocation `IgnoredAny`), buffers partial trailing lines until `\n`, supports backwards chunk pagination (`load_older` with zero-jump `TranscriptAnchor` shifting on scroll-up prefetch, banner click, or second `g`/`Home` at row 0), and projects records onto `AppState` rendered with `FrameLayout::compute_read_only` (zero coupling to `src/headless.rs` or `src/agent.rs`). Similarly, `--resume` (`load_and_repair_session`) streams `events.jsonl` with a reusable line buffer and direct tag dispatch, skipping superseded pre-compaction LLM payloads while preserving full visual transcript fidelity and crash-repair semantics.

---

## 9. Configuration & Tool Schemas

### 9.1 Precedence Order

1. **CLI flags** (`--config`, `--base-url`, `--api-key`, `--model`, `--vision`, `--workspace`, `--system-prompt`, `--temperature`, `--max-tokens`, `--max-turns`, `--max-context-tokens`, `--subagent-max-turns`, `--allow-network`, `--ro-bind`, `--extra-path`, `--extra-env`, `--git-name`, `--git-email`, `--webfetch-proxy`, `--webfetch-allow-domain`, `--skills-dir`, `--reasoning-expanded`, `--resume` / `-r`, `--no-save`, `--sessions-dir`, `--lessons-dir`, `--list-sessions`, `--delete-session`, `--non-interactive`, `-p` / `--prompt`, `--broker-socket`, `--worker-id`, `sessions --follow`, `learn [SESSION_ID] [FOCUS_PROMPT] [--focus]`)
2. **Environment variables** (`AGENT_*`, plus `OPENAI_API_KEY` fallback for `api_key`)
3. **Optional TOML config file** (`--config <path>` > `AGENT_CONFIG` > `$XDG_CONFIG_HOME/agent/config.toml` > `~/.config/agent/config.toml`)
4. **Built-in defaults**

### 9.2 TOML Configuration Schema (`src/config.rs`, `deny_unknown_fields`)

```toml
[llm]
base_url = "http://192.168.1.8:8000/v1" # Default: http://localhost:8000/v1
api_key = ""                            # Optional bearer token
model = ""                              # Empty => auto-discover via GET /v1/models
# vision = true                         # Optional override; omit to auto-detect from /v1/models (default false)
system_prompt = ""                      # Empty => built-in tool-aware system prompt
temperature = 0.2                       # Optional float [0.0, 2.0]
max_tokens = 8192                       # Optional completion cap

[agent]
# max_turns = 20                        # Optional max consecutive tool-call loops per prompt (unlimited when omitted or 0)
# max_context_tokens = 262144           # Optional override; defaults to vLLM max_model_len
compact_threshold_ratio = 0.75          # Auto-compact trigger ratio [0.2, 0.95]
# subagent_max_turns = 15               # Optional cap for explore subagent (unlimited when omitted)
max_image_bytes = 5242880               # 5 MiB target encoded payload cap (larger images auto-resize)
max_image_input_bytes = 52428800        # 50 MiB raw file cap for read_image (webfetch caps at 20 MiB)
max_image_dimension = 2048              # Longest-edge pixel cap before automatic downscaling
max_images_in_context = 4               # Rolling cap of active images retained in conversation history

[sandbox]
allow_network = false                   # false => CLONE_NEWNET offline sandbox
default_timeout_secs = 120              # Default per-command timeout
max_timeout_secs = 600                  # Hard ceiling on model-requested timeout
default_max_lines = 1000                # Default line truncation cap
default_output_bytes = 262144           # 256 KiB default output cap
max_output_bytes = 1048576              # 1 MiB hard ceiling on model-requested cap
ro_binds = []                           # Optional host paths mounted RO (e.g. ["~/.cargo", "~/.rustup"])
extra_paths = []                        # Optional PATH prefixes inside container
extra_envs = []                         # Optional "KEY=VALUE" entries injected into container env
# git_name = "Your Name"                # Optional override; defaults to host `git config user.name`
# git_email = "you@example.com"         # Optional override; defaults to host `git config user.email`

[webfetch]
enabled = true                          # Set false to disable host webfetch tool
# proxy = "http://127.0.0.1:8080"       # Optional external HTTP/HTTPS proxy
allowed_domains = []                    # Empty => any public domain; e.g. ["docs.rs", "*.rust-lang.org"]
allow_private_ips = false               # SSRF guard blocks loopback/LAN IPs by default
timeout_secs = 20                       # Request timeout in seconds
max_bytes = 262144                      # 256 KiB response body cap

[skills]
paths = []                              # Optional extra skill dirs (e.g. ["~/.config/opencode/skills"])

[session]
enabled = true                          # Default: true (set false or pass --no-save for ephemeral mode)
# dir = "~/.local/state/agent/sessions" # Optional override (default: $XDG_STATE_HOME/agent/sessions)
max_sessions_per_workspace = 50         # Max idle sessions retained per workspace (0 = unlimited)
max_age_days = 30                       # Max age in days for idle sessions (0 = unlimited)
auto_title = true                       # Background auto-titling after Turn 1, Turn 3 & compaction
# title_model = ""                      # Optional dedicated model override for auto-titling

[lessons]
# dir = "~/.local/state/agent/lessons"  # Optional override for `agent learn` staging drafts

[broker]
# socket = "/run/user/1000/my-broker.sock" # Optional control-plane Unix socket (used only with --non-interactive)
# worker_id = "repo-worker-1"              # Optional worker identifier announced in `hello`

[ui]
reasoning_expanded = false              # Initial expand/collapse state for reasoning blocks
```

### 9.3 Environment Variables

| Variable | Maps To | Notes |
| :--- | :--- | :--- |
| `AGENT_CONFIG` | Config file path | Overridden by `--config`; errors if missing |
| `AGENT_BASE_URL` | `llm.base_url` | OpenAI-compatible base URL |
| `AGENT_API_KEY` | `llm.api_key` | Falls back to `OPENAI_API_KEY` if unset |
| `AGENT_MODEL` | `llm.model` | Explicit model ID |
| `AGENT_VISION` | `llm.vision` | `true`/`1` or `false`/`0` overrides vision tool enablement |
| `AGENT_ALLOW_NETWORK` | `sandbox.allow_network` | `true`/`1` enables host networking in `bash` |
| `AGENT_GIT_NAME` | `sandbox.git_name` | Git author/committer name for sandbox `/tmp/.gitconfig` |
| `AGENT_GIT_EMAIL` | `sandbox.git_email` | Git author/committer email for sandbox `/tmp/.gitconfig` |
| `AGENT_MAX_TURNS` | `agent.max_turns` | Non-negative integer (`0` = unlimited) |
| `AGENT_WEBFETCH_PROXY` | `webfetch.proxy` | External HTTP/HTTPS proxy URL |
| `AGENT_SKILLS_DIRS` | `skills.paths` | Colon-separated extra skill directories (`~/` supported) |
| `AGENT_SESSION_SAVE` | `session.enabled` | `true`/`1` or `false`/`0` (`--no-save` / `--resume` override) |
| `AGENT_SESSIONS_DIR` | `session.dir` | Session storage root override (`~/` supported) |
| `AGENT_AUTO_TITLE` | `session.auto_title` | `true`/`1` or `false`/`0` toggles background auto-titling |
| `AGENT_TITLE_MODEL` | `session.title_model` | Optional dedicated model override for background title generation |
| `AGENT_LESSONS_DIR` | `lessons.dir` | Staging directory override for `agent learn` lesson drafts (`~/` supported) |
| `AGENT_BROKER_SOCKET` | `broker.socket` | Control-plane broker Unix socket path (consumed only in `--non-interactive` mode) |
| `AGENT_BROKER_WORKER_ID` | `broker.worker_id` | Control-plane worker identifier (defaults to `agent-<pid>`) |
| `HERDR_ENV` | Herdr broker detection | Must equal `1` (together with `HERDR_PANE_ID` & `HERDR_SOCKET_PATH`) to enable `HerdrBroker` |
| `HERDR_PANE_ID` | Herdr target pane ID | Injected by Herdr into managed panes (e.g. `w1:p1`) |
| `HERDR_SOCKET_PATH` | Herdr Unix socket path | Local NDJSON API socket injected by Herdr |

### 9.4 Built-In Tool Surface (Sent to vLLM)

| Tool | Module | Mutates Workspace? | Notes |
| :--- | :--- | :--- | :--- |
| `read_file` | `src/fs_tools.rs` | No | 1-based line ranges; also reads `/skills/<id>/...` |
| `read_image` | `src/fs_tools.rs` & `src/images.rs` | No | Workspace/skills PNG/JPEG/WebP/GIF visual inspection (registered when vision is enabled) |
| `edit_file` | `src/fs_tools.rs` | Yes | Exact-match replacement + unified diff preview |
| `write_file` | `src/fs_tools.rs` | Yes | Create/overwrite file + unified diff preview |
| `glob` | `src/fs_tools.rs` | No | `.gitignore`-aware glob path discovery |
| `grep` | `src/fs_tools.rs` | No | `.gitignore`-aware regex/literal content search |
| `bash` | `src/sandbox/` | Yes (`/work` RW; RO in `explore`) | Fresh unprivileged Linux container per call |
| `webfetch` | `src/webfetch.rs` | No | Host read-only HTTP/HTTPS -> Markdown (and validated raster images when vision is enabled) with SSRF + allowlist + proxy |
| `explore` | `src/explore.rs` | No | Read-only subagent with `read_file`, `read_image` (if vision enabled), `glob`, `grep`, RO `bash`, `report_findings` |
| `question` | `src/question.rs` | No | Multiple-choice (`options`) or open-ended free-text prompt with optional self-contained Markdown `context` and `placeholder` (interactive TUI sessions and control-plane broker non-interactive workers) |
| `status_update` | `src/status.rs` | No | Turn-ending structured outcome (`completed` \| `blocked` \| `failed` + clear, plain-English, self-contained Markdown `message`) exposed only in `--non-interactive` mode |
| `save_lesson` | `src/learn.rs` | No (writes only to `$XDG_STATE_HOME/agent/lessons`) | Staged Markdown skill-draft writer (`new_skill` \| `update_skill`) with frontmatter, unified diff preview, and prior-session overwrite guard (exposed only in `agent learn` mode) |
| `skill` | `src/skills.rs` | No | On-demand `<skill_content>` loader (registered when >= 1 skill discovered) |
