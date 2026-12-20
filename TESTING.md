# Testing Strategy & Test Plan

## 1. Testing Strategy

Because `agent` combines three failure-prone surfaces—streaming HTTP/SSE protocol parsing, live terminal Markdown layout, and Linux kernel namespace isolation—the architecture isolates pure logic behind traits (`LlmClient`, `ToolExecutor`) and separates TUI rendering from real TTYs via `ratatui::backend::TestBackend`.

This yields a fast, deterministic verification pyramid where **every core invariant runs headlessly in milliseconds without a live vLLM server or interactive terminal**, while real Linux kernel namespace tests verify actual sandbox containment on the host kernel.

```mermaid
flowchart BT
    L1["Layer 1: Unit & Pure Invariant Tests<br/>SSE framing, think-tag splitter, Markdown/table layout,<br/>truncation, config precedence, turn state machine (zero I/O)"]
    L2["Layer 2: Local Integration & Kernel Sandbox Tests<br/>Mock HTTP SSE server, headless TestBackend TUI,<br/>real unprivileged Linux namespace escape/isolation tests"]
    L3["Layer 3: Live vLLM Smoke Tests (#[ignore]) & Manual QA<br/>Real vLLM endpoint (e.g. http://192.168.1.8:8000/v1),<br/>interactive terminal resize, OSC 52 copy, UX feel"]

    L1 --> L2 --> L3
```

### Verification Principles

- **Offline Default:** `cargo test` never requires network access or a running vLLM instance. Live vLLM smoke tests live behind `#[ignore]` and run on demand.
- **Real Kernel Verification for Security Boundaries:** Sandbox filesystem confinement, read-only remounting, offline network isolation, and PID-namespace teardown execute real commands inside the compiled `agent` binary's pre-Tokio `__sandbox_worker`.
- **Deterministic Streaming Simulation:** SSE, reasoning-tag splitting, tool-call JSON assembly, and incremental Markdown rendering are tested under adversarial chunk boundaries (1-byte chunks, split UTF-8 sequences, split `<think>` tags, unclosed code fences).

---

## 2. Automated Test Suites

Run the full offline automated suite and linter:

```bash
cargo test
cargo clippy --all-targets -- -D warnings
```

Run the opt-in live vLLM end-to-end smoke test (defaults to `http://192.168.1.8:8000/v1`, overridable via `AGENT_LIVE_BASE_URL`):

```bash
cargo test --test live_vllm_smoke -- --ignored --nocapture
```

### Suite Inventory

| Suite / Module | Scope & Verified Behaviors | Flagship Tests |
| :--- | :--- | :--- |
| `src/config.rs` (unit) | Layered precedence (`CLI > env > TOML > defaults`), `~/` expansion, validation bounds, missing explicit config errors | `precedence_cli_over_env_over_toml_over_default`, `rejects_invalid_bounds_and_bad_extra_env` |
| `src/llm.rs` (unit) | Single-byte SSE framing with multi-byte UTF-8, leading `<think>` tag splitting across every chunk size while preserving literal `<think>` in Markdown content, structured reasoning disabling inline tag parsing, vLLM `reasoning` + `usage` decoding, incremental `tool_calls` reassembly | `think_splitter_handles_leading_split_tags_and_preserves_literal_tags_in_content`, `structured_reasoning_disables_inline_think_tag_parsing`, `sse_framer_handles_single_byte_splits_and_utf8` |
| `src/agent.rs` (unit) | Multi-step autonomous `bash` loop, interactive `question` tool dispatch via mocked `QuestionPrompter`, cancellation-safe atomic history commits (`is_history_structurally_valid`), malformed tool JSON self-recovery, `max_turns` enforcement | `tool_loop_executes_bash_and_finishes_with_valid_history`, `question_tool_returns_user_answers_and_maintains_valid_history`, `cancelling_mid_tool_preserves_structurally_valid_history`, `max_turns_guardrail_halts_infinite_tool_loops` |
| `src/question.rs` (unit) | `question` tool argument validation and structured LLM answer formatting | `validates_and_formats_answers_cleanly` |
| `src/skills.rs` (unit) | Skill discovery precedence (workspace > extra > user), YAML frontmatter parsing (single/multi-line), companion file enumeration, `<skill_content>` formatting, non-fatal malformed skill warnings | `discovers_skills_with_workspace_precedence_and_companion_files`, `malformed_skills_emit_non_fatal_warnings` |
| `src/markdown.rs` (unit) | Unclosed fenced code stabilization, narrow-viewport Unicode-width table fitting, prefix-by-prefix streaming convergence, width-keyed block cache reuse/invalidation | `streaming_prefixes_never_panic_and_converge`, `renders_tables_within_narrow_viewport_without_panicking`, `stabilizes_unclosed_code_fences_mid_stream` |
| `src/sandbox/mod.rs` (unit) | Line-count middle truncation preserving head/tail markers, hard output-limit 50-line truncation | `middle_truncation_preserves_head_and_tail`, `output_limit_truncation_keeps_first_50_lines` |
| `src/tui/mod.rs` (unit) | OSC 52 UTF-8 base64 escape sequence encoding | `osc52_encodes_utf8_payload_correctly` |
| `tests/llm_sse_integration.rs` | Local `TcpListener` mock HTTP server testing 0/1/N model discovery, odd-chunk TCP SSE streaming (`reasoning`, `<think>`, `tool_calls`, `usage`), HTTP 503 error surfacing | `model_auto_discovery_handles_zero_one_and_multiple_models`, `streaming_sse_decodes_vllm_reasoning_content_tool_calls_and_usage` |
| `tests/sandbox_isolation.rs` | Real Linux kernel namespace isolation via `CARGO_BIN_EXE_agent`: `/work` RW persistence, `/`, `/etc`, `/usr` RO rejection, hidden `$HOME` + RO `ro_binds`, `/skills/<id>` custom-target read-only mounts, `CLONE_NEWNET` offline denial, ephemeral `/tmp`, timeout orphan-process kill, byte-cap flood kill, invalid UTF-8 survival | `container_root_and_system_dirs_are_readonly`, `host_home_is_hidden_and_ro_binds_are_strictly_readonly`, `skill_ro_bind_targets_are_readable_and_strictly_readonly`, `default_sandbox_blocks_network_connections`, `timeout_kills_background_process_tree_and_cleans_tempdir` |
| `tests/tui_headless.rs` | Headless `ratatui::backend::TestBackend` rendering of Markdown tables/code/tool cards, `Ctrl+T` reasoning collapse/expand, mouse click-drag & double-click selection/highlight/copy, interactive batched/multi-select/custom `question` panel, `/skills` listing & `/<skill-id>` invocation, tiny-terminal guard, smart auto-follow pause/resume, slash commands, multiline paste | `renders_streaming_markdown_tables_and_toggles_reasoning`, `mouse_drag_selection_highlights_and_copies_console_text`, `interactive_question_panel_supports_batch_multiselect_custom_and_dismiss`, `slash_skills_list_and_direct_skill_invocation` |
| `tests/live_vllm_smoke.rs` (`#[ignore]`) | Real vLLM model auto-discovery + streaming reasoning/tool-call round-trip executing `bash` inside the real Linux sandbox and verifying host workspace write + history validity | `live_vllm_model_discovery_and_sandboxed_bash_roundtrip` |

---

## 3. Core Invariants

Every implementation and future change **must** preserve these seven non-negotiable invariants:

1. **Sandbox Write Confinement:** Inside a `bash` invocation, attempting to create, modify, or delete files anywhere outside `/work` and ephemeral `/tmp` (including `/`, `/etc`, `/usr`, and any configured `ro_binds`) must fail with `EROFS` or `EACCES`. Unmounted host paths (including `$HOME`) must not be visible or readable.
2. **Default Offline Network Isolation:** With `allow_network = false` (the default), any outbound TCP, UDP, or DNS attempt from inside a `bash` invocation must fail immediately inside the isolated network namespace.
3. **Zero Orphan Process & Mountpoint Leaks:** After any `bash` invocation ends—whether via normal exit, wall-clock timeout, output byte-cap termination, or user `Esc`/`Ctrl+C` cancellation—zero descendant processes (including backgrounded `sleep` or subshell forks) may remain alive, and zero temporary mountpoint directories may remain in host `/tmp`.
4. **Bounded Output & Non-Panicking Binary Handling:** Host memory buffered for a single `bash` command must never exceed `output_limit`, and arbitrary binary or invalid UTF-8 bytes emitted to stdout/stderr must never panic the runner, agent loop, or TUI renderer.
5. **Streaming Markdown & Reasoning Convergence:** Feeding any Markdown + reasoning document through the streaming splitter and renderer under arbitrary chunk splits (down to 1-byte boundaries, split multi-byte UTF-8, unclosed code fences, and partial tables) must never panic and must converge to the identical final rendered output as one-shot rendering.
6. **Conversation History Validity Under Cancellation & Failure:** Cancelling a turn mid-stream or mid-tool-call, or hitting an HTTP/tool error, must always leave the in-memory conversation history structurally valid for subsequent OpenAI Chat Completions requests (specifically: zero dangling assistant `tool_calls` lacking matching `tool` role responses).
7. **Terminal State Restoration Guarantee:** Exiting normally (`/quit`), terminating via `SIGINT`/`SIGTERM`, or encountering a panic must always restore terminal raw mode, alternate screen, bracketed paste, and mouse capture cleanly.

---

## 4. Manual / Interactive QA Checklist

Run this checklist against a real terminal emulator and live local vLLM server (e.g., `http://192.168.1.8:8000/v1`) before cutting releases:

- [ ] **Startup & Auto-Discovery:** Launch `agent --base-url http://192.168.1.8:8000/v1` without `--model`; verify the served model is discovered automatically and shown in the status bar.
- [ ] **Streaming Markdown Quality:** Ask for a response containing nested lists, a multi-column Markdown table with wide cells, inline code, and syntax-highlighted Rust/Python fenced code blocks; verify flicker-free streaming and clean final alignment.
- [ ] **Collapsible Reasoning Block:** Trigger a reasoning-heavy prompt; verify thinking tokens stream dimmed above the answer and toggle cleanly between collapsed and expanded states via `Ctrl+T`.
- [ ] **Sandbox Confinement Check:** Ask the agent to run `ls /work`, create a file in `/work`, attempt `touch /etc/pwn` and `ls /home`, and attempt `curl https://example.com` (default offline mode); verify `/work` succeeds while host writes, `$HOME` reads, and network fail cleanly.
- [ ] **Instant Cancellation:** Ask the agent to run `sleep 60` via `bash` and press `Esc` (or `Ctrl+C`) after 1 second; verify immediate return to `Idle`, no surviving `sleep` process on the host (`pgrep -f "sleep 60"`), and ability to send a follow-up prompt cleanly.
- [ ] **Viewport Auto-Follow & Resize:** Scroll upward while tokens are actively streaming; verify auto-follow pauses, resumes on `Ctrl+End`, and survives aggressive terminal resizing down to very small dimensions without crashing.
- [ ] **Multi-Line Paste & OSC 52 Copy:** Paste a multi-line snippet into the composer (must not prematurely submit), send a prompt, and run `/copy` (or `Ctrl+Y`); verify the raw Markdown response lands in the clipboard.
- [ ] **Clean Exit Hygiene:** Exit via `/quit` and via `SIGINT`; verify shell cursor visibility, typing echo, and normal terminal scrolling are fully restored.

---

## 5. Planned Test Expansion

High-value verification items to automate as the codebase matures:

- **Property-Based & Fuzz Testing (`proptest` / `cargo-fuzz`):** Randomly slice valid and malformed SSE streams, `<think>` sequences, tool-call JSON fragments, and complex Markdown tables/fences into arbitrary chunk boundaries to prove Invariant 5 automatically.
- **Visual Snapshot Regression Tests (`insta` + `TestBackend`):** Capture rendered `ratatui` buffer snapshots for representative transcripts (thinking collapsed/expanded, tool cards running/failed/truncated, tables at 60/80/120 columns, narrow-terminal guard).
- **Rendering Microbenchmarks (`criterion`):** Benchmark frame layout and incremental streaming updates on 5,000+ line transcripts to verify NFR-2 (< 50 ms frame budget) quantitatively.
- **Fault Injection Suite:** Simulate slow trickle servers, mid-JSON TCP resets, HTTP 429/500 responses, and hostile `bash` fork-bomb/output-flood commands under CI.
