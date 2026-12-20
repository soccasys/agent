# Testing Strategy & Test Plan

> **Status:** Greenfield verification plan (Stage 2). No application code or test suites exist yet; all test layers and suites below describe the planned verification strategy tied to [`SPECIFICATION.md`](SPECIFICATION.md) and [`ARCHITECTURE.md`](ARCHITECTURE.md).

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

- **Offline Default:** Standard test runs must never require network access or a running vLLM instance. Live vLLM smoke tests live behind an explicit opt-in (`#[ignore]` + environment variable).
- **Real Kernel Verification for Security Boundaries:** Sandbox filesystem confinement, read-only remounting, offline network isolation, and PID-namespace teardown must be tested by executing real commands inside the actual self-re-exec worker—never mocked away.
- **Deterministic Streaming Simulation:** SSE, reasoning-tag splitting, tool-call JSON assembly, and incremental Markdown rendering must be tested under adversarial chunk boundaries (1-byte chunks, split UTF-8 sequences, split `<think>` tags, partial code fences).

---

## 2. Planned Test Suite Layout

*(Planned — no test code exists yet; exact module paths and runnable commands will be recorded here once the Cargo project is initialized.)*

- **Config & Discovery Unit Tests (`config`, `llm`):** Layered precedence (`CLI > env > TOML > defaults`), invalid value rejection, `GET /v1/models` 0 / 1 / N model handling against a local mock HTTP server.
- **Stream & Agent Loop Tests (`llm`, `agent`):** SSE framing, `reasoning_content` + `<think>` fallback across split chunks, multi-call streamed `tool_calls` delta assembly, malformed tool JSON recovery, `max_turns` enforcement, cancellation history consistency.
- **Markdown & TUI Headless Tests (`markdown`, `tui`):** Incremental rendering of headings/lists/tables/fenced code blocks, unclosed fence stabilization, Unicode display-width table alignment, block cache invalidation on resize/collapse, `TestBackend` rendering at normal and tiny dimensions, smart auto-follow scroll state, OSC 52 payload encoding.
- **Native Linux Sandbox Integration Tests (`sandbox`):** Real kernel namespace execution verifying write confinement, read-only system dirs and container root, hidden `$HOME`, opt-in read-only mounts, offline network denial (`CLONE_NEWNET`), timeout kill of background child trees, byte-cap kill + truncation, line-cap middle truncation, invalid UTF-8 survival, and zero `/tmp` mountpoint leaks.
- **Live vLLM End-to-End Smoke Suite (Opt-In `#[ignore]`):** Connects to a configured local vLLM server (such as `http://192.168.1.8:8000/v1`) to verify real model discovery, streaming reasoning + content decoding, usage telemetry, and a round-trip `bash` tool call.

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

Run this checklist against a real terminal emulator and live local vLLM server (e.g., `http://192.168.1.8:8000/v1`) before cutting milestones:

- [ ] **Startup & Auto-Discovery:** Launch `agent --base-url http://192.168.1.8:8000/v1` without `--model`; verify the served model is discovered automatically and shown in the status bar.
- [ ] **Streaming Markdown Quality:** Ask for a response containing nested lists, a multi-column Markdown table with wide cells, inline code, and syntax-highlighted Rust/Python fenced code blocks; verify flicker-free streaming and clean final alignment.
- [ ] **Collapsible Reasoning Block:** Trigger a reasoning-heavy prompt; verify thinking tokens stream dimmed above the answer and toggle cleanly between collapsed and expanded states via the keybind.
- [ ] **Sandbox Confinement Check:** Ask the agent to run `ls /work`, create a file in `/work`, attempt `touch /etc/pwn` and `ls /home`, and attempt `curl https://example.com` (default offline mode); verify `/work` succeeds while host writes, `$HOME` reads, and network fail cleanly.
- [ ] **Instant Cancellation:** Ask the agent to run `sleep 60` via `bash` and press `Esc` (or `Ctrl+C`) after 1 second; verify immediate return to `Idle`, no surviving `sleep` process on the host (`pgrep -f "sleep 60"`), and ability to send a follow-up prompt cleanly.
- [ ] **Viewport Auto-Follow & Resize:** Scroll upward while tokens are actively streaming; verify auto-follow pauses, resumes on jump-to-bottom, and survives aggressive terminal resizing down to very small dimensions without crashing.
- [ ] **Multi-Line Paste & OSC 52 Copy:** Paste a multi-line snippet into the composer (must not prematurely submit), send a prompt, and run `/copy` (or copy keybind); verify the raw Markdown response lands in the clipboard.
- [ ] **Clean Exit Hygiene:** Exit via `/quit` and via `SIGINT`; verify shell cursor visibility, typing echo, and normal terminal scrolling are fully restored.

---

## 5. Planned Test Expansion

High-value verification items to automate as the codebase matures:

- **Property-Based & Fuzz Testing (`proptest` / `cargo-fuzz`):** Randomly slice valid and malformed SSE streams, `<think>` sequences, tool-call JSON fragments, and complex Markdown tables/fences into arbitrary chunk boundaries to prove Invariant 5 automatically.
- **Visual Snapshot Regression Tests (`insta` + `TestBackend`):** Capture rendered `ratatui` buffer snapshots for representative transcripts (thinking collapsed/expanded, tool cards running/failed/truncated, tables at 60/80/120 columns, narrow-terminal guard).
- **Rendering Microbenchmarks (`criterion`):** Benchmark frame layout and incremental streaming updates on 5,000+ line transcripts to verify NFR-2 (< 50 ms frame budget) quantitatively.
- **Fault Injection Suite:** Simulate slow trickle servers, mid-JSON TCP resets, HTTP 429/500 responses, and hostile `bash` fork-bomb/output-flood commands under CI.
