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
| `src/config.rs` (unit) | Layered precedence (`CLI > env > TOML > defaults`), `~/` expansion, vision override & image limit validation bounds, missing explicit config errors | `precedence_cli_over_env_over_toml_over_default`, `vision_and_image_limits_respect_precedence_and_bounds`, `rejects_invalid_bounds_and_bad_extra_env` |
| `src/llm.rs` (unit) | Single-byte SSE framing with multi-byte UTF-8, leading `<think>` tag splitting across every chunk size while preserving literal `<think>` in Markdown content, structured reasoning disabling inline tag parsing, vLLM `reasoning` + `usage` decoding, incremental `tool_calls` reassembly, multimodal `MessageContent` serialization, server vision metadata inference | `think_splitter_handles_leading_split_tags_and_preserves_literal_tags_in_content`, `chat_message_serializes_plain_text_and_multimodal_parts`, `model_entry_infers_vision_capability_from_server_metadata`, `sse_framer_handles_single_byte_splits_and_utf8` |
| `src/agent.rs` (unit) | Multi-step autonomous tool loop, `question`/`skill`/`explore`/`read_image`/`webfetch` image dispatch, vision gating, synthetic `role: "user"` image follow-up & rolling image cap, compaction image stripping, cancellation-safe atomic history commits (`is_history_structurally_valid`), malformed tool JSON self-recovery, `max_turns` enforcement | `tool_loop_executes_bash_and_finishes_with_valid_history`, `vision_tools_inject_user_image_followup_enforce_rolling_cap_and_strip_on_compact`, `vision_disabled_omits_read_image_tool_and_rejects_calls`, `explore_subagent_uses_read_image_when_vision_enabled`, `auto_compaction_and_explore_subagent_work_end_to_end` |
| `src/compaction.rs` (unit) | Read-only tool output deduplication (preserving stateful `bash`), rolling image pruning & duplicate source eviction, compaction image stripping, streaming repetition detection (ignoring benign dividers/tables), 3× identical tool-call loop tripping | `deduplicates_identical_readonly_calls_but_keeps_bash`, `prunes_duplicate_and_older_images_and_strips_for_compaction`, `detects_streaming_repetition_without_false_positives_on_tables`, `tool_loop_detector_trips_on_three_identical_calls` |
| `src/fs_tools.rs` (unit) | Workspace-jailed `read_file` & `read_image` (`/work`, relative, `/skills/<id>/...`), `write_file`, `edit_file` unified diffs, `..` & symlink escape rejection, `.gitignore`-aware `glob` & `grep` | `read_write_edit_and_jail_enforcement`, `read_image_validates_magic_bytes_size_cap_skills_and_jail`, `glob_and_grep_find_workspace_files_and_matches` |
| `src/images.rs` (unit) | PNG/JPEG/WebP/GIF magic-byte validation & header dimension parsing, truncated/corrupt byte safety, input-cap & decompression-bomb (100 MP) guards, aspect-preserving auto-resizing & JPEG fallback re-encoding, alpha flattening, `detail` parameter validation | `inspects_png_jpeg_webp_gif_dimensions_accurately`, `truncated_or_invalid_bytes_never_panic`, `encode_enforces_input_cap_magic_bytes_and_detail`, `auto_resizes_image_exceeding_max_dimension_preserving_aspect_ratio`, `auto_reencodes_and_shrinks_image_exceeding_output_byte_budget`, `rejects_decompression_bomb_header_before_decoding`, `rejects_corrupt_oversized_image_cleanly`, `flattens_alpha_over_white_when_falling_back_to_jpeg` |
| `src/webfetch.rs` (unit) | Domain allowlist exact & wildcard matching, SSRF blocking of loopback/RFC1918/link-local/ULA IPs before connecting, full URL summary formatting with credential redaction (`***@`) and two-line `requested → final` redirects, vision-gated image fetching with magic-byte validation, input-cap rejection, and auto-resizing | `domain_allowlist_handles_exact_and_wildcard_matches`, `ssrf_guard_blocks_loopback_private_and_link_local_ips`, `blocks_private_ip_url_before_connecting`, `sanitize_url_for_display_preserves_full_url_and_redacts_credentials`, `summary_shows_full_url_and_two_line_redirect`, `fetches_validated_image_when_vision_enabled_and_rejects_otherwise` |
| `src/question.rs` (unit) | `question` tool argument validation and structured LLM answer formatting | `validates_and_formats_answers_cleanly` |
| `src/skills.rs` (unit) | Skill discovery precedence (workspace > extra > user), YAML frontmatter parsing (single/multi-line), companion file enumeration, `<skill_content>` formatting, non-fatal malformed skill warnings | `discovers_skills_with_workspace_precedence_and_companion_files`, `malformed_skills_emit_non_fatal_warnings` |
| `src/markdown.rs` (unit) | Unclosed fenced code stabilization, narrow-viewport Unicode-width table fitting, prefix-by-prefix streaming convergence, width-keyed block cache reuse/invalidation | `streaming_prefixes_never_panic_and_converge`, `renders_tables_within_narrow_viewport_without_panicking`, `stabilizes_unclosed_code_fences_mid_stream` |
| `src/sandbox/mod.rs` (unit) | Line-count middle truncation preserving head/tail markers, hard output-limit 50-line truncation | `middle_truncation_preserves_head_and_tail`, `output_limit_truncation_keeps_first_50_lines` |
| `src/tui/layout.rs` (unit) | Responsive outer gutters (`<100` vs `>=100` cols), symmetric composer & compact-height fallback, semantic vertical block margin collapsing (`0`/`1`/`2`) | `page_grid_adapts_gutters_at_wide_breakpoint_and_aligns_content`, `frame_layout_gives_symmetric_composer_and_bottom_gap_with_compact_fallback`, `semantic_block_gaps_group_compact_steps_and_separate_user_turns` |
| `src/tui/mod.rs` (unit) | OSC 52 UTF-8 base64 escape sequence encoding | `osc52_encodes_utf8_payload_correctly` |
| `tests/llm_sse_integration.rs` | Local `TcpListener` mock HTTP server testing 0/1/N model discovery, vision metadata discovery, zero-inference `/tokenize` vision probing & multimodal wire serialization, odd-chunk TCP SSE streaming (`reasoning`, `<think>`, `tool_calls`, `usage`), HTTP 503 error surfacing | `model_auto_discovery_handles_zero_one_and_multiple_models`, `vision_capability_discovery_and_multimodal_wire_request`, `tokenize_probe_detects_vllm_vision_and_text_only_models`, `streaming_sse_decodes_vllm_reasoning_content_tool_calls_and_usage` |
| `tests/sandbox_isolation.rs` | Real Linux kernel namespace isolation via `CARGO_BIN_EXE_agent`: `/work` RW persistence, `/work` RO mode (`into_readonly`), `/`, `/etc`, `/usr` RO rejection, hidden `$HOME` + RO `ro_binds`, `/skills/<id>` custom-target read-only mounts, `CLONE_NEWNET` offline denial, ephemeral `/tmp`, timeout orphan-process kill, byte-cap flood kill, invalid UTF-8 survival | `container_root_and_system_dirs_are_readonly`, `readonly_work_mode_allows_reads_and_blocks_writes_inside_work`, `host_home_is_hidden_and_ro_binds_are_strictly_readonly`, `skill_ro_bind_targets_are_readable_and_strictly_readonly`, `timeout_kills_background_process_tree_and_cleans_tempdir` |
| `tests/tui_headless.rs` | Headless `ratatui::backend::TestBackend` rendering of Markdown tables/code/tool cards, CSS box-model alignment & semantic vertical gaps, inline bash timing, centered empty state & `/clear` lifecycle, colored diff cards, live `explore` progress, `webfetch` live status / full-URL wrapping / two-line redirects, `vision` badge & `read_image` activity card, `/compact`, status bar context %, `Ctrl+T` reasoning collapse/expand, mouse click-drag & double-click selection/highlight/copy, interactive `question` panel, floating `/help` & `/skills` modal dialogs (dimmed scrim, `Esc` / `Ctrl+C` / question precedence, `40×10` scrolling, skill picker insertion), & `/<skill-id>` | `renders_streaming_markdown_tables_and_toggles_reasoning`, `verifies_css_box_model_alignment_semantic_gaps_and_inline_bash_meta`, `renders_centered_empty_state_with_non_redundant_facts_and_clears_on_first_prompt`, `renders_diff_card_explore_progress_and_compact_command`, `renders_vision_badge_and_read_image_activity_card`, `webfetch_shows_live_status_full_url_wrapping_parens_and_two_line_redirects`, `mouse_drag_selection_highlights_and_copies_console_text`, `interactive_question_panel_supports_batch_multiselect_custom_and_dismiss`, `help_modal_renders_over_dimmed_scrim_without_polluting_transcript_and_closes_on_esc`, `modal_input_precedence_with_busy_turn_ctrl_c_and_incoming_question`, `modals_scroll_and_wrap_cleanly_at_min_terminal_size_40x10` |
| `tests/live_vllm_smoke.rs` (`#[ignore]`) | Real vLLM model & vision auto-discovery + streaming reasoning/tool-call round-trips executing `bash` inside the real Linux sandbox and `read_image` on a workspace PNG + history validity | `live_vllm_model_discovery_and_sandboxed_bash_roundtrip`, `live_vllm_vision_auto_discovery_and_read_image_roundtrip` |

---

## 3. Core Invariants

Every implementation and future change **must** preserve these ten non-negotiable invariants:

1. **Sandbox Write Confinement:** Inside a `bash` invocation, attempting to create, modify, or delete files anywhere outside `/work` and ephemeral `/tmp` (including `/`, `/etc`, `/usr`, `/skills/<id>`, and any configured `ro_binds`) must fail with `EROFS` or `EACCES`. Unmounted host paths (including `$HOME`) must not be visible or readable.
2. **Default Offline Network Isolation:** With `allow_network = false` (the default), any outbound TCP, UDP, or DNS attempt from inside a `bash` invocation must fail immediately inside the isolated network namespace.
3. **Zero Orphan Process & Mountpoint Leaks:** After any `bash` invocation ends—whether via normal exit, wall-clock timeout, output byte-cap termination, or user `Esc`/`Ctrl+C` cancellation—zero descendant processes (including backgrounded `sleep` or subshell forks) may remain alive, and zero temporary mountpoint directories may remain in host `/tmp`.
4. **Bounded Output & Non-Panicking Binary Handling:** Host memory buffered for a single `bash` command must never exceed `output_limit`, and arbitrary binary or invalid UTF-8 bytes emitted to stdout/stderr must never panic the runner, agent loop, or TUI renderer.
5. **Streaming Markdown & Reasoning Convergence:** Feeding any Markdown + reasoning document through the streaming splitter and renderer under arbitrary chunk splits (down to 1-byte boundaries, split multi-byte UTF-8, unclosed code fences, partial tables, and literal `<think>` tags inside Markdown content) must never panic and must converge to the identical final rendered output as one-shot rendering.
6. **Conversation History Validity Under Cancellation, Compaction & Failure:** Cancelling a turn mid-stream or mid-tool-call, compacting context, breaking a repetition/tool loop, or hitting an HTTP/tool error must always leave the in-memory conversation history structurally valid for subsequent OpenAI Chat Completions requests (zero dangling assistant `tool_calls` lacking matching `tool` role responses).
7. **Terminal State Restoration Guarantee:** Exiting normally (`/quit`), terminating via `SIGINT`/`SIGTERM`, or encountering a panic must always restore terminal raw mode, alternate screen, bracketed paste, and mouse capture cleanly.
8. **Workspace Path Jail & Read-Only Subagent Isolation:** Pure-Rust file/search/image tools (`read_file`, `read_image`, `edit_file`, `write_file`, `glob`, `grep`) must reject `..` traversal and symlink escapes outside canonicalized `workspace` (or read-only `/skills/<id>` roots), and `explore` subagents must never be able to write to `/work` (enforced both by restricted tool registration and `SandboxHost::into_readonly()`).
9. **`webfetch` Multi-Hop SSRF & Domain Allowlist Enforcement:** `webfetch` must validate scheme, `allowed_domains`, and private/loopback/link-local IP blocking on the initial URL and **every** HTTP redirect hop before reading response bodies, and must strictly cap host memory at `max_bytes` (or the remote image input cap for raster images when vision is enabled).
10. **Vision Gating, Magic-Byte Image Validation & Bounded Multimodal History:** When vision is disabled, `read_image` must never be advertised and no `image_url` payloads may ever enter outbound LLM requests. When vision is enabled, every local or fetched image must be validated by magic bytes (PNG/JPEG/WebP/GIF), bounded by raw input size and decompression-bomb pixel ceilings, auto-resized/re-encoded to fit `agent.max_image_bytes` and `agent.max_image_dimension`, delivered in a synthetic `role: "user"` message strictly after all `role: "tool"` messages of that batch, pruned to at most `agent.max_images_in_context` active images, and stripped completely before compaction requests.

---

## 4. Manual / Interactive QA Checklist

Run this checklist against a real terminal emulator and live local vLLM server (e.g., `http://192.168.1.8:8000/v1`) before cutting releases:

- [ ] **Startup & Auto-Discovery:** Launch `agent --base-url http://192.168.1.8:8000/v1` without `--model`; verify the served model and `max_model_len` are discovered automatically and context `%` appears in the bottom status strip after a turn.
- [ ] **Streaming Markdown & Minimalist Theme:** Ask for a response containing headings, nested lists, a multi-column table, inline code (including literal `` `<think>` ``), and syntax-highlighted fenced code blocks; verify clean typography, zero false switches to reasoning mode, and flicker-free streaming.
- [ ] **Collapsible Reasoning Block:** Trigger a reasoning-heavy prompt; verify thinking tokens stream dimmed above the answer and toggle cleanly via `Ctrl+T`.
- [ ] **File Tools & Colored Diff Cards:** Ask the agent to read and edit a file in the workspace; verify `read_file` and `edit_file` run without spawning bash and render a green/red unified diff card in the TUI.
- [ ] **Vision Tools (`--vision`):** Launch against a multimodal vLLM model with `--vision` (or auto-detected from `/v1/models`); verify the composer footer displays `· vision`, ask the model to inspect a local PNG/JPEG via `read_image` (and an external image URL via `webfetch`), and confirm accurate visual answers and clean compaction via `/compact`.
- [ ] **Sandbox Confinement & Read-Only `explore`:** Ask the agent to run `bash` testing `/work` write vs `touch /etc/pwn`, `ls /home`, and `curl https://example.com` (offline default), and trigger an `explore` subagent call; verify live step progress updates and read-only `/work` enforcement.
- [ ] **Help & Skills Modals + Interactive `question`:** Run `/help` and verify the floating modal opens over a dimmed backdrop without polluting the transcript, scrolls cleanly, and closes on `Esc`; launch with `--skills-dir ~/.config/opencode/skills`, run `/skills` to browse and press `Enter` to insert `/grill-me `, submit `/grill-me <idea>`, and verify the interactive violet-accented question panel handles single-select, multi-select (`Space`), custom answers, `Esc` dismiss, and renders a Q&A summary card.
- [ ] **Context Compaction (`/compact`):** After several turns, run `/compact`; verify conversation history summarizes cleanly, emits the compaction notice, and subsequent follow-up prompts remain coherent.
- [ ] **Instant Cancellation:** Ask the agent to run `sleep 60` via `bash` and press `Esc` (or `Ctrl+C`) after 1 second; verify immediate return to `Idle`, zero surviving `sleep` processes (`pgrep -f "sleep 60"`), and ability to send a follow-up prompt cleanly.
- [ ] **Viewport Auto-Follow, Mouse Selection & Clipboard:** Scroll up during streaming (auto-follow pauses, resumes on `Ctrl+End`), click-drag and double-click words in the transcript, and paste into another app; verify highlight, auto-copy (OSC 52 + `wl-copy`/`xclip`), `/copy`, and `Ctrl+Y`.
- [ ] **Clean Exit Hygiene:** Exit via `/quit` and via `SIGINT`; verify shell cursor visibility, typing echo, and normal terminal scrolling are fully restored.

---

## 5. Planned Test Expansion

High-value verification items to automate as the codebase matures:

- **Property-Based & Fuzz Testing (`proptest` / `cargo-fuzz`):** Randomly slice valid and malformed SSE streams, `<think>` sequences, tool-call JSON fragments, and complex Markdown tables/fences into arbitrary chunk boundaries to prove Invariant 5 automatically.
- **Visual Snapshot Regression Tests (`insta` + `TestBackend`):** Capture rendered `ratatui` buffer snapshots for representative transcripts (thinking collapsed/expanded, tool cards running/failed/truncated, tables at 60/80/120 columns, narrow-terminal guard).
- **Rendering Microbenchmarks (`criterion`):** Benchmark frame layout and incremental streaming updates on 5,000+ line transcripts to verify NFR-2 (< 50 ms frame budget) quantitatively.
- **Fault Injection Suite:** Simulate slow trickle servers, mid-JSON TCP resets, HTTP 429/500 responses, and hostile `bash` fork-bomb/output-flood commands under CI.
