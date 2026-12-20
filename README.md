# agent

A lightweight, single-binary Linux terminal agent written in Rust that talks to a local OpenAI-compatible vLLM server, renders streaming reasoning and rich Markdown inside a `ratatui` TUI, and executes autonomous `bash` commands inside a zero-dependency native Linux namespace sandbox.

> **Status:** Greenfield design complete — specification, target architecture, and verification plan are settled; implementation has not started yet.

## Planned Highlights

- **Local vLLM Ready:** Connects to any OpenAI-compatible Chat Completions endpoint (e.g., `http://192.168.1.8:8000/v1`) with automatic model discovery via `GET /v1/models`.
- **Rich Streaming Markdown TUI:** Built with `ratatui`, `pulldown-cmark`, and `syntect` for responsive, flicker-free rendering of headings, lists, tables, and syntax-highlighted fenced code blocks as tokens stream in.
- **Collapsible Reasoning Traces:** Streams model thinking (`reasoning_content` / `<think>`) into a distinct dimmed, collapsible block separate from the final Markdown answer.
- **Zero-Dependency Native Linux Sandbox:** Runs each `bash` tool call in a fresh unprivileged Linux namespace container (`pivot_root` + minimal `/dev` via `nix`, no Docker/Podman/bwrap required) with only the project directory writable, system directories and container root read-only, `$HOME` hidden, and network isolated by default.
- **Safe Autonomy & Guardrails:** Auto-runs sandboxed commands with configurable timeouts, output byte/line truncation, max agentic turns, OSC 52 clipboard copy, and instant `Esc`/`Ctrl+C` cancellation.

## Documentation

- [`SPECIFICATION.md`](SPECIFICATION.md) — Product motivation, core design principles, functional & non-functional requirements, and explicit v1 non-goals.
- [`ARCHITECTURE.md`](ARCHITECTURE.md) — Target layered architecture, module boundaries, async event flow, native Linux sandbox mechanics, streaming Markdown pipeline, and configuration/tool schemas.
- [`TESTING.md`](TESTING.md) — Verification strategy, testing pyramid, planned test suites, seven non-negotiable Core Invariants, and manual QA checklist.

## License

MIT License — Copyright (c) 2026 Socca Systems.
