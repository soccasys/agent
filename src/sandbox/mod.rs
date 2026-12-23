pub mod worker;

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tempfile::TempDir;
use thiserror::Error;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWriteExt};
use tokio::process::Command;
use tokio_util::sync::CancellationToken;

use crate::config::{MIN_OUTPUT_BYTES, SandboxSettings};
use crate::llm::{ToolDefinition, ToolFunctionDef};
use crate::sandbox::worker::{SandboxSpec, WORKER_ARG};

#[derive(Debug, Error)]
pub enum SandboxError {
    #[error("failed to locate current executable for sandbox worker: {0}")]
    CurrentExe(#[source] std::io::Error),
    #[error("failed to create temporary mount directory: {0}")]
    TempDir(#[source] std::io::Error),
    #[error("failed to spawn sandbox worker: {0}")]
    Spawn(#[source] std::io::Error),
    #[error("failed to communicate with sandbox worker: {0}")]
    Io(#[source] std::io::Error),
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BashToolArgs {
    pub command: String,
    pub timeout: Option<u64>,
    pub max_lines: Option<usize>,
    pub output_limit: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ToolRunStatus {
    Success,
    ExitCode(i32),
    TimedOut,
    OutputLimitExceeded,
    Cancelled,
}

#[derive(Debug, Clone)]
pub struct ToolExecutionOutput {
    pub command: String,
    pub status: ToolRunStatus,
    pub exit_code: Option<i32>,
    pub duration: Duration,
    /// Formatted text sent back to the LLM as the tool message content.
    pub llm_output: String,
    /// Captured (possibly truncated) raw output for TUI display.
    pub display_output: String,
    pub truncated: bool,
}

#[async_trait]
pub trait ToolExecutor: Send + Sync {
    async fn execute_bash(
        &self,
        args: BashToolArgs,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput, SandboxError>;
}

pub fn bash_tool_definition(allow_network: bool) -> ToolDefinition {
    bash_tool_definition_with_mode(allow_network, false)
}

pub fn bash_tool_definition_with_mode(allow_network: bool, read_only_work: bool) -> ToolDefinition {
    let net = if allow_network {
        "Outbound network access is enabled."
    } else {
        "Outbound network access is disabled (offline), with a fresh isolated network namespace per call (loopback 127.0.0.1/::1 UP by default and CAP_NET_ADMIN for ephemeral virtual interfaces such as dummy/veth via `ip`; network state resets on every call)."
    };
    let work_mode = if read_only_work {
        "with the project directory mounted READ-ONLY at /work (all write attempts to /work fail with Permission Denied/EROFS)"
    } else {
        "with the project directory mounted read-write at /work and everything else read-only (ephemeral writable /tmp)"
    };
    ToolDefinition {
        kind: "function".to_string(),
        function: ToolFunctionDef {
            name: "bash".to_string(),
            description: format!(
                "Execute a non-interactive /bin/bash command inside a fresh isolated Linux container {work_mode}. {net}"
            ),
            parameters: json!({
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
            }),
        },
    }
}

pub struct SandboxHost {
    workspace: PathBuf,
    settings: SandboxSettings,
    worker_exe: PathBuf,
    read_only_work: bool,
}

impl SandboxHost {
    pub fn new(workspace: PathBuf, settings: SandboxSettings) -> Result<Self, SandboxError> {
        let worker_exe = std::env::current_exe().map_err(SandboxError::CurrentExe)?;
        Ok(Self {
            workspace,
            settings,
            worker_exe,
            read_only_work: false,
        })
    }

    /// Create a read-only clone of this sandbox where `/work` is mounted strictly read-only.
    pub fn into_readonly(&self) -> Self {
        Self {
            workspace: self.workspace.clone(),
            settings: self.settings.clone(),
            worker_exe: self.worker_exe.clone(),
            read_only_work: true,
        }
    }

    /// Construct a `SandboxHost` pointing at an explicit binary path (used by integration tests
    /// to invoke the compiled `agent` binary via `CARGO_BIN_EXE_agent`).
    pub fn with_worker_exe(
        workspace: PathBuf,
        settings: SandboxSettings,
        worker_exe: PathBuf,
    ) -> Self {
        Self {
            workspace,
            settings,
            worker_exe,
            read_only_work: false,
        }
    }
}

#[async_trait]
impl ToolExecutor for SandboxHost {
    async fn execute_bash(
        &self,
        args: BashToolArgs,
        cancel: CancellationToken,
    ) -> Result<ToolExecutionOutput, SandboxError> {
        let started = Instant::now();
        let timeout = match args.timeout {
            Some(secs) => Duration::from_secs(secs.max(1)).min(self.settings.max_timeout),
            None => self.settings.default_timeout,
        };
        let max_lines = args
            .max_lines
            .filter(|&v| v > 0)
            .unwrap_or(self.settings.default_max_lines);
        let output_limit = args
            .output_limit
            .map(|v| v.clamp(MIN_OUTPUT_BYTES, self.settings.max_output_bytes))
            .unwrap_or(self.settings.default_output_bytes);

        // Host-owned temporary directory serving as the private mountpoint for `new_root`.
        // Automatically removed on drop once the worker exits.
        let root_dir = TempDir::with_prefix("agent-sandbox-").map_err(SandboxError::TempDir)?;
        let spec = SandboxSpec {
            workspace: self.workspace.clone(),
            new_root: root_dir.path().to_path_buf(),
            command: args.command.clone(),
            allow_network: self.settings.allow_network,
            read_only_work: self.read_only_work,
            ro_binds: self.settings.ro_binds.clone(),
            ro_bind_targets: self.settings.ro_bind_targets.clone(),
            extra_paths: self.settings.extra_paths.clone(),
            extra_envs: self.settings.extra_envs.clone(),
            git_name: self.settings.git_name.clone(),
            git_email: self.settings.git_email.clone(),
        };
        let spec_json = serde_json::to_vec(&spec).expect("SandboxSpec serializes cleanly");

        let mut child = Command::new(&self.worker_exe)
            .arg(WORKER_ARG)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(SandboxError::Spawn)?;

        // Write spec JSON to worker stdin and close immediately.
        if let Some(mut stdin) = child.stdin.take() {
            let _ = stdin.write_all(&spec_json).await;
            let _ = stdin.shutdown().await;
        }

        let stdout = child.stdout.take().expect("stdout piped");
        let stderr = child.stderr.take().expect("stderr piped");

        let cap_cancel = CancellationToken::new();
        let out_task = tokio::spawn(read_merged_bounded(
            stdout,
            stderr,
            output_limit,
            cap_cancel.clone(),
        ));

        let deadline = tokio::time::sleep(timeout);
        tokio::pin!(deadline);

        let outcome = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                RunOutcome::Cancelled
            }
            _ = cap_cancel.cancelled() => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                RunOutcome::OutputLimitExceeded
            }
            _ = &mut deadline => {
                let _ = child.kill().await;
                let _ = child.wait().await;
                RunOutcome::TimedOut
            }
            wait_res = child.wait() => {
                match wait_res {
                    Ok(status) => RunOutcome::Exited(status.code().unwrap_or(-1)),
                    Err(e) => return Err(SandboxError::Io(e)),
                }
            }
        };

        let captured = out_task.await.unwrap_or_else(|_| BoundedCapture {
            bytes: Vec::new(),
            exceeded: false,
        });
        drop(root_dir);

        let duration = started.elapsed();
        let raw_text = String::from_utf8_lossy(&captured.bytes).into_owned();

        let (status, exit_code, display_output, truncated, status_label) = match outcome {
            RunOutcome::Cancelled => (
                ToolRunStatus::Cancelled,
                None,
                format_line_truncation(&raw_text, max_lines).0,
                true,
                "CANCELLED BY USER".to_string(),
            ),
            RunOutcome::TimedOut => {
                let (mut body, _) = format_line_truncation(&raw_text, max_lines);
                body.push_str(&format!(
                    "\n\n--- ERROR: EXECUTION TIMEOUT ({}s) ---\n\
                     The command exceeded the timeout and its process tree was terminated.",
                    timeout.as_secs()
                ));
                (
                    ToolRunStatus::TimedOut,
                    None,
                    body,
                    true,
                    format!("FAILURE (TIMEOUT {}s)", timeout.as_secs()),
                )
            }
            RunOutcome::OutputLimitExceeded => {
                let body = format_output_limit_truncation(&raw_text, output_limit);
                (
                    ToolRunStatus::OutputLimitExceeded,
                    None,
                    body,
                    true,
                    format!("FAILURE (OUTPUT LIMIT EXCEEDED: {output_limit} bytes)"),
                )
            }
            RunOutcome::Exited(code) if captured.exceeded => {
                let body = format_output_limit_truncation(&raw_text, output_limit);
                (
                    ToolRunStatus::OutputLimitExceeded,
                    Some(code),
                    body,
                    true,
                    format!("FAILURE (OUTPUT LIMIT EXCEEDED: {output_limit} bytes)"),
                )
            }
            RunOutcome::Exited(0) => {
                let (body, truncated) = format_line_truncation(&raw_text, max_lines);
                (
                    ToolRunStatus::Success,
                    Some(0),
                    body,
                    truncated,
                    "SUCCESS (exit code 0)".to_string(),
                )
            }
            RunOutcome::Exited(code) => {
                let (body, truncated) = format_line_truncation(&raw_text, max_lines);
                (
                    ToolRunStatus::ExitCode(code),
                    Some(code),
                    body,
                    truncated,
                    format!("FAILURE (exit code {code})"),
                )
            }
        };

        let llm_output = format!(
            "Command: {}\nStatus: {}\nOutput:\n{}",
            args.command, status_label, display_output
        );

        Ok(ToolExecutionOutput {
            command: args.command,
            status,
            exit_code,
            duration,
            llm_output,
            display_output,
            truncated,
        })
    }
}

/// Best-effort lookup of the host user's effective `user.name` and `user.email`
/// for `workspace` (honoring host `~/.gitconfig`, XDG git config, `includeIf` rules,
/// and repo-local config without exposing host git config files or credentials to the sandbox).
pub fn detect_host_git_identity(workspace: &Path) -> (Option<String>, Option<String>) {
    let read_key = |key: &str| -> Option<String> {
        let output = std::process::Command::new("git")
            .arg("-C")
            .arg(workspace)
            .args(["config", "--get", key])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        let val = String::from_utf8(output.stdout).ok()?;
        let trimmed = val.trim();
        if trimmed.is_empty()
            || trimmed.contains('\0')
            || trimmed.contains('\n')
            || trimmed.contains('\r')
        {
            None
        } else {
            Some(trimmed.to_string())
        }
    };
    (read_key("user.name"), read_key("user.email"))
}

enum RunOutcome {
    Exited(i32),
    TimedOut,
    OutputLimitExceeded,
    Cancelled,
}

struct BoundedCapture {
    bytes: Vec<u8>,
    exceeded: bool,
}

async fn read_merged_bounded<R1, R2>(
    mut stdout: R1,
    mut stderr: R2,
    limit: usize,
    on_exceeded: CancellationToken,
) -> BoundedCapture
where
    R1: AsyncRead + Unpin,
    R2: AsyncRead + Unpin,
{
    let mut out = Vec::with_capacity(limit.min(16 * 1024));
    let mut buf1 = [0u8; 8192];
    let mut buf2 = [0u8; 8192];
    let mut done1 = false;
    let mut done2 = false;
    let mut exceeded = false;

    while !(done1 && done2) {
        let chunk: Option<&[u8]> = tokio::select! {
            res = stdout.read(&mut buf1), if !done1 => match res {
                Ok(0) | Err(_) => { done1 = true; None }
                Ok(n) => Some(&buf1[..n]),
            },
            res = stderr.read(&mut buf2), if !done2 => match res {
                Ok(0) | Err(_) => { done2 = true; None }
                Ok(n) => Some(&buf2[..n]),
            },
        };

        if let Some(bytes) = chunk {
            let remaining = limit.saturating_sub(out.len());
            if bytes.len() > remaining {
                out.extend_from_slice(&bytes[..remaining]);
                exceeded = true;
                on_exceeded.cancel();
                break;
            }
            out.extend_from_slice(bytes);
        }
    }

    BoundedCapture {
        bytes: out,
        exceeded,
    }
}

pub fn format_output_limit_truncation(text: &str, limit_bytes: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let keep = lines.len().min(50);
    let mut out = lines[..keep].join("\n");
    out.push_str(&format!(
        "\n\n--- ERROR: OUTPUT LIMIT EXCEEDED ({limit_bytes} bytes) ---\n\
         Output was truncated to the first {keep} lines to protect the context window. \
         Filter output with head, tail, or grep."
    ));
    out
}

pub fn format_line_truncation(text: &str, max_lines: usize) -> (String, bool) {
    let lines: Vec<&str> = text.split('\n').collect();
    if lines.len() <= max_lines {
        return (text.to_string(), false);
    }
    let tail_keep = 50.min(max_lines);
    let head_keep = max_lines.saturating_sub(tail_keep);
    let dropped = lines.len() - head_keep - tail_keep;

    let head = lines[..head_keep].join("\n");
    let tail = lines[lines.len() - tail_keep..].join("\n");
    let out = if head_keep > 0 {
        format!("{head}\n\n... [ TRUNCATED {dropped} LINES ] ...\n\n{tail}")
    } else {
        format!("... [ TRUNCATED {dropped} LINES ] ...\n\n{tail}")
    };
    (out, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn middle_truncation_preserves_head_and_tail() {
        let input = (1..=200)
            .map(|i| format!("line-{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let (out, truncated) = format_line_truncation(&input, 100);
        assert!(truncated);
        assert!(out.starts_with("line-1\n"));
        assert!(out.contains("line-50"));
        assert!(!out.contains("\nline-51\n"));
        assert!(out.contains("[ TRUNCATED 100 LINES ]"));
        assert!(out.ends_with("line-200"));
    }

    #[test]
    fn output_limit_truncation_keeps_first_50_lines() {
        let input = (1..=120)
            .map(|i| format!("row-{i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let out = format_output_limit_truncation(&input, 4096);
        assert!(out.contains("row-1"));
        assert!(out.contains("row-50"));
        assert!(!out.contains("row-51\n"));
        assert!(out.contains("OUTPUT LIMIT EXCEEDED (4096 bytes)"));
    }
}
