use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::llm::{ToolDefinition, ToolFunctionDef};

/// Default consecutive plain-text stop nudges before failing a non-interactive turn.
pub const DEFAULT_IDLE_NUDGE_LIMIT: usize = 5;

/// Semantic outcome reported by the model via `status_update` in non-interactive mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StatusKind {
    Completed,
    Blocked,
    Failed,
}

impl StatusKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Blocked => "blocked",
            Self::Failed => "failed",
        }
    }

    /// Whether this status corresponds to a successful one-shot exit code (`0`).
    pub fn is_success(self) -> bool {
        matches!(self, Self::Completed)
    }
}

/// JSON arguments parsed from the `status_update` tool call.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StatusUpdateArgs {
    pub status: StatusKind,
    pub message: String,
}

/// Validated turn-ending status update emitted by the agent in non-interactive mode.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StatusUpdate {
    /// Stable identifier for broker deduplication/ACK (originating tool `call_id`).
    pub id: String,
    pub status: StatusKind,
    pub message: String,
}

pub fn status_update_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_string(),
        function: ToolFunctionDef {
            name: "status_update".to_string(),
            description: concat!(
                "Report your final turn status and concise Markdown summary to the caller or broker, ",
                "ending the current turn. Always call this tool when you have finished the task ",
                "(`completed`), hit an unrecoverable error (`failed`), or cannot proceed without ",
                "handing control back (`blocked`). ",
                "If the `question` tool is available and you only need user input to continue working ",
                "within this turn, call `question` instead of `status_update(blocked)`."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "required": ["status", "message"],
                "properties": {
                    "status": {
                        "type": "string",
                        "enum": ["completed", "blocked", "failed"],
                        "description": "Outcome of the current turn: 'completed' (task finished), 'blocked' (cannot proceed; handing control back), or 'failed' (unrecoverable error)."
                    },
                    "message": {
                        "type": "string",
                        "description": "Concise, self-contained Markdown summary of what was accomplished, what is blocking progress, or why the task failed."
                    }
                },
                "additionalProperties": false
            }),
        },
    }
}

pub fn validate_status_update_args(args: &StatusUpdateArgs) -> Result<(), String> {
    if args.message.trim().is_empty() {
        return Err("`message` must not be empty".to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_roundtrips_status_update_args() {
        let parsed: StatusUpdateArgs = serde_json::from_str(
            r#"{"status":"completed","message":"Fixed all failing unit tests."}"#,
        )
        .unwrap();
        assert_eq!(parsed.status, StatusKind::Completed);
        assert!(parsed.status.is_success());
        assert!(validate_status_update_args(&parsed).is_ok());

        let blocked: StatusUpdateArgs =
            serde_json::from_str(r#"{"status":"blocked","message":"Missing API token."}"#).unwrap();
        assert_eq!(blocked.status, StatusKind::Blocked);
        assert!(!blocked.status.is_success());
        assert!(validate_status_update_args(&blocked).is_ok());

        let empty = StatusUpdateArgs {
            status: StatusKind::Failed,
            message: "   \n\t ".into(),
        };
        assert!(validate_status_update_args(&empty).is_err());

        // Unknown fields are rejected so malformed tool calls get an explicit error.
        let extra = serde_json::from_str::<StatusUpdateArgs>(
            r#"{"status":"completed","message":"ok","extra":true}"#,
        );
        assert!(extra.is_err());
    }
}
