use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_util::sync::CancellationToken;

use crate::llm::{ToolDefinition, ToolFunctionDef};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionArgs {
    pub questions: Vec<QuestionItem>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionItem {
    /// Very short tab label (recommended max 30 chars).
    pub header: String,
    /// Complete question presented to the user.
    pub question: String,
    /// Available structured choices. A free-form "Type your own answer" choice is appended automatically.
    pub options: Vec<QuestionOption>,
    /// When true, allow selecting more than one choice.
    #[serde(default)]
    pub multiple: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionOption {
    /// Concise display label (1–5 words).
    pub label: String,
    /// Explanation of the choice.
    pub description: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionAnswer {
    pub header: String,
    pub question: String,
    pub selected: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QuestionResponse {
    Answered(Vec<QuestionAnswer>),
    Dismissed,
    Cancelled,
}

#[async_trait]
pub trait QuestionPrompter: Send + Sync {
    async fn ask(
        &self,
        call_id: String,
        questions: Vec<QuestionItem>,
        cancel: CancellationToken,
    ) -> QuestionResponse;
}

pub fn question_tool_definition() -> ToolDefinition {
    ToolDefinition {
        kind: "function".to_string(),
        function: ToolFunctionDef {
            name: "question".to_string(),
            description: concat!(
                "Ask the user one or more structured clarifying questions in the TUI when you need ",
                "preferences, requirements, or decisions before proceeding. ",
                "A 'Type your own answer' free-form option is added automatically—do not include one manually. ",
                "Set `multiple: true` to allow selecting more than one choice. ",
                "If recommending a specific option, put it first and append '(Recommended)' to its label."
            )
            .to_string(),
            parameters: json!({
                "type": "object",
                "required": ["questions"],
                "properties": {
                    "questions": {
                        "type": "array",
                        "minItems": 1,
                        "description": "Questions to ask the user.",
                        "items": {
                            "type": "object",
                            "required": ["header", "question", "options"],
                            "properties": {
                                "header": {
                                    "type": "string",
                                    "description": "Very short label (max 30 chars)."
                                },
                                "question": {
                                    "type": "string",
                                    "description": "Complete question text."
                                },
                                "multiple": {
                                    "type": "boolean",
                                    "description": "Allow selecting multiple choices (default: false)."
                                },
                                "options": {
                                    "type": "array",
                                    "minItems": 1,
                                    "description": "Available choices.",
                                    "items": {
                                        "type": "object",
                                        "required": ["label", "description"],
                                        "properties": {
                                            "label": {
                                                "type": "string",
                                                "description": "Concise display text (1-5 words)."
                                            },
                                            "description": {
                                                "type": "string",
                                                "description": "Explanation of this choice."
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }),
        },
    }
}

pub fn validate_question_args(args: &QuestionArgs) -> Result<(), String> {
    if args.questions.is_empty() {
        return Err("`questions` must contain at least one question".to_string());
    }
    for (idx, q) in args.questions.iter().enumerate() {
        if q.question.trim().is_empty() {
            return Err(format!("question[{idx}].question must not be empty"));
        }
        if q.options.is_empty() {
            return Err(format!(
                "question[{idx}].options must contain at least one choice"
            ));
        }
        for (oi, opt) in q.options.iter().enumerate() {
            if opt.label.trim().is_empty() {
                return Err(format!(
                    "question[{idx}].options[{oi}].label must not be empty"
                ));
            }
        }
    }
    Ok(())
}

pub fn format_answers_for_llm(response: &QuestionResponse) -> String {
    match response {
        QuestionResponse::Answered(answers) => {
            let mut out = String::from("User has answered your questions:\n");
            for ans in answers {
                let joined = if ans.selected.is_empty() {
                    "(no selection)".to_string()
                } else {
                    ans.selected.join(", ")
                };
                out.push_str(&format!("- [{}] \"{}\" = \"{}\"\n", ans.header, ans.question, joined));
            }
            out.trim_end().to_string()
        }
        QuestionResponse::Dismissed => {
            "User dismissed the question prompt without answering. Proceed with reasonable defaults or ask concisely in text."
                .to_string()
        }
        QuestionResponse::Cancelled => "Turn cancelled by user.".to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_and_formats_answers_cleanly() {
        let valid = QuestionArgs {
            questions: vec![QuestionItem {
                header: "Auth".into(),
                question: "Which auth mode?".into(),
                options: vec![QuestionOption {
                    label: "JWT (Recommended)".into(),
                    description: "Stateless tokens".into(),
                }],
                multiple: false,
            }],
        };
        assert!(validate_question_args(&valid).is_ok());

        let invalid = QuestionArgs { questions: vec![] };
        assert!(validate_question_args(&invalid).is_err());

        let formatted = format_answers_for_llm(&QuestionResponse::Answered(vec![QuestionAnswer {
            header: "Auth".into(),
            question: "Which auth mode?".into(),
            selected: vec!["JWT (Recommended)".into()],
        }]));
        assert!(formatted.contains("[Auth]"));
        assert!(formatted.contains("JWT (Recommended)"));
    }
}
