use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio_util::sync::CancellationToken;

pub use agent_broker::protocol::{QuestionAnswer, QuestionItem, QuestionOption};

use crate::llm::{ToolDefinition, ToolFunctionDef};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuestionArgs {
    pub questions: Vec<QuestionItem>,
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
                "Ask the user one or more clarifying questions—either multiple-choice (with `options`) ",
                "or open-ended free text (omit `options` or pass `[]`). ",
                "Whenever you need user input before continuing (including preferences, requirements, ",
                "design trade-offs, or interview sessions such as `/grill-me`), always use this tool ",
                "rather than ending your turn with plain-text questions so the host UI and broker know ",
                "you are blocked waiting for a reply. ",
                "Make each question self-contained: put all relevant background, findings, analysis, ",
                "tables, code snippets, or trade-offs as rich Markdown in `context` instead of repeating ",
                "them in separate prose before the tool call (`context` is rendered as scrollable ",
                "Markdown and may be as detailed or multi-paragraph as needed, while `header` and ",
                "`question` stay concise). ",
                "Write for a reader who has not seen your internal reasoning or tool calls: use plain, ",
                "direct English without sacrificing technical accuracy—explain what referenced files, ",
                "symbols, or mechanisms do in context, and avoid internal shorthand. ",
                "When `options` is provided, a 'Type your own answer' free-form choice is added ",
                "automatically—do not include one manually. Set `multiple: true` to allow selecting ",
                "more than one choice, and put a recommended option first with '(Recommended)'."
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
                            "required": ["header", "question"],
                            "properties": {
                                "header": {
                                    "type": "string",
                                    "description": "Very short label (max 30 chars)."
                                },
                                "context": {
                                    "type": "string",
                                    "description": "Optional self-contained rich Markdown context shown directly above the question (rendered with headings, lists, tables, and fenced code blocks in a scrollable panel—may be as detailed or multi-paragraph as needed). Put all framing, findings, comparisons, and snippets here rather than in prose before the tool call, written in plain English that explains any non-obvious technical terms or code references in context."
                                },
                                "question": {
                                    "type": "string",
                                    "description": "The clear, concrete question being asked, phrased in plain English without internal shorthand so the decision needed is immediately obvious."
                                },
                                "multiple": {
                                    "type": "boolean",
                                    "description": "Allow selecting multiple choices when `options` is non-empty (default: false)."
                                },
                                "placeholder": {
                                    "type": "string",
                                    "description": "Optional hint text shown in the free-text input box for open-ended questions."
                                },
                                "options": {
                                    "type": "array",
                                    "description": "Optional structured choices. Omit or pass [] for an open-ended free-text question.",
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
                                                "description": "Plain-English explanation of this choice, focusing on its practical effect and trade-offs (not just an internal implementation label)."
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
                context: Some("Found `jwt.rs` and `session.rs`.".into()),
                question: "Which auth mode?".into(),
                options: vec![QuestionOption {
                    label: "JWT (Recommended)".into(),
                    description: "Stateless tokens".into(),
                }],
                placeholder: None,
                multiple: false,
            }],
        };
        assert!(validate_question_args(&valid).is_ok());

        // Open-ended question with omitted `options` deserializes and validates cleanly.
        let open_ended: QuestionArgs = serde_json::from_str(
            r#"{"questions":[{"header":"SLA","context":"Current p99 is **120ms**.","question":"What is your target latency?","placeholder":"e.g. <50ms p99"}]}"#,
        )
        .unwrap();
        assert!(validate_question_args(&open_ended).is_ok());
        assert!(open_ended.questions[0].options.is_empty());
        assert_eq!(
            open_ended.questions[0].context.as_deref(),
            Some("Current p99 is **120ms**.")
        );
        assert_eq!(
            open_ended.questions[0].placeholder.as_deref(),
            Some("e.g. <50ms p99")
        );

        let invalid = QuestionArgs { questions: vec![] };
        assert!(validate_question_args(&invalid).is_err());

        let formatted = format_answers_for_llm(&QuestionResponse::Answered(vec![QuestionAnswer {
            header: "Auth".into(),
            context: Some("Should not be echoed back to LLM".into()),
            question: "Which auth mode?".into(),
            selected: vec!["JWT (Recommended)".into()],
        }]));
        assert!(formatted.contains("[Auth]"));
        assert!(formatted.contains("JWT (Recommended)"));
        assert!(!formatted.contains("Should not be echoed"));

        // Legacy QuestionAnswer JSON without `context` still deserializes cleanly.
        let legacy: QuestionAnswer = serde_json::from_str(
            r#"{"header":"Auth","question":"Which auth mode?","selected":["JWT"]}"#,
        )
        .unwrap();
        assert_eq!(legacy.context, None);
    }
}
