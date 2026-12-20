use std::collections::HashMap;

use crate::llm::{ChatMessage, Role, ToolCall};

/// Tool names whose outputs are pure/idempotent snapshots and safe to deduplicate
/// when superseded by a later identical call.
const DEDUP_SAFE_TOOLS: &[&str] = &["read_file", "glob", "grep", "webfetch"];

pub const COMPACTION_SYSTEM_INSTRUCTION: &str = concat!(
    "You are compacting an ongoing coding agent session whose context window is nearly full. ",
    "Do NOT call any tools. Produce a concise, high-signal technical handoff summary covering:\n",
    "1. User goal & constraints\n",
    "2. Work completed so far (exact file paths, symbols, commands run, and outcomes)\n",
    "3. Key discoveries & current workspace state\n",
    "4. Open issues and exact next steps to resume seamlessly\n",
    "Be concrete and preserve exact identifiers, paths, and error messages."
);

/// Deduplicate superseded identical read-only tool outputs in-place to save context tokens.
/// Stateful tools (`bash`, `edit_file`, `write_file`, `question`, `skill`, `explore`) are never
/// deduplicated because their side effects and temporal ordering matter.
pub fn deduplicate_read_only_tool_outputs(messages: &mut [ChatMessage]) -> usize {
    let mut occurrences: Vec<(usize, String, String)> = Vec::new();
    let mut i = 0usize;
    while i < messages.len() {
        if messages[i].role == Role::Assistant
            && let Some(calls) = &messages[i].tool_calls
        {
            for (offset, tc) in calls.iter().enumerate() {
                let tool_idx = i + 1 + offset;
                if tool_idx < messages.len()
                    && messages[tool_idx].role == Role::Tool
                    && messages[tool_idx].tool_call_id.as_deref() == Some(tc.id.as_str())
                {
                    occurrences.push((
                        tool_idx,
                        tc.function.name.clone(),
                        tc.function.arguments.trim().to_string(),
                    ));
                }
            }
            i += 1 + calls.len();
            continue;
        }
        i += 1;
    }

    let mut latest_by_key: HashMap<(&str, &str), usize> = HashMap::new();
    for (idx, name, args) in &occurrences {
        if DEDUP_SAFE_TOOLS.contains(&name.as_str()) {
            latest_by_key.insert((name.as_str(), args.as_str()), *idx);
        }
    }

    let mut replaced = 0usize;
    for (idx, name, args) in &occurrences {
        if let Some(&latest) = latest_by_key.get(&(name.as_str(), args.as_str()))
            && *idx < latest
        {
            let marker = format!("[Output truncated: superseded by later identical call to {name}]");
            if messages[*idx].content.as_deref() != Some(marker.as_str()) {
                messages[*idx].content = Some(marker);
                replaced += 1;
            }
        }
    }
    replaced
}

/// Build a fresh, structurally valid message history after context compaction.
pub fn build_compacted_history(
    system_prompt: &str,
    summary: &str,
    continuation_hint: Option<&str>,
) -> Vec<ChatMessage> {
    let mut note = format!(
        "[Context compacted — prior conversation history was summarized to stay within context limits]\n\n\
         ## Session Summary\n\n{}",
        summary.trim()
    );
    if let Some(hint) = continuation_hint
        && !hint.trim().is_empty()
    {
        note.push_str("\n\n## Active Request\n\n");
        note.push_str(hint.trim());
    }
    note.push_str("\n\nContinue cleanly from this state without repeating already-completed work.");

    vec![ChatMessage::system(system_prompt), ChatMessage::user(note)]
}

/// Detect runaway local-LLM streaming repetition (degeneration loops) in the tail of a stream.
/// Ignores benign horizontal rules/whitespace runs so Markdown tables and dividers never false-trigger.
pub fn detect_streaming_repetition(text: &str) -> bool {
    if text.len() < 320 {
        return false;
    }

    // Inspect at most the trailing 1600 bytes on a valid char boundary.
    let mut start = text.len().saturating_sub(1600);
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    let tail = &text[start..];
    let bytes = tail.as_bytes();
    let n = bytes.len();

    // Check pattern lengths from 16..=200 bytes.
    // Shorter patterns require 6 consecutive repeats; longer phrases require 4.
    for pat_len in 16..=200 {
        let min_repeats = if pat_len <= 40 { 6 } else { 4 };
        let needed = pat_len * min_repeats;
        if n < needed {
            continue;
        }
        let pat = &bytes[n - pat_len..n];
        if is_benign_divider_or_whitespace(pat) {
            continue;
        }
        let mut all_match = true;
        for rep in 2..=min_repeats {
            let seg_start = n - pat_len * rep;
            if &bytes[seg_start..seg_start + pat_len] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return true;
        }
    }

    false
}

fn is_benign_divider_or_whitespace(pat: &[u8]) -> bool {
    let Ok(s) = std::str::from_utf8(pat) else {
        return false;
    };
    let mut distinct_non_ws = 0u8;
    let mut first_non_ws: Option<char> = None;
    for ch in s.chars() {
        if ch.is_whitespace() || matches!(ch, '-' | '=' | '_' | '*' | '|' | '+' | '─' | '┼' | '│') {
            continue;
        }
        if first_non_ws != Some(ch) {
            first_non_ws = Some(ch);
            distinct_non_ws = distinct_non_ws.saturating_add(1);
            if distinct_non_ws >= 2 {
                return false;
            }
        }
    }
    true
}

/// Tracks consecutive identical tool-call batches and triggers after `threshold` repeats.
#[derive(Debug, Clone)]
pub struct ToolLoopDetector {
    threshold: usize,
    last_signature: Option<String>,
    consecutive_count: usize,
}

impl ToolLoopDetector {
    pub fn new(threshold: usize) -> Self {
        Self {
            threshold: threshold.max(2),
            last_signature: None,
            consecutive_count: 0,
        }
    }

    /// Record a batch of tool calls. Returns `true` if the exact same batch has repeated
    /// `threshold` times in a row (and resets the counter so the agent can recover).
    pub fn observe(&mut self, calls: &[ToolCall]) -> bool {
        let sig = canonical_tool_signature(calls);
        if self.last_signature.as_deref() == Some(sig.as_str()) {
            self.consecutive_count += 1;
        } else {
            self.last_signature = Some(sig);
            self.consecutive_count = 1;
        }
        if self.consecutive_count >= self.threshold {
            self.consecutive_count = 0;
            self.last_signature = None;
            return true;
        }
        false
    }

    pub fn reset(&mut self) {
        self.last_signature = None;
        self.consecutive_count = 0;
    }
}

fn canonical_tool_signature(calls: &[ToolCall]) -> String {
    calls
        .iter()
        .map(|c| format!("{}:{}", c.function.name, c.function.arguments.trim()))
        .collect::<Vec<_>>()
        .join("||")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::llm::ToolCallFunction;

    fn make_tc(id: &str, name: &str, args: &str) -> ToolCall {
        ToolCall {
            id: id.into(),
            kind: "function".into(),
            function: ToolCallFunction {
                name: name.into(),
                arguments: args.into(),
            },
        }
    }

    #[test]
    fn deduplicates_identical_readonly_calls_but_keeps_bash() {
        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("check"),
            ChatMessage::assistant(None, Some(vec![make_tc("c1", "read_file", r#"{"path":"a.rs"}"#)])),
            ChatMessage::tool_result("c1", "old file content"),
            ChatMessage::assistant(None, Some(vec![make_tc("c2", "bash", r#"{"command":"ls"}"#)])),
            ChatMessage::tool_result("c2", "first ls"),
            ChatMessage::assistant(None, Some(vec![make_tc("c3", "read_file", r#"{"path":"a.rs"}"#)])),
            ChatMessage::tool_result("c3", "new file content"),
            ChatMessage::assistant(None, Some(vec![make_tc("c4", "bash", r#"{"command":"ls"}"#)])),
            ChatMessage::tool_result("c4", "second ls"),
        ];

        let count = deduplicate_read_only_tool_outputs(&mut msgs);
        assert_eq!(count, 1);
        assert!(
            msgs[3]
                .content
                .as_deref()
                .unwrap()
                .contains("superseded by later identical call to read_file")
        );
        assert_eq!(msgs[5].content.as_deref(), Some("first ls"));
        assert_eq!(msgs[7].content.as_deref(), Some("new file content"));
        assert_eq!(msgs[9].content.as_deref(), Some("second ls"));
    }

    #[test]
    fn detects_streaming_repetition_without_false_positives_on_tables() {
        let table_rule = format!("| A | B |\n{}\n", "─".repeat(400));
        assert!(!detect_streaming_repetition(&table_rule));

        let loop_text = "Let me re-read the file again to be sure. ".repeat(8);
        assert!(detect_streaming_repetition(&loop_text));
    }

    #[test]
    fn tool_loop_detector_trips_on_three_identical_calls() {
        let mut det = ToolLoopDetector::new(3);
        let calls = vec![make_tc("c1", "grep", r#"{"pattern":"foo"}"#)];
        assert!(!det.observe(&calls));
        assert!(!det.observe(&calls));
        assert!(det.observe(&calls));
        // Resets after tripping
        assert!(!det.observe(&calls));
    }
}
