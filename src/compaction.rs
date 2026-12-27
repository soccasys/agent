use std::collections::{HashMap, HashSet};

use crate::llm::{ChatMessage, ContentPart, MessageContent, Role, ToolCall};
use crate::skills::is_valid_skill_id;

/// Tool names whose outputs are pure/idempotent snapshots and safe to deduplicate
/// when superseded by a later identical call.
const DEDUP_SAFE_TOOLS: &[&str] = &["read_file", "read_image", "glob", "grep", "webfetch"];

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
            if messages[*idx].content_text() != Some(marker.as_str()) {
                messages[*idx].content = Some(MessageContent::Text(marker));
                replaced += 1;
            }
        }
    }
    replaced
}

/// Prune superseded duplicate image attachments and enforce a rolling `max_images` cap
/// across conversation history (keeping the newest `max_images` `ImageUrl` parts intact).
/// Any multipart message with zero remaining images is collapsed back to plain `MessageContent::Text`.
pub fn prune_images_in_history(messages: &mut [ChatMessage], max_images: usize) -> usize {
    // 1. Collect all (msg_idx, part_idx, optional_source_key) in chronological order.
    let mut locations: Vec<(usize, usize, Option<String>)> = Vec::new();
    for (msg_idx, msg) in messages.iter().enumerate() {
        if let Some(MessageContent::Parts(parts)) = &msg.content {
            for (part_idx, part) in parts.iter().enumerate() {
                if matches!(part, ContentPart::ImageUrl { .. }) {
                    let source_key = part_idx
                        .checked_sub(1)
                        .and_then(|prev| parts.get(prev))
                        .and_then(|p| match p {
                            ContentPart::Text { text } => extract_attachment_source(text),
                            ContentPart::ImageUrl { .. } => None,
                        });
                    locations.push((msg_idx, part_idx, source_key));
                }
            }
        }
    }

    if locations.is_empty() {
        return 0;
    }

    // 2. Walk newest -> oldest: drop duplicate sources first, then enforce rolling cap.
    let mut seen_sources: HashSet<String> = HashSet::new();
    let mut kept = 0usize;
    let mut to_replace: Vec<(usize, usize, &'static str)> = Vec::new();

    for &(msg_idx, part_idx, ref source_key) in locations.iter().rev() {
        if let Some(src) = source_key
            && !seen_sources.insert(src.clone())
        {
            to_replace.push((
                msg_idx,
                part_idx,
                "[Image data omitted: superseded by later read]",
            ));
            continue;
        }
        if kept < max_images {
            kept += 1;
        } else {
            to_replace.push((
                msg_idx,
                part_idx,
                "[Image data omitted from earlier turn to stay within context image limit]",
            ));
        }
    }

    let replaced = to_replace.len();
    for (msg_idx, part_idx, placeholder) in to_replace {
        if let Some(MessageContent::Parts(parts)) = &mut messages[msg_idx].content
            && let Some(slot) = parts.get_mut(part_idx)
        {
            *slot = ContentPart::Text {
                text: placeholder.to_string(),
            };
        }
    }

    // 3. Collapse any multipart messages that no longer carry images into plain text.
    for msg in messages.iter_mut() {
        collapse_text_only_parts(msg);
    }

    replaced
}

/// Strip all `ImageUrl` parts in `messages`, replacing each with `placeholder` text and
/// collapsing text-only multipart messages back into plain strings. Returns stripped count.
pub fn strip_images_with_placeholder(messages: &mut [ChatMessage], placeholder: &str) -> usize {
    let mut stripped = 0usize;
    for msg in messages.iter_mut() {
        if let Some(MessageContent::Parts(parts)) = &mut msg.content {
            for part in parts.iter_mut() {
                if matches!(part, ContentPart::ImageUrl { .. }) {
                    *part = ContentPart::Text {
                        text: placeholder.to_string(),
                    };
                    stripped += 1;
                }
            }
        }
        collapse_text_only_parts(msg);
    }
    stripped
}

/// Strip all `ImageUrl` parts before running tool-free context compaction so summarization
/// never wastes vision tokens or violates server `--limit-mm-per-prompt` ceilings.
pub fn strip_images_for_compaction(messages: &mut [ChatMessage]) -> usize {
    strip_images_with_placeholder(messages, "[Image data omitted during compaction]")
}

fn extract_attachment_source(caption: &str) -> Option<String> {
    let rest = caption.strip_prefix("[Tool image attachment: ")?;
    let end = rest.rfind(" (").or_else(|| rest.rfind(']'))?;
    let source = rest[..end].trim();
    if source.is_empty() {
        None
    } else {
        Some(source.to_string())
    }
}

fn collapse_text_only_parts(msg: &mut ChatMessage) {
    let should_collapse = matches!(
        &msg.content,
        Some(MessageContent::Parts(parts))
            if !parts.iter().any(|p| matches!(p, ContentPart::ImageUrl { .. }))
    );
    if should_collapse
        && let Some(MessageContent::Parts(parts)) = msg.content.take()
    {
        let joined = parts
            .into_iter()
            .filter_map(|p| match p {
                ContentPart::Text { text } => Some(text),
                ContentPart::ImageUrl { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n");
        msg.content = Some(MessageContent::Text(joined));
    }
}

/// Append the compaction instruction to `messages` without creating two consecutive `Role::User`
/// messages (which can confuse strict alternation chat templates when compaction runs at step 0
/// of a new user turn or after an image-attachment user message).
pub fn append_compaction_instruction(messages: &mut Vec<ChatMessage>, instruction: &str) {
    if let Some(last) = messages.last_mut()
        && last.role == Role::User
    {
        match &mut last.content {
            Some(MessageContent::Text(existing)) => {
                if existing.trim().is_empty() {
                    *existing = instruction.to_string();
                } else {
                    existing.push_str("\n\n---\n\n");
                    existing.push_str(instruction);
                }
                return;
            }
            None => {
                last.content = Some(MessageContent::Text(instruction.to_string()));
                return;
            }
            Some(MessageContent::Parts(parts)) => {
                parts.push(ContentPart::Text {
                    text: format!("\n\n---\n\n{instruction}"),
                });
                return;
            }
        }
    }
    messages.push(ChatMessage::user(instruction));
}

/// Format an actionable diagnostic when a compaction stream ends with empty visible content.
pub fn diagnose_empty_compaction_summary(
    finish_reason: Option<&str>,
    reasoning_chars: usize,
    tool_call_count: usize,
    completion_tokens: Option<u64>,
) -> String {
    let cause = if tool_call_count > 0 {
        let plural = if tool_call_count == 1 { "" } else { "s" };
        Some(format!(
            "attempted {tool_call_count} tool call{plural} despite tool-free request"
        ))
    } else if finish_reason == Some("length") && reasoning_chars > 0 {
        Some("hit max_tokens limit during reasoning before emitting summary".to_string())
    } else if finish_reason == Some("length") {
        Some("hit max_tokens limit before emitting summary".to_string())
    } else if reasoning_chars > 0 {
        Some("emitted reasoning only without a visible summary".to_string())
    } else {
        None
    };

    let mut meta = Vec::new();
    if let Some(reason) = finish_reason.filter(|r| !r.is_empty()) {
        meta.push(format!("finish_reason={reason}"));
    }
    if reasoning_chars > 0 {
        meta.push(format!("reasoning_chars={reasoning_chars}"));
    }
    if let Some(tok) = completion_tokens.filter(|&n| n > 0) {
        meta.push(format!("completion_tokens={tok}"));
    }

    match (cause, meta.is_empty()) {
        (Some(c), false) => format!(
            "model returned an empty compaction summary ({c}; {})",
            meta.join(", ")
        ),
        (Some(c), true) => format!("model returned an empty compaction summary ({c})"),
        (None, false) => format!(
            "model returned an empty compaction summary ({})",
            meta.join(", ")
        ),
        (None, true) => "model returned an empty compaction summary".to_string(),
    }
}

/// Lightweight metadata for a skill that was loaded prior to context compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadedSkillRef {
    pub id: String,
    pub name: String,
}

/// Extract unique skill IDs (in first-loaded chronological order) that were loaded in `messages`
/// via either:
/// 1. Successful `skill({ "id": "..." })` tool calls whose paired `Role::Tool` result contains
///    a `<skill_content` payload (ignoring failed, unknown, or cancelled calls), or
/// 2. Direct `/<skill-id>` injections in `Role::User` messages containing a
///    `<skill_content ...>...\nBase directory: /skills/<id>\n...</skill_content>` block.
pub fn extract_loaded_skill_ids(messages: &[ChatMessage]) -> Vec<String> {
    let mut tool_results_by_id: HashMap<&str, &str> = HashMap::new();
    for msg in messages {
        if msg.role == Role::Tool
            && let Some(call_id) = msg.tool_call_id.as_deref()
            && let Some(text) = msg.content_text()
        {
            tool_results_by_id.insert(call_id, text);
        }
    }

    let mut seen: HashSet<String> = HashSet::new();
    let mut ordered: Vec<String> = Vec::new();
    let mut record = |id: String| {
        if is_valid_skill_id(&id) && seen.insert(id.clone()) {
            ordered.push(id);
        }
    };

    for msg in messages {
        match msg.role {
            Role::User => {
                if let Some(content) = &msg.content {
                    match content {
                        MessageContent::Text(text) => {
                            for id in extract_skill_ids_from_content_blocks(text) {
                                record(id);
                            }
                        }
                        MessageContent::Parts(parts) => {
                            for part in parts {
                                if let ContentPart::Text { text } = part {
                                    for id in extract_skill_ids_from_content_blocks(text) {
                                        record(id);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            Role::Assistant => {
                if let Some(calls) = &msg.tool_calls {
                    for tc in calls {
                        if tc.function.name != "skill" {
                            continue;
                        }
                        let Some(result_text) = tool_results_by_id.get(tc.id.as_str()).copied()
                        else {
                            continue;
                        };
                        if !result_text.contains("<skill_content ") {
                            continue;
                        }
                        let from_block = extract_skill_ids_from_content_blocks(result_text);
                        if !from_block.is_empty() {
                            for id in from_block {
                                record(id);
                            }
                        } else if let Ok(args) =
                            serde_json::from_str::<serde_json::Value>(&tc.function.arguments)
                            && let Some(id) = args.get("id").and_then(|v| v.as_str())
                        {
                            record(id.to_string());
                        }
                    }
                }
            }
            Role::System | Role::Tool => {}
        }
    }

    ordered
}

fn extract_skill_ids_from_content_blocks(text: &str) -> Vec<String> {
    let mut ids = Vec::new();
    let mut rest = text;
    while let Some(start) = rest.find("<skill_content ") {
        let after_open = &rest[start..];
        let Some(end_rel) = after_open.find("</skill_content>") else {
            break;
        };
        let block = &after_open[..end_rel];
        // Scan from the end because `format_skill_content` places `Base directory: /skills/<id>`
        // after the skill markdown body, avoiding false matches on examples inside the body.
        if let Some(id) = block.lines().rev().find_map(|line| {
            let candidate = line.trim().strip_prefix("Base directory: /skills/")?;
            let candidate = candidate.trim();
            is_valid_skill_id(candidate).then(|| candidate.to_string())
        }) {
            ids.push(id);
        }
        rest = &after_open[end_rel + "</skill_content>".len()..];
    }
    ids
}

/// Remove `<skill_content ...>...</skill_content>` blocks from `text` and trim outer whitespace
/// so `/continue` compaction hints keep only the user's request text instead of re-embedding
/// dropped skill instructions.
pub fn strip_skill_content_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("<skill_content ") {
        out.push_str(&rest[..start]);
        let after_open = &rest[start..];
        let Some(end_rel) = after_open.find("</skill_content>") else {
            out.push_str(after_open);
            return out.trim().to_string();
        };
        rest = &after_open[end_rel + "</skill_content>".len()..];
    }
    out.push_str(rest);
    out.trim().to_string()
}

/// Build a fresh, structurally valid message history after context compaction.
pub fn build_compacted_history(
    system_prompt: &str,
    summary: &str,
    continuation_hint: Option<&str>,
    loaded_skills: &[LoadedSkillRef],
) -> Vec<ChatMessage> {
    let mut note = format!(
        "[Context compacted — prior conversation history was summarized to stay within context limits]\n\n\
         ## Session Summary\n\n{}",
        summary.trim()
    );
    if !loaded_skills.is_empty() {
        note.push_str(
            "\n\n## Previously Loaded Skills\n\n\
             The following skills were loaded before compaction, and their full instructions were omitted from this summary:\n",
        );
        for skill in loaded_skills {
            if skill.name.is_empty() || skill.name == skill.id {
                note.push_str(&format!("- `{}`\n", skill.id));
            } else {
                note.push_str(&format!("- `{}` ({})\n", skill.id, skill.name));
            }
        }
        note.push_str(
            "\nIf any of these skills are still relevant to the current task, call the `skill` tool with their `id` to reload their full instructions.",
        );
    }
    if let Some(hint) = continuation_hint
        && !hint.trim().is_empty()
    {
        note.push_str("\n\n## Active Request\n\n");
        note.push_str(hint.trim());
    }
    note.push_str("\n\nContinue cleanly from this state without repeating already-completed work.");

    vec![ChatMessage::system(system_prompt), ChatMessage::user(note)]
}

/// Extract the user-visible compacted handoff message from a compacted history slice
/// (excluding the leading `Role::System` prompt).
pub fn extract_compacted_message(messages: &[ChatMessage]) -> String {
    let mut parts = Vec::new();
    for msg in messages {
        if msg.role == Role::System {
            continue;
        }
        match msg.content.as_ref() {
            Some(MessageContent::Text(s)) if !s.trim().is_empty() => {
                parts.push(s.trim().to_string());
            }
            Some(MessageContent::Parts(ps)) => {
                let joined: Vec<&str> = ps
                    .iter()
                    .filter_map(|p| match p {
                        ContentPart::Text { text } if !text.trim().is_empty() => Some(text.trim()),
                        _ => None,
                    })
                    .collect();
                if !joined.is_empty() {
                    parts.push(joined.join("\n"));
                }
            }
            _ => {}
        }
    }
    parts.join("\n\n")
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
                .content_text()
                .unwrap()
                .contains("superseded by later identical call to read_file")
        );
        assert_eq!(msgs[5].content_text(), Some("first ls"));
        assert_eq!(msgs[7].content_text(), Some("new file content"));
        assert_eq!(msgs[9].content_text(), Some("second ls"));
    }

    #[test]
    fn prunes_duplicate_and_older_images_and_strips_for_compaction() {
        use crate::images::{ImageAttachment, ImageFormat, ImageMetadata};

        let make_img = |src: &str| ImageAttachment {
            source: src.into(),
            mime_type: "image/png".into(),
            data_url: format!("data:image/png;base64,fake_{src}"),
            metadata: ImageMetadata {
                format: ImageFormat::Png,
                width: Some(100),
                height: Some(100),
                byte_len: 1024,
            },
            original_metadata: None,
            detail: None,
        };

        let make_resized_img = |src: &str| ImageAttachment {
            source: src.into(),
            mime_type: "image/jpeg".into(),
            data_url: format!("data:image/jpeg;base64,resized_{src}"),
            metadata: ImageMetadata {
                format: ImageFormat::Jpeg,
                width: Some(2048),
                height: Some(1152),
                byte_len: 250_000,
            },
            original_metadata: Some(ImageMetadata {
                format: ImageFormat::Png,
                width: Some(3840),
                height: Some(2160),
                byte_len: 8 * 1024 * 1024,
            }),
            detail: None,
        };

        let mut msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user_with_images(&[make_img("a.png")]),
            ChatMessage::user_with_images(&[make_img("b.png")]),
            ChatMessage::user_with_images(&[make_img("c.png")]),
            ChatMessage::user_with_images(&[make_resized_img("a.png")]), // supersedes msgs[1]
        ];

        // Cap at 2 images: keeps c.png and latest a.png; prunes older a.png (dup) and b.png (cap).
        let pruned = prune_images_in_history(&mut msgs, 2);
        assert_eq!(pruned, 2);
        assert!(msgs[1].content_text().unwrap().contains("superseded"));
        assert!(msgs[1].content_text().unwrap().contains("a.png"));
        assert!(msgs[2].content_text().unwrap().contains("context image limit"));
        assert!(msgs[3].content.as_ref().unwrap().has_images());
        assert!(msgs[4].content.as_ref().unwrap().has_images());

        // Compaction strips all remaining images and collapses to plain text.
        let stripped = strip_images_for_compaction(&mut msgs);
        assert_eq!(stripped, 2);
        for m in &msgs {
            if let Some(c) = &m.content {
                assert!(!c.has_images());
            }
        }
        assert!(msgs[4].content_text().unwrap().contains("a.png"));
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

    #[test]
    fn append_compaction_instruction_avoids_consecutive_user_messages() {
        let mut after_user = vec![ChatMessage::system("sys"), ChatMessage::user("fix bug")];
        append_compaction_instruction(&mut after_user, COMPACTION_SYSTEM_INSTRUCTION);
        assert_eq!(after_user.len(), 2);
        let merged = after_user[1].content_text().unwrap();
        assert!(merged.contains("fix bug"));
        assert!(merged.contains(COMPACTION_SYSTEM_INSTRUCTION));

        let mut after_tool = vec![
            ChatMessage::system("sys"),
            ChatMessage::user("check"),
            ChatMessage::assistant(None, Some(vec![make_tc("c1", "read_file", "{}")])),
            ChatMessage::tool_result("c1", "ok"),
        ];
        append_compaction_instruction(&mut after_tool, COMPACTION_SYSTEM_INSTRUCTION);
        assert_eq!(after_tool.len(), 5);
        assert_eq!(after_tool[4].role, Role::User);
        assert_eq!(
            after_tool[4].content_text(),
            Some(COMPACTION_SYSTEM_INSTRUCTION)
        );
    }

    #[test]
    fn diagnose_empty_compaction_summary_explains_reasoning_truncation_and_tool_attempts() {
        let trunc = diagnose_empty_compaction_summary(Some("length"), 6120, 0, Some(2048));
        assert!(trunc.contains("hit max_tokens limit during reasoning"));
        assert!(trunc.contains("finish_reason=length"));
        assert!(trunc.contains("reasoning_chars=6120"));
        assert!(trunc.contains("completion_tokens=2048"));

        let tools = diagnose_empty_compaction_summary(Some("tool_calls"), 0, 2, Some(80));
        assert!(tools.contains("attempted 2 tool calls despite tool-free request"));
        assert!(tools.contains("finish_reason=tool_calls"));

        let reasoning_only = diagnose_empty_compaction_summary(Some("stop"), 420, 0, None);
        assert!(reasoning_only.contains("emitted reasoning only"));

        let bare = diagnose_empty_compaction_summary(None, 0, 0, None);
        assert_eq!(bare, "model returned an empty compaction summary");
    }

    #[test]
    fn extracts_loaded_skill_ids_from_tool_and_slash_injections_ignoring_failures() {
        use crate::skills::{Skill, format_skill_content};

        let rust_tui = Skill {
            id: "rust-tui".into(),
            name: "Rust TUI".into(),
            description: "Build TUIs".into(),
            // Deliberately include an example line in the body to verify reverse scanning.
            body: "Example reference:\nBase directory: /skills/fake-example\nUse ratatui.".into(),
            host_dir: std::path::PathBuf::from("/tmp/rust-tui"),
            files: vec!["references/layout.md".into()],
        };
        let debug = Skill {
            id: "debug".into(),
            name: "Debug".into(),
            description: "Debug issues".into(),
            body: "Isolate root causes.".into(),
            host_dir: std::path::PathBuf::from("/tmp/debug"),
            files: vec![],
        };

        let msgs = vec![
            ChatMessage::system("sys"),
            ChatMessage::user(format!(
                "{}\n\nBuild the modal",
                format_skill_content(&rust_tui)
            )),
            ChatMessage::assistant(
                None,
                Some(vec![
                    make_tc("c_bad", "skill", r#"{"id":"missing"}"#),
                    make_tc("c_cancel", "skill", r#"{"id":"cancelled-skill"}"#),
                    make_tc("c_ok", "skill", r#"{"id":"debug"}"#),
                    make_tc("c_dup", "skill", r#"{"id":"rust-tui"}"#),
                ]),
            ),
            ChatMessage::tool_result("c_bad", "Error: unknown skill 'missing'."),
            ChatMessage::tool_result("c_cancel", "[Tool execution cancelled by user]"),
            ChatMessage::tool_result("c_ok", format_skill_content(&debug)),
            ChatMessage::tool_result("c_dup", format_skill_content(&rust_tui)),
        ];

        assert_eq!(
            extract_loaded_skill_ids(&msgs),
            vec!["rust-tui".to_string(), "debug".to_string()]
        );
    }

    #[test]
    fn strip_skill_content_blocks_keeps_only_user_request_text() {
        use crate::skills::{Skill, format_skill_content};

        let skill = Skill {
            id: "debug".into(),
            name: "Debug".into(),
            description: "Debug issues".into(),
            body: "Detailed debugging instructions.".into(),
            host_dir: std::path::PathBuf::from("/tmp/debug"),
            files: vec![],
        };
        let injected = format!("{}\n\nFix the crash in parser.rs", format_skill_content(&skill));
        assert_eq!(
            strip_skill_content_blocks(&injected),
            "Fix the crash in parser.rs"
        );
        assert_eq!(
            strip_skill_content_blocks("Plain prompt without skill"),
            "Plain prompt without skill"
        );
    }

    #[test]
    fn build_compacted_history_includes_previously_loaded_skills_only_when_present() {
        let without_skills = build_compacted_history("sys", "Summary body.", Some("Next step"), &[]);
        let note_without = without_skills[1].content_text().unwrap();
        assert!(!note_without.contains("## Previously Loaded Skills"));
        assert!(note_without.contains("## Session Summary"));
        assert!(note_without.contains("## Active Request"));

        let with_skills = build_compacted_history(
            "sys",
            "Summary body.",
            Some("Next step"),
            &[
                LoadedSkillRef {
                    id: "rust-tui".into(),
                    name: "Rust TUI".into(),
                },
                LoadedSkillRef {
                    id: "debug".into(),
                    name: "debug".into(),
                },
            ],
        );
        let note_with = with_skills[1].content_text().unwrap();
        assert!(note_with.contains("## Previously Loaded Skills"));
        assert!(note_with.contains("- `rust-tui` (Rust TUI)\n"));
        assert!(note_with.contains("- `debug`\n"));
        assert!(note_with.contains("call the `skill` tool with their `id` to reload"));
        assert!(note_with.contains("## Active Request\n\nNext step"));
    }

    #[test]
    fn extract_compacted_message_skips_system_prompt_and_returns_handoff() {
        let history = build_compacted_history("sys prompt", "Key facts kept.", Some("Next"), &[]);
        let extracted = extract_compacted_message(&history);
        assert!(!extracted.contains("sys prompt"));
        assert!(extracted.contains("## Session Summary"));
        assert!(extracted.contains("Key facts kept."));
        assert!(extracted.contains("## Active Request\n\nNext"));

        assert_eq!(
            extract_compacted_message(&[ChatMessage::system("only sys")]),
            ""
        );
    }
}
