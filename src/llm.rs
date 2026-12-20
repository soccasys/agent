use std::collections::BTreeMap;
use std::pin::Pin;
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{Stream, StreamExt};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use serde::{Deserialize, Serialize};
use thiserror::Error;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, Error)]
pub enum LlmError {
    #[error("HTTP request to {url} failed: {source}")]
    Http {
        url: String,
        #[source]
        source: reqwest::Error,
    },
    #[error("LLM endpoint returned HTTP {status}: {body}")]
    ApiStatus { status: u16, body: String },
    #[error("failed to decode LLM response JSON: {0}")]
    Decode(String),
    #[error("no models found at {url}; specify one explicitly with --model")]
    NoModels { url: String },
    #[error("multiple models available ({models}); specify one explicitly with --model <id>")]
    MultipleModels { models: String },
    #[error("stream aborted")]
    Cancelled,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolCallFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCallFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: Option<String>, tool_calls: Option<Vec<ToolCall>>) -> Self {
        Self {
            role: Role::Assistant,
            content,
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ToolFunctionDef,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolFunctionDef {
    pub name: String,
    pub description: String,
    pub parameters: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools: Vec<ToolDefinition>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u64,
    #[serde(default)]
    pub completion_tokens: u64,
    #[serde(default)]
    pub total_tokens: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamDelta {
    Reasoning(String),
    Content(String),
    ToolCallDelta {
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: Option<String>,
    },
    Usage(Usage),
    FinishReason(String),
}

pub type DeltaStream = Pin<Box<dyn Stream<Item = Result<StreamDelta, LlmError>> + Send>>;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelInfo {
    pub id: String,
    pub max_model_len: Option<u64>,
}

#[async_trait]
pub trait LlmClient: Send + Sync {
    async fn list_models(&self) -> Result<Vec<String>, LlmError>;
    async fn list_model_infos(&self) -> Result<Vec<ModelInfo>, LlmError> {
        Ok(self
            .list_models()
            .await?
            .into_iter()
            .map(|id| ModelInfo {
                id,
                max_model_len: None,
            })
            .collect())
    }
    async fn chat_stream(
        &self,
        request: ChatRequest,
        cancel: CancellationToken,
    ) -> Result<DeltaStream, LlmError>;
}

/// Resolve an explicit model or auto-discover via `GET /v1/models`, returning model ID and
/// optional server-advertised `max_model_len` (when available from vLLM).
pub async fn resolve_model_info(
    client: &dyn LlmClient,
    configured: Option<&str>,
    base_url: &str,
) -> Result<ModelInfo, LlmError> {
    if let Some(m) = configured.filter(|s| !s.trim().is_empty()) {
        // Best-effort metadata lookup to learn max_model_len even when --model is explicit.
        let max_len = client
            .list_model_infos()
            .await
            .ok()
            .and_then(|infos| infos.into_iter().find(|i| i.id == m))
            .and_then(|i| i.max_model_len);
        return Ok(ModelInfo {
            id: m.to_string(),
            max_model_len: max_len,
        });
    }
    let models = client.list_model_infos().await?;
    match models.as_slice() {
        [] => Err(LlmError::NoModels {
            url: format!("{}/models", base_url.trim_end_matches('/')),
        }),
        [only] => Ok(only.clone()),
        many => Err(LlmError::MultipleModels {
            models: many.iter().map(|m| m.id.as_str()).collect::<Vec<_>>().join(", "),
        }),
    }
}

/// Resolve an explicit model or auto-discover via `GET /v1/models`.
pub async fn resolve_model(
    client: &dyn LlmClient,
    configured: Option<&str>,
    base_url: &str,
) -> Result<String, LlmError> {
    resolve_model_info(client, configured, base_url)
        .await
        .map(|m| m.id)
}

pub struct OpenAiClient {
    http: reqwest::Client,
    base_url: String,
    api_key: Option<String>,
}

impl OpenAiClient {
    pub fn new(base_url: impl Into<String>, api_key: Option<String>) -> Result<Self, LlmError> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .build()
            .map_err(|source| LlmError::Http {
                url: "client_init".to_string(),
                source,
            })?;
        Ok(Self {
            http,
            base_url: base_url.into().trim_end_matches('/').to_string(),
            api_key,
        })
    }

    fn auth_headers(&self) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if let Some(key) = &self.api_key
            && let Ok(val) = HeaderValue::from_str(&format!("Bearer {key}"))
        {
            headers.insert(AUTHORIZATION, val);
        }
        headers
    }
}

#[derive(Deserialize)]
struct ModelsResponse {
    data: Vec<ModelEntry>,
}

#[derive(Deserialize)]
struct ModelEntry {
    id: String,
    #[serde(default)]
    max_model_len: Option<u64>,
}

#[derive(Serialize)]
struct WireChatRequest<'a> {
    model: &'a str,
    messages: &'a [ChatMessage],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    tools: &'a Vec<ToolDefinition>,
    stream: bool,
    stream_options: StreamOptions,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
}

#[derive(Serialize)]
struct StreamOptions {
    include_usage: bool,
}

#[derive(Deserialize)]
struct WireChunk {
    #[serde(default)]
    choices: Vec<WireChoice>,
    #[serde(default)]
    usage: Option<Usage>,
}

#[derive(Deserialize)]
struct WireChoice {
    #[serde(default)]
    delta: WireDelta,
    #[serde(default)]
    finish_reason: Option<String>,
}

#[derive(Default, Deserialize)]
struct WireDelta {
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    reasoning_content: Option<String>,
    #[serde(default)]
    reasoning: Option<String>,
    #[serde(default)]
    tool_calls: Option<Vec<WireToolCallDelta>>,
}

#[derive(Deserialize)]
struct WireToolCallDelta {
    #[serde(default)]
    index: usize,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    function: Option<WireToolFunctionDelta>,
}

#[derive(Deserialize)]
struct WireToolFunctionDelta {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    arguments: Option<String>,
}

#[async_trait]
impl LlmClient for OpenAiClient {
    async fn list_models(&self) -> Result<Vec<String>, LlmError> {
        Ok(self
            .list_model_infos()
            .await?
            .into_iter()
            .map(|m| m.id)
            .collect())
    }

    async fn list_model_infos(&self) -> Result<Vec<ModelInfo>, LlmError> {
        let url = format!("{}/models", self.base_url);
        let resp = self
            .http
            .get(&url)
            .headers(self.auth_headers())
            .timeout(Duration::from_secs(10))
            .send()
            .await
            .map_err(|source| LlmError::Http {
                url: url.clone(),
                source,
            })?;

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(LlmError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }

        let parsed: ModelsResponse = resp
            .json()
            .await
            .map_err(|e| LlmError::Decode(e.to_string()))?;
        Ok(parsed
            .data
            .into_iter()
            .map(|m| ModelInfo {
                id: m.id,
                max_model_len: m.max_model_len,
            })
            .collect())
    }

    async fn chat_stream(
        &self,
        request: ChatRequest,
        cancel: CancellationToken,
    ) -> Result<DeltaStream, LlmError> {
        let url = format!("{}/chat/completions", self.base_url);
        let wire = WireChatRequest {
            model: &request.model,
            messages: &request.messages,
            tools: &request.tools,
            stream: true,
            stream_options: StreamOptions {
                include_usage: true,
            },
            temperature: request.temperature,
            max_tokens: request.max_tokens,
        };

        let send_fut = self
            .http
            .post(&url)
            .headers(self.auth_headers())
            .json(&wire)
            .send();

        let resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
            res = send_fut => res.map_err(|source| LlmError::Http { url: url.clone(), source })?,
        };

        let status = resp.status();
        if !status.is_success() {
            let body = resp.text().await.unwrap_or_default();
            return Err(LlmError::ApiStatus {
                status: status.as_u16(),
                body,
            });
        }

        let (tx, rx) = mpsc::channel::<Result<StreamDelta, LlmError>>(128);
        let mut byte_stream = resp.bytes_stream();

        tokio::spawn(async move {
            let mut framer = SseFramer::default();
            let mut think_splitter = ThinkTagSplitter::default();

            loop {
                let next_chunk = tokio::select! {
                    biased;
                    _ = cancel.cancelled() => {
                        let _ = tx.send(Err(LlmError::Cancelled)).await;
                        return;
                    }
                    item = byte_stream.next() => item,
                };

                match next_chunk {
                    Some(Ok(bytes)) => {
                        for data in framer.push_bytes(&bytes) {
                            if data == "[DONE]" {
                                for d in think_splitter.finish() {
                                    if tx.send(Ok(d)).await.is_err() {
                                        return;
                                    }
                                }
                                return;
                            }
                            match decode_sse_chunk(&data, &mut think_splitter) {
                                Ok(deltas) => {
                                    for d in deltas {
                                        if tx.send(Ok(d)).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    return;
                                }
                            }
                        }
                    }
                    Some(Err(source)) => {
                        let _ = tx
                            .send(Err(LlmError::Http {
                                url: url.clone(),
                                source,
                            }))
                            .await;
                        return;
                    }
                    None => {
                        for data in framer.finish() {
                            if data == "[DONE]" {
                                break;
                            }
                            match decode_sse_chunk(&data, &mut think_splitter) {
                                Ok(deltas) => {
                                    for d in deltas {
                                        if tx.send(Ok(d)).await.is_err() {
                                            return;
                                        }
                                    }
                                }
                                Err(err) => {
                                    let _ = tx.send(Err(err)).await;
                                    return;
                                }
                            }
                        }
                        for d in think_splitter.finish() {
                            let _ = tx.send(Ok(d)).await;
                        }
                        return;
                    }
                }
            }
        });

        let stream = futures_util::stream::unfold(rx, |mut rx| async move {
            rx.recv().await.map(|item| (item, rx))
        });
        Ok(Box::pin(stream))
    }
}

/// Incremental SSE `data:` line framer resilient to arbitrary byte-chunk splits (including mid-UTF-8).
#[derive(Default)]
pub struct SseFramer {
    buf: Vec<u8>,
}

impl SseFramer {
    pub fn push_bytes(&mut self, bytes: &[u8]) -> Vec<String> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
            let mut line = self.buf.drain(..=pos).collect::<Vec<u8>>();
            if line.ends_with(b"\n") {
                line.pop();
            }
            if line.ends_with(b"\r") {
                line.pop();
            }
            if let Some(payload) = parse_sse_line(&line) {
                out.push(payload);
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.buf.is_empty() {
            return Vec::new();
        }
        let mut line = std::mem::take(&mut self.buf);
        if line.ends_with(b"\r") {
            line.pop();
        }
        parse_sse_line(&line).into_iter().collect()
    }
}

fn parse_sse_line(line: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(line);
    let trimmed = text.trim();
    if trimmed.is_empty() || trimmed.starts_with(':') {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("data:") {
        let payload = rest.strip_prefix(' ').unwrap_or(rest);
        if !payload.is_empty() {
            return Some(payload.to_string());
        }
    }
    None
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum ThinkTagState {
    /// Before any non-whitespace content has been emitted; `<think>` is only recognized here.
    #[default]
    Start,
    /// Inside an inline `<think>...</think>` block emitted at the beginning of content.
    InThink,
    /// Structured reasoning is already active or visible content has started: pass everything verbatim.
    ContentOnly,
}

/// Stateful streaming splitter that separates an optional leading `<think>...</think>` block
/// from content, even when tags are split across arbitrary token or single-byte boundaries.
/// Once structured reasoning has been observed or non-tag content has begun, literal `<think>`
/// occurrences inside Markdown prose or code blocks are passed through untouched.
#[derive(Default)]
pub struct ThinkTagSplitter {
    state: ThinkTagState,
    pending: String,
}

impl ThinkTagSplitter {
    const OPEN: &'static str = "<think>";
    const CLOSE: &'static str = "</think>";

    /// Disable inline `<think>` parsing (called when the server provides structured reasoning fields).
    pub fn disable(&mut self) -> Vec<StreamDelta> {
        self.state = ThinkTagState::ContentOnly;
        if self.pending.is_empty() {
            Vec::new()
        } else {
            vec![StreamDelta::Content(std::mem::take(&mut self.pending))]
        }
    }

    pub fn push(&mut self, chunk: &str) -> Vec<StreamDelta> {
        if chunk.is_empty() {
            return Vec::new();
        }
        if self.state == ThinkTagState::ContentOnly {
            return vec![StreamDelta::Content(chunk.to_string())];
        }

        self.pending.push_str(chunk);
        let mut out = Vec::new();

        loop {
            match self.state {
                ThinkTagState::Start => {
                    let trimmed = self.pending.trim_start();
                    if trimmed.is_empty() {
                        // Only whitespace seen so far; wait for first non-whitespace token.
                        break;
                    }
                    if let Some(rest) = trimmed.strip_prefix(Self::OPEN) {
                        let rest_owned = rest.to_string();
                        self.pending = rest_owned;
                        self.state = ThinkTagState::InThink;
                        continue;
                    }
                    if Self::OPEN.starts_with(trimmed) {
                        // Could still complete into `<think>` on the next chunk.
                        break;
                    }
                    // Diverged from `<think>`: lock permanently into ContentOnly and flush verbatim.
                    self.state = ThinkTagState::ContentOnly;
                    out.push(StreamDelta::Content(std::mem::take(&mut self.pending)));
                    break;
                }
                ThinkTagState::InThink => {
                    if let Some(idx) = self.pending.find(Self::CLOSE) {
                        let before = &self.pending[..idx];
                        if !before.is_empty() {
                            out.push(StreamDelta::Reasoning(before.to_string()));
                        }
                        self.pending.drain(..idx + Self::CLOSE.len());
                        self.state = ThinkTagState::ContentOnly;
                        if !self.pending.is_empty() {
                            out.push(StreamDelta::Content(std::mem::take(&mut self.pending)));
                        }
                        break;
                    }
                    // Retain only the longest suffix that could be a prefix of `</think>`.
                    let keep = partial_suffix_match(&self.pending, Self::CLOSE);
                    let emit_len = self.pending.len() - keep;
                    if emit_len > 0 {
                        let emit: String = self.pending.drain(..emit_len).collect();
                        out.push(StreamDelta::Reasoning(emit));
                    }
                    break;
                }
                ThinkTagState::ContentOnly => {
                    if !self.pending.is_empty() {
                        out.push(StreamDelta::Content(std::mem::take(&mut self.pending)));
                    }
                    break;
                }
            }
        }

        out
    }

    pub fn finish(&mut self) -> Vec<StreamDelta> {
        if self.pending.is_empty() {
            return Vec::new();
        }
        let rem = std::mem::take(&mut self.pending);
        match self.state {
            ThinkTagState::InThink => vec![StreamDelta::Reasoning(rem)],
            ThinkTagState::Start | ThinkTagState::ContentOnly => vec![StreamDelta::Content(rem)],
        }
    }
}

fn partial_suffix_match(haystack: &str, needle: &str) -> usize {
    let max_check = haystack.len().min(needle.len().saturating_sub(1));
    for len in (1..=max_check).rev() {
        let start = haystack.len() - len;
        if haystack.is_char_boundary(start) && haystack[start..] == needle[..len] {
            return len;
        }
    }
    0
}

fn decode_sse_chunk(
    data: &str,
    think_splitter: &mut ThinkTagSplitter,
) -> Result<Vec<StreamDelta>, LlmError> {
    let chunk: WireChunk = serde_json::from_str(data)
        .map_err(|e| LlmError::Decode(format!("{e} (payload: {data})")))?;

    let mut deltas = Vec::new();
    if let Some(choice) = chunk.choices.into_iter().next() {
        let d = choice.delta;
        if let Some(r) = d.reasoning_content.filter(|s| !s.is_empty()) {
            deltas.extend(think_splitter.disable());
            deltas.push(StreamDelta::Reasoning(r));
        }
        if let Some(r) = d.reasoning.filter(|s| !s.is_empty()) {
            deltas.extend(think_splitter.disable());
            deltas.push(StreamDelta::Reasoning(r));
        }
        if let Some(c) = d.content.filter(|s| !s.is_empty()) {
            deltas.extend(think_splitter.push(&c));
        }
        if let Some(tcs) = d.tool_calls {
            for tc in tcs {
                let (name, arguments) = match tc.function {
                    Some(f) => (f.name, f.arguments),
                    None => (None, None),
                };
                deltas.push(StreamDelta::ToolCallDelta {
                    index: tc.index,
                    id: tc.id,
                    name,
                    arguments,
                });
            }
        }
        if let Some(reason) = choice.finish_reason {
            deltas.push(StreamDelta::FinishReason(reason));
        }
    }
    if let Some(usage) = chunk.usage {
        deltas.push(StreamDelta::Usage(usage));
    }
    Ok(deltas)
}

/// Accumulates streamed OpenAI `tool_calls` deltas keyed by index into ordered `ToolCall`s.
#[derive(Default)]
pub struct ToolCallAssembler {
    entries: BTreeMap<usize, PartialToolCall>,
}

#[derive(Default)]
struct PartialToolCall {
    id: String,
    name: String,
    arguments: String,
}

impl ToolCallAssembler {
    pub fn push(
        &mut self,
        index: usize,
        id: Option<String>,
        name: Option<String>,
        arguments: Option<String>,
    ) {
        let entry = self.entries.entry(index).or_default();
        if let Some(id) = id
            && !id.is_empty()
        {
            entry.id = id;
        }
        if let Some(name) = name
            && !name.is_empty()
        {
            entry.name.push_str(&name);
        }
        if let Some(args) = arguments {
            entry.arguments.push_str(&args);
        }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn finish(self) -> Vec<ToolCall> {
        self.entries
            .into_iter()
            .enumerate()
            .map(|(seq, (_, partial))| ToolCall {
                id: if partial.id.is_empty() {
                    format!("call_{seq}")
                } else {
                    partial.id
                },
                kind: "function".to_string(),
                function: ToolCallFunction {
                    name: partial.name,
                    arguments: partial.arguments,
                },
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sse_framer_handles_single_byte_splits_and_utf8() {
        let raw = ": keepalive\r\n\r\ndata: {\"a\":\"héllo\"}\n\ndata: [DONE]\n";
        let mut framer = SseFramer::default();
        let mut items = Vec::new();
        for b in raw.as_bytes() {
            items.extend(framer.push_bytes(&[*b]));
        }
        items.extend(framer.finish());
        assert_eq!(items, vec!["{\"a\":\"héllo\"}", "[DONE]"]);
    }

    #[test]
    fn think_splitter_handles_leading_split_tags_and_preserves_literal_tags_in_content() {
        let input = "\n<think>secret plan</think>final answer mentioning `<think>…</think>` literally";
        for chunk_size in [1, 2, 3, 5, 7, 100] {
            let mut splitter = ThinkTagSplitter::default();
            let mut reasoning = String::new();
            let mut content = String::new();

            let mut idx = 0;
            while idx < input.len() {
                let mut end = (idx + chunk_size).min(input.len());
                while end < input.len() && !input.is_char_boundary(end) {
                    end += 1;
                }
                for d in splitter.push(&input[idx..end]) {
                    match d {
                        StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                        StreamDelta::Content(s) => content.push_str(&s),
                        _ => {}
                    }
                }
                idx = end;
            }
            for d in splitter.finish() {
                match d {
                    StreamDelta::Reasoning(s) => reasoning.push_str(&s),
                    StreamDelta::Content(s) => content.push_str(&s),
                    _ => {}
                }
            }
            assert_eq!(reasoning, "secret plan", "chunk_size={chunk_size}");
            assert_eq!(
                content,
                "final answer mentioning `<think>…</think>` literally",
                "chunk_size={chunk_size}"
            );
        }
    }

    #[test]
    fn think_splitter_ignores_literal_think_tag_mid_markdown_content() {
        let mut splitter = ThinkTagSplitter::default();
        let mut deltas = splitter.push("Overview: splits reasoning / `<think>…` traces");
        deltas.extend(splitter.finish());
        assert_eq!(
            deltas,
            vec![StreamDelta::Content(
                "Overview: splits reasoning / `<think>…` traces".to_string()
            )]
        );
    }

    #[test]
    fn structured_reasoning_disables_inline_think_tag_parsing() {
        let mut splitter = ThinkTagSplitter::default();
        let d1 = decode_sse_chunk(
            r#"{"choices":[{"index":0,"delta":{"reasoning":"Step 1"},"finish_reason":null}]}"#,
            &mut splitter,
        )
        .unwrap();
        assert_eq!(d1, vec![StreamDelta::Reasoning("Step 1".into())]);

        let d2 = decode_sse_chunk(
            r#"{"choices":[{"index":0,"delta":{"content":"<think>literal tag in answer"},"finish_reason":null}]}"#,
            &mut splitter,
        )
        .unwrap();
        assert_eq!(
            d2,
            vec![StreamDelta::Content("<think>literal tag in answer".into())]
        );
    }

    #[test]
    fn tool_call_assembler_reassembles_vllm_chunks() {
        let mut asm = ToolCallAssembler::default();
        asm.push(
            0,
            Some("chatcmpl-tool-1".into()),
            Some("bash".into()),
            None,
        );
        asm.push(0, None, None, Some("{\"command\": \"".into()));
        asm.push(0, None, None, Some("echo hi\"}".into()));
        let calls = asm.finish();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "chatcmpl-tool-1");
        assert_eq!(calls[0].function.name, "bash");
        assert_eq!(calls[0].function.arguments, "{\"command\": \"echo hi\"}");
    }

    #[test]
    fn decode_vllm_reasoning_and_usage_chunks() {
        let mut splitter = ThinkTagSplitter::default();
        let d1 = decode_sse_chunk(
            r#"{"choices":[{"index":0,"delta":{"reasoning":"Step 1"},"finish_reason":null}]}"#,
            &mut splitter,
        )
        .unwrap();
        assert_eq!(d1, vec![StreamDelta::Reasoning("Step 1".into())]);

        let d2 = decode_sse_chunk(
            r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":20,"total_tokens":30}}"#,
            &mut splitter,
        )
        .unwrap();
        assert_eq!(
            d2,
            vec![StreamDelta::Usage(Usage {
                prompt_tokens: 10,
                completion_tokens: 20,
                total_tokens: 30,
            })]
        );
    }
}
