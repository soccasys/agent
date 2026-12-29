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
    #[error(
        "HTTP request to {url} failed{}: {}",
        format_payload_hint(*payload_bytes),
        format_error_chain(source)
    )]
    Http {
        url: String,
        payload_bytes: Option<usize>,
        #[source]
        source: reqwest::Error,
    },
    #[error("LLM endpoint returned HTTP {status}: {body}")]
    ApiStatus { status: u16, body: String },
    #[error("failed to decode LLM response JSON: {0}")]
    Decode(String),
    #[error("{0}")]
    CompactionFailed(String),
    #[error("no models found at {url}; specify one explicitly with --model")]
    NoModels { url: String },
    #[error("multiple models available ({models}); specify one explicitly with --model <id>")]
    MultipleModels { models: String },
    #[error("stream aborted")]
    Cancelled,
}

impl LlmError {
    /// Returns `true` for transient transport/stream failures (e.g. TCP timeout, reset,
    /// dropped mid-stream body) and retryable gateway/overload HTTP statuses (`408`, `429`,
    /// `502`, `503`, `504`). Deterministic client/decode errors and cancellation return `false`.
    pub fn is_transient(&self) -> bool {
        match self {
            LlmError::Http { url, source, .. } => {
                url != "client_init" && !source.is_builder() && !source.is_status()
            }
            LlmError::ApiStatus { status, .. } => matches!(status, 408 | 429 | 502 | 503 | 504),
            LlmError::Decode(_)
            | LlmError::CompactionFailed(_)
            | LlmError::NoModels { .. }
            | LlmError::MultipleModels { .. }
            | LlmError::Cancelled => false,
        }
    }
}

/// Default retry count after the initial attempt for transient LLM transport/stream errors.
pub const DEFAULT_LLM_MAX_RETRIES: usize = 3;
/// Default initial backoff before retry #1 (doubles each retry up to `DEFAULT_LLM_MAX_BACKOFF`).
pub const DEFAULT_LLM_INITIAL_BACKOFF: Duration = Duration::from_secs(2);
/// Default upper bound on backoff delay between retries.
pub const DEFAULT_LLM_MAX_BACKOFF: Duration = Duration::from_secs(16);

/// Bounded exponential backoff policy for transient LLM transport and gateway errors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Maximum number of retry attempts after the initial try (`0` disables retries).
    pub max_retries: usize,
    /// Delay before the first retry; doubles on each subsequent retry up to `max_backoff`.
    pub initial_backoff: Duration,
    /// Upper bound on backoff delay between retries.
    pub max_backoff: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_retries: DEFAULT_LLM_MAX_RETRIES,
            initial_backoff: DEFAULT_LLM_INITIAL_BACKOFF,
            max_backoff: DEFAULT_LLM_MAX_BACKOFF,
        }
    }
}

impl RetryPolicy {
    pub fn disabled() -> Self {
        Self {
            max_retries: 0,
            initial_backoff: Duration::ZERO,
            max_backoff: Duration::ZERO,
        }
    }

    /// Returns the backoff delay before 1-based `retry_attempt` (`1..=max_retries`),
    /// or `None` once retries are exhausted.
    pub fn delay_for_retry(&self, retry_attempt: usize) -> Option<Duration> {
        if retry_attempt == 0 || retry_attempt > self.max_retries {
            return None;
        }
        let shift = (retry_attempt - 1).min(16) as u32;
        let multiplier = 1u32.checked_shl(shift).unwrap_or(u32::MAX);
        let scaled = self.initial_backoff.saturating_mul(multiplier);
        Some(scaled.min(self.max_backoff))
    }
}

/// Sleep for `delay` unless `cancel` triggers first. Returns `true` when the sleep completes
/// normally and `false` if cancelled.
pub async fn sleep_with_cancel(delay: Duration, cancel: &CancellationToken) -> bool {
    if cancel.is_cancelled() {
        return false;
    }
    if delay.is_zero() {
        return true;
    }
    tokio::select! {
        biased;
        _ = cancel.cancelled() => false,
        _ = tokio::time::sleep(delay) => true,
    }
}

/// Human-friendly duration label for retry notices (e.g. `"2s"`, `"1.5s"`, `"50ms"`).
pub fn format_backoff(delay: Duration) -> String {
    if delay >= Duration::from_secs(1) {
        if delay.subsec_millis() == 0 {
            format!("{}s", delay.as_secs())
        } else {
            format!("{:.1}s", delay.as_secs_f64())
        }
    } else {
        format!("{}ms", delay.as_millis())
    }
}

/// Format a terminal LLM error, appending the retry count when automatic retries were attempted.
pub fn format_exhausted_error(err: &LlmError, retries_attempted: usize) -> String {
    match retries_attempted {
        0 => err.to_string(),
        1 => format!("{err} (after 1 retry)"),
        n => format!("{err} (after {n} retries)"),
    }
}

fn format_payload_hint(payload_bytes: Option<usize>) -> String {
    match payload_bytes {
        Some(n) if n > 0 => format!(" (payload {})", crate::images::format_human_bytes(n)),
        _ => String::new(),
    }
}

/// Walk the full `std::error::Error::source()` chain so `reqwest::Error` reveals its
/// underlying `hyper`/OS transport cause (e.g. `Broken pipe`, `Connection reset`,
/// `connection closed before message completed`) rather than only `"error sending request"`.
fn format_error_chain(err: &(dyn std::error::Error + 'static)) -> String {
    let mut parts = vec![err.to_string()];
    let mut cur = err.source();
    while let Some(src) = cur {
        let s = src.to_string();
        if !parts.last().is_some_and(|prev| prev.contains(&s)) {
            parts.push(s);
        }
        cur = src.source();
    }
    parts.join(": ")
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
pub struct ImageUrl {
    pub url: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text { text: String },
    ImageUrl { image_url: ImageUrl },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

impl MessageContent {
    pub fn as_text(&self) -> Option<&str> {
        match self {
            MessageContent::Text(s) => Some(s.as_str()),
            MessageContent::Parts(_) => None,
        }
    }

    pub fn has_images(&self) -> bool {
        match self {
            MessageContent::Text(_) => false,
            MessageContent::Parts(parts) => parts
                .iter()
                .any(|p| matches!(p, ContentPart::ImageUrl { .. })),
        }
    }
}

impl From<String> for MessageContent {
    fn from(s: String) -> Self {
        MessageContent::Text(s)
    }
}

impl From<&str> for MessageContent {
    fn from(s: &str) -> Self {
        MessageContent::Text(s.to_string())
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<MessageContent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(MessageContent::Text(content.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(MessageContent::Text(content.into())),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user_parts(parts: Vec<ContentPart>) -> Self {
        Self {
            role: Role::User,
            content: Some(MessageContent::Parts(parts)),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user_with_images(images: &[crate::images::ImageAttachment]) -> Self {
        let mut parts = Vec::with_capacity(images.len() * 2);
        for img in images {
            parts.extend(img.to_content_parts());
        }
        Self::user_parts(parts)
    }

    pub fn assistant(content: Option<String>, tool_calls: Option<Vec<ToolCall>>) -> Self {
        Self {
            role: Role::Assistant,
            content: content.map(MessageContent::Text),
            tool_calls,
            tool_call_id: None,
        }
    }

    pub fn tool_result(tool_call_id: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(MessageContent::Text(content.into())),
            tool_calls: None,
            tool_call_id: Some(tool_call_id.into()),
        }
    }

    pub fn content_text(&self) -> Option<&str> {
        self.content.as_ref().and_then(MessageContent::as_text)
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
    pub supports_vision: Option<bool>,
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
                supports_vision: None,
            })
            .collect())
    }
    /// Optional zero-inference probe (e.g. vLLM `POST /tokenize`) used when `/v1/models`
    /// does not advertise multimodal capabilities.
    async fn probe_vision_support(&self, _model: &str) -> Option<bool> {
        None
    }
    async fn chat_stream(
        &self,
        request: ChatRequest,
        cancel: CancellationToken,
    ) -> Result<DeltaStream, LlmError>;
}

/// Outcome of startup model discovery via `GET /v1/models`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelResolution {
    /// A single model was resolved (explicitly configured, only model served, or matched a preferred session model).
    Resolved(ModelInfo),
    /// Multiple models are available and none was explicitly configured or auto-matched.
    Choose(Vec<ModelInfo>),
}

/// Complete vision probing for a selected `ModelInfo` when vision is not explicitly pinned and
/// `/v1/models` did not advertise multimodal support.
pub async fn finalize_model_info(
    client: &dyn LlmClient,
    mut info: ModelInfo,
    probe_vision: bool,
) -> ModelInfo {
    if probe_vision && info.supports_vision.is_none() {
        info.supports_vision = client.probe_vision_support(&info.id).await;
    }
    info
}

/// Best-effort metadata lookup + optional vision probe for an explicit model ID (used by `--model`
/// and `/model <id>`).
pub async fn lookup_model_info(
    client: &dyn LlmClient,
    model_id: &str,
    probe_vision: bool,
) -> ModelInfo {
    let found = client
        .list_model_infos()
        .await
        .ok()
        .and_then(|infos| infos.into_iter().find(|i| i.id == model_id));
    let info = ModelInfo {
        id: model_id.to_string(),
        max_model_len: found.as_ref().and_then(|i| i.max_model_len),
        supports_vision: found.as_ref().and_then(|i| i.supports_vision),
    };
    finalize_model_info(client, info, probe_vision).await
}

/// Resolve an explicit model, auto-select a single served model (or a matching `preferred` model
/// such as a resumed session's saved model), or return all available models for interactive
/// selection when multiple models are offered.
pub async fn resolve_or_list_models(
    client: &dyn LlmClient,
    configured: Option<&str>,
    preferred: Option<&str>,
    base_url: &str,
    probe_vision: bool,
) -> Result<ModelResolution, LlmError> {
    if let Some(m) = configured.filter(|s| !s.trim().is_empty()) {
        let info = lookup_model_info(client, m, probe_vision).await;
        return Ok(ModelResolution::Resolved(info));
    }

    let models = client.list_model_infos().await?;
    match models.as_slice() {
        [] => Err(LlmError::NoModels {
            url: format!("{}/models", base_url.trim_end_matches('/')),
        }),
        [only] => {
            let info = finalize_model_info(client, only.clone(), probe_vision).await;
            Ok(ModelResolution::Resolved(info))
        }
        many => {
            if let Some(pref) = preferred.filter(|s| !s.trim().is_empty())
                && let Some(matched) = many.iter().find(|m| m.id == pref)
            {
                let info = finalize_model_info(client, matched.clone(), probe_vision).await;
                return Ok(ModelResolution::Resolved(info));
            }
            Ok(ModelResolution::Choose(models))
        }
    }
}

/// Resolve an explicit model or auto-discover via `GET /v1/models`, returning model ID,
/// optional server-advertised `max_model_len`, and optional `supports_vision` capability
/// (falling back to a zero-inference `/tokenize` probe when `/v1/models` omits vision metadata).
pub async fn resolve_model_info(
    client: &dyn LlmClient,
    configured: Option<&str>,
    base_url: &str,
) -> Result<ModelInfo, LlmError> {
    match resolve_or_list_models(client, configured, None, base_url, true).await? {
        ModelResolution::Resolved(info) => Ok(info),
        ModelResolution::Choose(many) => Err(LlmError::MultipleModels {
            models: many
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<_>>()
                .join(", "),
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
        // Disable idle keep-alive connection pooling (`pool_max_idle_per_host(0)`):
        // vLLM/uvicorn closes idle HTTP/1.1 keep-alive connections after 5s by default while
        // reqwest pools them for 90s, causing non-retryable `Broken pipe`/`IncompleteMessage`
        // failures when sending large multimodal POST bodies after tool execution or pauses.
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(15))
            .pool_max_idle_per_host(0)
            .tcp_keepalive(Some(Duration::from_secs(30)))
            .build()
            .map_err(|source| LlmError::Http {
                url: "client_init".to_string(),
                payload_bytes: None,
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
    #[serde(default)]
    capabilities: Option<ModelCapabilities>,
    #[serde(default)]
    architecture: Option<ModelArchitecture>,
    #[serde(default)]
    modalities: Option<Vec<String>>,
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    vision: Option<bool>,
    #[serde(default)]
    multimodal: Option<bool>,
}

#[derive(Deserialize)]
struct ModelCapabilities {
    #[serde(default)]
    vision: Option<bool>,
    #[serde(default)]
    image_input: Option<bool>,
}

#[derive(Deserialize)]
struct ModelArchitecture {
    #[serde(default)]
    input_modalities: Option<Vec<String>>,
    #[serde(default)]
    modality: Option<String>,
}

impl ModelEntry {
    fn infer_supports_vision(&self) -> Option<bool> {
        if let Some(caps) = &self.capabilities
            && let Some(v) = caps.vision.or(caps.image_input)
        {
            return Some(v);
        }
        if let Some(v) = self.vision.or(self.multimodal) {
            return Some(v);
        }
        let check_list = |items: &[String]| -> Option<bool> {
            if items.is_empty() {
                return None;
            }
            Some(items.iter().any(|m| {
                let l = m.to_ascii_lowercase();
                l == "image" || l == "images" || l == "vision"
            }))
        };
        if let Some(arch) = &self.architecture {
            if let Some(mods) = &arch.input_modalities
                && let Some(res) = check_list(mods)
            {
                return Some(res);
            }
            if let Some(mod_str) = &arch.modality {
                let lower = mod_str.to_ascii_lowercase();
                if lower.contains("image") {
                    return Some(true);
                }
                if lower.starts_with("text->") || lower == "text" {
                    return Some(false);
                }
            }
        }
        if let Some(mods) = &self.input_modalities
            && let Some(res) = check_list(mods)
        {
            return Some(res);
        }
        if let Some(mods) = &self.modalities
            && let Some(res) = check_list(mods)
        {
            return Some(res);
        }
        None
    }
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

/// Valid 32x32 RGB PNG (82 bytes) used for zero-inference vLLM `/tokenize` vision probing.
/// Sized >= 28x28 so patch-based vision processors (e.g. Qwen-VL factor=28) accept it cleanly.
const VISION_PROBE_PNG_DATA_URL: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAACAAAAAgCAIAAAD8GO2jAAAAGUlEQVR4nO3BMQEAAADCoPVP7WENoAAAAG4MIAABt9NlCQAAAABJRU5ErkJggg==";

fn tokenize_url(base_url: &str) -> String {
    let trimmed = base_url.trim_end_matches('/');
    let root = trimmed.strip_suffix("/v1").unwrap_or(trimmed);
    format!("{root}/tokenize")
}

#[derive(Deserialize)]
struct TokenizeResponse {
    #[serde(default)]
    count: Option<usize>,
    #[serde(default)]
    tokens: Option<Vec<serde_json::Value>>,
}

impl TokenizeResponse {
    fn token_count(&self) -> Option<usize> {
        self.count.or_else(|| self.tokens.as_ref().map(Vec::len))
    }
}

impl OpenAiClient {
    async fn tokenize_messages_count(
        &self,
        url: &str,
        model: &str,
        parts: Vec<ContentPart>,
    ) -> Result<usize, Option<u16>> {
        let payload = serde_json::json!({
            "model": model,
            "messages": [ChatMessage::user_parts(parts)],
        });
        let resp = self
            .http
            .post(url)
            .headers(self.auth_headers())
            .timeout(Duration::from_secs(5))
            .json(&payload)
            .send()
            .await
            .map_err(|_| None)?;
        let status = resp.status();
        if !status.is_success() {
            return Err(Some(status.as_u16()));
        }
        let parsed: TokenizeResponse = resp.json().await.map_err(|_| None)?;
        parsed.token_count().ok_or(None)
    }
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

    async fn probe_vision_support(&self, model: &str) -> Option<bool> {
        let url = tokenize_url(&self.base_url);
        let with_image = self
            .tokenize_messages_count(
                &url,
                model,
                vec![
                    ContentPart::Text { text: "x".into() },
                    ContentPart::ImageUrl {
                        image_url: ImageUrl {
                            url: VISION_PROBE_PNG_DATA_URL.to_string(),
                            detail: None,
                        },
                    },
                ],
            )
            .await;

        match with_image {
            Ok(img_count) => {
                // Confirm the server actually expanded the image into vision placeholder tokens.
                let base_count = self
                    .tokenize_messages_count(
                        &url,
                        model,
                        vec![ContentPart::Text { text: "x".into() }],
                    )
                    .await
                    .ok()?;
                Some(img_count > base_count)
            }
            Err(Some(400 | 422)) => {
                // Confirm `/tokenize` supports chat messages for this model before concluding text-only.
                if self
                    .tokenize_messages_count(
                        &url,
                        model,
                        vec![ContentPart::Text { text: "x".into() }],
                    )
                    .await
                    .is_ok()
                {
                    Some(false)
                } else {
                    None
                }
            }
            Err(_) => None,
        }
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
                payload_bytes: None,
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
            .map(|m| {
                let supports_vision = m.infer_supports_vision();
                ModelInfo {
                    id: m.id,
                    max_model_len: m.max_model_len,
                    supports_vision,
                }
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

        let body = serde_json::to_vec(&wire)
            .map_err(|e| LlmError::Decode(format!("failed to serialize chat request: {e}")))?;
        let payload_bytes = Some(body.len());

        let send_fut = self
            .http
            .post(&url)
            .headers(self.auth_headers())
            .body(body)
            .send();

        let resp = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(LlmError::Cancelled),
            res = send_fut => res.map_err(|source| LlmError::Http {
                url: url.clone(),
                payload_bytes,
                source,
            })?,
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
                                payload_bytes,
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

    pub fn current_name(&self, index: usize) -> Option<&str> {
        self.entries
            .get(&index)
            .map(|e| e.name.as_str())
            .filter(|s| !s.is_empty())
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

    #[test]
    fn chat_message_serializes_plain_text_and_multimodal_parts() {
        let plain = ChatMessage::user("hello");
        let plain_json: serde_json::Value = serde_json::to_value(&plain).unwrap();
        assert_eq!(plain_json["role"], "user");
        assert_eq!(plain_json["content"], "hello");

        let parts = ChatMessage::user_parts(vec![
            ContentPart::Text {
                text: "[Tool image attachment: ui.png]".into(),
            },
            ContentPart::ImageUrl {
                image_url: ImageUrl {
                    url: "data:image/png;base64,AAAA".into(),
                    detail: Some("high".into()),
                },
            },
        ]);
        let mm_json: serde_json::Value = serde_json::to_value(&parts).unwrap();
        assert_eq!(mm_json["role"], "user");
        assert_eq!(mm_json["content"][0]["type"], "text");
        assert_eq!(mm_json["content"][1]["type"], "image_url");
        assert_eq!(
            mm_json["content"][1]["image_url"]["url"],
            "data:image/png;base64,AAAA"
        );
        assert_eq!(mm_json["content"][1]["image_url"]["detail"], "high");
    }

    #[test]
    fn model_entry_infers_vision_capability_from_server_metadata() {
        let plain: ModelEntry = serde_json::from_str(r#"{"id":"qwen3"}"#).unwrap();
        assert_eq!(plain.infer_supports_vision(), None);

        let caps: ModelEntry =
            serde_json::from_str(r#"{"id":"m1","capabilities":{"vision":true}}"#).unwrap();
        assert_eq!(caps.infer_supports_vision(), Some(true));

        let arch: ModelEntry = serde_json::from_str(
            r#"{"id":"m2","architecture":{"input_modalities":["text","image"]}}"#,
        )
        .unwrap();
        assert_eq!(arch.infer_supports_vision(), Some(true));

        let text_only: ModelEntry =
            serde_json::from_str(r#"{"id":"m3","input_modalities":["text"]}"#).unwrap();
        assert_eq!(text_only.infer_supports_vision(), Some(false));
    }

    #[tokio::test]
    async fn http_error_includes_payload_size_and_root_cause_chain() {
        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            // Accept and immediately close without sending an HTTP response.
            if let Ok((sock, _)) = listener.accept().await {
                drop(sock);
            }
        });

        let client = OpenAiClient::new(format!("http://{addr}/v1"), None).unwrap();
        let req = ChatRequest {
            model: "test-model".into(),
            messages: vec![ChatMessage::user("hello")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
        };
        let err = match client.chat_stream(req, CancellationToken::new()).await {
            Ok(_) => panic!("expected HTTP error when peer drops connection"),
            Err(e) => e,
        };
        let msg = err.to_string();
        assert!(msg.contains("(payload "), "missing payload size: {msg}");
        assert!(
            msg.contains("connection closed") || msg.contains("Connection reset") || msg.contains("client error"),
            "missing underlying hyper/OS cause chain: {msg}"
        );
    }

    struct MockModelLlm {
        models: Vec<ModelInfo>,
        probed: std::sync::Mutex<Vec<String>>,
        probe_result: Option<bool>,
    }

    #[async_trait]
    impl LlmClient for MockModelLlm {
        async fn list_models(&self) -> Result<Vec<String>, LlmError> {
            Ok(self.models.iter().map(|m| m.id.clone()).collect())
        }

        async fn list_model_infos(&self) -> Result<Vec<ModelInfo>, LlmError> {
            Ok(self.models.clone())
        }

        async fn probe_vision_support(&self, model: &str) -> Option<bool> {
            self.probed.lock().unwrap().push(model.to_string());
            self.probe_result
        }

        async fn chat_stream(
            &self,
            _request: ChatRequest,
            _cancel: CancellationToken,
        ) -> Result<DeltaStream, LlmError> {
            Err(LlmError::Cancelled)
        }
    }

    #[tokio::test]
    async fn resolve_or_list_models_handles_multi_model_preferred_and_lazy_probe() {
        let multi = MockModelLlm {
            models: vec![
                ModelInfo {
                    id: "qwen3-coder".into(),
                    max_model_len: Some(131_072),
                    supports_vision: None,
                },
                ModelInfo {
                    id: "llama3-vision".into(),
                    max_model_len: Some(65_536),
                    supports_vision: Some(true),
                },
            ],
            probed: std::sync::Mutex::new(Vec::new()),
            probe_result: Some(false),
        };

        // Multiple models without configured/preferred returns Choose without probing every model.
        let res = resolve_or_list_models(&multi, None, None, "http://localhost:8000/v1", true)
            .await
            .unwrap();
        assert!(matches!(res, ModelResolution::Choose(ref items) if items.len() == 2));
        assert!(multi.probed.lock().unwrap().is_empty());

        // Preferred resumed session model auto-resolves and probes only that model.
        let res_pref = resolve_or_list_models(
            &multi,
            None,
            Some("qwen3-coder"),
            "http://localhost:8000/v1",
            true,
        )
        .await
        .unwrap();
        assert_eq!(
            res_pref,
            ModelResolution::Resolved(ModelInfo {
                id: "qwen3-coder".into(),
                max_model_len: Some(131_072),
                supports_vision: Some(false),
            })
        );
        assert_eq!(*multi.probed.lock().unwrap(), vec!["qwen3-coder".to_string()]);

        // Missing preferred model falls back to Choose.
        let res_missing = resolve_or_list_models(
            &multi,
            None,
            Some("retired-model"),
            "http://localhost:8000/v1",
            true,
        )
        .await
        .unwrap();
        assert!(matches!(res_missing, ModelResolution::Choose(ref items) if items.len() == 2));

        // Explicit configured model always resolves (even if not in /v1/models).
        let res_explicit = resolve_or_list_models(
            &multi,
            Some("custom-alias"),
            None,
            "http://localhost:8000/v1",
            false,
        )
        .await
        .unwrap();
        assert_eq!(
            res_explicit,
            ModelResolution::Resolved(ModelInfo {
                id: "custom-alias".into(),
                max_model_len: None,
                supports_vision: None,
            })
        );
    }

    #[test]
    fn retry_policy_backoff_and_bounds() {
        let default = RetryPolicy::default();
        assert_eq!(default.delay_for_retry(0), None);
        assert_eq!(default.delay_for_retry(1), Some(Duration::from_secs(2)));
        assert_eq!(default.delay_for_retry(2), Some(Duration::from_secs(4)));
        assert_eq!(default.delay_for_retry(3), Some(Duration::from_secs(8)));
        assert_eq!(default.delay_for_retry(4), None);

        let capped = RetryPolicy {
            max_retries: 5,
            initial_backoff: Duration::from_secs(3),
            max_backoff: Duration::from_secs(10),
        };
        assert_eq!(capped.delay_for_retry(1), Some(Duration::from_secs(3)));
        assert_eq!(capped.delay_for_retry(2), Some(Duration::from_secs(6)));
        assert_eq!(capped.delay_for_retry(3), Some(Duration::from_secs(10)));
        assert_eq!(capped.delay_for_retry(5), Some(Duration::from_secs(10)));
        assert_eq!(capped.delay_for_retry(6), None);

        assert_eq!(RetryPolicy::disabled().delay_for_retry(1), None);
        assert_eq!(format_backoff(Duration::from_secs(2)), "2s");
        assert_eq!(format_backoff(Duration::from_millis(1500)), "1.5s");
        assert_eq!(format_backoff(Duration::from_millis(50)), "50ms");
    }

    #[tokio::test]
    async fn llm_error_is_transient_classifies_statuses_and_mid_stream_body_drop() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        use tokio::net::TcpListener;

        for status in [408, 429, 502, 503, 504] {
            let err = LlmError::ApiStatus {
                status,
                body: "retryable".into(),
            };
            assert!(err.is_transient(), "HTTP {status} should be transient");
        }
        for status in [400, 401, 403, 404, 422, 500] {
            let err = LlmError::ApiStatus {
                status,
                body: "non-retryable".into(),
            };
            assert!(!err.is_transient(), "HTTP {status} must not be transient");
        }
        assert!(!LlmError::Decode("bad json".into()).is_transient());
        assert!(!LlmError::CompactionFailed("empty".into()).is_transient());
        assert!(!LlmError::Cancelled.is_transient());

        // Real TCP server that sends HTTP 200 chunked headers and drops mid-body.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            if let Ok((mut sock, _)) = listener.accept().await {
                let mut buf = vec![0u8; 4096];
                let _ = sock.read(&mut buf).await;
                let partial = concat!(
                    "HTTP/1.1 200 OK\r\n",
                    "Content-Type: text/event-stream\r\n",
                    "Transfer-Encoding: chunked\r\n",
                    "\r\n",
                    "50\r\n",
                    "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"}}]}\n\n"
                );
                let _ = sock.write_all(partial.as_bytes()).await;
                let _ = sock.flush().await;
                drop(sock);
            }
        });

        let client = OpenAiClient::new(format!("http://{addr}/v1"), None).unwrap();
        let req = ChatRequest {
            model: "test-model".into(),
            messages: vec![ChatMessage::user("hello")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
        };
        let mut stream = client
            .chat_stream(req, CancellationToken::new())
            .await
            .expect("200 headers should establish stream");

        let mut seen_err = None;
        while let Some(item) = stream.next().await {
            if let Err(err) = item {
                seen_err = Some(err);
                break;
            }
        }
        let err = seen_err.expect("truncated chunked body must yield stream error");
        assert!(
            err.is_transient(),
            "mid-stream HTTP body read error must be classified as transient: {err}"
        );
        assert!(
            err.to_string().contains("error decoding response body"),
            "unexpected error string: {err}"
        );
    }

    #[tokio::test]
    async fn sleep_with_cancel_exits_immediately_on_cancellation() {
        let cancel = CancellationToken::new();
        let cancel_clone = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            cancel_clone.cancel();
        });
        let started = std::time::Instant::now();
        let completed = sleep_with_cancel(Duration::from_secs(30), &cancel).await;
        assert!(!completed);
        assert!(started.elapsed() < Duration::from_secs(1));
    }
}
