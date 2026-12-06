use futures::StreamExt;
use reqwest::Client;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::format;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Semaphore;
use tokio::time::sleep;

use crate::error::{AgentError, Result};
use crate::memory::{Message, Role};

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
// Streaming: longest accepted silence (waiting for the headers or between two chunks).
const DEFAULT_STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
// Non-stream calls: total deadline (the whole answer is generated before the first byte arrives).
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(600);
// Streaming: generous upper bound for one whole response. It only exists so that a
// server that keeps trickling data forever cannot hold a run (and its session) forever.
const DEFAULT_STREAM_TOTAL_TIMEOUT: Duration = Duration::from_secs(3600);

const MAX_ATTEMPTS: u32 = 3;
const INITIAL_BACKOFF: Duration = Duration::from_millis(1500);
// A `Retry-After` beyond this is not slept inside a request; the error (with the hint) is returned instead.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(60);
const MAX_ERROR_BODY_CHARS: usize = 4000;

const ANTHROPIC_MAX_TOKENS: u32 = 16000;

#[derive(Clone)]
pub struct LLMConfig {
    pub base_url: String,
    pub model: String,
    pub api_key: Option<String>,
    pub provider: String,
    pub connect_timeout: Duration,
    /// Streaming requests: maximum time without PROGRESS, i.e. while waiting for the
    /// response headers or between two data events. SSE comments (`: keep-alive`) and
    /// blank lines are not progress.
    pub stream_idle_timeout: Duration,
    /// Non-stream requests: total deadline.
    pub request_timeout: Duration,
    /// Streaming requests: upper bound for one whole response (default 1 hour).
    pub stream_total_timeout: Duration,
}

impl std::fmt::Debug for LLMConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LLMConfig")
            .field("base_url", &self.base_url)
            .field("model", &self.model)
            .field("provider", &self.provider)
            .field("api_key", &"***")
            .finish()
    }
}

impl LLMConfig {
    pub fn new(
        model: &str,
        api_key: Option<&str>,
        provider: Option<&str>,
        base_url: Option<&str>,
    ) -> Result<Self> {
        let provider_str = provider.unwrap_or("openai").to_string();

        let resolved_url = match base_url {
            Some(url) => url.to_string(),
            None => match provider_str.as_str() {
                "gemini" => "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions".to_string(),
                "openai" => "https://api.openai.com/v1/chat/completions".to_string(),
                "ollama" => "http://localhost:11434/v1/chat/completions".to_string(),
                "anthropic" => "https://api.anthropic.com/v1/messages".to_string(),
                other => {
                    return Err(AgentError::InternalError(format!(
                        "Unknown provider: '{}'. Known values: gemini, openai, ollama, anthropic. If you want to use a different provider, specify the base_url manually.",
                        other
                    )));
                }
            },
        };

        Ok(Self {
            base_url: resolved_url,
            model: model.to_string(),
            api_key: api_key.map(|k| k.to_string()),
            provider: provider_str,
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            stream_idle_timeout: DEFAULT_STREAM_IDLE_TIMEOUT,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
            stream_total_timeout: DEFAULT_STREAM_TOTAL_TIMEOUT,
        })
    }

    /// Upper bound for one whole streamed response (default 1 hour). Zero is ignored.
    pub fn with_stream_total_timeout(mut self, stream_total_timeout: Duration) -> Self {
        if !stream_total_timeout.is_zero() {
            self.stream_total_timeout = stream_total_timeout;
        }
        self
    }

    /// Overrides the default timeouts (connect 10 s, stream idle 120 s, non-stream total 600 s).
    /// Zero durations are ignored.
    pub fn with_timeouts(
        mut self,
        connect_timeout: Duration,
        stream_idle_timeout: Duration,
        request_timeout: Duration,
    ) -> Self {
        if !connect_timeout.is_zero() {
            self.connect_timeout = connect_timeout;
        }
        if !stream_idle_timeout.is_zero() {
            self.stream_idle_timeout = stream_idle_timeout;
        }
        if !request_timeout.is_zero() {
            self.request_timeout = request_timeout;
        }
        self
    }
}

#[derive(Clone)]
pub struct LLMClient {
    http_client: Client,
    config: LLMConfig,
    semaphore: Arc<Semaphore>,
}

impl LLMClient {
    pub fn new(config: LLMConfig) -> Self {
        Self {
            // No client-wide total timeout: it would also cut long (healthy) streams.
            // Non-stream requests set their deadline per request, streams use a
            // progress-based idle timeout plus a generous total bound.
            http_client: Client::builder()
                .connect_timeout(config.connect_timeout)
                .build()
                .unwrap_or_else(|_| Client::new()),
            config,
            semaphore: Arc::new(Semaphore::new(50)),
        }
    }

    fn map_http_error(
        &self,
        status: reqwest::StatusCode,
        body: String,
        retry_after: Option<Duration>,
    ) -> AgentError {
        let code = status.as_u16();
        let message = truncate_chars(&body, MAX_ERROR_BODY_CHARS);
        match code {
            401 | 403 => AgentError::AuthError {
                status: code,
                message,
            },
            429 => AgentError::RateLimited {
                message,
                retry_after_secs: retry_after.map(|d| d.as_secs().max(1)),
            },
            _ => AgentError::ProviderError {
                provider: self.config.provider.clone(),
                status: code,
                message,
            },
        }
    }

    // Shared send + retry loop of all request kinds. `header_timeout` bounds the wait
    // for the response headers of requests that carry no total deadline (streams).
    async fn send_with_retry<F>(
        &self,
        label: &str,
        header_timeout: Option<Duration>,
        build_request: F,
    ) -> Result<reqwest::Response>
    where
        F: Fn() -> reqwest::RequestBuilder,
    {
        let mut backoff = INITIAL_BACKOFF;
        let mut attempt: u32 = 0;

        loop {
            attempt += 1;

            let send = build_request().send();
            let outcome = match header_timeout {
                Some(limit) => match tokio::time::timeout(limit, send).await {
                    Ok(outcome) => outcome,
                    Err(_) => {
                        return Err(AgentError::InternalError(format!(
                            "{} request timed out: the LLM API sent no response within {} seconds.",
                            label,
                            limit.as_secs()
                        )));
                    }
                },
                None => send.await,
            };

            match outcome {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        return Ok(response);
                    }

                    let retry_after = parse_retry_after(response.headers());
                    let body = response.text().await.unwrap_or_default();

                    match retry_delay(status.as_u16(), &body, retry_after, attempt, backoff) {
                        Some(delay) => {
                            let delay = delay + jitter(delay / 4);
                            tracing::warn!(
                                "{} API retryable status ({}). Retrying in {} ms (attempt {}/{})...",
                                label,
                                status,
                                delay.as_millis(),
                                attempt,
                                MAX_ATTEMPTS
                            );
                            sleep(delay).await;
                            backoff *= 2;
                        }
                        None => return Err(self.map_http_error(status, body, retry_after)),
                    }
                }
                Err(e) => {
                    // A request that ran into its deadline is not sent again: the next
                    // attempt would most likely just block for the same amount of time.
                    let deadline_hit = e.is_timeout() && !e.is_connect();
                    if attempt >= MAX_ATTEMPTS || deadline_hit {
                        return Err(AgentError::ApiError(e));
                    }
                    let delay = backoff + jitter(backoff / 4);
                    tracing::warn!(
                        "{} network error: {}. Retrying in {} ms (attempt {}/{})...",
                        label,
                        e,
                        delay.as_millis(),
                        attempt,
                        MAX_ATTEMPTS
                    );
                    sleep(delay).await;
                    backoff *= 2;
                }
            }
        }
    }

    pub async fn send_request(
        &self,
        messages: Vec<crate::memory::Message>,
        tools_schema: Option<Vec<Value>>,
    ) -> Result<Value> {
        if self.config.provider == "anthropic" {
            return self.send_anthropic_request(messages, tools_schema).await;
        }

        let payload = build_chat_payload(&self.config.model, &messages, tools_schema.as_deref(), false);

        let _permit = self.semaphore.acquire().await
            .map_err(|_| AgentError::InternalError("Failed to acquire semaphore".to_string()))?;

        let response = self
            .send_with_retry("Chat", None, || {
                let mut request_builder = self
                    .http_client
                    .post(&self.config.base_url)
                    .timeout(self.config.request_timeout);
                if let Some(key) = &self.config.api_key {
                    request_builder = request_builder.bearer_auth(key);
                }
                request_builder.json(&payload)
            })
            .await?;

        response
            .json()
            .await
            .map_err(|e| AgentError::InternalError(e.to_string()))
    }

    async fn send_anthropic_request(
        &self,
        messages: Vec<crate::memory::Message>,
        tools_schema: Option<Vec<Value>>,
    ) -> Result<Value> {
        let (system_prompt, anthropic_messages) = to_anthropic_messages(&messages);

        let mut payload = json!({
            "model": self.config.model,
            "messages": anthropic_messages,
            "max_tokens": ANTHROPIC_MAX_TOKENS
        });
        if !system_prompt.is_empty() {
            payload["system"] = json!(system_prompt);
        }

        if let Some(schemas) = tools_schema {
            if !schemas.is_empty() {
                payload["tools"] = json!(to_anthropic_tools(&schemas));
            }
        }

        let _permit = self.semaphore.acquire().await
            .map_err(|_| AgentError::InternalError("Failed to acquire semaphore".to_string()))?;

        let response = self
            .send_with_retry("Anthropic", None, || {
                let mut request_builder = self
                    .http_client
                    .post(&self.config.base_url)
                    .timeout(self.config.request_timeout)
                    .header("anthropic-version", "2023-06-01");
                if let Some(key) = &self.config.api_key {
                    request_builder = request_builder.header("x-api-key", key);
                }
                request_builder.json(&payload)
            })
            .await?;

        response
            .json()
            .await
            .map_err(|e| AgentError::InternalError(e.to_string()))
    }

    /// Converts the raw JSON of [`send_request`](Self::send_request) into an assistant
    /// message (OpenAI `choices[0].message` or Anthropic `content` blocks, depending on
    /// the provider). Tool calls always come back in the internal OpenAI format.
    pub fn parse_chat_response(&self, raw: &Value) -> Result<Message> {
        if self.config.provider == "anthropic" {
            message_from_anthropic_response(raw)
        } else {
            message_from_openai_response(raw)
        }
    }

    pub async fn send_stream_request(
        &self,
        messages: Vec<crate::memory::Message>,
        schemas: Option<Vec<serde_json::Value>>,
        callback: &Option<Box<dyn Fn(String) + Send + Sync>>,
    ) -> crate::error::Result<crate::memory::Message> {
        self.send_stream_request_with_metadata(messages, schemas, callback)
            .await
            .map(|(message, _)| message)
    }

    /// Like [`send_stream_request`](Self::send_stream_request), but also returns the
    /// response METADATA: every top-level field of the response (of its SSE events, or
    /// of a non-stream JSON body) that is not part of the OpenAI chat-completion format,
    /// as one JSON object (empty when there is none). A later event overwrites a field
    /// of an earlier one. This is how a local inference server hands extra signals
    /// (e.g. the uncertainty of a tool choice) to a [`crate::guard::ToolCallGuard`].
    /// Always empty for the Anthropic wire format.
    pub async fn send_stream_request_with_metadata(
        &self,
        messages: Vec<crate::memory::Message>,
        schemas: Option<Vec<serde_json::Value>>,
        callback: &Option<Box<dyn Fn(String) + Send + Sync>>,
    ) -> crate::error::Result<(crate::memory::Message, Value)> {
        if self.config.provider == "anthropic" {
            // No SSE support for the Anthropic wire format yet: run the non-stream request
            // and hand the finished text to the callback in one piece.
            let raw = self.send_anthropic_request(messages, schemas).await?;
            let message = message_from_anthropic_response(&raw)?;
            if let (Some(cb), Some(text)) = (callback, &message.content) {
                if !text.is_empty() {
                    cb(text.clone());
                }
            }
            return Ok((message, Value::Object(Default::default())));
        }

        let body = build_chat_payload(&self.config.model, &messages, schemas.as_deref(), true);

        let _permit = self.semaphore.acquire().await
            .map_err(|_| AgentError::InternalError("Failed to acquire semaphore".to_string()))?;

        let idle_timeout = self.config.stream_idle_timeout;

        let response = self
            .send_with_retry("Stream", Some(idle_timeout), || {
                let mut request_builder = self.http_client.post(&self.config.base_url);
                if let Some(key) = &self.config.api_key {
                    request_builder = request_builder.header("Authorization", format!("Bearer {}", key));
                }
                request_builder.json(&body)
            })
            .await?;

        let mut stream = response.bytes_stream();
        let mut lines = LineBuffer::default();
        let mut accumulator = StreamAccumulator::default();

        let stream_started = tokio::time::Instant::now();
        let total_timeout = self.config.stream_total_timeout;
        // Reset by PROGRESS only (a data event / a line of a non-SSE body), never by raw
        // bytes: a proxy that keeps sending `: keep-alive` comments while the upstream
        // hangs would otherwise keep the request (and the session lock) alive forever.
        let mut last_progress = stream_started;

        loop {
            let idle_left = idle_timeout.saturating_sub(last_progress.elapsed());
            let total_left = total_timeout.saturating_sub(stream_started.elapsed());
            let wait = idle_left.min(total_left);

            let next = match tokio::time::timeout(wait, stream.next()).await {
                Ok(next) => next,
                Err(_) if total_left <= idle_left => {
                    return Err(AgentError::InternalError(format!(
                        "Stream aborted: the LLM API response was still not complete after {} seconds (stream_total_timeout).{}",
                        total_timeout.as_secs(),
                        accumulator.partial_note()
                    )));
                }
                Err(_) => {
                    return Err(AgentError::InternalError(format!(
                        "Stream stalled: the LLM API sent no data for {} seconds.{}",
                        idle_timeout.as_secs(),
                        accumulator.partial_note()
                    )));
                }
            };
            let Some(chunk_result) = next else { break };
            let chunk = chunk_result.map_err(|e| {
                AgentError::InternalError(format!(
                    "Stream buffer error: {}.{}",
                    e,
                    accumulator.partial_note()
                ))
            })?;

            let progress_before = accumulator.progress_marker();
            for line in lines.push(&chunk) {
                if let Some(text) = accumulator.feed_line(&line)? {
                    if let Some(cb) = callback {
                        cb(text);
                    }
                }
            }
            if accumulator.progress_marker() != progress_before {
                last_progress = tokio::time::Instant::now();
            }
        }

        // The last line is not necessarily newline-terminated.
        if let Some(rest) = lines.finish() {
            if let Some(text) = accumulator.feed_line(&rest)? {
                if let Some(cb) = callback {
                    cb(text);
                }
            }
        }

        let outcome = accumulator.finish()?;
        if let (Some(cb), Some(text)) = (callback, outcome.undelivered_text) {
            cb(text);
        }
        Ok((outcome.message, Value::Object(outcome.metadata)))
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    match text.char_indices().nth(max_chars) {
        Some((cut, _)) => format!("{}... [truncated]", &text[..cut]),
        None => text.to_string(),
    }
}

// Cheap jitter without a RNG dependency; only has to de-synchronize parallel retries.
fn jitter(max: Duration) -> Duration {
    let max_ms = max.as_millis() as u64;
    if max_ms == 0 {
        return Duration::ZERO;
    }
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.subsec_nanos() as u64)
        .unwrap_or(0);
    Duration::from_millis(nanos % max_ms)
}

// Billing problems are reported as 429 as well, but waiting never fixes them.
fn is_quota_exhausted(body: &str) -> bool {
    let s = body.to_lowercase();
    s.contains("insufficient_quota") || s.contains("billing_hard_limit")
}

/// How long to wait before the next attempt, or `None` when the error must be returned.
fn retry_delay(
    status: u16,
    body: &str,
    retry_after: Option<Duration>,
    attempt: u32,
    backoff: Duration,
) -> Option<Duration> {
    let retryable = status == 429 || (500..=599).contains(&status);
    if !retryable || attempt >= MAX_ATTEMPTS || is_quota_exhausted(body) {
        return None;
    }
    match retry_after {
        Some(wait) if wait > MAX_RETRY_AFTER => None,
        Some(wait) => Some(wait),
        None => Some(backoff),
    }
}

fn parse_retry_after(headers: &reqwest::header::HeaderMap) -> Option<Duration> {
    if let Some(ms) = headers
        .get("retry-after-ms")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.trim().parse::<f64>().ok())
    {
        if ms.is_finite() && ms >= 0.0 {
            return Some(Duration::from_millis(ms as u64));
        }
    }
    headers
        .get(reqwest::header::RETRY_AFTER)
        .and_then(|v| v.to_str().ok())
        .and_then(|v| parse_retry_after_value(v, chrono::Utc::now()))
}

// `Retry-After` is either a number of seconds or an HTTP date.
fn parse_retry_after_value(value: &str, now: chrono::DateTime<chrono::Utc>) -> Option<Duration> {
    let value = value.trim();
    if let Ok(secs) = value.parse::<f64>() {
        if secs.is_finite() && secs >= 0.0 {
            return Some(Duration::from_millis((secs * 1000.0) as u64));
        }
        return None;
    }
    let date = chrono::DateTime::parse_from_rfc2822(value).ok()?;
    let millis = (date.with_timezone(&chrono::Utc) - now).num_milliseconds();
    Some(Duration::from_millis(millis.max(0) as u64))
}

// OpenAI-compatible request body. `tools` is only sent when there is at least one
// tool: an empty array is rejected with HTTP 400.
fn build_chat_payload(
    model: &str,
    messages: &[Message],
    schemas: Option<&[Value]>,
    stream: bool,
) -> Value {
    let mut messages_json = json!(messages);
    normalize_outgoing_tool_arguments(&mut messages_json);

    let mut payload = json!({
        "model": model,
        "messages": messages_json,
    });
    if stream {
        payload["stream"] = json!(true);
    }

    if let Some(schemas) = schemas {
        if !schemas.is_empty() {
            payload["tools"] = json!(schemas);
            if !stream {
                payload["tool_choice"] = json!("auto");
            }
        }
    }
    payload
}

// Histories written by older versions may contain `"arguments": ""`, which several
// providers reject as invalid JSON.
fn normalize_outgoing_tool_arguments(messages_json: &mut Value) {
    let Some(messages) = messages_json.as_array_mut() else { return };
    for message in messages {
        let Some(calls) = message.get_mut("tool_calls").and_then(|c| c.as_array_mut()) else {
            continue;
        };
        for call in calls {
            if let Some(function) = call.get_mut("function") {
                let normalized = normalize_arguments(function.get("arguments"));
                function["arguments"] = json!(normalized);
            }
        }
    }
}

// Tool call arguments as a JSON string; empty / missing / null arguments become "{}".
fn normalize_arguments(arguments: Option<&Value>) -> String {
    match arguments {
        Some(Value::String(s)) if s.trim().is_empty() => "{}".to_string(),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => "{}".to_string(),
        Some(other) => other.to_string(),
    }
}

fn message_from_openai_message(message: &Value) -> Message {
    let content = message
        .get("content")
        .and_then(|c| c.as_str())
        .map(|s| s.to_string());

    let tool_calls: Vec<Value> = message
        .get("tool_calls")
        .and_then(|tc| tc.as_array())
        .map(|calls| {
            calls
                .iter()
                .enumerate()
                .map(|(pos, call)| {
                    let id = call.get("id").and_then(|i| i.as_str()).unwrap_or_default();
                    let function = call.get("function");
                    json!({
                        "id": if id.is_empty() { format!("call_local_{}", pos) } else { id.to_string() },
                        "type": "function",
                        "function": {
                            "name": function.and_then(|f| f.get("name")).and_then(|n| n.as_str()).unwrap_or_default(),
                            "arguments": normalize_arguments(function.and_then(|f| f.get("arguments")))
                        }
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    if tool_calls.is_empty() {
        Message {
            role: Role::Assistant,
            content: Some(content.unwrap_or_default()),
            tool_calls: None,
            tool_call_id: None,
        }
    } else {
        Message {
            role: Role::Assistant,
            content: content.filter(|c| !c.trim().is_empty()),
            tool_calls: Some(json!(tool_calls)),
            tool_call_id: None,
        }
    }
}

fn message_from_openai_response(raw: &Value) -> Result<Message> {
    if let Some(err) = raw.get("error").filter(|e| !e.is_null()) {
        return Err(AgentError::InternalError(format!("API stream error: {}", err)));
    }
    match raw["choices"][0].get("message") {
        Some(message) if message.is_object() => Ok(message_from_openai_message(message)),
        _ => Err(AgentError::InternalError(format!(
            "The LLM API response contains no 'choices[0].message': {}",
            truncate_chars(&raw.to_string(), 500)
        ))),
    }
}

// OpenAI tool schema ({"type":"function","function":{name, description, parameters}})
// -> Anthropic tool definition ({name, description, input_schema}).
fn to_anthropic_tools(schemas: &[Value]) -> Vec<Value> {
    schemas
        .iter()
        .map(|schema| {
            let function = schema.get("function").unwrap_or(schema);
            let input_schema = function
                .get("parameters")
                .or_else(|| function.get("input_schema"))
                .filter(|p| p.is_object())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            json!({
                "name": function.get("name").and_then(|n| n.as_str()).unwrap_or_default(),
                "description": function.get("description").and_then(|d| d.as_str()).unwrap_or_default(),
                "input_schema": input_schema
            })
        })
        .collect()
}

// Internal history -> Anthropic `system` + `messages`:
// - assistant `tool_calls` become `tool_use` blocks, `tool` messages become `tool_result`
//   blocks; consecutive messages of one role are merged, so all results of a turn end
//   up in the single user message that has to follow the `tool_use` message,
// - empty text blocks are not allowed and therefore skipped.
fn to_anthropic_messages(messages: &[Message]) -> (String, Vec<Value>) {
    let system_prompt = messages
        .iter()
        .filter(|m| m.role == Role::System)
        .filter_map(|m| m.content.clone())
        .filter(|c| !c.trim().is_empty())
        .collect::<Vec<String>>()
        .join("\n\n");

    let mut converted: Vec<(&'static str, Vec<Value>)> = Vec::new();

    for m in messages.iter().filter(|m| m.role != Role::System) {
        let text = m.content.as_deref().unwrap_or_default();
        let mut blocks: Vec<Value> = Vec::new();

        let role = match m.role {
            Role::Tool => {
                blocks.push(json!({
                    "type": "tool_result",
                    "tool_use_id": m.tool_call_id.clone().unwrap_or_default(),
                    "content": if text.is_empty() { "(no output)" } else { text }
                }));
                "user"
            }
            Role::Assistant => {
                if !text.trim().is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                if let Some(calls) = m.tool_calls.as_ref().and_then(|tc| tc.as_array()) {
                    for call in calls {
                        let arguments = normalize_arguments(call["function"].get("arguments"));
                        let input = serde_json::from_str::<Value>(&arguments)
                            .ok()
                            .filter(|v| v.is_object())
                            .unwrap_or_else(|| json!({}));
                        blocks.push(json!({
                            "type": "tool_use",
                            "id": call["id"].as_str().unwrap_or_default(),
                            "name": call["function"]["name"].as_str().unwrap_or_default(),
                            "input": input
                        }));
                    }
                }
                "assistant"
            }
            _ => {
                if !text.trim().is_empty() {
                    blocks.push(json!({"type": "text", "text": text}));
                }
                "user"
            }
        };

        if blocks.is_empty() {
            continue;
        }
        match converted.last_mut() {
            Some((last_role, last_blocks)) if *last_role == role => last_blocks.extend(blocks),
            _ => converted.push((role, blocks)),
        }
    }

    // The first message has to be a user message.
    if matches!(converted.first(), Some((role, _)) if *role != "user") {
        converted.insert(
            0,
            ("user", vec![json!({"type": "text", "text": "(conversation continues)"})]),
        );
    }

    let anthropic_messages = converted
        .into_iter()
        .map(|(role, blocks)| json!({"role": role, "content": blocks}))
        .collect();

    (system_prompt, anthropic_messages)
}

// Anthropic response (`content` blocks) -> internal assistant message.
fn message_from_anthropic_response(raw: &Value) -> Result<Message> {
    if raw.get("type").and_then(|t| t.as_str()) == Some("error") || raw.get("error").is_some_and(|e| !e.is_null()) {
        return Err(AgentError::InternalError(format!(
            "API stream error: {}",
            raw.get("error").unwrap_or(raw)
        )));
    }

    let blocks = raw.get("content").and_then(|c| c.as_array()).ok_or_else(|| {
        AgentError::InternalError(format!(
            "The Anthropic response contains no 'content' blocks: {}",
            truncate_chars(&raw.to_string(), 500)
        ))
    })?;

    let mut text = String::new();
    let mut tool_calls: Vec<Value> = Vec::new();
    for block in blocks {
        match block.get("type").and_then(|t| t.as_str()) {
            Some("text") => text.push_str(block.get("text").and_then(|t| t.as_str()).unwrap_or_default()),
            Some("tool_use") => {
                let input = block.get("input").filter(|i| i.is_object()).cloned().unwrap_or_else(|| json!({}));
                tool_calls.push(json!({
                    "id": block.get("id").and_then(|i| i.as_str()).unwrap_or_default(),
                    "type": "function",
                    "function": {
                        "name": block.get("name").and_then(|n| n.as_str()).unwrap_or_default(),
                        "arguments": input.to_string()
                    }
                }));
            }
            // thinking & co. are not part of the visible answer
            _ => {}
        }
    }

    let stop_reason = raw.get("stop_reason").and_then(|s| s.as_str()).unwrap_or("unknown");
    if stop_reason == "max_tokens" {
        tracing::warn!("The Anthropic response was cut off at max_tokens ({}).", ANTHROPIC_MAX_TOKENS);
    }

    if tool_calls.is_empty() {
        if text.trim().is_empty() {
            return Err(AgentError::InternalError(format!(
                "The LLM returned an empty response (stop_reason: {}).",
                stop_reason
            )));
        }
        Ok(Message {
            role: Role::Assistant,
            content: Some(text),
            tool_calls: None,
            tool_call_id: None,
        })
    } else {
        Ok(Message {
            role: Role::Assistant,
            content: if text.trim().is_empty() { None } else { Some(text) },
            tool_calls: Some(json!(tool_calls)),
            tool_call_id: None,
        })
    }
}

// Top-level fields of an OpenAI chat-completion response / chunk. Everything else is
// provider- or server-specific metadata.
const STANDARD_RESPONSE_FIELDS: &[&str] = &[
    "id",
    "object",
    "created",
    "model",
    "choices",
    "usage",
    "system_fingerprint",
    "service_tier",
    "error",
];

fn collect_metadata(json: &Value, into: &mut serde_json::Map<String, Value>) {
    if let Some(object) = json.as_object() {
        for (key, value) in object {
            if !STANDARD_RESPONSE_FIELDS.contains(&key.as_str()) {
                into.insert(key.clone(), value.clone());
            }
        }
    }
}

// Splits the byte stream into lines; a multi-byte character can never be torn apart
// because the split happens on b'\n' only.
#[derive(Default)]
struct LineBuffer {
    bytes: Vec<u8>,
}

impl LineBuffer {
    fn push(&mut self, chunk: &[u8]) -> Vec<String> {
        self.bytes.extend_from_slice(chunk);
        let mut lines = Vec::new();
        while let Some(newline_pos) = self.bytes.iter().position(|&b| b == b'\n') {
            let line_bytes: Vec<u8> = self.bytes.drain(..=newline_pos).collect();
            lines.push(String::from_utf8_lossy(&line_bytes).into_owned());
        }
        lines
    }

    // Whatever is left after the stream ended (body without a trailing newline).
    fn finish(self) -> Option<String> {
        if self.bytes.iter().all(|b| b.is_ascii_whitespace()) {
            None
        } else {
            Some(String::from_utf8_lossy(&self.bytes).into_owned())
        }
    }
}

#[derive(Default)]
struct ToolCallDraft {
    id: String,
    name: String,
    arguments: String,
}

impl ToolCallDraft {
    fn arguments_complete(&self) -> bool {
        !self.arguments.trim().is_empty()
            && serde_json::from_str::<Value>(&self.arguments).is_ok()
    }

    // Without ids, a delta that carries a name starts a NEW call when this draft
    // already has a different name, or has complete arguments and more arrive.
    fn starts_new_call(&self, name: Option<&str>, has_arguments: bool) -> bool {
        match name {
            Some(new_name) if !self.name.is_empty() => {
                if self.arguments.trim().is_empty() {
                    self.name != new_name
                } else {
                    // A repeated name without arguments is just a chatty continuation.
                    self.arguments_complete() && (self.name != new_name || has_arguments)
                }
            }
            _ => false,
        }
    }
}

struct StreamOutcome {
    message: Message,
    // Non-standard top-level fields of the response (see `collect_metadata`).
    metadata: serde_json::Map<String, Value>,
    // Text that was NOT forwarded to the stream callback yet (non-SSE fallback).
    undelivered_text: Option<String>,
}

// Pure (network-free) assembly of an OpenAI-compatible SSE stream.
#[derive(Default)]
struct StreamAccumulator {
    full_text: String,
    tool_calls: Vec<ToolCallDraft>,
    // provider `index` -> position in `tool_calls`
    index_slots: HashMap<u64, usize>,
    data_events: usize,
    finish_reason: Option<String>,
    error_event_pending: bool,
    // Lines of a body that is not SSE at all (plain JSON answer / error).
    non_sse_body: String,
    metadata: serde_json::Map<String, Value>,
}

impl StreamAccumulator {
    // Changes whenever the body made progress: a data event or a line of a non-SSE
    // body. Comments, blank lines and `event:` / `id:` / `retry:` fields do not count.
    fn progress_marker(&self) -> (usize, usize) {
        (self.data_events, self.non_sse_body.len())
    }

    fn partial_note(&self) -> String {
        if self.full_text.is_empty() {
            String::new()
        } else {
            format!(
                " {} characters of the answer had already been streamed; the partial answer was discarded.",
                self.full_text.chars().count()
            )
        }
    }

    /// Processes one line of the body. Returns the text delta that has to be
    /// forwarded to the stream callback, if any.
    fn feed_line(&mut self, line: &str) -> Result<Option<String>> {
        let trimmed = line.trim();

        if trimmed.is_empty() || trimmed.starts_with(':') {
            return Ok(None);
        }

        if let Some(event_str) = trimmed.strip_prefix("event:") {
            if event_str.trim() == "error" {
                tracing::warn!("The server sent an SSE error event; reading the error details...");
                self.error_event_pending = true;
            }
            return Ok(None);
        }
        if trimmed.starts_with("id:") || trimmed.starts_with("retry:") {
            return Ok(None);
        }

        if let Some(data_str) = trimmed.strip_prefix("data:") {
            let data = data_str.trim();
            if data == "[DONE]" {
                return Ok(None);
            }

            return match serde_json::from_str::<Value>(data) {
                Ok(json) => self.feed_event(&json),
                Err(_) if self.error_event_pending => Err(AgentError::InternalError(format!(
                    "API stream error: {}",
                    data
                ))),
                Err(e) => {
                    tracing::warn!(
                        "Could not parse the incoming stream chunk: {}. Data: {}",
                        e,
                        truncate_chars(data, 500)
                    );
                    Ok(None)
                }
            };
        }

        if trimmed.starts_with('{') {
            if let Ok(err_json) = serde_json::from_str::<Value>(trimmed) {
                if err_json.get("error").is_some_and(|e| !e.is_null()) {
                    return Err(AgentError::InternalError(format!(
                        "Hidden stream error detected: {}",
                        err_json
                    )));
                }
            }
        }

        // Not SSE: may be a (pretty-printed) JSON body, evaluated as a whole in `finish`.
        self.non_sse_body.push_str(line);
        if !line.ends_with('\n') {
            self.non_sse_body.push('\n');
        }
        Ok(None)
    }

    fn feed_event(&mut self, json: &Value) -> Result<Option<String>> {
        if let Some(err) = json.get("error").filter(|e| !e.is_null()) {
            return Err(AgentError::InternalError(format!("API stream error: {}", err)));
        }
        if self.error_event_pending {
            return Err(AgentError::InternalError(format!("API stream error: {}", json)));
        }

        self.data_events += 1;
        collect_metadata(json, &mut self.metadata);

        let Some(choice) = json.get("choices").and_then(|c| c.as_array()).and_then(|c| c.first()) else {
            return Ok(None);
        };

        if let Some(reason) = choice.get("finish_reason").and_then(|r| r.as_str()) {
            self.finish_reason = Some(reason.to_string());
        }

        let Some(delta) = choice.get("delta") else {
            return Ok(None);
        };

        if let Some(tc_array) = delta.get("tool_calls").and_then(|tc| tc.as_array()) {
            for tc in tc_array {
                self.merge_tool_call_delta(tc);
            }
        }

        match delta.get("content").and_then(|c| c.as_str()) {
            Some(content) if !content.is_empty() => {
                self.full_text.push_str(content);
                Ok(Some(content.to_string()))
            }
            _ => Ok(None),
        }
    }

    fn open_slot(&mut self) -> usize {
        self.tool_calls.push(ToolCallDraft::default());
        self.tool_calls.len() - 1
    }

    // Decides which call a delta belongs to. `index` is the primary key, but some
    // providers omit it (Gemini) or send 0 for every call, so a CHANGED id always
    // starts a new call, and without an id a new name does.
    fn resolve_slot(&mut self, index: Option<u64>, id: Option<&str>, name: Option<&str>, has_arguments: bool) -> usize {
        match index {
            Some(idx) => {
                if let Some(&pos) = self.index_slots.get(&idx) {
                    let existing = &self.tool_calls[pos];
                    let id_changed =
                        matches!(id, Some(new_id) if !existing.id.is_empty() && existing.id != new_id);
                    // Same index and no ids at all: only the name can tell two calls apart.
                    let new_call_without_ids = id.is_none()
                        && existing.id.is_empty()
                        && existing.starts_new_call(name, has_arguments);
                    if !id_changed && !new_call_without_ids {
                        return pos;
                    }
                }
                let pos = self.open_slot();
                self.index_slots.insert(idx, pos);
                pos
            }
            None => {
                if let Some(new_id) = id {
                    if let Some(pos) = self.tool_calls.iter().rposition(|c| c.id == new_id) {
                        return pos;
                    }
                    return self.open_slot();
                }
                let Some(last) = self.tool_calls.len().checked_sub(1) else {
                    return self.open_slot();
                };
                if self.tool_calls[last].starts_new_call(name, has_arguments) {
                    self.open_slot()
                } else {
                    last
                }
            }
        }
    }

    fn merge_tool_call_delta(&mut self, tc: &Value) {
        let index = tc.get("index").and_then(|i| i.as_u64());
        let id = tc.get("id").and_then(|i| i.as_str()).filter(|s| !s.is_empty());
        let function = tc.get("function");
        let name = function
            .and_then(|f| f.get("name"))
            .and_then(|n| n.as_str())
            .filter(|s| !s.is_empty());
        let arguments = function.and_then(|f| f.get("arguments")).filter(|a| !a.is_null());
        let has_arguments = match arguments {
            Some(Value::String(s)) => !s.is_empty(),
            Some(_) => true,
            None => false,
        };

        let pos = self.resolve_slot(index, id, name, has_arguments);
        let entry = &mut self.tool_calls[pos];

        // id and name arrive once (some servers repeat them in every chunk): never glue duplicates.
        if let Some(id) = id {
            if entry.id.is_empty() {
                entry.id = id.to_string();
            }
        }
        if let Some(name) = name {
            if entry.name.is_empty() {
                entry.name = name.to_string();
            } else if entry.name != name {
                entry.name.push_str(name);
            }
        }
        match arguments {
            Some(Value::String(fragment)) => entry.arguments.push_str(fragment),
            // Non-standard: arguments delivered as a JSON object instead of a string.
            Some(other) if entry.arguments.is_empty() => entry.arguments = other.to_string(),
            _ => {}
        }
    }

    fn finish(self) -> Result<StreamOutcome> {
        if self.data_events == 0 {
            return self.finish_non_sse();
        }

        if !self.tool_calls.is_empty() {
            let tc_json: Vec<Value> = self
                .tool_calls
                .into_iter()
                .enumerate()
                .map(|(pos, call)| {
                    let tc_id = if call.id.is_empty() {
                        format!("call_local_{}", pos)
                    } else {
                        call.id
                    };
                    json!({
                        "id": tc_id,
                        "type": "function",
                        "function": {
                            "name": call.name,
                            "arguments": normalize_arguments(Some(&Value::String(call.arguments)))
                        }
                    })
                })
                .collect();

            return Ok(StreamOutcome {
                message: Message {
                    role: Role::Assistant,
                    content: if self.full_text.trim().is_empty() {
                        None
                    } else {
                        Some(self.full_text)
                    },
                    tool_calls: Some(json!(tc_json)),
                    tool_call_id: None,
                },
                metadata: self.metadata,
                undelivered_text: None,
            });
        }

        let finish_reason = self.finish_reason.as_deref();
        if self.full_text.trim().is_empty() && finish_reason != Some("stop") {
            return Err(AgentError::InternalError(format!(
                "The LLM returned an empty response (finish_reason: {}).",
                finish_reason.unwrap_or("none")
            )));
        }
        if matches!(finish_reason, Some("length") | Some("content_filter")) {
            tracing::warn!(
                "The LLM answer is incomplete (finish_reason: {}).",
                finish_reason.unwrap_or_default()
            );
        }

        Ok(StreamOutcome {
            message: Message {
                role: Role::Assistant,
                content: Some(self.full_text),
                tool_calls: None,
                tool_call_id: None,
            },
            metadata: self.metadata,
            undelivered_text: None,
        })
    }

    // HTTP 200 without a single SSE event: the server ignored `stream: true` (plain
    // chat.completion JSON), sent a JSON error, or sent nothing at all.
    fn finish_non_sse(self) -> Result<StreamOutcome> {
        let body = self.non_sse_body.trim();
        if body.is_empty() {
            return Err(AgentError::InternalError(
                "The LLM API returned an empty response body (no SSE events).".to_string(),
            ));
        }

        let json = serde_json::from_str::<Value>(body).map_err(|_| {
            AgentError::InternalError(format!(
                "Unexpected non-SSE response from the LLM API: {}",
                truncate_chars(body, 500)
            ))
        })?;

        if let Some(err) = json.get("error").filter(|e| !e.is_null()) {
            return Err(AgentError::InternalError(format!(
                "Hidden stream error detected: {}",
                err
            )));
        }

        let message = message_from_openai_response(&json)?;
        if message.tool_calls.is_none() && message.content.as_deref().unwrap_or_default().trim().is_empty() {
            return Err(AgentError::InternalError(
                "The LLM returned an empty response (non-stream body).".to_string(),
            ));
        }
        let undelivered_text = message.content.clone().filter(|c| !c.is_empty());
        let mut metadata = serde_json::Map::new();
        collect_metadata(&json, &mut metadata);
        Ok(StreamOutcome {
            message,
            metadata,
            undelivered_text,
        })
    }
}

// Local mock of an OpenAI-compatible / Anthropic endpoint for the unit tests of the
// client and the agent loop (plain TCP on 127.0.0.1, no network, no Redis).
#[cfg(test)]
pub(crate) mod mock_llm {
    use serde_json::{json, Value};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    pub(crate) struct MockResponse {
        pub status: u16,
        pub headers: Vec<(String, String)>,
        pub body: String,
        // pause before the response head is sent
        pub delay: Duration,
        // send the body in pieces of N bytes with a pause in front of every piece
        pub chunking: Option<(usize, Duration)>,
    }

    pub(crate) struct MockLlm {
        pub url: String,
        requests: Arc<std::sync::Mutex<Vec<(String, Value)>>>,
    }

    impl MockLlm {
        /// JSON bodies of all requests received so far.
        pub fn requests(&self) -> Vec<Value> {
            self.requests.lock().unwrap().iter().map(|(_, body)| body.clone()).collect()
        }

        /// Lower-cased request heads (request line + headers).
        pub fn request_heads(&self) -> Vec<String> {
            self.requests.lock().unwrap().iter().map(|(head, _)| head.clone()).collect()
        }
    }

    pub(crate) fn sse(events: &[Value]) -> String {
        let mut body = String::new();
        for e in events {
            body.push_str(&format!("data: {}\n\n", e));
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    pub(crate) fn raw(status: u16, body: &str) -> MockResponse {
        MockResponse {
            status,
            headers: Vec::new(),
            body: body.to_string(),
            delay: Duration::ZERO,
            chunking: None,
        }
    }

    pub(crate) fn answer(text: &str) -> MockResponse {
        raw(
            200,
            &sse(&[
                json!({"choices": [{"delta": {"content": text}}]}),
                json!({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
            ]),
        )
    }

    pub(crate) fn answer_after(text: &str, delay: Duration) -> MockResponse {
        MockResponse {
            delay,
            ..answer(text)
        }
    }

    pub(crate) fn tool_call(id: &str, name: &str, arguments: &str) -> MockResponse {
        raw(
            200,
            &sse(&[
                json!({"choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": arguments}}
                ]}}]}),
                json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
            ]),
        )
    }

    pub(crate) fn http_error(status: u16, body: &str) -> MockResponse {
        raw(status, body)
    }

    // Serves the given responses in order (the last one is repeated) and records every request.
    pub(crate) async fn spawn_mock(responses: Vec<MockResponse>) -> MockLlm {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/chat/completions", listener.local_addr().unwrap());
        let requests = Arc::new(std::sync::Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let responses = Arc::new(responses);
        let served = Arc::new(AtomicUsize::new(0));

        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { break };
                let recorded = recorded.clone();
                let responses = responses.clone();
                let served = served.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut tmp = [0u8; 8192];
                    let (head, body) = loop {
                        let n = socket.read(&mut tmp).await.unwrap_or(0);
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&tmp[..n]);
                        let Some(header_end) = buf.windows(4).position(|w| w == b"\r\n\r\n") else {
                            continue;
                        };
                        let head = String::from_utf8_lossy(&buf[..header_end]).to_lowercase();
                        let content_length = head
                            .lines()
                            .find_map(|l| l.strip_prefix("content-length:"))
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .unwrap_or(0);
                        if buf.len() >= header_end + 4 + content_length {
                            break (head, buf[header_end + 4..header_end + 4 + content_length].to_vec());
                        }
                    };
                    recorded
                        .lock()
                        .unwrap()
                        .push((head, serde_json::from_slice::<Value>(&body).unwrap_or(Value::Null)));

                    let n = served.fetch_add(1, Ordering::SeqCst);
                    let response = &responses[n.min(responses.len() - 1)];
                    tokio::time::sleep(response.delay).await;

                    let mut head = format!(
                        "HTTP/1.1 {} X\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n",
                        response.status,
                        response.body.len()
                    );
                    for (name, value) in &response.headers {
                        head.push_str(&format!("{}: {}\r\n", name, value));
                    }
                    head.push_str("\r\n");
                    let _ = socket.write_all(head.as_bytes()).await;

                    match response.chunking {
                        Some((size, pause)) => {
                            for piece in response.body.as_bytes().chunks(size.max(1)) {
                                tokio::time::sleep(pause).await;
                                if socket.write_all(piece).await.is_err() {
                                    return;
                                }
                                let _ = socket.flush().await;
                            }
                        }
                        None => {
                            let _ = socket.write_all(response.body.as_bytes()).await;
                        }
                    }
                    let _ = socket.shutdown().await;
                });
            }
        });

        MockLlm { url, requests }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Runs a whole body through LineBuffer + StreamAccumulator, split into chunks of
    // `chunk_size` bytes, and returns (message, text seen by the callback).
    fn run_stream(body: &str, chunk_size: usize) -> Result<(Message, String)> {
        let mut lines = LineBuffer::default();
        let mut acc = StreamAccumulator::default();
        let mut streamed = String::new();

        for chunk in body.as_bytes().chunks(chunk_size.max(1)) {
            for line in lines.push(chunk) {
                if let Some(text) = acc.feed_line(&line)? {
                    streamed.push_str(&text);
                }
            }
        }
        if let Some(rest) = lines.finish() {
            if let Some(text) = acc.feed_line(&rest)? {
                streamed.push_str(&text);
            }
        }
        let outcome = acc.finish()?;
        if let Some(text) = outcome.undelivered_text {
            streamed.push_str(&text);
        }
        Ok((outcome.message, streamed))
    }

    fn sse(events: &[Value]) -> String {
        let mut body = String::new();
        for e in events {
            body.push_str(&format!("data: {}\n\n", e));
        }
        body.push_str("data: [DONE]\n\n");
        body
    }

    fn text_delta(text: &str) -> Value {
        json!({"choices": [{"index": 0, "delta": {"content": text}}]})
    }

    fn stop(reason: &str) -> Value {
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": reason}]})
    }

    fn tool_delta(tc: Value) -> Value {
        json!({"choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]})
    }

    fn calls(message: &Message) -> Vec<(String, String, String)> {
        message
            .tool_calls
            .as_ref()
            .and_then(|tc| tc.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|c| {
                        (
                            c["id"].as_str().unwrap().to_string(),
                            c["function"]["name"].as_str().unwrap().to_string(),
                            c["function"]["arguments"].as_str().unwrap().to_string(),
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }

    #[test]
    fn text_stream_survives_any_chunking_including_multibyte_characters() {
        let body = sse(&[text_delta("Merhaba "), text_delta("dünya, "), text_delta("çığ 🚀"), stop("stop")]);
        for chunk_size in [1, 2, 3, 7, 64, 4096] {
            let (message, streamed) = run_stream(&body, chunk_size).unwrap();
            assert_eq!(message.content.as_deref(), Some("Merhaba dünya, çığ 🚀"), "chunk {}", chunk_size);
            assert_eq!(streamed, "Merhaba dünya, çığ 🚀");
            assert!(message.tool_calls.is_none());
        }
    }

    #[test]
    fn trailing_line_without_newline_is_processed() {
        let body = format!("data: {}\n\ndata: {}", text_delta("Hel"), text_delta("lo"));
        // no finish_reason and no trailing newline: the text must still be complete
        let (message, streamed) = run_stream(&body, 5).unwrap();
        assert_eq!(message.content.as_deref(), Some("Hello"));
        assert_eq!(streamed, "Hello");
    }

    #[test]
    fn json_error_body_without_newline_is_an_error() {
        let err = run_stream(r#"{"error":{"message":"model overloaded"}}"#, 16).unwrap_err();
        assert!(err.to_string().contains("model overloaded"), "{}", err);

        let pretty = "{\n  \"error\": {\n    \"message\": \"model overloaded\"\n  }\n}";
        let err = run_stream(pretty, 16).unwrap_err();
        assert!(err.to_string().contains("model overloaded"), "{}", err);
    }

    #[test]
    fn plain_chat_completion_body_is_used_and_delivered_once() {
        let body = json!({
            "id": "x", "object": "chat.completion",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}]
        });
        for text in [body.to_string(), serde_json::to_string_pretty(&body).unwrap()] {
            let (message, streamed) = run_stream(&text, 9).unwrap();
            assert_eq!(message.content.as_deref(), Some("Hello!"));
            assert_eq!(streamed, "Hello!");
        }

        let with_tool = json!({
            "choices": [{"message": {"role": "assistant", "content": null, "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": ""}}
            ]}}]
        });
        let (message, streamed) = run_stream(&with_tool.to_string(), 32).unwrap();
        assert_eq!(calls(&message), vec![("call_1".to_string(), "get_time".to_string(), "{}".to_string())]);
        assert!(message.content.is_none());
        assert!(streamed.is_empty());
    }

    #[test]
    fn nothing_parsed_is_an_error_not_an_empty_answer() {
        assert!(run_stream("", 8).is_err());
        assert!(run_stream("\n\n", 8).is_err());
        assert!(run_stream("data: [DONE]\n\n", 8).is_err());
        assert!(run_stream("<html>502 Bad Gateway</html>", 8).is_err());
        assert!(run_stream(": keep-alive\n\n", 8).is_err());
    }

    #[test]
    fn empty_answer_is_only_accepted_with_finish_reason_stop() {
        let filtered = sse(&[json!({"choices": [{"delta": {"role": "assistant"}}]}), stop("content_filter")]);
        let err = run_stream(&filtered, 64).unwrap_err();
        assert!(err.to_string().contains("content_filter"), "{}", err);

        let no_choices = sse(&[json!({"choices": []})]);
        assert!(run_stream(&no_choices, 64).is_err());

        let stopped = sse(&[json!({"choices": [{"delta": {"role": "assistant", "content": ""}}]}), stop("stop")]);
        let (message, streamed) = run_stream(&stopped, 64).unwrap();
        assert_eq!(message.content.as_deref(), Some(""));
        assert!(streamed.is_empty());
    }

    #[test]
    fn in_stream_errors_are_returned() {
        let body = format!(
            "data: {}\n\ndata: {}\n\n",
            text_delta("par"),
            json!({"error": {"message": "boom", "code": "tool_use_failed"}})
        );
        let err = run_stream(&body, 11).unwrap_err();
        assert!(err.to_string().contains("API stream error"), "{}", err);
        assert!(err.is_healable_tool_format_error());

        let event_error = "event: error\ndata: {\"type\":\"overloaded\",\"message\":\"busy\"}\n\n";
        let err = run_stream(event_error, 11).unwrap_err();
        assert!(err.to_string().contains("busy"), "{}", err);

        let hidden = format!("data: {}\n\n{}\n", text_delta("x"), json!({"error": {"message": "late failure"}}));
        let err = run_stream(&hidden, 13).unwrap_err();
        assert!(err.to_string().contains("late failure"), "{}", err);
    }

    #[test]
    fn standard_indexed_tool_call_fragments_are_merged() {
        let body = sse(&[
            tool_delta(json!({"index": 0, "id": "call_a", "type": "function", "function": {"name": "get_weather", "arguments": ""}})),
            tool_delta(json!({"index": 0, "function": {"arguments": "{\"city\":"}})),
            tool_delta(json!({"index": 1, "id": "call_b", "type": "function", "function": {"name": "get_time", "arguments": ""}})),
            tool_delta(json!({"index": 0, "function": {"arguments": "\"Ankara\"}"}})),
            tool_delta(json!({"index": 1, "function": {"arguments": "{}"}})),
            stop("tool_calls"),
        ]);
        for chunk_size in [1, 17, 4096] {
            let (message, _) = run_stream(&body, chunk_size).unwrap();
            assert_eq!(
                calls(&message),
                vec![
                    ("call_a".to_string(), "get_weather".to_string(), "{\"city\":\"Ankara\"}".to_string()),
                    ("call_b".to_string(), "get_time".to_string(), "{}".to_string()),
                ]
            );
            assert!(message.content.is_none());
        }
    }

    #[test]
    fn calls_without_index_are_not_glued_together() {
        // Audited repro (Gemini OpenAI-compat): two complete calls, no `index`.
        let body = sse(&[
            tool_delta(json!({"id": "call_a", "type": "function", "function": {"name": "alpha", "arguments": "{\"x\":\"1\"}"}})),
            tool_delta(json!({"id": "call_b", "type": "function", "function": {"name": "beta", "arguments": "{\"x\":\"2\"}"}})),
            stop("tool_calls"),
        ]);
        let (message, _) = run_stream(&body, 23).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_a".to_string(), "alpha".to_string(), "{\"x\":\"1\"}".to_string()),
                ("call_b".to_string(), "beta".to_string(), "{\"x\":\"2\"}".to_string()),
            ]
        );

        // No index AND no id: the name is the boundary, local ids are generated.
        let body = sse(&[
            tool_delta(json!({"function": {"name": "alpha", "arguments": "{\"x\":\"1\"}"}})),
            tool_delta(json!({"function": {"name": "alpha", "arguments": "{\"x\":\"2\"}"}})),
            tool_delta(json!({"function": {"name": "get_time", "arguments": ""}})),
            tool_delta(json!({"function": {"name": "beta", "arguments": "{}"}})),
        ]);
        let (message, _) = run_stream(&body, 4096).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_local_0".to_string(), "alpha".to_string(), "{\"x\":\"1\"}".to_string()),
                ("call_local_1".to_string(), "alpha".to_string(), "{\"x\":\"2\"}".to_string()),
                ("call_local_2".to_string(), "get_time".to_string(), "{}".to_string()),
                ("call_local_3".to_string(), "beta".to_string(), "{}".to_string()),
            ]
        );
    }

    #[test]
    fn duplicated_index_uses_the_id_change_as_boundary() {
        let body = sse(&[
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "alpha", "arguments": "{\"x\""}})),
            tool_delta(json!({"index": 0, "function": {"arguments": ":1}"}})),
            tool_delta(json!({"index": 0, "id": "call_b", "function": {"name": "beta", "arguments": "{\"y\""}})),
            tool_delta(json!({"index": 0, "function": {"arguments": ":2}"}})),
        ]);
        let (message, _) = run_stream(&body, 4096).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_a".to_string(), "alpha".to_string(), "{\"x\":1}".to_string()),
                ("call_b".to_string(), "beta".to_string(), "{\"y\":2}".to_string()),
            ]
        );
    }

    #[test]
    fn same_index_without_ids_uses_the_name_as_boundary() {
        // Servers that send `index: 0` for every call and no id at all.
        let body = sse(&[
            tool_delta(json!({"index": 0, "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}})),
            tool_delta(json!({"index": 0, "function": {"name": "get_time", "arguments": "{\"tz\":\"UTC\"}"}})),
        ]);
        let (message, _) = run_stream(&body, 4096).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_local_0".to_string(), "get_weather".to_string(), "{\"city\":\"Paris\"}".to_string()),
                ("call_local_1".to_string(), "get_time".to_string(), "{\"tz\":\"UTC\"}".to_string()),
            ]
        );

        // The same tool twice, plus fragments that follow the second call.
        let body = sse(&[
            tool_delta(json!({"index": 0, "id": "", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}})),
            tool_delta(json!({"index": 0, "id": "", "function": {"name": "get_weather", "arguments": "{\"city\":"}})),
            tool_delta(json!({"index": 0, "function": {"arguments": "\"London\"}"}})),
        ]);
        let (message, _) = run_stream(&body, 4096).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_local_0".to_string(), "get_weather".to_string(), "{\"city\":\"Paris\"}".to_string()),
                ("call_local_1".to_string(), "get_weather".to_string(), "{\"city\":\"London\"}".to_string()),
            ]
        );
    }

    #[test]
    fn repeated_id_and_name_are_not_appended() {
        let with_index = sse(&[
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "get_weather", "arguments": "{\"city\":"}})),
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "get_weather", "arguments": "\"Izmir\"}"}})),
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "get_weather", "arguments": ""}})),
        ]);
        let without_index = sse(&[
            tool_delta(json!({"id": "call_a", "function": {"name": "get_weather", "arguments": "{\"city\":"}})),
            tool_delta(json!({"id": "call_a", "function": {"name": "get_weather", "arguments": "\"Izmir\"}"}})),
        ]);
        let anonymous = sse(&[
            tool_delta(json!({"function": {"name": "get_weather", "arguments": "{\"city\":"}})),
            tool_delta(json!({"function": {"name": "get_weather", "arguments": "\"Izmir\"}"}})),
            tool_delta(json!({"function": {"name": "get_weather", "arguments": ""}})),
        ]);
        for (body, id) in [(with_index, "call_a"), (without_index, "call_a"), (anonymous, "call_local_0")] {
            let (message, _) = run_stream(&body, 4096).unwrap();
            assert_eq!(
                calls(&message),
                vec![(id.to_string(), "get_weather".to_string(), "{\"city\":\"Izmir\"}".to_string())]
            );
        }
    }

    #[test]
    fn empty_and_object_arguments_are_normalized() {
        let body = sse(&[
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "get_time", "arguments": ""}})),
            tool_delta(json!({"index": 1, "id": "call_b", "function": {"name": "get_weather", "arguments": {"city": "Van"}}})),
        ]);
        let (message, _) = run_stream(&body, 4096).unwrap();
        assert_eq!(
            calls(&message),
            vec![
                ("call_a".to_string(), "get_time".to_string(), "{}".to_string()),
                ("call_b".to_string(), "get_weather".to_string(), "{\"city\":\"Van\"}".to_string()),
            ]
        );
    }

    #[test]
    fn text_next_to_tool_calls_is_kept_and_streamed() {
        let body = sse(&[
            text_delta("Bakıyorum..."),
            tool_delta(json!({"index": 0, "id": "call_a", "function": {"name": "get_time", "arguments": "{}"}})),
        ]);
        let (message, streamed) = run_stream(&body, 4096).unwrap();
        assert_eq!(message.content.as_deref(), Some("Bakıyorum..."));
        assert_eq!(streamed, "Bakıyorum...");
        assert_eq!(calls(&message).len(), 1);
    }

    #[test]
    fn payload_never_contains_an_empty_tools_array() {
        let messages = vec![Message::user("hi")];
        let schema = json!({"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}});

        let stream_empty = build_chat_payload("m", &messages, Some(&[]), true);
        assert!(stream_empty.get("tools").is_none());
        assert_eq!(stream_empty["stream"], json!(true));

        let stream_none = build_chat_payload("m", &messages, None, true);
        assert!(stream_none.get("tools").is_none());

        let stream_tools = build_chat_payload("m", &messages, Some(std::slice::from_ref(&schema)), true);
        assert_eq!(stream_tools["tools"].as_array().unwrap().len(), 1);

        let plain = build_chat_payload("m", &messages, Some(&[schema]), false);
        assert!(plain.get("stream").is_none());
        assert_eq!(plain["tool_choice"], json!("auto"));
        let plain_empty = build_chat_payload("m", &messages, Some(&[]), false);
        assert!(plain_empty.get("tools").is_none() && plain_empty.get("tool_choice").is_none());
    }

    #[test]
    fn payload_repairs_empty_arguments_in_the_history() {
        let history = vec![
            Message::user("saat kaç?"),
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(json!([{"id": "c1", "type": "function", "function": {"name": "get_time", "arguments": ""}}])),
                tool_call_id: None,
            },
        ];
        let payload = build_chat_payload("m", &history, None, true);
        assert_eq!(payload["messages"][1]["tool_calls"][0]["function"]["arguments"], json!("{}"));
        assert_eq!(payload["messages"][0]["content"], json!("saat kaç?"));
    }

    #[test]
    fn retry_policy_honours_retry_after_and_never_retries_quota_errors() {
        let backoff = Duration::from_millis(1500);
        let secs = Duration::from_secs;

        assert_eq!(retry_delay(429, "", None, 1, backoff), Some(backoff));
        assert_eq!(retry_delay(503, "", None, 2, backoff), Some(backoff));
        assert_eq!(retry_delay(429, "", Some(secs(17)), 1, backoff), Some(secs(17)));
        // too long to sleep inside a request -> surface the error with the hint
        assert_eq!(retry_delay(429, "", Some(secs(3600)), 1, backoff), None);
        // attempts exhausted
        assert_eq!(retry_delay(429, "", None, MAX_ATTEMPTS, backoff), None);
        // billing problem: waiting does not help
        let quota = r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#;
        assert_eq!(retry_delay(429, quota, Some(secs(1)), 1, backoff), None);
        // not retryable at all
        for status in [400, 401, 403, 404, 422] {
            assert_eq!(retry_delay(status, "", Some(secs(1)), 1, backoff), None);
        }
    }

    #[test]
    fn retry_after_header_formats() {
        let now = chrono::DateTime::parse_from_rfc3339("2015-10-21T07:27:00Z")
            .unwrap()
            .with_timezone(&chrono::Utc);
        assert_eq!(parse_retry_after_value("17", now), Some(Duration::from_secs(17)));
        assert_eq!(parse_retry_after_value(" 1.5 ", now), Some(Duration::from_millis(1500)));
        assert_eq!(
            parse_retry_after_value("Wed, 21 Oct 2015 07:28:00 GMT", now),
            Some(Duration::from_secs(60))
        );
        // date in the past -> retry immediately
        assert_eq!(
            parse_retry_after_value("Wed, 21 Oct 2015 07:00:00 GMT", now),
            Some(Duration::ZERO)
        );
        assert_eq!(parse_retry_after_value("-5", now), None);
        assert_eq!(parse_retry_after_value("soon", now), None);

        let mut headers = reqwest::header::HeaderMap::new();
        headers.insert("retry-after", "20".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), Some(Duration::from_secs(20)));
        headers.insert("retry-after-ms", "250".parse().unwrap());
        assert_eq!(parse_retry_after(&headers), Some(Duration::from_millis(250)));
    }

    #[test]
    fn http_errors_keep_the_provider_body() {
        let client = LLMClient::new(LLMConfig::new("m", None, Some("openai"), None).unwrap());

        let auth = client.map_http_error(reqwest::StatusCode::FORBIDDEN, "model access denied".into(), None);
        assert!(matches!(&auth, AgentError::AuthError { status: 403, message } if message == "model access denied"));

        let limited = client.map_http_error(
            reqwest::StatusCode::TOO_MANY_REQUESTS,
            r#"{"error":{"code":"insufficient_quota"}}"#.into(),
            Some(Duration::from_secs(17)),
        );
        assert!(limited.to_string().contains("insufficient_quota"));
        assert!(matches!(limited, AgentError::RateLimited { retry_after_secs: Some(17), .. }));

        let bad_request = client.map_http_error(reqwest::StatusCode::BAD_REQUEST, "tool_use_failed".into(), None);
        assert!(bad_request.is_healable_tool_format_error());

        let huge = client.map_http_error(reqwest::StatusCode::BAD_GATEWAY, "x".repeat(50_000), None);
        assert!(huge.to_string().len() < 5_000);
    }

    #[test]
    fn anthropic_tool_schema_conversion() {
        let schemas = vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            }
        })];
        let tools = to_anthropic_tools(&schemas);
        assert_eq!(
            tools,
            vec![json!({
                "name": "get_weather",
                "description": "Weather for a city",
                "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
            })]
        );
    }

    #[test]
    fn anthropic_message_conversion_keeps_tool_use_and_tool_result_paired() {
        let tool_msg = |id: &str, out: &str| Message {
            role: Role::Tool,
            content: Some(out.to_string()),
            tool_calls: None,
            tool_call_id: Some(id.to_string()),
        };
        let history = vec![
            Message::system("SYS"),
            Message::user("hava ve saat?"),
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(json!([
                    {"id": "toolu_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Van\"}"}},
                    {"id": "toolu_2", "type": "function", "function": {"name": "get_time", "arguments": ""}}
                ])),
                tool_call_id: None,
            },
            tool_msg("toolu_1", "12C"),
            tool_msg("toolu_2", ""),
            Message::user("ek soru"),
            Message::assistant(""),
        ];

        let (system, messages) = to_anthropic_messages(&history);
        assert_eq!(system, "SYS");
        assert_eq!(
            json!(messages),
            json!([
                {"role": "user", "content": [{"type": "text", "text": "hava ve saat?"}]},
                {"role": "assistant", "content": [
                    {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Van"}},
                    {"type": "tool_use", "id": "toolu_2", "name": "get_time", "input": {}}
                ]},
                // all results of the turn in ONE user message, results first, then the text
                {"role": "user", "content": [
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": "12C"},
                    {"type": "tool_result", "tool_use_id": "toolu_2", "content": "(no output)"},
                    {"type": "text", "text": "ek soru"}
                ]}
            ])
        );

        let (_, leading_assistant) = to_anthropic_messages(&[Message::assistant("selam"), Message::user("x")]);
        assert_eq!(leading_assistant[0]["role"], json!("user"));
        assert_eq!(leading_assistant.len(), 3);
    }

    #[test]
    fn anthropic_response_conversion() {
        let raw = json!({
            "type": "message", "role": "assistant", "stop_reason": "tool_use",
            "content": [
                {"type": "thinking", "thinking": ""},
                {"type": "text", "text": "Bakıyorum. "},
                {"type": "text", "text": "Bir saniye."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {"city": "Van"}}
            ]
        });
        let message = message_from_anthropic_response(&raw).unwrap();
        assert_eq!(message.content.as_deref(), Some("Bakıyorum. Bir saniye."));
        assert_eq!(
            calls(&message),
            vec![("toolu_1".to_string(), "get_weather".to_string(), "{\"city\":\"Van\"}".to_string())]
        );

        let text_only = json!({"content": [{"type": "text", "text": "Merhaba"}], "stop_reason": "end_turn"});
        let message = message_from_anthropic_response(&text_only).unwrap();
        assert_eq!(message.content.as_deref(), Some("Merhaba"));
        assert!(message.tool_calls.is_none());

        let refusal = json!({"content": [], "stop_reason": "refusal"});
        let err = message_from_anthropic_response(&refusal).unwrap_err();
        assert!(err.to_string().contains("refusal"), "{}", err);

        let api_error = json!({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}});
        assert!(message_from_anthropic_response(&api_error).is_err());
        assert!(message_from_anthropic_response(&json!({"foo": 1})).is_err());
    }

    #[test]
    fn non_standard_top_level_fields_become_metadata() {
        // SSE: fields of all events are merged, later events win; standard fields are dropped.
        let mut acc = StreamAccumulator::default();
        acc.feed_line(r#"data: {"id":"a","model":"m","choices":[{"delta":{"content":"Hi"}}],"x_server":{"v":1}}"#).unwrap();
        acc.feed_line(r#"data: {"id":"a","choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"total_tokens":3},"x_server":{"v":2},"tool_signals":{"entropy":0.5}}"#).unwrap();
        let outcome = acc.finish().unwrap();
        assert_eq!(
            Value::Object(outcome.metadata),
            json!({"x_server": {"v": 2}, "tool_signals": {"entropy": 0.5}})
        );

        // A server that ignores `stream: true` and sends one JSON body.
        let mut acc = StreamAccumulator::default();
        acc.feed_line(r#"{"id":"b","choices":[{"message":{"role":"assistant","content":"ok"}}],"tool_signals":{"entropy":0.1}}"#).unwrap();
        let outcome = acc.finish().unwrap();
        assert_eq!(Value::Object(outcome.metadata), json!({"tool_signals": {"entropy": 0.1}}));
    }

    #[test]
    fn openai_response_conversion() {
        let client = LLMClient::new(LLMConfig::new("m", None, Some("openai"), None).unwrap());
        let raw = json!({"choices": [{"message": {"role": "assistant", "content": "Selam"}}]});
        assert_eq!(client.parse_chat_response(&raw).unwrap().content.as_deref(), Some("Selam"));
        assert!(client.parse_chat_response(&json!({"choices": []})).is_err());
        assert!(client.parse_chat_response(&json!({"error": {"message": "x"}})).is_err());

        let anthropic = LLMClient::new(LLMConfig::new("claude", None, Some("anthropic"), None).unwrap());
        let raw = json!({"content": [{"type": "text", "text": "Selam"}], "stop_reason": "end_turn"});
        assert_eq!(anthropic.parse_chat_response(&raw).unwrap().content.as_deref(), Some("Selam"));
    }

    #[test]
    fn timeouts_have_defaults_and_can_be_overridden() {
        let config = LLMConfig::new("m", None, None, None).unwrap();
        assert_eq!(config.connect_timeout, DEFAULT_CONNECT_TIMEOUT);
        assert_eq!(config.stream_idle_timeout, DEFAULT_STREAM_IDLE_TIMEOUT);
        assert_eq!(config.request_timeout, DEFAULT_REQUEST_TIMEOUT);

        let config = config.with_timeouts(Duration::from_secs(3), Duration::ZERO, Duration::from_secs(30));
        assert_eq!(config.connect_timeout, Duration::from_secs(3));
        assert_eq!(config.stream_idle_timeout, DEFAULT_STREAM_IDLE_TIMEOUT);
        assert_eq!(config.request_timeout, Duration::from_secs(30));
    }

    // ---------- end-to-end against the local mock server ----------

    use super::mock_llm::{answer, http_error, raw, spawn_mock, MockResponse};
    use std::time::Instant;

    fn client_for(url: &str, provider: &str, idle: Duration) -> LLMClient {
        let config = LLMConfig::new("mock-model", Some("test-key"), Some(provider), Some(url))
            .unwrap()
            .with_timeouts(Duration::from_secs(2), idle, Duration::from_secs(5));
        LLMClient::new(config)
    }

    #[tokio::test]
    async fn long_streams_survive_but_a_stalled_stream_is_detected() {
        let events: Vec<Value> = (0..8).map(|i| text_delta(&format!("t{} ", i))).chain([stop("stop")]).collect();
        let body = sse(&events);
        let piece = body.len() / 8 + 1;

        // ~0.9 s of streaming with a 400 ms IDLE timeout: a total deadline would kill it
        let healthy = spawn_mock(vec![MockResponse {
            chunking: Some((piece, Duration::from_millis(110))),
            ..raw(200, &body)
        }])
        .await;
        let client = client_for(&healthy.url, "openai", Duration::from_millis(400));
        let started = Instant::now();
        let message = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap();
        assert_eq!(message.content.as_deref(), Some("t0 t1 t2 t3 t4 t5 t6 t7 "));
        assert!(started.elapsed() > Duration::from_millis(700), "{:?}", started.elapsed());

        let stalled = spawn_mock(vec![MockResponse {
            chunking: Some((piece, Duration::from_millis(900))),
            ..raw(200, &body)
        }])
        .await;
        let client = client_for(&stalled.url, "openai", Duration::from_millis(300));
        let started = Instant::now();
        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(err.to_string().contains("Stream stalled"), "{}", err);
        assert!(started.elapsed() < Duration::from_secs(3));

        // no response head at all within the idle timeout
        let silent = spawn_mock(vec![MockResponse {
            delay: Duration::from_millis(1500),
            ..answer("late")
        }])
        .await;
        let client = client_for(&silent.url, "openai", Duration::from_millis(300));
        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(err.to_string().contains("timed out"), "{}", err);
        assert_eq!(silent.requests().len(), 1);
    }

    #[tokio::test]
    async fn keep_alive_comments_are_not_progress_and_a_stream_has_a_total_bound() {
        // A proxy that answers 200 and then only sends SSE comments while the upstream hangs.
        let comment = ": keep-alive\n\n";
        let pings = comment.repeat(40);
        let only_comments = spawn_mock(vec![MockResponse {
            chunking: Some((comment.len(), Duration::from_millis(100))),
            ..raw(200, &pings)
        }])
        .await;
        let client = client_for(&only_comments.url, "openai", Duration::from_millis(400));
        let started = Instant::now();
        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(err.to_string().contains("Stream stalled"), "{}", err);
        assert!(started.elapsed() < Duration::from_millis(2000), "{:?}", started.elapsed());

        // A healthy but endless trickle is cut by the total bound.
        let events: Vec<Value> = (0..30).map(|i| text_delta(&format!("t{} ", i))).collect();
        let body = sse(&events);
        let trickle = spawn_mock(vec![MockResponse {
            chunking: Some((body.len() / 30 + 1, Duration::from_millis(100))),
            ..raw(200, &body)
        }])
        .await;
        let config = LLMConfig::new("mock-model", Some("test-key"), Some("openai"), Some(&trickle.url))
            .unwrap()
            .with_timeouts(Duration::from_secs(2), Duration::from_secs(2), Duration::from_secs(5))
            .with_stream_total_timeout(Duration::from_millis(600));
        let started = Instant::now();
        let err = LLMClient::new(config)
            .send_stream_request(vec![Message::user("x")], None, &None)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("stream_total_timeout"), "{}", err);
        assert!(err.to_string().contains("had already been streamed"), "{}", err);
        assert!(started.elapsed() < Duration::from_millis(2000), "{:?}", started.elapsed());
    }

    #[tokio::test]
    async fn retry_after_is_honoured_and_the_429_body_is_kept() {
        let limited = MockResponse {
            headers: vec![("retry-after-ms".to_string(), "120".to_string())],
            ..http_error(429, r#"{"error":{"message":"TPM limit reached","code":"rate_limit_exceeded"}}"#)
        };
        let mock = spawn_mock(vec![limited, answer("ok")]).await;
        let client = client_for(&mock.url, "openai", Duration::from_secs(5));

        let started = Instant::now();
        let message = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap();
        assert_eq!(message.content.as_deref(), Some("ok"));
        assert_eq!(mock.requests().len(), 2);
        let waited = started.elapsed();
        // the header (120 ms), not the default 1.5 s backoff
        assert!(waited >= Duration::from_millis(120) && waited < Duration::from_millis(1200), "{:?}", waited);

        // a Retry-After that is too long to sleep: fail at once, but tell the caller
        let long_wait = MockResponse {
            headers: vec![("Retry-After".to_string(), "3600".to_string())],
            ..http_error(429, "daily limit")
        };
        let mock = spawn_mock(vec![long_wait]).await;
        let client = client_for(&mock.url, "openai", Duration::from_secs(5));
        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(matches!(&err, AgentError::RateLimited { retry_after_secs: Some(3600), .. }), "{}", err);
        assert!(err.to_string().contains("daily limit") && err.to_string().contains("3600"), "{}", err);
        assert_eq!(mock.requests().len(), 1);
    }

    #[tokio::test]
    async fn insufficient_quota_is_not_retried() {
        let quota = r#"{"error":{"message":"You exceeded your current quota","type":"insufficient_quota","code":"insufficient_quota"}}"#;
        let mock = spawn_mock(vec![http_error(429, quota), answer("never")]).await;
        let client = client_for(&mock.url, "openai", Duration::from_secs(5));

        let started = Instant::now();
        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(matches!(err, AgentError::RateLimited { .. }));
        assert!(err.to_string().contains("insufficient_quota"), "{}", err);
        assert!(err.is_critical_provider_error());
        assert_eq!(mock.requests().len(), 1);
        assert!(started.elapsed() < Duration::from_millis(1000));
    }

    #[tokio::test]
    async fn non_sse_bodies_are_not_swallowed_end_to_end() {
        let completion = json!({"choices": [{"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "stop"}]});
        let mock = spawn_mock(vec![
            raw(200, r#"{"error":{"message":"model overloaded"}}"#),
            raw(200, &completion.to_string()),
            raw(200, ""),
        ])
        .await;
        let client = client_for(&mock.url, "openai", Duration::from_secs(5));

        let err = client.send_stream_request(vec![Message::user("x")], None, &None).await.unwrap_err();
        assert!(err.to_string().contains("model overloaded"), "{}", err);

        let streamed = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let sink = streamed.clone();
        let cb: Option<Box<dyn Fn(String) + Send + Sync>> = Some(Box::new(move |t| sink.lock().unwrap().push(t)));
        let message = client.send_stream_request(vec![Message::user("x")], None, &cb).await.unwrap();
        assert_eq!(message.content.as_deref(), Some("Hello!"));
        assert_eq!(*streamed.lock().unwrap(), vec!["Hello!".to_string()]);

        assert!(client.send_stream_request(vec![Message::user("x")], None, &None).await.is_err());
    }

    #[tokio::test]
    async fn anthropic_works_through_the_stream_entry_point() {
        let tool_use = json!({
            "type": "message", "role": "assistant", "stop_reason": "tool_use",
            "content": [
                {"type": "text", "text": "Bakıyorum."},
                {"type": "tool_use", "id": "toolu_1", "name": "get_time", "input": {}}
            ]
        });
        let mock = spawn_mock(vec![raw(200, &tool_use.to_string())]).await;
        let client = client_for(&mock.url, "anthropic", Duration::from_secs(5));

        let schemas = vec![json!({"type": "function", "function": {
            "name": "get_time", "description": "time", "parameters": {"type": "object", "properties": {}}
        }})];
        let streamed = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let sink = streamed.clone();
        let cb: Option<Box<dyn Fn(String) + Send + Sync>> = Some(Box::new(move |t| sink.lock().unwrap().push(t)));

        let message = client
            .send_stream_request(vec![Message::system("SYS"), Message::user("saat?")], Some(schemas), &cb)
            .await
            .unwrap();

        assert_eq!(message.content.as_deref(), Some("Bakıyorum."));
        assert_eq!(calls(&message), vec![("toolu_1".to_string(), "get_time".to_string(), "{}".to_string())]);
        // the finished text reaches the callback exactly once
        assert_eq!(*streamed.lock().unwrap(), vec!["Bakıyorum.".to_string()]);

        let request = &mock.requests()[0];
        assert_eq!(request["system"], json!("SYS"));
        assert!(request.get("stream").is_none());
        assert_eq!(request["tools"][0]["name"], json!("get_time"));
        assert!(request["tools"][0].get("input_schema").is_some());
        assert!(request["tools"][0].get("function").is_none());
        assert_eq!(request["messages"][0]["role"], json!("user"));

        let head = &mock.request_heads()[0];
        assert!(head.contains("x-api-key: test-key"));
        assert!(head.contains("anthropic-version: 2023-06-01"));
        assert!(!head.contains("authorization:"));
    }
}
