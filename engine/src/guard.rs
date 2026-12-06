//! Hooks around the decision point of the reason/act loop.
//!
//! * [`ToolCallGuard`] is asked about every tool call the model requested, AFTER the
//!   response was parsed and BEFORE any tool runs. A blocked call is not executed; the
//!   model receives a tool observation that says so, which keeps the history valid and
//!   lets the model react (pick another tool, ask the user, answer directly).
//! * [`ToolCallConfirmer`] is asked when the guard answers
//!   [`ToolCallDecision::Confirm`]: typically a human approves or declines the call. A
//!   declined call is handled like a blocked one. Without a confirmer such calls are
//!   blocked (fail-closed).
//! * [`TraceSink`] receives one JSON event per step of a run (LLM response, guard
//!   decision, tool observation), e.g. to export agent traces for offline analysis.
//!
//! Both hooks see the *response metadata*: the non-standard top-level fields an
//! OpenAI-compatible server added to its response (see
//! [`crate::client::LLMClient::send_stream_request_with_metadata`]). A local inference
//! server can put internal signals there (uncertainty of the tool choice, the rendered
//! prompt, ...) without any change to the wire protocol the engine speaks.

use async_trait::async_trait;
use serde_json::Value;

/// One tool call the model requested, as shown to a [`ToolCallGuard`].
#[derive(Debug, Clone)]
pub struct ToolCallRequest {
    pub session_id: String,
    /// Reason/act iteration of the run (0 for the first LLM response).
    pub step: usize,
    pub call_id: String,
    pub tool_name: String,
    /// The arguments as the model sent them (normally a JSON string).
    pub arguments: Value,
    /// Non-standard fields of the LLM response that requested this call
    /// (an empty object when the server added none).
    pub response_metadata: Value,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolCallDecision {
    Allow,
    /// The call is not executed; the reason is shown to the model.
    Block(String),
    /// The call runs only if the [`ToolCallConfirmer`] approves it; the reason (why
    /// confirmation is needed) is passed to the confirmer.
    Confirm(String),
}

#[async_trait]
pub trait ToolCallGuard: Send + Sync {
    async fn check(&self, request: &ToolCallRequest) -> ToolCallDecision;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ConfirmationDecision {
    Approve,
    /// The call is not executed; the message (may be empty) is shown to the model.
    Decline(String),
}

/// Decides about the calls a [`ToolCallGuard`] sent for confirmation. It may take as
/// long as a human needs; the run waits (a cancelled run still never starts the tool).
#[async_trait]
pub trait ToolCallConfirmer: Send + Sync {
    async fn confirm(&self, request: &ToolCallRequest, reason: &str) -> ConfirmationDecision;
}

/// Receives trace events, JSON objects with `event` and `session_id`:
/// * `"llm_response"`: `step`, `request_messages` (exactly what was sent), `tools`
///   (names), `response` (the parsed assistant message) and `metadata`,
/// * `"guard_decision"`: `step`, `call_id`, `tool_name`, `decision` (`"allow"` /
///   `"block"` / `"confirm"`) and `reason`,
/// * `"confirmation"` (after a `"confirm"` decision): `step`, `call_id`, `tool_name`,
///   `approved` and `reason` (the decline message; also set when no confirmer is installed),
/// * `"tool_result"`: `call_id`, `is_error` and `output` (also for calls that were
///   blocked or aborted and never ran).
///
/// Called on the run's task: keep it fast and never block for long.
pub trait TraceSink: Send + Sync {
    fn record(&self, event: Value);
}
