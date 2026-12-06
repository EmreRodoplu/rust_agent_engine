use thiserror::Error;

#[derive(Error, Debug)]
pub enum AgentError {
    #[error("Could not contact the LLM API or the connection was lost: {0}")]
    ApiError(#[from] reqwest::Error),

    #[error("The LLM returned invalid JSON or the data schema did not match: {0}")]
    ParseError(#[from] serde_json::Error),

    #[error("System or memory layer error: {0}")]
    SystemError(#[from] anyhow::Error),

    #[error("An error occurred while executing the tool: {0}")]
    ToolExecutionError(String),

    #[error("Critical: the LLM attempted to call a non-existent tool named '{0}'!")]
    ToolNotFound(String),

    #[error("Communication error with the MCP server: {0}")]
    McpError(String),

    #[error("Unexpected internal system error: {0}")]
    InternalError(String),

    #[error("Could not register tool '{0}': tool pool is locked (agent may be running)")]
    ToolRegisterLocked(String),

    #[error("Rate limited by the LLM provider{}{}", retry_after_suffix(.retry_after_secs), detail_suffix(.message))]
    RateLimited {
        /// Response body of the provider (may be empty).
        message: String,
        /// Value of the `Retry-After` header, if the provider sent one.
        retry_after_secs: Option<u64>,
    },

    #[error("Authentication failed against the LLM provider (status {status}){}", detail_suffix(.message))]
    AuthError {
        status: u16,
        /// Response body of the provider (may be empty).
        message: String,
    },

    #[error("Tool / request validation failed: {0}")]
    ToolValidation(String),

    #[error("Agent reached the step limit (max_steps={0})")]
    MaxStepsExceeded(usize),

    #[error("Provider error from '{provider}' (status {status}): {message}")]
    ProviderError {
        provider: String,
        status: u16,
        message: String,
    },

    #[error("The run was cancelled by the caller")]
    Cancelled,

    #[error("Session '{session_id}' is still busy with another run after waiting {waited_secs} s. That run may be hanging; try again later or use another session_id.")]
    SessionBusy {
        session_id: String,
        waited_secs: u64,
    },
}

pub type Result<T> = std::result::Result<T, AgentError>;

fn detail_suffix(message: &str) -> String {
    let trimmed = message.trim();
    if trimmed.is_empty() {
        String::new()
    } else {
        format!(": {}", trimmed)
    }
}

fn retry_after_suffix(retry_after_secs: &Option<u64>) -> String {
    match retry_after_secs {
        Some(secs) => format!(" (retry after {} s)", secs),
        None => String::new(),
    }
}

// What the classifiers below look at: the lowercased error text WITHOUT the parts that
// say nothing about the cause.
//  * Google wraps EVERY 400 in `"status": "INVALID_ARGUMENT"`; that constant must not
//    count as "invalid ... argument" of a tool call.
//  * Groq echoes the model's rejected generation in `failed_generation`; tool names and
//    argument names in there (`get_billing_info`, `api_key`) are not error markers.
fn classification_text(message: &str, keep_failed_generation: bool) -> String {
    let stripped = if keep_failed_generation {
        None
    } else {
        strip_failed_generation(message)
    };
    stripped
        .unwrap_or_else(|| message.to_string())
        .to_lowercase()
        .replace("invalid_argument", " ")
}

// Re-serializes the JSON part of `message` without any `failed_generation` value.
fn strip_failed_generation(message: &str) -> Option<String> {
    let start = message.find('{')?;
    let mut json: serde_json::Value = serde_json::from_str(message[start..].trim()).ok()?;

    fn strip(value: &mut serde_json::Value) {
        match value {
            serde_json::Value::Object(map) => {
                map.remove("failed_generation");
                map.values_mut().for_each(strip);
            }
            serde_json::Value::Array(items) => items.iter_mut().for_each(strip),
            _ => {}
        }
    }
    strip(&mut json);
    Some(format!("{}{}", &message[..start], json))
}

// `marker` at a position that is not the inside of a longer identifier:
// "billing" matches `"billing_hard_limit"` but not the tool name `get_billing_info`.
fn contains_marker(lowercase: &str, marker: &str) -> bool {
    lowercase.match_indices(marker).any(|(pos, _)| {
        !lowercase[..pos]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_alphanumeric() || c == '_')
    })
}

// Auth / quota / rate-limit markers: never something the LLM can fix by
// rewriting its tool call.
fn has_critical_marker(lowercase: &str) -> bool {
    const MARKERS: [&str; 11] = [
        "api_key",
        "api key",
        "apikey",
        "unauthorized",
        "unauthenticated",
        "authentication",
        "permission_denied",
        "insufficient_quota",
        "rate_limit",
        "rate limit",
        "billing",
    ];
    MARKERS.iter().any(|m| contains_marker(lowercase, m))
}

// Request errors that look like validation errors but have nothing to do with
// the tool call the model produced.
fn has_unrelated_request_marker(lowercase: &str) -> bool {
    const MARKERS: [&str; 9] = [
        "context_length",
        "context length",
        "context window",
        "maximum context",
        "too many tokens",
        "max_tokens",
        "model_not_found",
        "content_filter",
        "content_policy",
    ];
    MARKERS.iter().any(|m| lowercase.contains(m))
}

// "invalid argument(s)" as one phrase: the two words close together, in this order.
// A body that merely contains both words somewhere (a schema error next to an
// unrelated "argument") is not a rejected tool call.
fn mentions_invalid_arguments(lowercase: &str) -> bool {
    lowercase.match_indices("invalid").any(|(pos, _)| {
        let window: String = lowercase[pos..].chars().take(48).collect();
        window.contains("argument")
    })
}

// Signature of "the provider rejected the tool call the model generated".
fn has_tool_format_signature(lowercase: &str) -> bool {
    if has_unrelated_request_marker(lowercase) {
        return false;
    }
    let mentions_tool = lowercase.contains("tool") || lowercase.contains("function");

    lowercase.contains("tool_use_failed")
        || lowercase.contains("failed_generation")
        || lowercase.contains("failed to call a function")
        || (mentions_tool && mentions_invalid_arguments(lowercase))
        || (mentions_tool && lowercase.contains("validation failed"))
        || (mentions_tool && lowercase.contains("did not match schema"))
}

impl AgentError {
    /// `true` when the provider rejected the request because of the tool call the
    /// model generated, i.e. something the model can repair on the next attempt.
    /// Only request-validation statuses (400/422) and errors reported inside the
    /// response stream qualify; network, auth, quota and 5xx errors never do.
    pub fn is_retriable_tool_format_error(&self) -> bool {
        match self {
            AgentError::ToolValidation(_) => true,
            AgentError::ParseError(_) => true,
            AgentError::ProviderError {
                status, message, ..
            } => matches!(*status, 400 | 422) && has_tool_format_signature(&classification_text(message, true)),
            AgentError::InternalError(message) => {
                let s = classification_text(message, true);
                // Errors the provider reported inside a 200 stream (see client.rs).
                (s.starts_with("api stream error") || s.starts_with("hidden stream error"))
                    && has_tool_format_signature(&s)
            }
            _ => false,
        }
    }

    /// `true` for errors that must end the run immediately (auth, quota, rate
    /// limit, provider outages). A 400/422 validation error is only critical when
    /// its body carries an auth/quota marker.
    pub fn is_critical_provider_error(&self) -> bool {
        match self {
            AgentError::RateLimited { .. } | AgentError::AuthError { .. } => true,
            AgentError::ProviderError {
                status, message, ..
            } => !matches!(*status, 400 | 422) || has_critical_marker(&classification_text(message, false)),
            AgentError::Cancelled | AgentError::SessionBusy { .. } => false,
            other => has_critical_marker(&classification_text(&other.to_string(), false)),
        }
    }

    /// The single predicate the agent loop uses for its self-healing branch.
    pub fn is_healable_tool_format_error(&self) -> bool {
        self.is_retriable_tool_format_error() && !self.is_critical_provider_error()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn provider(status: u16, message: &str) -> AgentError {
        AgentError::ProviderError {
            provider: "openai".into(),
            status,
            message: message.into(),
        }
    }

    #[test]
    fn http_400_tool_use_failed_is_healable() {
        let groq = provider(
            400,
            r#"{"error":{"message":"Failed to call a function. Please adjust your prompt.","type":"invalid_request_error","code":"tool_use_failed","failed_generation":"..."}}"#,
        );
        assert!(groq.is_retriable_tool_format_error());
        assert!(!groq.is_critical_provider_error());
        assert!(groq.is_healable_tool_format_error());

        let openai = provider(
            400,
            r#"{"error":{"message":"Invalid arguments for function 'get_weather': expected integer","type":"invalid_request_error"}}"#,
        );
        assert!(openai.is_healable_tool_format_error());

        let unprocessable = provider(422, "tool call validation failed: parameters did not match schema");
        assert!(unprocessable.is_healable_tool_format_error());
    }

    #[test]
    fn auth_quota_and_rate_limit_stay_critical() {
        let auth = AgentError::AuthError {
            status: 401,
            message: "invalid api key".into(),
        };
        assert!(auth.is_critical_provider_error());
        assert!(!auth.is_healable_tool_format_error());

        let limited = AgentError::RateLimited {
            message: r#"{"error":{"code":"insufficient_quota"}}"#.into(),
            retry_after_secs: None,
        };
        assert!(limited.is_critical_provider_error());
        assert!(!limited.is_healable_tool_format_error());

        // Gemini reports a bad key as 400 INVALID_ARGUMENT.
        let gemini_key = provider(
            400,
            r#"{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT","details":[{"reason":"API_KEY_INVALID"}]}}"#,
        );
        assert!(gemini_key.is_critical_provider_error());
        assert!(!gemini_key.is_healable_tool_format_error());

        // A tool signature does not make an auth-flavoured 400 healable.
        let mixed = provider(400, "tool_use_failed: insufficient_quota");
        assert!(!mixed.is_healable_tool_format_error());
    }

    #[test]
    fn google_error_envelope_is_not_a_tool_format_signature() {
        // Every Google 400 carries `"status": "INVALID_ARGUMENT"`.
        for body in [
            r#"{"error":{"code":400,"message":"Function calling is not enabled for models/gemma-3-27b-it","status":"INVALID_ARGUMENT"}}"#,
            r#"{"error":{"code":400,"message":"Please ensure that function call turn comes immediately after a user turn or after a function response turn.","status":"INVALID_ARGUMENT"}}"#,
            r#"{"error":{"code":400,"message":"Invalid JSON payload received. Unknown name \"additionalProperties\" at 'tools[0].function_declarations[0].parameters': Cannot find field.","status":"INVALID_ARGUMENT"}}"#,
        ] {
            let e = provider(400, body);
            assert!(!e.is_healable_tool_format_error(), "{}", body);
            assert!(!e.is_critical_provider_error(), "{}", body);
        }

        // ... while a real rejected tool call from the same provider still heals.
        let real = provider(
            400,
            r#"{"error":{"code":400,"message":"Invalid arguments for function call get_weather: expected INTEGER","status":"INVALID_ARGUMENT"}}"#,
        );
        assert!(real.is_healable_tool_format_error());
    }

    #[test]
    fn tool_and_argument_names_are_not_critical_markers() {
        // The rejected generation mentions an `api_key` parameter / a billing tool.
        let groq = provider(
            400,
            r#"{"error":{"message":"Failed to call a function. Please adjust your prompt. See 'failed_generation' for more details.","type":"invalid_request_error","code":"tool_use_failed","failed_generation":"<function=send_mail>{\"api_key\": 5, \"billing\": true}"}}"#,
        );
        assert!(!groq.is_critical_provider_error());
        assert!(groq.is_healable_tool_format_error());

        let named = provider(400, "Invalid arguments for function 'get_billing_info': expected integer");
        assert!(!named.is_critical_provider_error());
        assert!(named.is_healable_tool_format_error());

        // Real markers keep working, also as a prefix of a longer code.
        assert!(provider(400, r#"{"error":{"code":"billing_hard_limit_reached"}}"#).is_critical_provider_error());
        assert!(provider(400, r#"{"error":{"code":"rate_limit_exceeded"}}"#).is_critical_provider_error());
    }

    #[test]
    fn server_errors_and_other_statuses_are_critical() {
        for status in [404u16, 408, 409, 500, 502, 503, 529] {
            let e = provider(status, "tool_use_failed");
            assert!(e.is_critical_provider_error(), "status {}", status);
            assert!(!e.is_healable_tool_format_error(), "status {}", status);
        }
    }

    #[test]
    fn unrelated_validation_errors_do_not_trigger_healing() {
        let context = provider(
            400,
            r#"{"error":{"message":"This model's maximum context length is 8192 tokens.","type":"invalid_request_error","code":"context_length_exceeded"}}"#,
        );
        assert!(!context.is_retriable_tool_format_error());
        assert!(!context.is_healable_tool_format_error());

        // A bare invalid_request_error is too broad to mean "fix your tool call".
        let bare = provider(400, r#"{"error":{"type":"invalid_request_error","message":"Unknown parameter: foo"}}"#);
        assert!(!bare.is_healable_tool_format_error());
    }

    #[test]
    fn in_stream_errors_are_classified_by_content() {
        let tool = AgentError::InternalError(
            r#"API stream error: {"code":"tool_use_failed","message":"Failed to call a function"}"#.into(),
        );
        assert!(tool.is_healable_tool_format_error());

        let context = AgentError::InternalError(
            r#"API stream error: {"type":"invalid_request_error","code":"context_length_exceeded","message":"too long"}"#.into(),
        );
        assert!(!context.is_healable_tool_format_error());

        let quota = AgentError::InternalError(
            r#"API stream error: {"code":"rate_limit_exceeded","message":"tool_use_failed"}"#.into(),
        );
        assert!(quota.is_critical_provider_error());
        assert!(!quota.is_healable_tool_format_error());

        // Internal errors that did not come from the provider stream never heal.
        let internal = AgentError::InternalError("invalid argument for tool pool".into());
        assert!(!internal.is_healable_tool_format_error());
        let timeout = AgentError::InternalError("Stream buffer error: invalid argument (os error 22), tool".into());
        assert!(!timeout.is_healable_tool_format_error());
    }

    #[test]
    fn local_validation_errors_remain_healable() {
        assert!(AgentError::ToolValidation("bad args".into()).is_healable_tool_format_error());
        let parse = AgentError::ParseError(serde_json::from_str::<serde_json::Value>("{").unwrap_err());
        assert!(parse.is_healable_tool_format_error());
    }

    #[test]
    fn display_keeps_the_provider_body() {
        let limited = AgentError::RateLimited {
            message: "slow down".into(),
            retry_after_secs: Some(17),
        };
        assert_eq!(
            limited.to_string(),
            "Rate limited by the LLM provider (retry after 17 s): slow down"
        );
        let bare = AgentError::RateLimited {
            message: String::new(),
            retry_after_secs: None,
        };
        assert_eq!(bare.to_string(), "Rate limited by the LLM provider");
        let auth = AgentError::AuthError {
            status: 403,
            message: "model access denied".into(),
        };
        assert_eq!(
            auth.to_string(),
            "Authentication failed against the LLM provider (status 403): model access denied"
        );
    }
}
