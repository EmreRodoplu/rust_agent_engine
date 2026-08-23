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

    #[error("Rate limited by the LLM provider")]
    RateLimited,

    #[error("Authentication failed against the LLM provider")]
    AuthError,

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
}

pub type Result<T> = std::result::Result<T, AgentError>;

impl AgentError {
    pub fn is_retriable_tool_format_error(&self) -> bool {
        match self {
            AgentError::ToolValidation(_) => true,
            AgentError::ParseError(_) => true,
            other => {
                let s = other.to_string().to_lowercase();
                s.contains("tool_use_failed")
                    || (s.contains("invalid") && s.contains("argument"))
                    || s.contains("validation failed")
                    || s.contains("invalid_request_error")
            }
        }
    }

    pub fn is_critical_provider_error(&self) -> bool {
        matches!(
            self,
            AgentError::RateLimited | AgentError::AuthError | AgentError::ProviderError { .. }
        ) || {
            let s = self.to_string().to_lowercase();
            s.contains("api_key")
                || s.contains("unauthorized")
                || s.contains("insufficient_quota")
                || s.contains("rate_limit")
        }
    }
}