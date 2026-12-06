use serde_json::Value;

/// Upper bound (in characters) for a tool output that is written to the conversation history.
/// A single oversized observation would otherwise overflow the LLM context and make the
/// token pruning drop the whole conversation.
pub const MAX_TOOL_OUTPUT_CHARS: usize = 32_000;

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub output: String,
    pub is_error: bool,
    pub metadata: Option<Value>,
}

impl ToolResult {
    pub fn ok(output: impl Into<String>) -> Self {
        Self {
            output: truncate_output(output.into(), MAX_TOOL_OUTPUT_CHARS),
            is_error: false,
            metadata: None,
        }
    }

    pub fn err(output: impl Into<String>) -> Self {
        Self {
            output: truncate_output(output.into(), MAX_TOOL_OUTPUT_CHARS),
            is_error: true,
            metadata: None,
        }
    }

    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = Some(metadata);
        self
    }

    /// Applies a custom (usually stricter) output limit.
    pub fn truncated(mut self, max_chars: usize) -> Self {
        self.output = truncate_output(self.output, max_chars);
        self
    }
}

/// Keeps the first `max_chars` characters and appends a notice, so the LLM knows the output is partial.
fn truncate_output(output: String, max_chars: usize) -> String {
    // Cheap pre-check: a string with <= max_chars bytes cannot have more than max_chars characters.
    if output.len() <= max_chars {
        return output;
    }
    let cut = match output.char_indices().nth(max_chars) {
        Some((byte_idx, _)) => byte_idx,
        None => return output,
    };
    let total_chars = max_chars + output[cut..].chars().count();

    let mut truncated = output;
    truncated.truncate(cut);
    truncated.push_str(&format!(
        "\n\n[... output truncated: showing the first {} of {} characters ...]",
        max_chars, total_chars
    ));
    truncated
}

impl From<String> for ToolResult {
    // A successful result. Errors must be reported explicitly with `ToolResult::err`;
    // guessing from an "ERROR:" prefix misclassified legitimate outputs (e.g. log lines).
    fn from(output: String) -> Self {
        Self::ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_output_is_untouched() {
        let result = ToolResult::ok("hello");
        assert_eq!(result.output, "hello");
        assert!(!result.is_error);
        assert_eq!(ToolResult::ok("x".repeat(MAX_TOOL_OUTPUT_CHARS)).output.len(), MAX_TOOL_OUTPUT_CHARS);
    }

    #[test]
    fn oversized_output_is_capped_with_a_notice() {
        let result = ToolResult::ok("x".repeat(2_000_000));
        assert!(result.output.len() < MAX_TOOL_OUTPUT_CHARS + 200);
        assert!(result.output.contains("output truncated"));
        assert!(result.output.contains("of 2000000 characters"));

        let error = ToolResult::err("e".repeat(MAX_TOOL_OUTPUT_CHARS + 1));
        assert!(error.is_error);
        assert!(error.output.contains("output truncated"));
    }

    #[test]
    fn truncation_respects_char_boundaries() {
        // Multi-byte characters: more bytes than the limit, fewer characters.
        let result = ToolResult::ok("ş".repeat(10)).truncated(10);
        assert_eq!(result.output, "ş".repeat(10));

        let result = ToolResult::ok("ğüşiöç".repeat(10)).truncated(7);
        assert!(result.output.starts_with("ğüşiöçğ\n"));
        assert!(result.output.contains("first 7 of 60 characters"));
    }

    #[test]
    fn from_string_does_not_guess_errors_from_the_prefix() {
        let result: ToolResult = "ERROR: disk full (log line)".to_string().into();
        assert!(!result.is_error);
    }
}
