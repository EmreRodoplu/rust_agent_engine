use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;

use crate::error::{AgentError, Result};
use crate::tools::{Tool, ToolResult};

pub struct ToolPool {
    tools: HashMap<String, Box<dyn Tool>>,
    cached_schemas: Vec<Value>,
    // Pool-wide timeout; when unset every tool uses its own `Tool::timeout()` (30 s by default).
    default_timeout: Option<Duration>,
    // Per-tool overrides, take precedence over everything else.
    timeout_overrides: HashMap<String, Duration>,
    // Per-tool override of `Tool::is_concurrency_safe()` (e.g. for tools with ordering
    // requirements or thread affinity); `false` = run sequentially, in call order.
    concurrency_overrides: HashMap<String, bool>,
}

impl ToolPool {
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
            cached_schemas: Vec::new(),
            default_timeout: None,
            timeout_overrides: HashMap::new(),
            concurrency_overrides: HashMap::new(),
        }
    }

    pub fn register_tool(&mut self, tool: Box<dyn Tool>) {
        let tool_name = tool.name();
        let full_schema = json!({
            "type": "function",
            "function": {
                "name": tool_name,
                "description": tool.description(),
                "parameters": tool.schema()
            }
        });

        self.cached_schemas
            .retain(|s| s["function"]["name"].as_str() != Some(tool_name.as_str()));
        self.cached_schemas.push(full_schema);
        self.tools.insert(tool_name, tool);
    }

    pub fn get_tool_schemas(&self) -> Vec<Value> {
        self.cached_schemas.clone()
    }

    /// Timeout for every tool of this pool that has no per-tool override.
    /// A zero duration is ignored.
    pub fn set_default_timeout(&mut self, timeout: Duration) {
        if !timeout.is_zero() {
            self.default_timeout = Some(timeout);
        }
    }

    /// Timeout of a single tool (may be set before the tool is registered).
    /// A zero duration is ignored.
    pub fn set_tool_timeout(&mut self, name: &str, timeout: Duration) {
        if !timeout.is_zero() {
            self.timeout_overrides.insert(name.to_string(), timeout);
        }
    }

    /// Effective timeout: per-tool override > pool default > `Tool::timeout()`.
    pub fn timeout_for(&self, name: &str) -> Duration {
        if let Some(timeout) = self.timeout_overrides.get(name) {
            return *timeout;
        }
        if let Some(timeout) = self.default_timeout {
            return timeout;
        }
        self.tools
            .get(name)
            .map(|t| t.timeout())
            .unwrap_or_else(|| Duration::from_secs(30))
    }

    /// Overrides `Tool::is_concurrency_safe()` for one tool (may be set before the tool is registered).
    pub fn set_tool_concurrency_safe(&mut self, name: &str, concurrency_safe: bool) {
        self.concurrency_overrides
            .insert(name.to_string(), concurrency_safe);
    }

    pub fn is_concurrency_safe(&self, name: &str) -> bool {
        if let Some(concurrency_safe) = self.concurrency_overrides.get(name) {
            return *concurrency_safe;
        }
        self.tools
            .get(name)
            .map(|t| t.is_concurrency_safe())
            .unwrap_or(true)
    }

    pub async fn execute_tool(&self, name: &str, args: Value) -> Result<ToolResult> {
        let tool = self
            .tools
            .get(name)
            .ok_or_else(|| AgentError::ToolNotFound(name.to_string()))?;

        let timeout = self.timeout_for(name);
        match tokio::time::timeout(timeout, tool.execute(args)).await {
            Ok(result) => result,
            Err(_) => Ok(ToolResult::err(timeout_message(name, timeout))),
        }
    }
}

// The timeout only stops WAITING: a blocking tool (e.g. a Python function) cannot
// be cancelled and keeps running, so the message must not claim it was stopped.
fn timeout_message(name: &str, timeout: Duration) -> String {
    format!(
        "ERROR: Tool '{}' did not finish within {} seconds, so the engine stopped waiting for it. The tool was NOT cancelled: it may still be running in the background and its side effects may still complete. Do not blindly call it again with the same arguments; verify the outcome first or tell the user that the operation is taking longer than expected.",
        name,
        format_seconds(timeout)
    )
}

fn format_seconds(timeout: Duration) -> String {
    if timeout.subsec_nanos() == 0 {
        timeout.as_secs().to_string()
    } else {
        format!("{:.1}", timeout.as_secs_f64())
    }
}

impl Default for ToolPool {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use async_trait::async_trait;

    struct SleepyTool {
        sleep: Duration,
    }

    #[async_trait]
    impl Tool for SleepyTool {
        fn name(&self) -> String {
            "sleepy".to_string()
        }

        fn description(&self) -> String {
            "sleeps".to_string()
        }

        fn schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }

        async fn execute(&self, _args: Value) -> Result<ToolResult> {
            tokio::time::sleep(self.sleep).await;
            Ok(ToolResult::ok("done"))
        }
    }

    fn pool_with(sleep: Duration) -> ToolPool {
        let mut pool = ToolPool::new();
        pool.register_tool(Box::new(SleepyTool { sleep }));
        pool
    }

    #[test]
    fn timeout_precedence_is_override_then_pool_default_then_tool() {
        let mut pool = pool_with(Duration::ZERO);
        assert_eq!(pool.timeout_for("sleepy"), Duration::from_secs(30));
        assert_eq!(pool.timeout_for("unknown"), Duration::from_secs(30));

        pool.set_default_timeout(Duration::from_secs(90));
        assert_eq!(pool.timeout_for("sleepy"), Duration::from_secs(90));
        assert_eq!(pool.timeout_for("unknown"), Duration::from_secs(90));

        pool.set_tool_timeout("sleepy", Duration::from_secs(5));
        assert_eq!(pool.timeout_for("sleepy"), Duration::from_secs(5));
        assert_eq!(pool.timeout_for("unknown"), Duration::from_secs(90));

        // Zero would make every call time out immediately -> ignored.
        pool.set_tool_timeout("sleepy", Duration::ZERO);
        pool.set_default_timeout(Duration::ZERO);
        assert_eq!(pool.timeout_for("sleepy"), Duration::from_secs(5));
        assert_eq!(pool.timeout_for("unknown"), Duration::from_secs(90));
    }

    #[test]
    fn concurrency_safety_can_be_overridden_per_tool() {
        let mut pool = pool_with(Duration::ZERO);
        assert!(pool.is_concurrency_safe("sleepy"));
        pool.set_tool_concurrency_safe("sleepy", false);
        assert!(!pool.is_concurrency_safe("sleepy"));
        assert!(pool.is_concurrency_safe("unknown"));
    }

    #[tokio::test]
    async fn configured_timeout_is_applied_and_the_message_is_honest() {
        let mut pool = pool_with(Duration::from_millis(400));
        pool.set_tool_timeout("sleepy", Duration::from_millis(50));

        let result = pool.execute_tool("sleepy", json!({})).await.unwrap();
        assert!(result.is_error);
        assert!(result.output.contains("'sleepy'"));
        assert!(result.output.contains("0.1 seconds") || result.output.contains("0.0 seconds"));
        assert!(result.output.contains("may still be running"));
        assert!(!result.output.contains("timed out after"));
    }

    #[tokio::test]
    async fn a_longer_timeout_lets_a_slow_tool_finish() {
        let mut pool = pool_with(Duration::from_millis(150));
        pool.set_default_timeout(Duration::from_millis(20));
        let timed_out = pool.execute_tool("sleepy", json!({})).await.unwrap();
        assert!(timed_out.is_error);

        pool.set_tool_timeout("sleepy", Duration::from_secs(5));
        let finished = pool.execute_tool("sleepy", json!({})).await.unwrap();
        assert!(!finished.is_error);
        assert_eq!(finished.output, "done");
    }

    #[test]
    fn seconds_are_formatted_without_losing_sub_second_timeouts() {
        assert_eq!(format_seconds(Duration::from_secs(30)), "30");
        assert_eq!(format_seconds(Duration::from_millis(1500)), "1.5");
    }
}
