use serde_json::{json, Value};
use std::collections::HashMap;
use std::time::Duration;

use crate::error::{AgentError, Result};
use crate::tools::{Tool, ToolResult};

pub struct ToolPool {
    tools: HashMap<String, Box<dyn Tool>>,
    cached_schemas: Vec<Value>,
}

impl ToolPool {
    pub fn new() -> Self {
        Self {
            tools: HashMap::new(),
            cached_schemas: Vec::new(),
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

    pub fn timeout_for(&self, name: &str) -> Duration {
        self.tools
            .get(name)
            .map(|t| t.timeout())
            .unwrap_or_else(|| Duration::from_secs(30))
    }

    pub fn is_concurrency_safe(&self, name: &str) -> bool {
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

        let timeout = tool.timeout();
        match tokio::time::timeout(timeout, tool.execute(args)).await {
            Ok(result) => result,
            Err(_) => Ok(ToolResult::err(format!(
                "ERROR: Tool '{}' timed out after {} seconds.",
                name,
                timeout.as_secs()
            ))),
        }
    }
}

impl Default for ToolPool {
    fn default() -> Self {
        Self::new()
    }
}