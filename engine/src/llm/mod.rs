use async_trait::async_trait;
use serde_json::Value;

use crate::error::Result;
use crate::memory::{Message, Role};

#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub message: Message,
    pub raw: Option<Value>,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    TextDelta(String),
    ToolCallDelta { index: usize, fragment: Value },
    Done,
}

#[async_trait]
pub trait LLMProvider: Send + Sync {
    fn name(&self) -> &str;

    async fn chat(
        &self,
        messages: Vec<Message>,
        tools: Option<Vec<Value>>,
    ) -> Result<ChatResponse>;
}

pub use crate::client::{LLMClient, LLMConfig};

#[async_trait]
impl LLMProvider for LLMClient {
    fn name(&self) -> &str {
        "llm_client"
    }

    async fn chat(
        &self,
        messages: Vec<Message>,
        tools: Option<Vec<Value>>,
    ) -> Result<ChatResponse> {
        let raw = self.send_request(messages, tools).await?;

        let content = raw["choices"][0]["message"]["content"]
            .as_str()
            .map(|s| s.to_string())
            .or_else(|| {
                raw["content"]
                    .as_array()
                    .and_then(|arr| arr.first())
                    .and_then(|c| c["text"].as_str())
                    .map(|s| s.to_string())
            });

        let tool_calls_val = &raw["choices"][0]["message"]["tool_calls"];
        let tool_calls = if tool_calls_val.is_null() {
            None
        } else {
            Some(tool_calls_val.clone())
        };

        Ok(ChatResponse {
            message: Message {
                role: Role::Assistant,
                content,
                tool_calls,
                tool_call_id: None,
            },
            raw: Some(raw),
        })
    }
}