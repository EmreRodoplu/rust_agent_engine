use async_trait::async_trait;
use serde_json::Value;

use crate::error::Result;
use crate::memory::Message;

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

        // Provider-aware conversion (OpenAI `choices[0].message` / Anthropic content
        // blocks incl. `tool_use` -> internal tool_calls).
        let message = self.parse_chat_response(&raw)?;

        Ok(ChatResponse {
            message,
            raw: Some(raw),
        })
    }
}
