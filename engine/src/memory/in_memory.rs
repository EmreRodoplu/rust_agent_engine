use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::Arc;
use tokio::sync::RwLock;
use super::{prune_messages_by_tokens, AgentMemory, Message};

#[derive(Clone)]
pub struct InMemoryHistory {
    pub store: Arc<RwLock<HashMap<String, Vec<Message>>>>,
}

impl InMemoryHistory {
    pub fn new() -> Self {
        Self {
            store: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl Default for InMemoryHistory {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl AgentMemory for InMemoryHistory {
    async fn add_message(&self, session_id: &str, msg: Message) -> anyhow::Result<()> {
        let mut store = self.store.write().await;
        store.entry(session_id.to_string()).or_default().push(msg);
        Ok(())
    }

    async fn get_history(&self, session_id: &str) -> anyhow::Result<Vec<Message>> {
        let store = self.store.read().await;
        Ok(store.get(session_id).cloned().unwrap_or_default())
    }

    async fn set_history(&self, session_id: &str, messages: Vec<Message>) -> anyhow::Result<()> {
        let mut store = self.store.write().await;
        store.insert(session_id.to_string(), messages);
        Ok(())
    }

    async fn clear(&self, session_id: &str) -> anyhow::Result<()> {
        let mut store = self.store.write().await;
        store.remove(session_id);
        Ok(())
    }

    async fn get_active_sessions(&self) -> anyhow::Result<Vec<String>> {
        let store = self.store.read().await;
        Ok(store.keys().cloned().collect())
    }

    // Same pruning as the default implementation, but the write-back keeps messages
    // that were appended to the session while the token counting was running.
    async fn prune_by_tokens(&self, session_id: &str, max_tokens: usize) -> anyhow::Result<()> {
        let snapshot = self.get_history(session_id).await?;
        if snapshot.is_empty() {
            return Ok(());
        }

        let snapshot_len = snapshot.len();
        let (mut pruned, changed) = prune_messages_by_tokens(snapshot, max_tokens);
        if !changed {
            return Ok(());
        }

        let mut store = self.store.write().await;
        match store.get_mut(session_id) {
            Some(current) if current.len() >= snapshot_len => {
                pruned.extend(current.drain(snapshot_len..));
                *current = pruned;
            }
            // Cleared or rewritten in the meantime: nothing safe to write back.
            _ => {}
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::Role;
    use serde_json::json;

    fn roles(messages: &[Message]) -> Vec<Role> {
        messages.iter().map(|m| m.role.clone()).collect()
    }

    #[tokio::test]
    async fn prune_by_tokens_removes_tool_call_group_as_a_unit() {
        let memory = InMemoryHistory::new();
        let long_output = "lorem ipsum dolor sit amet ".repeat(200);
        let history = vec![
            Message::system("You are a helpful agent."),
            Message::user("search the docs"),
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(json!([{ "id": "call_1", "type": "function", "function": { "name": "rag", "arguments": "{}" } }])),
                tool_call_id: None,
            },
            Message {
                role: Role::Tool,
                content: Some(long_output),
                tool_calls: None,
                tool_call_id: Some("call_1".to_string()),
            },
            Message::assistant("Here is what I found."),
            Message::user("thanks, and now?"),
            Message::assistant("Anything else?"),
        ];
        for msg in history {
            memory.add_message("s1", msg).await.unwrap();
        }

        memory.prune_by_tokens("s1", 200).await.unwrap();

        let pruned = memory.get_history("s1").await.unwrap();
        assert_eq!(roles(&pruned), vec![Role::System, Role::User, Role::Assistant]);
        assert_eq!(pruned[1].content.as_deref(), Some("thanks, and now?"));
    }

    #[tokio::test]
    async fn prune_by_tokens_is_a_noop_under_budget_and_for_unknown_sessions() {
        let memory = InMemoryHistory::new();
        memory.add_message("s1", Message::system("sys")).await.unwrap();
        memory.add_message("s1", Message::user("hi")).await.unwrap();
        memory.add_message("s1", Message::assistant("hello")).await.unwrap();

        memory.prune_by_tokens("s1", 4096).await.unwrap();
        memory.prune_by_tokens("missing", 10).await.unwrap();

        assert_eq!(memory.get_history("s1").await.unwrap().len(), 3);
        assert!(memory.get_history("missing").await.unwrap().is_empty());
        assert_eq!(memory.get_active_sessions().await.unwrap(), vec!["s1".to_string()]);
    }
}