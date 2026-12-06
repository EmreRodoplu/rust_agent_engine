use std::sync::OnceLock;

use serde::{Deserialize, Serialize};
use serde_json::Value;
use async_trait::async_trait;
use tiktoken_rs::{cl100k_base, CoreBPE};

pub mod in_memory;
pub mod redis_memory;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Value>,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
}

impl Message {
    pub fn system(content: &str) -> Self {
        Self {
            role: Role::System,
            content: Some(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn user(content: &str) -> Self {
        Self {
            role: Role::User,
            content: Some(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
        }
    }

    pub fn assistant(content: &str) -> Self {
        Self {
            role: Role::Assistant,
            content: Some(content.to_string()),
            tool_calls: None,
            tool_call_id: None,
        }
    }
}


#[async_trait]
pub trait AgentMemory: Send + Sync {
    async fn add_message(&self, session_id: &str, msg: Message) -> anyhow::Result<()>;
    
    async fn get_history(&self, session_id: &str) -> anyhow::Result<Vec<Message>>;
    
    async fn set_history(&self, session_id: &str, messages: Vec<Message>) -> anyhow::Result<()>;
    
    async fn clear(&self, session_id: &str) -> anyhow::Result<()>;

    async fn get_active_sessions(&self) -> anyhow::Result<Vec<String>>;

    /// Turn-based pruning (see [`prune_messages_by_tokens`]). The history is only
    /// rewritten when pruning actually changed something.
    async fn prune_by_tokens(&self, session_id: &str, max_tokens: usize) -> anyhow::Result<()> {
        let messages = self.get_history(session_id).await?;

        if messages.is_empty() {
            return Ok(());
        }

        let (pruned, changed) = prune_messages_by_tokens(messages, max_tokens);
        if changed {
            self.set_history(session_id, pruned).await?;
        }
        Ok(())
    }
}

// Rough per-message framing cost (role + separators) of the chat format.
const MESSAGE_OVERHEAD_TOKENS: usize = 4;

static TOKENIZER: OnceLock<Option<CoreBPE>> = OnceLock::new();

// Building the cl100k BPE table costs ~50 ms, so it is built once per process.
fn tokenizer() -> Option<&'static CoreBPE> {
    TOKENIZER
        .get_or_init(|| match cl100k_base() {
            Ok(bpe) => Some(bpe),
            Err(e) => {
                tracing::error!("Could not initialize the tokenizer, falling back to a byte-based estimate: {}", e);
                None
            }
        })
        .as_ref()
}

fn count_text_tokens(text: &str) -> usize {
    match tokenizer() {
        Some(bpe) => bpe.encode_with_special_tokens(text).len(),
        None => text.len().div_ceil(4),
    }
}

/// Token cost of a single message: content + serialized tool_calls + tool_call_id
/// plus a small fixed per-message overhead.
pub fn count_message_tokens(msg: &Message) -> usize {
    let mut tokens = MESSAGE_OVERHEAD_TOKENS;
    if let Some(content) = &msg.content {
        tokens += count_text_tokens(content);
    }
    if let Some(tool_calls) = &msg.tool_calls {
        let tool_str = serde_json::to_string(tool_calls).unwrap_or_default();
        tokens += count_text_tokens(&tool_str);
    }
    if let Some(tool_call_id) = &msg.tool_call_id {
        tokens += count_text_tokens(tool_call_id);
    }
    tokens
}

/// Token cost of a whole history, using the same rule as `prune_by_tokens`.
pub fn count_history_tokens(messages: &[Message]) -> usize {
    messages.iter().map(count_message_tokens).sum()
}

fn tool_call_ids(msg: &Message) -> Vec<String> {
    if msg.role != Role::Assistant {
        return Vec::new();
    }
    match msg.tool_calls.as_ref().and_then(|v| v.as_array()) {
        Some(calls) => calls
            .iter()
            .map(|tc| tc["id"].as_str().unwrap_or_default().to_string())
            .collect(),
        None => Vec::new(),
    }
}

/// Returns a history that an OpenAI-compatible API will accept:
/// - `tool` messages that do not directly follow an assistant message whose
///   `tool_calls` contain their `tool_call_id` are dropped (orphans, duplicates),
/// - an assistant `tool_calls` message that did not receive a result for EVERY
///   call is dropped together with its partial results (also when it is the last
///   message: an unanswered `tool_calls` message is never valid to send),
/// - an empty/non-array `tool_calls` field is stripped from assistant messages.
///
/// Nothing else is reordered or removed.
pub fn sanitize_history(messages: Vec<Message>) -> Vec<Message> {
    sanitize_impl(messages, false).0
}

// `keep_trailing_incomplete`: keep an unanswered tool_calls group at the very end
// of the history. Used when the result is PERSISTED (pruning), because the tool
// results of a still running turn may simply not have been written yet.
fn sanitize_impl(messages: Vec<Message>, keep_trailing_incomplete: bool) -> (Vec<Message>, bool) {
    let total = messages.len();
    let mut out: Vec<Message> = Vec::with_capacity(total);
    let mut changed = false;
    let mut iter = messages.into_iter().peekable();

    while let Some(mut msg) = iter.next() {
        if msg.role == Role::Tool {
            // Not consumed by a tool_calls group below -> orphan.
            changed = true;
            continue;
        }

        let mut pending_ids = tool_call_ids(&msg);
        if pending_ids.is_empty() {
            if msg.role == Role::Assistant && msg.tool_calls.is_some() {
                msg.tool_calls = None;
                if msg.content.is_none() {
                    msg.content = Some(String::new());
                }
                changed = true;
            }
            out.push(msg);
            continue;
        }

        let mut results: Vec<Message> = Vec::new();
        let mut dropped_results = false;
        while let Some(result) = iter.next_if(|m| m.role == Role::Tool) {
            let id = result.tool_call_id.as_deref().unwrap_or_default();
            match pending_ids.iter().position(|p| p == id) {
                Some(pos) => {
                    pending_ids.swap_remove(pos);
                    results.push(result);
                }
                None => dropped_results = true,
            }
        }

        let is_trailing = iter.peek().is_none();
        if pending_ids.is_empty() || (keep_trailing_incomplete && is_trailing) {
            changed |= dropped_results;
            out.push(msg);
            out.extend(results);
        } else {
            changed = true;
        }
    }

    (out, changed)
}

/// Turn-based pruning of a history down to `max_tokens`. Returns the pruned
/// history and whether anything was changed.
///
/// - a system message at index 0 is always kept,
/// - messages are removed in whole turns (a `user` message and everything up to
///   the next `user` message), oldest first, so an assistant `tool_calls` message
///   always leaves together with all of its `tool` results,
/// - leftovers in front of the first `user` message are dropped, so the first
///   non-system message is always a `user` message,
/// - the most recent turn is always kept, even if the budget is still exceeded.
pub fn prune_messages_by_tokens(messages: Vec<Message>, max_tokens: usize) -> (Vec<Message>, bool) {
    let (mut messages, mut changed) = sanitize_impl(messages, true);

    let head = match messages.first() {
        Some(first) if first.role == Role::System => 1,
        _ => 0,
    };

    let turn_starts: Vec<usize> = (head..messages.len())
        .filter(|&i| messages[i].role == Role::User)
        .collect();
    if turn_starts.is_empty() {
        // No user turn at all: there is no safe place to cut.
        return (messages, changed);
    }

    let counts: Vec<usize> = messages.iter().map(count_message_tokens).collect();
    let system_tokens: usize = counts[..head].iter().sum();
    let mut kept_tokens: usize = counts[turn_starts[0]..].iter().sum();

    let mut first_kept_turn = 0;
    while system_tokens + kept_tokens > max_tokens && first_kept_turn + 1 < turn_starts.len() {
        let turn = turn_starts[first_kept_turn]..turn_starts[first_kept_turn + 1];
        kept_tokens -= counts[turn].iter().sum::<usize>();
        first_kept_turn += 1;
    }

    if system_tokens + kept_tokens > max_tokens {
        tracing::warn!(
            "History budget of {} tokens cannot be met: system prompt ({} tokens) + most recent turn ({} tokens) are always kept.",
            max_tokens, system_tokens, kept_tokens
        );
    }

    let cut = turn_starts[first_kept_turn];
    if cut > head {
        messages.drain(head..cut);
        changed = true;
    }

    (messages, changed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn assistant_calls(ids: &[&str]) -> Message {
        let calls: Vec<Value> = ids
            .iter()
            .map(|id| json!({ "id": id, "type": "function", "function": { "name": "search", "arguments": "{\"q\":\"x\"}" } }))
            .collect();
        Message {
            role: Role::Assistant,
            content: None,
            tool_calls: Some(json!(calls)),
            tool_call_id: None,
        }
    }

    fn tool(id: &str, content: &str) -> Message {
        Message {
            role: Role::Tool,
            content: Some(content.to_string()),
            tool_calls: None,
            tool_call_id: Some(id.to_string()),
        }
    }

    fn roles(messages: &[Message]) -> String {
        messages
            .iter()
            .map(|m| match m.role {
                Role::System => "S",
                Role::User => "U",
                Role::Assistant if m.tool_calls.is_some() => "A*",
                Role::Assistant => "A",
                Role::Tool => "T",
            })
            .collect::<Vec<_>>()
            .join(",")
    }

    // What an OpenAI-compatible API requires: every `tool` message directly follows
    // (only other tool messages in between) an assistant message whose tool_calls
    // contain its id, and every tool_call is answered.
    fn assert_api_valid(messages: &[Message]) {
        let mut i = 0;
        while i < messages.len() {
            let msg = &messages[i];
            assert_ne!(msg.role, Role::Tool, "orphan tool message at {} in [{}]", i, roles(messages));
            let mut pending = tool_call_ids(msg);
            i += 1;
            if msg.tool_calls.is_some() {
                assert!(!pending.is_empty(), "empty tool_calls at {} in [{}]", i - 1, roles(messages));
            }
            while i < messages.len() && messages[i].role == Role::Tool && !pending.is_empty() {
                let id = messages[i].tool_call_id.clone().unwrap_or_default();
                let pos = pending.iter().position(|p| *p == id);
                assert!(pos.is_some(), "tool result '{}' does not match in [{}]", id, roles(messages));
                pending.swap_remove(pos.unwrap());
                i += 1;
            }
            assert!(pending.is_empty(), "unanswered tool_calls {:?} in [{}]", pending, roles(messages));
        }
    }

    fn assert_first_non_system_is_user(messages: &[Message]) {
        let first = messages.iter().find(|m| m.role != Role::System);
        if let Some(first) = first {
            assert_eq!(first.role, Role::User, "history starts with a non-user message: [{}]", roles(messages));
        }
    }

    fn parallel_history() -> Vec<Message> {
        let long = "The quick brown fox jumps over the lazy dog. ".repeat(20);
        vec![
            Message::system("You are a helpful assistant with tools."),
            Message::user("compare both documents"),
            assistant_calls(&["call_1", "call_2"]),
            tool("call_1", &long),
            tool("call_2", &long),
            Message::assistant("Both documents talk about foxes."),
            Message::user("and the dog?"),
            assistant_calls(&["call_3"]),
            tool("call_3", &long),
            Message::assistant("The dog is lazy."),
            Message::user("thanks"),
            Message::assistant("You are welcome."),
        ]
    }

    #[test]
    fn count_history_tokens_sums_content_tool_calls_and_overhead() {
        assert_eq!(count_history_tokens(&[]), 0);

        let user = Message::user("hello world");
        assert_eq!(count_message_tokens(&user), MESSAGE_OVERHEAD_TOKENS + count_text_tokens("hello world"));

        let call = assistant_calls(&["call_1"]);
        let calls_json = serde_json::to_string(call.tool_calls.as_ref().unwrap()).unwrap();
        assert_eq!(count_message_tokens(&call), MESSAGE_OVERHEAD_TOKENS + count_text_tokens(&calls_json));

        let result = tool("call_1", "42");
        assert_eq!(
            count_message_tokens(&result),
            MESSAGE_OVERHEAD_TOKENS + count_text_tokens("42") + count_text_tokens("call_1")
        );

        let history = vec![user.clone(), call.clone(), result.clone()];
        assert_eq!(
            count_history_tokens(&history),
            count_message_tokens(&user) + count_message_tokens(&call) + count_message_tokens(&result)
        );
    }

    #[test]
    fn tokenizer_is_cached() {
        let first = tokenizer().expect("cl100k_base must load") as *const CoreBPE;
        let second = tokenizer().unwrap() as *const CoreBPE;
        assert_eq!(first, second);
    }

    #[test]
    fn sanitize_keeps_a_valid_history_untouched() {
        let history = parallel_history();
        let (sanitized, changed) = sanitize_impl(history.clone(), false);
        assert!(!changed);
        assert_eq!(roles(&sanitized), roles(&history));
        assert_api_valid(&sanitized);
    }

    #[test]
    fn sanitize_drops_orphan_tool_messages() {
        // Exactly what the old one-by-one pruning left behind.
        let history = vec![
            Message::system("sys"),
            tool("call_1", "orphan"),
            Message::assistant("answer"),
            Message::user("next"),
        ];
        let sanitized = sanitize_history(history);
        assert_eq!(roles(&sanitized), "S,A,U");

        // Second result of a parallel call whose assistant message is gone.
        let history = vec![tool("call_1", "a"), tool("call_2", "b"), Message::user("hi")];
        assert_eq!(roles(&sanitize_history(history)), "U");
    }

    #[test]
    fn sanitize_drops_tool_result_with_unknown_or_duplicate_id() {
        let history = vec![
            Message::user("q"),
            assistant_calls(&["call_1"]),
            tool("call_1", "ok"),
            tool("call_1", "duplicate"),
            tool("call_9", "unknown"),
            Message::assistant("done"),
        ];
        let sanitized = sanitize_history(history);
        assert_eq!(roles(&sanitized), "U,A*,T,A");
        assert_eq!(sanitized[2].content.as_deref(), Some("ok"));
        assert_api_valid(&sanitized);
    }

    #[test]
    fn sanitize_drops_tool_calls_with_missing_or_partial_results() {
        // No result at all, followed by a new user turn.
        let history = vec![
            Message::user("q1"),
            assistant_calls(&["call_1"]),
            Message::user("q2"),
            Message::assistant("a2"),
        ];
        assert_eq!(roles(&sanitize_history(history)), "U,U,A");

        // Partial results of a parallel call.
        let history = vec![
            Message::user("q1"),
            assistant_calls(&["call_1", "call_2"]),
            tool("call_1", "only one"),
            Message::user("q2"),
        ];
        assert_eq!(roles(&sanitize_history(history)), "U,U");

        // A trailing unanswered tool_calls message is not valid to send either.
        let history = vec![
            Message::user("q1"),
            assistant_calls(&["call_1", "call_2"]),
            tool("call_2", "only one"),
        ];
        assert_eq!(roles(&sanitize_history(history)), "U");
    }

    #[test]
    fn sanitize_does_not_de_interleave() {
        // Two concurrent runs wrote into the same session: the result no longer
        // directly follows its tool_calls message, so both halves are dropped.
        let history = vec![
            Message::user("q1"),
            assistant_calls(&["call_1"]),
            Message::user("q2"),
            tool("call_1", "late"),
            Message::assistant("a"),
        ];
        let sanitized = sanitize_history(history);
        assert_eq!(roles(&sanitized), "U,U,A");
        assert_api_valid(&sanitized);
    }

    #[test]
    fn sanitize_matches_results_per_group_when_ids_repeat() {
        // Providers without ids get `call_local_<idx>`, which repeats in every turn.
        let history = vec![
            Message::user("q1"),
            assistant_calls(&["call_local_0", "call_local_1"]),
            tool("call_local_1", "b"),
            tool("call_local_0", "a"),
            Message::assistant("a1"),
            Message::user("q2"),
            assistant_calls(&["call_local_0"]),
            tool("call_local_0", "c"),
            Message::assistant("a2"),
            tool("call_local_0", "orphan with a known id"),
        ];
        let sanitized = sanitize_history(history);
        assert_eq!(roles(&sanitized), "U,A*,T,T,A,U,A*,T,A");
        assert_api_valid(&sanitized);
    }

    #[test]
    fn sanitize_strips_empty_tool_calls() {
        let history = vec![
            Message::user("q"),
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(json!([])),
                tool_call_id: None,
            },
        ];
        let sanitized = sanitize_history(history);
        assert_eq!(roles(&sanitized), "U,A");
        assert!(sanitized[1].tool_calls.is_none());
        assert_eq!(sanitized[1].content.as_deref(), Some(""));
    }

    #[test]
    fn sanitize_is_idempotent() {
        let mut history = parallel_history();
        history.remove(2); // drop assistant(tool_calls) -> two orphans
        history.remove(7); // drop tool(call_3) -> unanswered call
        let once = sanitize_history(history);
        assert_api_valid(&once);
        let (twice, changed) = sanitize_impl(once.clone(), false);
        assert!(!changed);
        assert_eq!(roles(&once), roles(&twice));
    }

    #[test]
    fn prune_reproduces_the_audited_scenario_without_orphans() {
        let history = vec![
            Message::system("sys"),
            Message::user("find it"),
            assistant_calls(&["call_1"]),
            tool("call_1", &"long rag output ".repeat(300)),
            Message::assistant("final answer"),
        ];
        let total = count_history_tokens(&history);
        // Old behaviour: user + assistant(tool_calls) removed, tool message kept.
        let budget = total - count_message_tokens(&history[1]) - count_message_tokens(&history[2]);
        let (pruned, changed) = prune_messages_by_tokens(history.clone(), budget);
        // Single (most recent) turn: kept as a whole.
        assert!(!changed);
        assert_eq!(roles(&pruned), "S,U,A*,T,A");

        let mut two_turns = history;
        two_turns.push(Message::user("next question"));
        two_turns.push(Message::assistant("next answer"));
        let (pruned, changed) = prune_messages_by_tokens(two_turns, budget);
        assert!(changed);
        assert_eq!(roles(&pruned), "S,U,A");
        assert_eq!(pruned[1].content.as_deref(), Some("next question"));
    }

    #[test]
    fn prune_budget_sweep_never_breaks_the_history() {
        let history = parallel_history();
        let total = count_history_tokens(&history);
        let last_turn = count_history_tokens(&history[10..]);
        let system = count_message_tokens(&history[0]);

        for budget in 0..=(total + 20) {
            let (pruned, changed) = prune_messages_by_tokens(history.clone(), budget);
            assert_api_valid(&pruned);
            assert_first_non_system_is_user(&pruned);
            assert_eq!(pruned[0].role, Role::System, "system prompt lost at budget {}", budget);
            assert_eq!(pruned[0].content, history[0].content);
            // The most recent turn always survives.
            let n = pruned.len();
            assert_eq!(roles(&pruned[n - 2..]), "U,A");
            assert_eq!(pruned[n - 1].content.as_deref(), Some("You are welcome."));

            let tokens = count_history_tokens(&pruned);
            if budget >= system + last_turn {
                assert!(tokens <= budget, "budget {} exceeded: {}", budget, tokens);
            } else {
                assert_eq!(roles(&pruned), "S,U,A");
            }
            assert_eq!(changed, pruned.len() != history.len());
            if budget >= total {
                assert!(!changed);
            }
        }
    }

    #[test]
    fn prune_budget_sweep_without_system_prompt() {
        let history: Vec<Message> = parallel_history().into_iter().skip(1).collect();
        let total = count_history_tokens(&history);
        for budget in (0..=(total + 20)).step_by(7) {
            let (pruned, _) = prune_messages_by_tokens(history.clone(), budget);
            assert!(!pruned.is_empty());
            assert_api_valid(&pruned);
            assert_first_non_system_is_user(&pruned);
        }
    }

    #[test]
    fn prune_removes_the_largest_possible_suffix_of_whole_turns() {
        let history = parallel_history();
        // Budget fits the system prompt + the last two turns exactly.
        let budget = count_message_tokens(&history[0]) + count_history_tokens(&history[6..]);
        let (pruned, changed) = prune_messages_by_tokens(history.clone(), budget);
        assert!(changed);
        assert_eq!(roles(&pruned), "S,U,A*,T,A,U,A");

        let (pruned, _) = prune_messages_by_tokens(history, budget - 1);
        assert_eq!(roles(&pruned), "S,U,A");
    }

    #[test]
    fn prune_system_only_and_empty_histories() {
        let (pruned, changed) = prune_messages_by_tokens(Vec::new(), 10);
        assert!(pruned.is_empty());
        assert!(!changed);

        let (pruned, changed) = prune_messages_by_tokens(vec![Message::system("only the system prompt")], 0);
        assert_eq!(roles(&pruned), "S");
        assert!(!changed);
    }

    #[test]
    fn prune_keeps_the_latest_turn_when_the_system_prompt_exceeds_the_budget() {
        let history = vec![
            Message::system(&"You are a very detailed assistant. ".repeat(100)),
            Message::user("old question"),
            Message::assistant("old answer"),
            Message::user("hi"),
            Message::assistant("hello"),
        ];
        let (pruned, changed) = prune_messages_by_tokens(history, 100);
        assert!(changed);
        assert_eq!(roles(&pruned), "S,U,A");
        assert_eq!(pruned[1].content.as_deref(), Some("hi"));
    }

    #[test]
    fn prune_heals_leftovers_of_the_old_pruning_even_under_budget() {
        let history = vec![
            Message::system("sys"),
            tool("call_1", "orphan"),
            tool("call_2", "orphan"),
            Message::assistant("answer to a question that is gone"),
            Message::user("next"),
            Message::assistant("ok"),
        ];
        let (pruned, changed) = prune_messages_by_tokens(history, 100_000);
        assert!(changed);
        assert_eq!(roles(&pruned), "S,U,A");
    }

    #[test]
    fn prune_keeps_an_in_flight_tool_call_at_the_end() {
        // The tool results of a running turn may not have been written yet; the
        // persisted history must not lose the tool_calls message they belong to.
        let history = vec![
            Message::system("sys"),
            Message::user("old"),
            Message::assistant("old answer"),
            Message::user("q"),
            assistant_calls(&["call_1", "call_2"]),
            tool("call_1", "first result"),
        ];
        let (pruned, changed) = prune_messages_by_tokens(history.clone(), 100_000);
        assert!(!changed);
        assert_eq!(roles(&pruned), "S,U,A,U,A*,T");

        let (pruned, changed) = prune_messages_by_tokens(history, 0);
        assert!(changed);
        assert_eq!(roles(&pruned), "S,U,A*,T");
        // ... while the copy that is sent to the API is strict.
        assert_eq!(roles(&sanitize_history(pruned)), "S,U");
    }

    #[test]
    fn prune_without_any_user_turn_does_not_cut() {
        let history = vec![Message::system("sys"), Message::assistant("greeting")];
        let (pruned, changed) = prune_messages_by_tokens(history, 0);
        assert!(!changed);
        assert_eq!(roles(&pruned), "S,A");
    }
}
