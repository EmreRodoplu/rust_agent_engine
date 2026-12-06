use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, Instant};
use tokio::sync::{OwnedMutexGuard, RwLock};

use crate::client::{LLMClient, LLMConfig};
use crate::error::{AgentError, Result};
use crate::guard::{
    ConfirmationDecision, ToolCallConfirmer, ToolCallDecision, ToolCallGuard, ToolCallRequest, TraceSink,
};
use crate::memory::{sanitize_history, AgentMemory, Message, Role};
use crate::pool::ToolPool;
use crate::tools::ToolResult;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AgentPhase {
    Reasoning,
    ToolCalling,
    Observing,
    Finished,
    Failed,
}

pub struct AgentState {
    pub session_id: String,
    pub step: usize,
    pub max_steps: usize,
    pub consecutive_errors: u32,
    pub phase: AgentPhase,
    pub final_answer: Option<String>,
    pub last_error: Option<AgentError>,
    pub pending_tool_calls: Vec<Value>,
    /// Non-standard fields of the last LLM response (see `guard`); empty object if none.
    pub last_response_metadata: Value,
    pub started_at: Instant,
    pub max_wall_time: Option<Duration>,
    cancel: Option<CancelFlag>,
    // Messages of this run that are part of every request but not yet in the memory
    // (the user message until the first LLM answer arrives), so a run that fails
    // before the LLM answered leaves no trace in the persisted history.
    unpersisted: Vec<Message>,
    // Self-healing hints: only sent with the retry request, never persisted.
    transient_warnings: Vec<Message>,
}

impl AgentState {
    fn new(session_id: &str, max_steps: usize, max_wall_time: Option<Duration>) -> Self {
        Self {
            session_id: session_id.to_string(),
            step: 0,
            max_steps,
            consecutive_errors: 0,
            phase: AgentPhase::Reasoning,
            final_answer: None,
            last_error: None,
            pending_tool_calls: Vec::new(),
            last_response_metadata: json!({}),
            started_at: Instant::now(),
            max_wall_time,
            cancel: None,
            unpersisted: Vec::new(),
            transient_warnings: Vec::new(),
        }
    }

    fn wall_time_exceeded(&self) -> bool {
        self.max_wall_time
            .map(|limit| self.started_at.elapsed() >= limit)
            .unwrap_or(false)
    }

    fn cancelled(&self) -> bool {
        self.cancel.as_ref().is_some_and(CancelFlag::is_cancelled)
    }

    fn remaining_wall_time(&self) -> Option<Duration> {
        self.max_wall_time
            .map(|limit| limit.saturating_sub(self.started_at.elapsed()))
    }
}

/// Cooperative cancellation of a run. The loop checks it between its phases: a
/// cancelled run never STARTS a tool (pending tool calls are answered with a synthetic
/// "NOT executed" result, so the history stays valid) and ends with
/// [`AgentError::Cancelled`]. A tool that is already running is not interrupted.
#[derive(Clone, Default, Debug)]
pub struct CancelFlag(Arc<AtomicBool>);

impl CancelFlag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn cancel(&self) {
        self.0.store(true, Ordering::SeqCst);
    }

    pub fn is_cancelled(&self) -> bool {
        self.0.load(Ordering::SeqCst)
    }
}

/// Options of [`Agent::run_with_options`].
#[derive(Clone, Debug)]
pub struct RunOptions {
    pub max_steps: usize,
    pub max_wall_time: Option<Duration>,
    /// Prune the session to this many tokens after the run, during the SAME hold of
    /// the session lock: a caller that is already queued for the session cannot get
    /// in between the run and its prune (and delay the answer of this run).
    pub prune_to_tokens: Option<usize>,
    pub cancel: Option<CancelFlag>,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            max_steps: 15,
            max_wall_time: None,
            prune_to_tokens: None,
            cancel: None,
        }
    }
}

/// Longest wait for the session lock. A run that hangs must not block every later
/// caller of the same session forever.
const DEFAULT_SESSION_LOCK_TIMEOUT: Duration = Duration::from_secs(600);

// (memory instance, session id): two agents only share a lock when they share the
// memory object, so a tool that runs ANOTHER agent with its own memory cannot deadlock.
type SessionKey = (usize, String);

const SESSION_LOCK_SWEEP_MIN: usize = 64;

struct SessionLocks {
    // Weak: an entry dies as soon as no run holds / waits for the lock any more.
    map: HashMap<SessionKey, Weak<tokio::sync::Mutex<()>>>,
    sweep_at: usize,
}

static SESSION_LOCKS: OnceLock<std::sync::Mutex<SessionLocks>> = OnceLock::new();

fn session_lock(key: SessionKey) -> Arc<tokio::sync::Mutex<()>> {
    let registry = SESSION_LOCKS.get_or_init(|| {
        std::sync::Mutex::new(SessionLocks {
            map: HashMap::new(),
            sweep_at: SESSION_LOCK_SWEEP_MIN,
        })
    });
    let mut locks = registry.lock().unwrap_or_else(|e| e.into_inner());

    if let Some(existing) = locks.map.get(&key).and_then(Weak::upgrade) {
        return existing;
    }

    // Amortized cleanup of dead entries: the map never holds more than
    // max(64, 2 x live sessions) entries.
    if locks.map.len() >= locks.sweep_at {
        locks.map.retain(|_, lock| lock.strong_count() > 0);
        locks.sweep_at = (locks.map.len() * 2).max(SESSION_LOCK_SWEEP_MIN);
    }

    let lock = Arc::new(tokio::sync::Mutex::new(()));
    locks.map.insert(key, Arc::downgrade(&lock));
    lock
}

/// Exclusive access to one session of one memory; released on drop.
pub struct SessionGuard {
    _guard: OwnedMutexGuard<()>,
}

pub struct Agent {
    pub name: String,
    pub system_prompt: String,
    client: LLMClient,
    tools: Option<Arc<RwLock<ToolPool>>>,
    pub memory: Arc<dyn AgentMemory>,
    session_lock_timeout: Duration,
    tool_call_guard: Option<Arc<dyn ToolCallGuard>>,
    tool_call_confirmer: Option<Arc<dyn ToolCallConfirmer>>,
    trace_sink: Option<Arc<dyn TraceSink>>,
}

impl Agent {
    pub fn new(
        name: &str,
        system_prompt: &str,
        config: LLMConfig,
        memory: Arc<dyn AgentMemory>,
    ) -> Self {
        Self {
            name: name.to_string(),
            system_prompt: system_prompt.to_string(),
            client: LLMClient::new(config),
            tools: None,
            memory,
            session_lock_timeout: DEFAULT_SESSION_LOCK_TIMEOUT,
            tool_call_guard: None,
            tool_call_confirmer: None,
            trace_sink: None,
        }
    }

    /// Asked about every tool call before it runs (see [`crate::guard`]). `None`
    /// removes the guard.
    pub fn set_tool_call_guard(&mut self, guard: Option<Arc<dyn ToolCallGuard>>) {
        self.tool_call_guard = guard;
    }

    /// Asked about the calls the guard sends for confirmation
    /// ([`ToolCallDecision::Confirm`]). Without one, such calls are blocked. `None`
    /// removes it.
    pub fn set_tool_call_confirmer(&mut self, confirmer: Option<Arc<dyn ToolCallConfirmer>>) {
        self.tool_call_confirmer = confirmer;
    }

    /// Receives one JSON event per step of every run (see [`crate::guard::TraceSink`]).
    /// `None` removes the sink.
    pub fn set_trace_sink(&mut self, sink: Option<Arc<dyn TraceSink>>) {
        self.trace_sink = sink;
    }

    fn trace(&self, event: Value) {
        if let Some(sink) = &self.trace_sink {
            sink.record(event);
        }
    }

    /// Longest wait for a session that is busy with another run (default 600 s).
    /// Zero is ignored.
    pub fn set_session_lock_timeout(&mut self, timeout: Duration) {
        if !timeout.is_zero() {
            self.session_lock_timeout = timeout;
        }
    }

    pub fn set_tools(&mut self, pool: Arc<RwLock<ToolPool>>) {
        self.tools = Some(pool);
    }

    pub fn register_tool(&mut self, tool: Box<dyn crate::tools::Tool>) -> Result<()> {
        let tool_name = tool.name();
        self.with_pool_mut(&tool_name, |pool| pool.register_tool(tool))
    }

    /// Timeout of a single tool (default: the tool's own `timeout()`, 30 s).
    pub fn set_tool_timeout(&mut self, tool_name: &str, timeout: Duration) -> Result<()> {
        self.with_pool_mut(tool_name, |pool| pool.set_tool_timeout(tool_name, timeout))
    }

    /// Timeout for all tools of this agent that have no per-tool timeout.
    pub fn set_default_tool_timeout(&mut self, timeout: Duration) -> Result<()> {
        self.with_pool_mut("*", |pool| pool.set_default_timeout(timeout))
    }

    /// `false` runs the tool sequentially (in tool_calls order) instead of in parallel
    /// with the other calls of the same turn.
    pub fn set_tool_concurrency_safe(&mut self, tool_name: &str, concurrency_safe: bool) -> Result<()> {
        self.with_pool_mut(tool_name, |pool| {
            pool.set_tool_concurrency_safe(tool_name, concurrency_safe)
        })
    }

    fn with_pool_mut<F: FnOnce(&mut ToolPool)>(&mut self, tool_name: &str, f: F) -> Result<()> {
        let pool_arc = self
            .tools
            .get_or_insert_with(|| Arc::new(RwLock::new(crate::pool::ToolPool::new())));

        match pool_arc.try_write() {
            Ok(mut pool) => {
                f(&mut pool);
                Ok(())
            }
            Err(_) => Err(AgentError::ToolRegisterLocked(tool_name.to_string())),
        }
    }

    /// Waits for exclusive access to `session_id` of this agent's memory. Every run
    /// holds this lock from its first read to its last write, so concurrent runs on
    /// one session are serialized instead of interleaving their messages.
    /// The wait is bounded (`set_session_lock_timeout`, default 600 s): a session that
    /// stays busy for longer yields [`AgentError::SessionBusy`] instead of blocking forever.
    /// Do NOT call `run_with_stream*` / `prune_session` while holding the guard.
    pub async fn lock_session(&self, session_id: &str) -> Result<SessionGuard> {
        let memory_id = Arc::as_ptr(&self.memory) as *const () as usize;
        let lock = session_lock((memory_id, session_id.to_string()));
        match tokio::time::timeout(self.session_lock_timeout, lock.lock_owned()).await {
            Ok(guard) => Ok(SessionGuard { _guard: guard }),
            Err(_) => Err(AgentError::SessionBusy {
                session_id: session_id.to_string(),
                waited_secs: self.session_lock_timeout.as_secs(),
            }),
        }
    }

    /// `memory.prune_by_tokens` under the session lock, i.e. never in the middle of a run.
    /// To prune right after a run use `RunOptions::prune_to_tokens` instead: it does
    /// both under ONE hold of the lock.
    pub async fn prune_session(&self, session_id: &str, max_tokens: usize) -> Result<()> {
        let _session = self.lock_session(session_id).await?;
        self.memory.prune_by_tokens(session_id, max_tokens).await?;
        Ok(())
    }

    pub async fn run_with_stream(
        &self,
        session_id: &str,
        user_input: &str,
        callback: Option<Box<dyn Fn(String) + Send + Sync>>,
        max_steps: usize,
    ) -> Result<String> {
        self.run_with_stream_ex(session_id, user_input, callback, max_steps, None)
            .await
    }

    pub async fn run_with_stream_ex(
        &self,
        session_id: &str,
        user_input: &str,
        callback: Option<Box<dyn Fn(String) + Send + Sync>>,
        max_steps: usize,
        max_wall_time: Option<Duration>,
    ) -> Result<String> {
        let options = RunOptions {
            max_steps,
            max_wall_time,
            ..RunOptions::default()
        };
        self.run_with_options(session_id, user_input, callback, options)
            .await
    }

    /// One user turn. The session lock is taken ONCE for the run and the optional
    /// prune that follows it, and released before this returns.
    pub async fn run_with_options(
        &self,
        session_id: &str,
        user_input: &str,
        callback: Option<Box<dyn Fn(String) + Send + Sync>>,
        options: RunOptions,
    ) -> Result<String> {
        let _session = self.lock_session(session_id).await?;
        let result = self
            .run_locked(session_id, user_input, callback, &options)
            .await;

        if let Some(max_tokens) = options.prune_to_tokens {
            if let Err(e) = self.memory.prune_by_tokens(session_id, max_tokens).await {
                tracing::warn!("Failed to prune the memory of session '{}': {}", session_id, e);
            }
        }
        result
    }

    async fn run_locked(
        &self,
        session_id: &str,
        user_input: &str,
        callback: Option<Box<dyn Fn(String) + Send + Sync>>,
        options: &RunOptions,
    ) -> Result<String> {
        let max_steps = options.max_steps;
        let max_wall_time = options.max_wall_time;
        self.sync_system_prompt(session_id).await?;

        let schemas = if let Some(pool) = &self.tools {
            Some(pool.read().await.get_tool_schemas())
        } else {
            None
        };

        // The wall clock starts after the wait for the session lock.
        let mut state = AgentState::new(session_id, max_steps, max_wall_time);
        state.cancel = options.cancel.clone();
        state.unpersisted.push(Message::user(user_input));

        while state.step < state.max_steps {
            // Terminal phases first: an answer that is already there is returned even
            // if the wall time ran out in the meantime.
            match state.phase {
                AgentPhase::Finished => {
                    return Ok(state.final_answer.unwrap_or_default());
                }
                AgentPhase::Failed => {
                    return Err(state.last_error.unwrap_or_else(|| {
                        AgentError::InternalError("Agent failed without a detailed error".into())
                    }));
                }
                _ => {}
            }

            if state.cancelled() {
                // The caller gave up (e.g. its stream callback failed): no tool of this
                // run may start any more.
                self.abort_pending_tool_calls(&mut state, "the run was cancelled by the caller")
                    .await?;
                return Err(AgentError::Cancelled);
            }

            if state.wall_time_exceeded() {
                // Never leave an assistant tool_calls message without its results behind.
                self.abort_pending_tool_calls(&mut state, "the run was aborted (max_wall_time exceeded)")
                    .await?;
                return Err(wall_time_error(max_wall_time));
            }

            match state.phase {
                AgentPhase::Reasoning => {
                    self.phase_reason(&mut state, schemas.clone(), &callback)
                        .await?;
                }
                AgentPhase::ToolCalling => {
                    self.phase_tool_calling(&mut state).await?;
                }
                AgentPhase::Observing => {
                    state.phase = AgentPhase::Reasoning;
                    state.step += 1;
                }
                AgentPhase::Finished | AgentPhase::Failed => {}
            }
        }

        match state.phase {
            AgentPhase::Finished => Ok(state.final_answer.unwrap_or_default()),
            AgentPhase::Failed => Err(state.last_error.unwrap_or_else(|| {
                AgentError::InternalError("Agent failed without a detailed error".into())
            })),
            _ => Err(AgentError::MaxStepsExceeded(max_steps)),
        }
    }

    // The persisted system message has to follow the CONFIGURED prompt: sessions
    // outlive the process (Redis), so an edited prompt would otherwise never apply.
    async fn sync_system_prompt(&self, session_id: &str) -> Result<()> {
        let history = self.memory.get_history(session_id).await?;
        let was_empty = history.is_empty();

        let (history, changed) = apply_system_prompt(history, &self.system_prompt);
        if !changed {
            return Ok(());
        }

        if was_empty {
            self.memory
                .add_message(session_id, Message::system(&self.system_prompt))
                .await?;
        } else {
            tracing::info!(
                "Agent '{}': system prompt of session '{}' differs from the configured one; updating the stored prompt.",
                self.name,
                session_id
            );
            self.memory.set_history(session_id, history).await?;
        }
        Ok(())
    }

    async fn phase_reason(
        &self,
        state: &mut AgentState,
        schemas: Option<Vec<Value>>,
        callback: &Option<Box<dyn Fn(String) + Send + Sync>>,
    ) -> Result<()> {
        // A persisted history can be poisoned (crashed run, interleaved writers, old
        // pruning): orphan tool messages / unanswered tool_calls make every provider
        // answer 400 forever, so only a sanitized COPY is ever sent.
        let mut current_messages = sanitize_history(self.memory.get_history(&state.session_id).await?);
        current_messages.extend(state.unpersisted.iter().cloned());
        current_messages.extend(state.transient_warnings.iter().cloned());

        // Only cloned when someone records them.
        let traced_request = self.trace_sink.as_ref().map(|_| {
            (
                json!(current_messages),
                json!(schemas
                    .as_deref()
                    .unwrap_or_default()
                    .iter()
                    .map(|s| s["function"]["name"].clone())
                    .collect::<Vec<Value>>()),
            )
        });

        let request = self
            .client
            .send_stream_request_with_metadata(current_messages, schemas, callback);
        let response = match state.remaining_wall_time() {
            Some(remaining) => match tokio::time::timeout(remaining, request).await {
                Ok(response) => response,
                Err(_) => {
                    state.phase = AgentPhase::Failed;
                    state.last_error = Some(wall_time_error(state.max_wall_time));
                    return Ok(());
                }
            },
            None => request.await,
        };

        let (mut response_msg, metadata) = match response {
            Ok(answer) => answer,
            Err(e) => {
                if e.is_healable_tool_format_error() {
                    tracing::warn!(
                        "[API GUARDRAIL] LLM provider rejected the malformed tool call, self-healing activated: {}",
                        e
                    );
                    state.transient_warnings.push(Message::user(&format!(
                        "SYSTEM WARNING: Your last tool call was rejected by the API server! Details: {}. Please fix the parameter types (e.g., use integer instead of string) and try again.",
                        e
                    )));

                    state.consecutive_errors += 1;
                    if state.consecutive_errors >= 3 {
                        state.phase = AgentPhase::Failed;
                        state.last_error = Some(AgentError::ToolValidation(format!(
                            "LLM hit API validation errors 3 times in a row. Death loop prevented. Last error: {}",
                            e
                        )));
                    } else {
                        state.step += 1;
                    }
                    return Ok(());
                }

                state.phase = AgentPhase::Failed;
                state.last_error = Some(e);
                return Ok(());
            }
        };

        normalize_tool_calls(&mut response_msg);
        if let Some((messages, tools)) = traced_request {
            self.trace(json!({
                "event": "llm_response",
                "session_id": state.session_id,
                "step": state.step,
                "request_messages": messages,
                "tools": tools,
                "response": response_msg,
                "metadata": metadata,
            }));
        }
        state.last_response_metadata = metadata;

        // The LLM answered: now the turn becomes part of the history.
        for msg in std::mem::take(&mut state.unpersisted) {
            self.memory.add_message(&state.session_id, msg).await?;
        }
        state.transient_warnings.clear();

        self.memory
            .add_message(&state.session_id, response_msg.clone())
            .await?;

        if let Some(tool_calls) = response_msg.tool_calls {
            let calls_array = tool_calls.as_array().cloned().unwrap_or_default();
            if calls_array.is_empty() {
                state.final_answer = Some(response_msg.content.unwrap_or_default());
                state.phase = AgentPhase::Finished;
            } else {
                state.pending_tool_calls = calls_array;
                state.phase = AgentPhase::ToolCalling;
            }
        } else {
            state.final_answer = Some(response_msg.content.unwrap_or_default());
            state.phase = AgentPhase::Finished;
        }

        Ok(())
    }

    // Answers every pending tool call with a synthetic error result, so the persisted
    // assistant tool_calls message stays valid for the next request.
    async fn abort_pending_tool_calls(&self, state: &mut AgentState, reason: &str) -> Result<()> {
        for tc in std::mem::take(&mut state.pending_tool_calls) {
            let (call_id, name, _) = tool_call_parts(&tc);
            let result = ToolResult::err(format!(
                "ERROR: Tool '{}' was NOT executed: {}.",
                name, reason
            ));
            self.write_tool_observation(&state.session_id, call_id, result)
                .await?;
        }
        Ok(())
    }

    async fn phase_tool_calling(&self, state: &mut AgentState) -> Result<()> {
        let tools_arc = match &self.tools {
            Some(t) => t.clone(),
            None => {
                self.abort_pending_tool_calls(state, "this agent has no tools")
                    .await?;
                state.phase = AgentPhase::Failed;
                state.last_error = Some(AgentError::InternalError(
                    "Agent called a tool but the tool pool is not defined.".into(),
                ));
                return Ok(());
            }
        };

        let requested = std::mem::take(&mut state.pending_tool_calls);
        let mut has_error_in_this_step = false;

        let mut calls = Vec::with_capacity(requested.len());
        for tc in requested {
            match self.check_tool_call(state, &tc).await {
                None => calls.push(tc),
                Some(why_not) => {
                    let (call_id, name, _) = tool_call_parts(&tc);
                    has_error_in_this_step = true;
                    let result = ToolResult::err(format!(
                        "ERROR: Tool '{}' was NOT executed: {}. Do not repeat the same call; choose another tool, ask the user, or answer without it.",
                        name, why_not
                    ));
                    self.write_tool_observation(&state.session_id, call_id, result)
                        .await?;
                }
            }
        }

        let mut parallel_calls = Vec::new();
        let mut sequential_calls = Vec::new();
        {
            let pool = tools_arc.read().await;
            for tc in calls {
                let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                if pool.is_concurrency_safe(&name) {
                    parallel_calls.push(tc);
                } else {
                    sequential_calls.push(tc);
                }
            }
        }

        let mut handles = Vec::new();
        for tc in parallel_calls {
            let pool_clone = tools_arc.clone();
            let (call_id, name, args) = tool_call_parts(&tc);

            handles.push((
                call_id,
                tokio::spawn(async move {
                    Self::execute_one_tool(pool_clone, name, args).await
                }),
            ));
        }

        for (call_id, handle) in handles {
            let tool_result = match handle.await {
                Ok(res) => res,
                Err(join_err) => {
                    if join_err.is_panic() {
                        ToolResult::err(
                            "ERROR: System panicked during tool execution (Thread Panic).",
                        )
                    } else {
                        ToolResult::err(
                            "ERROR: Thread was cancelled during tool execution (Task Cancelled).",
                        )
                    }
                }
            };
            if tool_result.is_error {
                has_error_in_this_step = true;
            }
            self.write_tool_observation(&state.session_id, call_id, tool_result)
                .await?;
        }

        for tc in sequential_calls {
            let (call_id, name, args) = tool_call_parts(&tc);
            let tool_result = if state.cancelled() {
                ToolResult::err(format!(
                    "ERROR: Tool '{}' was NOT executed: the run was cancelled by the caller.",
                    name
                ))
            } else {
                Self::execute_one_tool(tools_arc.clone(), name, args).await
            };
            if tool_result.is_error {
                has_error_in_this_step = true;
            }
            self.write_tool_observation(&state.session_id, call_id, tool_result)
                .await?;
        }

        if has_error_in_this_step {
            state.consecutive_errors += 1;
            if state.consecutive_errors >= 3 {
                state.phase = AgentPhase::Failed;
                state.last_error = Some(AgentError::ToolValidation(
                    "LLM called an invalid tool 3 times in a row. Death loop prevented.".into(),
                ));
                return Ok(());
            }
        } else {
            state.consecutive_errors = 0;
        }

        state.phase = AgentPhase::Observing;
        Ok(())
    }

    // None: the call may run. Some(why): it must not, and `why` completes the sentence
    // "Tool 'x' was NOT executed: ..." shown to the model. No guard: every call runs.
    async fn check_tool_call(&self, state: &AgentState, tc: &Value) -> Option<String> {
        let guard = self.tool_call_guard.as_ref()?;
        let (call_id, tool_name, arguments) = tool_call_parts(tc);
        let request = ToolCallRequest {
            session_id: state.session_id.clone(),
            step: state.step,
            call_id,
            tool_name,
            arguments,
            response_metadata: state.last_response_metadata.clone(),
        };
        let decision = guard.check(&request).await;
        let (verdict, reason) = match &decision {
            ToolCallDecision::Allow => ("allow", None),
            ToolCallDecision::Block(reason) => ("block", Some(reason.as_str())),
            ToolCallDecision::Confirm(reason) => ("confirm", Some(reason.as_str())),
        };
        if verdict == "block" {
            tracing::info!(
                "Agent '{}': tool call '{}' ({}) blocked by the guard: {}",
                self.name,
                request.tool_name,
                request.call_id,
                reason.unwrap_or_default()
            );
        }
        self.trace(json!({
            "event": "guard_decision",
            "session_id": request.session_id,
            "step": request.step,
            "call_id": request.call_id,
            "tool_name": request.tool_name,
            "decision": verdict,
            "reason": reason,
        }));
        match decision {
            ToolCallDecision::Allow => None,
            ToolCallDecision::Block(reason) => Some(format!("it was blocked by the tool-call guard ({})", reason)),
            ToolCallDecision::Confirm(reason) => self.confirm_tool_call(&request, &reason).await,
        }
    }

    async fn confirm_tool_call(&self, request: &ToolCallRequest, reason: &str) -> Option<String> {
        let (approved, message, why_not) = match &self.tool_call_confirmer {
            None => {
                tracing::warn!(
                    "Agent '{}': the guard asked for confirmation of tool call '{}' ({}) but no confirmer is installed; the call is blocked.",
                    self.name,
                    request.tool_name,
                    request.call_id
                );
                let message = "no confirmation handler is installed".to_string();
                let why_not = format!("it needs the user's confirmation ({}), but {}", reason, message);
                (false, Some(message), Some(why_not))
            }
            Some(confirmer) => match confirmer.confirm(request, reason).await {
                ConfirmationDecision::Approve => (true, None, None),
                ConfirmationDecision::Decline(message) => {
                    let message = message.trim().to_string();
                    let why_not = if message.is_empty() {
                        "the user declined it".to_string()
                    } else {
                        format!("the user declined it ({})", message)
                    };
                    (false, Some(message), Some(why_not))
                }
            },
        };
        self.trace(json!({
            "event": "confirmation",
            "session_id": request.session_id,
            "step": request.step,
            "call_id": request.call_id,
            "tool_name": request.tool_name,
            "approved": approved,
            "reason": message,
        }));
        why_not
    }

    async fn execute_one_tool(
        pool_arc: Arc<RwLock<ToolPool>>,
        name: String,
        args: Value,
    ) -> ToolResult {
        let args_val = match parse_tool_arguments(&args) {
            Ok(val) => val,
            Err(e) => {
                return ToolResult::err(format!(
                    "ERROR: The JSON arguments you sent could not be parsed. Syntax error: {}. Please fix the JSON format and try again.",
                    e
                ));
            }
        };

        if name.is_empty() {
            return ToolResult::err(
                "ERROR: LLM made a call with an empty/invalid tool name.",
            );
        }

        let pool = pool_arc.read().await;
        match pool.execute_tool(&name, args_val).await {
            Ok(result) => result,
            Err(e) => ToolResult::err(format!(
                "ERROR: Tool execution failed. Details: {}",
                e
            )),
        }
    }

    async fn write_tool_observation(
        &self,
        session_id: &str,
        call_id: String,
        tool_result: ToolResult,
    ) -> Result<()> {
        self.trace(json!({
            "event": "tool_result",
            "session_id": session_id,
            "call_id": call_id,
            "is_error": tool_result.is_error,
            "output": tool_result.output,
        }));
        self.memory
            .add_message(
                session_id,
                Message {
                    role: Role::Tool,
                    content: Some(tool_result.output),
                    tool_calls: None,
                    tool_call_id: Some(call_id),
                },
            )
            .await?;
        Ok(())
    }
}

fn wall_time_error(max_wall_time: Option<Duration>) -> AgentError {
    AgentError::InternalError(format!(
        "Agent exceeded max_wall_time ({:?})",
        max_wall_time
    ))
}

// (call id, tool name, raw `arguments` value) of one tool call.
fn tool_call_parts(tc: &Value) -> (String, String, Value) {
    (
        tc["id"].as_str().unwrap_or_default().to_string(),
        tc["function"]["name"].as_str().unwrap_or("").to_string(),
        tc["function"]["arguments"].clone(),
    )
}

// Tool arguments arrive as a JSON string. Parameterless calls are sent as "" (or
// null / nothing at all) by many OpenAI-compatible servers: that means `{}`, it is
// not a syntax error the model could fix.
fn parse_tool_arguments(raw: &Value) -> std::result::Result<Value, String> {
    let parsed = match raw {
        Value::Null => return Ok(json!({})),
        Value::String(s) if s.trim().is_empty() => return Ok(json!({})),
        Value::String(s) => serde_json::from_str::<Value>(s).map_err(|e| e.to_string())?,
        Value::Object(_) => raw.clone(),
        other => return Err(format!("expected a JSON object, got `{}`", other)),
    };
    Ok(if parsed.is_null() { json!({}) } else { parsed })
}

// What goes into the history must be valid for the next request: `arguments` is
// always a JSON string and never empty.
fn normalize_tool_calls(msg: &mut Message) {
    let Some(calls) = msg.tool_calls.as_mut().and_then(|tc| tc.as_array_mut()) else {
        return;
    };
    for call in calls {
        let Some(function) = call.get_mut("function").filter(|f| f.is_object()) else {
            continue;
        };
        let normalized = match function.get("arguments") {
            Some(Value::String(s)) if !s.trim().is_empty() => continue,
            Some(Value::String(_)) | Some(Value::Null) | None => "{}".to_string(),
            Some(other) => other.to_string(),
        };
        function["arguments"] = Value::String(normalized);
    }
}

// Exactly one system message, at index 0, carrying the configured prompt. Only the
// agent writes system messages, so every other one is an outdated / duplicated prompt.
// An agent WITHOUT a prompt leaves the history alone.
fn apply_system_prompt(mut history: Vec<Message>, system_prompt: &str) -> (Vec<Message>, bool) {
    if system_prompt.is_empty() {
        return (history, false);
    }

    let system_count = history.iter().filter(|m| m.role == Role::System).count();
    let up_to_date = system_count == 1
        && history[0].role == Role::System
        && history[0].content.as_deref() == Some(system_prompt);
    if up_to_date {
        return (history, false);
    }

    history.retain(|m| m.role != Role::System);
    history.insert(0, Message::system(system_prompt));
    (history, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::memory::in_memory::InMemoryHistory;
    use crate::tools::Tool;
    use async_trait::async_trait;
    use crate::client::mock_llm::{answer, answer_after, http_error, spawn_mock, tool_call, MockLlm, MockResponse};
    use std::sync::atomic::{AtomicUsize, Ordering};

    // ---------- pure helpers ----------

    #[test]
    fn empty_arguments_mean_an_empty_object() {
        assert_eq!(parse_tool_arguments(&json!("")).unwrap(), json!({}));
        assert_eq!(parse_tool_arguments(&json!("  \n")).unwrap(), json!({}));
        assert_eq!(parse_tool_arguments(&Value::Null).unwrap(), json!({}));
        assert_eq!(parse_tool_arguments(&json!("null")).unwrap(), json!({}));
        assert_eq!(parse_tool_arguments(&json!("{}")).unwrap(), json!({}));
        assert_eq!(parse_tool_arguments(&json!("{\"a\": 1}")).unwrap(), json!({"a": 1}));
        assert_eq!(parse_tool_arguments(&json!({"a": 1})).unwrap(), json!({"a": 1}));
        assert!(parse_tool_arguments(&json!("{\"a\": ")).is_err());
        assert!(parse_tool_arguments(&json!(5)).is_err());
    }

    #[test]
    fn persisted_tool_calls_always_carry_valid_arguments() {
        let mut msg = Message {
            role: Role::Assistant,
            content: None,
            tool_calls: Some(json!([
                {"id": "a", "type": "function", "function": {"name": "t", "arguments": ""}},
                {"id": "b", "type": "function", "function": {"name": "t"}},
                {"id": "c", "type": "function", "function": {"name": "t", "arguments": {"x": 1}}},
                {"id": "d", "type": "function", "function": {"name": "t", "arguments": "{\"y\":2}"}}
            ])),
            tool_call_id: None,
        };
        normalize_tool_calls(&mut msg);
        let args: Vec<Value> = msg.tool_calls.unwrap().as_array().unwrap()
            .iter().map(|c| c["function"]["arguments"].clone()).collect();
        assert_eq!(args, vec![json!("{}"), json!("{}"), json!("{\"x\":1}"), json!("{\"y\":2}")]);
    }

    #[test]
    fn system_prompt_is_inserted_refreshed_and_deduplicated() {
        let roles = |h: &[Message]| h.iter().map(|m| m.role.clone()).collect::<Vec<_>>();

        let (h, changed) = apply_system_prompt(vec![], "NEW");
        assert!(changed);
        assert_eq!(h[0].content.as_deref(), Some("NEW"));

        let stored = vec![Message::system("OLD"), Message::user("u"), Message::assistant("a")];
        let (h, changed) = apply_system_prompt(stored.clone(), "OLD");
        assert!(!changed);
        assert_eq!(h.len(), 3);

        let (h, changed) = apply_system_prompt(stored.clone(), "NEW");
        assert!(changed);
        assert_eq!(roles(&h), vec![Role::System, Role::User, Role::Assistant]);
        assert_eq!(h[0].content.as_deref(), Some("NEW"));

        // session that started without a prompt / got a late or duplicated prompt
        let late = vec![Message::user("u"), Message::system("OLD"), Message::assistant("a"), Message::system("OLD")];
        let (h, changed) = apply_system_prompt(late, "NEW");
        assert!(changed);
        assert_eq!(roles(&h), vec![Role::System, Role::User, Role::Assistant]);

        // an agent without a prompt never touches the history
        let (h, changed) = apply_system_prompt(stored, "");
        assert!(!changed);
        assert_eq!(h[0].content.as_deref(), Some("OLD"));
    }

    #[tokio::test]
    async fn session_locks_serialize_per_key_and_do_not_leak() {
        let a1 = session_lock((1, "lock-test-a".into()));
        let a2 = session_lock((1, "lock-test-a".into()));
        let b = session_lock((1, "lock-test-b".into()));
        let other_memory = session_lock((2, "lock-test-a".into()));
        assert!(Arc::ptr_eq(&a1, &a2));
        assert!(!Arc::ptr_eq(&a1, &b));
        assert!(!Arc::ptr_eq(&a1, &other_memory));

        let held = a1.clone().lock_owned().await;
        assert!(a2.try_lock().is_err());
        assert!(b.try_lock().is_ok());
        drop(held);
        assert!(a2.try_lock().is_ok());

        // Dead entries are swept: thousands of finished sessions do not accumulate.
        for i in 0..5000 {
            drop(session_lock((3, format!("lock-test-leak-{}", i))));
        }
        let registry = SESSION_LOCKS.get().unwrap().lock().unwrap();
        let live = registry.map.values().filter(|w| w.strong_count() > 0).count();
        assert!(
            registry.map.len() <= (live * 2).max(SESSION_LOCK_SWEEP_MIN) + 1,
            "map holds {} entries for {} live locks",
            registry.map.len(),
            live
        );
    }

    // ---------- tool-call guard, response metadata and trace (crate::guard) ----------

    struct RecordingGuard {
        block: bool,
        seen: std::sync::Mutex<Vec<ToolCallRequest>>,
    }

    #[async_trait]
    impl ToolCallGuard for RecordingGuard {
        async fn check(&self, request: &ToolCallRequest) -> ToolCallDecision {
            self.seen.lock().unwrap().push(request.clone());
            if self.block {
                ToolCallDecision::Block("entropy too high".into())
            } else {
                ToolCallDecision::Allow
            }
        }
    }

    #[derive(Default)]
    struct VecSink(std::sync::Mutex<Vec<Value>>);

    impl TraceSink for VecSink {
        fn record(&self, event: Value) {
            self.0.lock().unwrap().push(event);
        }
    }

    // A tool call whose SSE events carry a non-standard top-level field, like a local
    // inference server that reports internal signals.
    fn tool_call_with_signals(id: &str, name: &str, signals: Value) -> MockResponse {
        crate::client::mock_llm::raw(
            200,
            &crate::client::mock_llm::sse(&[
                json!({"id": "chunk-1", "model": "m", "choices": [{"delta": {"tool_calls": [
                    {"index": 0, "id": id, "type": "function", "function": {"name": name, "arguments": "{}"}}
                ]}}]}),
                json!({"id": "chunk-1", "choices": [{"delta": {}, "finish_reason": "tool_calls"}], "tool_signals": signals}),
            ]),
        )
    }

    fn guarded_agent(mock: &MockLlm, memory: Arc<dyn AgentMemory>, guard: Arc<RecordingGuard>, calls: Arc<AtomicUsize>) -> Agent {
        let mut agent = agent_for(mock, "SYS", memory);
        agent
            .register_tool(Box::new(CountingTool { calls, sleep: Duration::ZERO }))
            .unwrap();
        agent.set_tool_call_guard(Some(guard));
        agent
    }

    #[tokio::test]
    async fn blocked_tool_call_is_not_executed_and_the_model_is_told_why() {
        let mock = spawn_mock(vec![
            tool_call_with_signals("call_1", "get_time", json!({"entropy": 1.7})),
            answer("Saati bilemiyorum."),
        ])
        .await;
        let memory = Arc::new(InMemoryHistory::new());
        let guard = Arc::new(RecordingGuard { block: true, seen: Default::default() });
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = guarded_agent(&mock, memory.clone(), guard.clone(), calls.clone());

        let out = agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(out, "Saati bilemiyorum.");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "a blocked tool must never run");

        // The guard saw the call together with the server's extra fields only.
        {
            let seen = guard.seen.lock().unwrap();
            assert_eq!(seen.len(), 1);
            assert_eq!(seen[0].tool_name, "get_time");
            assert_eq!(seen[0].call_id, "call_1");
            assert_eq!(seen[0].step, 0);
            assert_eq!(seen[0].response_metadata, json!({"tool_signals": {"entropy": 1.7}}));
        }

        // The history stays valid: the tool_calls message is answered by an observation.
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        assert_eq!(history[3].tool_call_id.as_deref(), Some("call_1"));
        let observation = history[3].content.as_deref().unwrap();
        assert!(observation.contains("NOT executed") && observation.contains("entropy too high"), "{}", observation);
        assert_eq!(sent_roles(&mock.requests()[1]), vec!["system", "user", "assistant", "tool"]);
    }

    #[tokio::test]
    async fn allowed_tool_call_runs_normally() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}"), answer("Saat 12:00")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let guard = Arc::new(RecordingGuard { block: false, seen: Default::default() });
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = guarded_agent(&mock, memory.clone(), guard.clone(), calls.clone());

        let out = agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(out, "Saat 12:00");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        // Plain OpenAI chunks carry no metadata.
        assert_eq!(guard.seen.lock().unwrap()[0].response_metadata, json!({}));
    }

    #[tokio::test]
    async fn repeatedly_blocked_calls_end_the_run_instead_of_looping() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let guard = Arc::new(RecordingGuard { block: true, seen: Default::default() });
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = guarded_agent(&mock, memory, guard.clone(), calls.clone());

        let err = agent.run_with_stream("s", "saat kaç?", None, 10).await.unwrap_err();
        assert!(matches!(err, AgentError::ToolValidation(_)), "{:?}", err);
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert_eq!(guard.seen.lock().unwrap().len(), 3);
    }

    #[tokio::test]
    async fn trace_records_every_step_of_a_run() {
        let mock = spawn_mock(vec![
            tool_call_with_signals("call_1", "get_time", json!({"entropy": 0.1})),
            answer("Saat 12:00"),
        ])
        .await;
        let memory = Arc::new(InMemoryHistory::new());
        let guard = Arc::new(RecordingGuard { block: false, seen: Default::default() });
        let calls = Arc::new(AtomicUsize::new(0));
        let mut agent = guarded_agent(&mock, memory, guard, calls);
        let sink = Arc::new(VecSink::default());
        agent.set_trace_sink(Some(sink.clone()));

        agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();

        let events = sink.0.lock().unwrap();
        let kinds: Vec<&str> = events.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["llm_response", "guard_decision", "tool_result", "llm_response"]);

        let first = &events[0];
        assert_eq!(first["step"], json!(0));
        assert_eq!(first["tools"], json!(["get_time"]));
        assert_eq!(first["metadata"], json!({"tool_signals": {"entropy": 0.1}}));
        assert_eq!(first["response"]["tool_calls"][0]["function"]["name"], json!("get_time"));
        // exactly the messages of the request
        assert_eq!(first["request_messages"], mock.requests()[0]["messages"]);

        assert_eq!(events[1]["decision"], json!("allow"));
        assert_eq!(events[1]["reason"], Value::Null);
        assert_eq!(events[2]["call_id"], json!("call_1"));
        assert_eq!(events[2]["is_error"], json!(false));
        assert_eq!(events[3]["step"], json!(1));
        assert_eq!(events[3]["metadata"], json!({}));
    }

    // ---------- confirmation (ToolCallDecision::Confirm + ToolCallConfirmer) ----------

    struct ConfirmGuard;

    #[async_trait]
    impl ToolCallGuard for ConfirmGuard {
        async fn check(&self, _request: &ToolCallRequest) -> ToolCallDecision {
            ToolCallDecision::Confirm("changes data".into())
        }
    }

    struct RecordingConfirmer {
        decision: ConfirmationDecision,
        seen: std::sync::Mutex<Vec<(String, String)>>, // (tool name, reason)
    }

    #[async_trait]
    impl ToolCallConfirmer for RecordingConfirmer {
        async fn confirm(&self, request: &ToolCallRequest, reason: &str) -> ConfirmationDecision {
            self.seen.lock().unwrap().push((request.tool_name.clone(), reason.to_string()));
            self.decision.clone()
        }
    }

    fn confirming_agent(
        mock: &MockLlm,
        memory: Arc<dyn AgentMemory>,
        confirmer: Option<Arc<RecordingConfirmer>>,
        calls: Arc<AtomicUsize>,
    ) -> Agent {
        let mut agent = agent_for(mock, "SYS", memory);
        agent
            .register_tool(Box::new(CountingTool { calls, sleep: Duration::ZERO }))
            .unwrap();
        agent.set_tool_call_guard(Some(Arc::new(ConfirmGuard)));
        if let Some(confirmer) = confirmer {
            agent.set_tool_call_confirmer(Some(confirmer));
        }
        agent
    }

    #[tokio::test]
    async fn approved_confirmation_runs_the_tool() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}"), answer("Saat 12:00")]).await;
        let confirmer = Arc::new(RecordingConfirmer { decision: ConfirmationDecision::Approve, seen: Default::default() });
        let calls = Arc::new(AtomicUsize::new(0));
        let mut agent = confirming_agent(&mock, Arc::new(InMemoryHistory::new()), Some(confirmer.clone()), calls.clone());
        let sink = Arc::new(VecSink::default());
        agent.set_trace_sink(Some(sink.clone()));

        let out = agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(out, "Saat 12:00");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(*confirmer.seen.lock().unwrap(), vec![("get_time".to_string(), "changes data".to_string())]);

        let events = sink.0.lock().unwrap();
        let kinds: Vec<&str> = events.iter().map(|e| e["event"].as_str().unwrap()).collect();
        assert_eq!(kinds, vec!["llm_response", "guard_decision", "confirmation", "tool_result", "llm_response"]);
        assert_eq!(events[1]["decision"], json!("confirm"));
        assert_eq!(events[1]["reason"], json!("changes data"));
        assert_eq!(events[2]["approved"], json!(true));
        assert_eq!(events[2]["reason"], Value::Null);
    }

    #[tokio::test]
    async fn declined_confirmation_is_not_executed_and_the_model_is_told_why() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}"), answer("Tamam, çalıştırmadım.")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let confirmer = Arc::new(RecordingConfirmer {
            decision: ConfirmationDecision::Decline("use the backup instead".into()),
            seen: Default::default(),
        });
        let calls = Arc::new(AtomicUsize::new(0));
        let agent = confirming_agent(&mock, memory.clone(), Some(confirmer), calls.clone());

        let out = agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(out, "Tamam, çalıştırmadım.");
        assert_eq!(calls.load(Ordering::SeqCst), 0, "a declined tool must never run");
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        let observation = history[3].content.as_deref().unwrap();
        assert!(
            observation.contains("NOT executed")
                && observation.contains("the user declined it")
                && observation.contains("use the backup instead"),
            "{}",
            observation
        );
    }

    #[tokio::test]
    async fn confirmation_without_a_confirmer_blocks_the_call() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}"), answer("Yapamadım.")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let mut agent = confirming_agent(&mock, memory.clone(), None, calls.clone());
        let sink = Arc::new(VecSink::default());
        agent.set_trace_sink(Some(sink.clone()));

        agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 0, "fail-closed: no confirmer, no execution");
        let history = memory.get_history("s").await.unwrap();
        let observation = history[3].content.as_deref().unwrap();
        assert!(
            observation.contains("NOT executed") && observation.contains("no confirmation handler is installed"),
            "{}",
            observation
        );
        let events = sink.0.lock().unwrap();
        let confirmation = events.iter().find(|e| e["event"] == "confirmation").unwrap();
        assert_eq!(confirmation["approved"], json!(false));
        assert_eq!(confirmation["reason"], json!("no confirmation handler is installed"));
    }

    // ---------- agent loop against the local mock LLM server (client::mock_llm; no network, no Redis) ----------

    struct CountingTool {
        calls: Arc<AtomicUsize>,
        sleep: Duration,
    }

    #[async_trait]
    impl Tool for CountingTool {
        fn name(&self) -> String {
            "get_time".to_string()
        }

        fn description(&self) -> String {
            "Returns the time".to_string()
        }

        fn schema(&self) -> Value {
            json!({"type": "object", "properties": {}})
        }

        async fn execute(&self, args: Value) -> Result<ToolResult> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            tokio::time::sleep(self.sleep).await;
            Ok(ToolResult::ok(format!("12:00 args={}", args)))
        }
    }

    fn agent_for(mock: &MockLlm, prompt: &str, memory: Arc<dyn AgentMemory>) -> Agent {
        let config = LLMConfig::new("mock-model", Some("test-key"), Some("openai"), Some(&mock.url)).unwrap();
        Agent::new("tester", prompt, config, memory)
    }

    fn roles(messages: &[Message]) -> Vec<Role> {
        messages.iter().map(|m| m.role.clone()).collect()
    }

    fn sent_roles(request: &Value) -> Vec<String> {
        request["messages"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["role"].as_str().unwrap().to_string())
            .collect()
    }

    #[tokio::test]
    async fn plain_run_persists_system_user_assistant() {
        let mock = spawn_mock(vec![answer("Merhaba!")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        let streamed = Arc::new(std::sync::Mutex::new(String::new()));
        let sink = streamed.clone();
        let cb: Box<dyn Fn(String) + Send + Sync> = Box::new(move |t| sink.lock().unwrap().push_str(&t));

        let out = agent.run_with_stream("s", "selam", Some(cb), 5).await.unwrap();
        assert_eq!(out, "Merhaba!");
        assert_eq!(*streamed.lock().unwrap(), "Merhaba!");

        let history = memory.get_history("s").await.unwrap();
        assert_eq!(roles(&history), vec![Role::System, Role::User, Role::Assistant]);

        let requests = mock.requests();
        assert_eq!(sent_roles(&requests[0]), vec!["system", "user"]);
        // no tools registered -> no `tools` key at all
        assert!(requests[0].get("tools").is_none());
        assert_eq!(requests[0]["stream"], json!(true));
    }

    #[tokio::test]
    async fn poisoned_history_is_sanitized_before_every_request() {
        let mock = spawn_mock(vec![answer("ok")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        // crashed run: unanswered tool_calls; plus an orphan tool message from the old pruning
        let poisoned = vec![
            Message::system("SYS"),
            Message {
                role: Role::Tool,
                content: Some("orphan".into()),
                tool_calls: None,
                tool_call_id: Some("gone".into()),
            },
            Message::user("eski soru"),
            Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(json!([{"id": "call_x", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}])),
                tool_call_id: None,
            },
        ];
        memory.set_history("s", poisoned).await.unwrap();

        let agent = agent_for(&mock, "SYS", memory.clone());
        assert_eq!(agent.run_with_stream("s", "yeni soru", None, 5).await.unwrap(), "ok");

        let request = &mock.requests()[0];
        assert_eq!(sent_roles(request), vec!["system", "user", "user"]);
        assert!(request["messages"].as_array().unwrap().iter().all(|m| m.get("tool_calls").is_none()));

        // the post-run prune (under the session lock) heals the persisted copy as well
        agent.prune_session("s", 100_000).await.unwrap();
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::User, Role::Assistant]
        );
    }

    #[tokio::test]
    async fn empty_string_arguments_run_the_tool_instead_of_the_death_loop() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", ""), answer("Saat 12:00")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        agent
            .register_tool(Box::new(CountingTool { calls: calls.clone(), sleep: Duration::ZERO }))
            .unwrap();

        let out = agent.run_with_stream("s", "saat kaç?", None, 5).await.unwrap();
        assert_eq!(out, "Saat 12:00");
        assert_eq!(calls.load(Ordering::SeqCst), 1);

        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool, Role::Assistant]
        );
        assert_eq!(
            history[2].tool_calls.as_ref().unwrap()[0]["function"]["arguments"],
            json!("{}")
        );
        assert_eq!(history[3].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(history[3].content.as_deref(), Some("12:00 args={}"));

        let requests = mock.requests();
        assert_eq!(requests[0]["tools"].as_array().unwrap().len(), 1);
        assert_eq!(sent_roles(&requests[1]), vec!["system", "user", "assistant", "tool"]);
    }

    #[tokio::test]
    async fn failed_run_leaves_no_trace_and_retries_do_not_duplicate_the_question() {
        let mock = spawn_mock(vec![
            http_error(401, r#"{"error":{"message":"bad key"}}"#),
            http_error(401, r#"{"error":{"message":"bad key"}}"#),
            answer("cevap"),
        ])
        .await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        for _ in 0..2 {
            let err = agent.run_with_stream("s", "soru?", None, 5).await.unwrap_err();
            assert!(matches!(err, AgentError::AuthError { status: 401, .. }), "{}", err);
            assert!(err.to_string().contains("bad key"));
            assert_eq!(roles(&memory.get_history("s").await.unwrap()), vec![Role::System]);
        }

        assert_eq!(agent.run_with_stream("s", "soru?", None, 5).await.unwrap(), "cevap");
        assert_eq!(sent_roles(&mock.requests()[2]), vec!["system", "user"]);
        assert_eq!(
            roles(&memory.get_history("s").await.unwrap()),
            vec![Role::System, Role::User, Role::Assistant]
        );
    }

    #[tokio::test]
    async fn http_400_tool_use_failed_is_healed_without_polluting_the_history() {
        let rejected = r#"{"error":{"message":"Failed to call a function.","type":"invalid_request_error","code":"tool_use_failed"}}"#;
        let mock = spawn_mock(vec![http_error(400, rejected), answer("düzeldi")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        assert_eq!(agent.run_with_stream("s", "soru", None, 5).await.unwrap(), "düzeldi");

        let requests = mock.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(sent_roles(&requests[1]), vec!["system", "user", "user"]);
        assert!(requests[1]["messages"][2]["content"].as_str().unwrap().starts_with("SYSTEM WARNING"));

        // the warning was only part of the retry request
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(roles(&history), vec![Role::System, Role::User, Role::Assistant]);
        assert_eq!(history[1].content.as_deref(), Some("soru"));
    }

    #[tokio::test]
    async fn unrelated_400_fails_fast_with_the_real_error() {
        let too_long = r#"{"error":{"message":"maximum context length is 8192 tokens","type":"invalid_request_error","code":"context_length_exceeded"}}"#;
        let mock = spawn_mock(vec![http_error(400, too_long)]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        let err = agent.run_with_stream("s", "soru", None, 5).await.unwrap_err();
        assert!(matches!(err, AgentError::ProviderError { status: 400, .. }), "{}", err);
        assert_eq!(mock.requests().len(), 1);
        assert_eq!(roles(&memory.get_history("s").await.unwrap()), vec![Role::System]);
    }

    #[tokio::test]
    async fn persistent_validation_errors_stop_after_three_attempts_and_keep_the_cause() {
        let rejected = r#"{"error":{"code":"tool_use_failed","message":"Failed to call a function."}}"#;
        let mock = spawn_mock(vec![http_error(400, rejected)]).await;
        let agent = agent_for(&mock, "SYS", Arc::new(InMemoryHistory::new()));

        let err = agent.run_with_stream("s", "soru", None, 10).await.unwrap_err();
        assert!(matches!(err, AgentError::ToolValidation(_)));
        assert!(err.to_string().contains("tool_use_failed"), "{}", err);
        assert_eq!(mock.requests().len(), 3);
    }

    #[tokio::test]
    async fn changed_system_prompt_replaces_the_stored_one() {
        let mock = spawn_mock(vec![answer("a1"), answer("a2")]).await;
        let memory = Arc::new(InMemoryHistory::new());

        agent_for(&mock, "OLD PROMPT", memory.clone())
            .run_with_stream("s", "bir", None, 5)
            .await
            .unwrap();
        // "restart" with an edited prompt, same (persistent) memory + session
        agent_for(&mock, "NEW PROMPT", memory.clone())
            .run_with_stream("s", "iki", None, 5)
            .await
            .unwrap();

        let requests = mock.requests();
        assert_eq!(requests[0]["messages"][0]["content"], json!("OLD PROMPT"));
        assert_eq!(requests[1]["messages"][0]["content"], json!("NEW PROMPT"));
        assert_eq!(sent_roles(&requests[1]), vec!["system", "user", "assistant", "user"]);

        let history = memory.get_history("s").await.unwrap();
        assert_eq!(history.iter().filter(|m| m.role == Role::System).count(), 1);
        assert_eq!(history[0].content.as_deref(), Some("NEW PROMPT"));
    }

    #[tokio::test]
    async fn concurrent_runs_on_one_session_do_not_interleave() {
        // Run A: tool call (slow tool) -> final answer. Run B starts while A's tool is running.
        let mock = spawn_mock(vec![
            tool_call("call_a", "get_time", "{}"),
            answer("A bitti"),
            answer("B bitti"),
        ])
        .await;
        let memory = Arc::new(InMemoryHistory::new());
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        agent
            .register_tool(Box::new(CountingTool { calls: calls.clone(), sleep: Duration::from_millis(400) }))
            .unwrap();
        let agent = Arc::new(agent);

        let a = {
            let agent = agent.clone();
            tokio::spawn(async move { agent.run_with_stream("shared", "A sorusu", None, 5).await })
        };
        tokio::time::sleep(Duration::from_millis(150)).await;
        let b = {
            let agent = agent.clone();
            tokio::spawn(async move { agent.run_with_stream("shared", "B sorusu", None, 5).await })
        };
        // a different session is NOT blocked by the running one
        let other_started = Instant::now();
        let prune_other = agent.prune_session("other", 1000).await;
        assert!(prune_other.is_ok());
        assert!(other_started.elapsed() < Duration::from_millis(300));

        assert_eq!(a.await.unwrap().unwrap(), "A bitti");
        assert_eq!(b.await.unwrap().unwrap(), "B bitti");

        let history = memory.get_history("shared").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![
                Role::System,
                Role::User, Role::Assistant, Role::Tool, Role::Assistant, // run A, complete
                Role::User, Role::Assistant,                              // run B
            ]
        );
        assert_eq!(history[1].content.as_deref(), Some("A sorusu"));
        assert_eq!(history[5].content.as_deref(), Some("B sorusu"));
        assert_eq!(history.iter().filter(|m| m.role == Role::System).count(), 1);
    }

    // Memory whose writes take a while, to move the wall-time limit to a precise
    // spot of the loop (after the LLM answer was persisted, before the tools start).
    struct SlowWrites {
        inner: InMemoryHistory,
        delay: Duration,
    }

    #[async_trait]
    impl AgentMemory for SlowWrites {
        async fn add_message(&self, session_id: &str, msg: Message) -> anyhow::Result<()> {
            tokio::time::sleep(self.delay).await;
            self.inner.add_message(session_id, msg).await
        }
        async fn get_history(&self, session_id: &str) -> anyhow::Result<Vec<Message>> {
            self.inner.get_history(session_id).await
        }
        async fn set_history(&self, session_id: &str, messages: Vec<Message>) -> anyhow::Result<()> {
            self.inner.set_history(session_id, messages).await
        }
        async fn clear(&self, session_id: &str) -> anyhow::Result<()> {
            self.inner.clear(session_id).await
        }
        async fn get_active_sessions(&self) -> anyhow::Result<Vec<String>> {
            self.inner.get_active_sessions().await
        }
    }

    #[tokio::test]
    async fn wall_time_never_leaves_unanswered_tool_calls_behind() {
        // The clock starts after the system prompt was synced. The limit (250 ms) runs out
        // while the turn is being persisted (user 150 ms + assistant 150 ms), i.e. AFTER
        // the tool_calls message was written and BEFORE the tool phase: the loop has to
        // answer the call itself.
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}")]).await;
        let memory = Arc::new(SlowWrites {
            inner: InMemoryHistory::new(),
            delay: Duration::from_millis(150),
        });
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        agent
            .register_tool(Box::new(CountingTool { calls: calls.clone(), sleep: Duration::ZERO }))
            .unwrap();

        let err = agent
            .run_with_stream_ex("s", "soru", None, 5, Some(Duration::from_millis(250)))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("max_wall_time"), "{}", err);
        assert_eq!(calls.load(Ordering::SeqCst), 0, "the tool must not run after the limit");

        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        assert_eq!(history[3].tool_call_id.as_deref(), Some("call_1"));
        let observation = history[3].content.as_deref().unwrap();
        assert!(observation.contains("NOT executed"), "{}", observation);
        assert!(observation.contains("max_wall_time"), "{}", observation);
        assert_eq!(sanitize_history(history.clone()).len(), history.len());

        // A slow TOOL is not interrupted by the limit: its real result is written.
        let mock = spawn_mock(vec![MockResponse {
            delay: Duration::from_millis(300),
            ..tool_call("call_1", "get_time", "{}")
        }])
        .await;
        let memory = Arc::new(InMemoryHistory::new());
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        agent
            .register_tool(Box::new(CountingTool {
                calls: Arc::new(AtomicUsize::new(0)),
                sleep: Duration::from_millis(500),
            }))
            .unwrap();
        let err = agent
            .run_with_stream_ex("s", "soru", None, 5, Some(Duration::from_millis(600)))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("max_wall_time"), "{}", err);
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(sanitize_history(history.clone()).len(), history.len(), "{:?}", roles(&history));

        // LLM slower than the whole budget: the request itself is cut off, nothing is persisted
        let slow = spawn_mock(vec![answer_after("geç", Duration::from_millis(800))]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&slow, "SYS", memory.clone());
        let started = Instant::now();
        let err = agent
            .run_with_stream_ex("s", "soru", None, 5, Some(Duration::from_millis(200)))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("max_wall_time"), "{}", err);
        assert!(started.elapsed() < Duration::from_millis(700));
        assert_eq!(roles(&memory.get_history("s").await.unwrap()), vec![Role::System]);
    }

    #[tokio::test]
    async fn queued_runs_do_not_delay_the_answer_of_a_finished_run() {
        // Three callers on ONE session, each "run + prune". The first answer is ready
        // after one LLM turn and must be returned then, not after the whole queue.
        let turn = Duration::from_millis(400);
        let mock = spawn_mock(vec![answer_after("cevap", turn)]).await;
        let agent = Arc::new(agent_for(&mock, "SYS", Arc::new(InMemoryHistory::new())));

        let started = Instant::now();
        let mut handles = Vec::new();
        for i in 0..3 {
            let agent = agent.clone();
            handles.push(tokio::spawn(async move {
                let options = RunOptions {
                    max_steps: 5,
                    prune_to_tokens: Some(4096),
                    ..RunOptions::default()
                };
                agent
                    .run_with_options("shared", &format!("soru {}", i), None, options)
                    .await
                    .unwrap();
                started.elapsed()
            }));
            tokio::time::sleep(Duration::from_millis(30)).await;
        }

        let mut returned = Vec::new();
        for handle in handles {
            returned.push(handle.await.unwrap());
        }
        returned.sort();
        assert!(returned[0] < turn * 2, "first caller came back after {:?}", returned[0]);
        assert!(returned[2] >= turn * 3, "runs must still be serialized: {:?}", returned);
    }

    #[tokio::test]
    async fn busy_session_is_reported_after_the_lock_timeout() {
        let mock = spawn_mock(vec![answer_after("geç", Duration::from_millis(900))]).await;
        let mut agent = agent_for(&mock, "SYS", Arc::new(InMemoryHistory::new()));
        agent.set_session_lock_timeout(Duration::from_millis(200));
        let agent = Arc::new(agent);

        let first = {
            let agent = agent.clone();
            tokio::spawn(async move { agent.run_with_stream("s", "bir", None, 5).await })
        };
        tokio::time::sleep(Duration::from_millis(100)).await;

        let started = Instant::now();
        let err = agent.run_with_stream("s", "iki", None, 5).await.unwrap_err();
        assert!(matches!(err, AgentError::SessionBusy { .. }), "{}", err);
        assert!(started.elapsed() < Duration::from_millis(700), "{:?}", started.elapsed());
        assert!(agent.prune_session("s", 1000).await.is_err());

        // the first run is unaffected, and the session is free again afterwards
        assert_eq!(first.await.unwrap().unwrap(), "geç");
        assert!(agent.prune_session("s", 1000).await.is_ok());
    }

    #[tokio::test]
    async fn cancelled_run_never_starts_the_tools_of_the_same_response() {
        // Text and a tool call in ONE response; the caller cancels while the text is
        // streamed (what a failing stream callback does in the Python binding).
        let body = crate::client::mock_llm::sse(&[
            json!({"choices": [{"delta": {"content": "Tamam, siliyorum."}}]}),
            json!({"choices": [{"delta": {"tool_calls": [
                {"index": 0, "id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}}
            ]}}]}),
            json!({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}),
        ]);
        let mock = spawn_mock(vec![crate::client::mock_llm::raw(200, &body)]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        let calls = Arc::new(AtomicUsize::new(0));
        agent
            .register_tool(Box::new(CountingTool { calls: calls.clone(), sleep: Duration::ZERO }))
            .unwrap();

        let cancel = CancelFlag::new();
        let trigger = cancel.clone();
        let cb: Box<dyn Fn(String) + Send + Sync> = Box::new(move |_| trigger.cancel());
        let options = RunOptions {
            max_steps: 5,
            cancel: Some(cancel),
            ..RunOptions::default()
        };

        let err = agent.run_with_options("s", "sil", Some(cb), options).await.unwrap_err();
        assert!(matches!(err, AgentError::Cancelled), "{}", err);
        assert_eq!(calls.load(Ordering::SeqCst), 0, "the tool ran although the run was cancelled");
        assert_eq!(mock.requests().len(), 1);

        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        assert!(history[3].content.as_deref().unwrap().contains("NOT executed"));
        assert_eq!(sanitize_history(history.clone()).len(), history.len());
    }

    #[tokio::test]
    async fn aborting_answers_every_pending_tool_call() {
        let mock = spawn_mock(vec![answer("unused")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        let pending = json!([
            {"id": "call_1", "type": "function", "function": {"name": "get_time", "arguments": "{}"}},
            {"id": "call_2", "type": "function", "function": {"name": "get_weather", "arguments": "{}"}}
        ]);
        memory.add_message("s", Message::user("soru")).await.unwrap();
        memory
            .add_message("s", Message {
                role: Role::Assistant,
                content: None,
                tool_calls: Some(pending.clone()),
                tool_call_id: None,
            })
            .await
            .unwrap();

        let mut state = AgentState::new("s", 5, None);
        state.pending_tool_calls = pending.as_array().unwrap().clone();
        agent.abort_pending_tool_calls(&mut state, "test abort").await.unwrap();

        assert!(state.pending_tool_calls.is_empty());
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(roles(&history), vec![Role::User, Role::Assistant, Role::Tool, Role::Tool]);
        assert_eq!(history[2].tool_call_id.as_deref(), Some("call_1"));
        assert_eq!(history[3].tool_call_id.as_deref(), Some("call_2"));
        assert!(history[3].content.as_deref().unwrap().contains("NOT executed: test abort"));
        assert_eq!(sanitize_history(history.clone()).len(), history.len());
    }

    #[tokio::test]
    async fn tool_call_without_a_tool_pool_is_answered_before_failing() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let agent = agent_for(&mock, "SYS", memory.clone());

        assert!(agent.run_with_stream("s", "soru", None, 5).await.is_err());
        let history = memory.get_history("s").await.unwrap();
        assert_eq!(
            roles(&history),
            vec![Role::System, Role::User, Role::Assistant, Role::Tool]
        );
        assert_eq!(sanitize_history(history.clone()).len(), history.len());
    }

    #[tokio::test]
    async fn tool_timeout_is_configurable_per_agent() {
        let mock = spawn_mock(vec![tool_call("call_1", "get_time", "{}"), answer("bitti")]).await;
        let memory = Arc::new(InMemoryHistory::new());
        let mut agent = agent_for(&mock, "SYS", memory.clone());
        agent
            .register_tool(Box::new(CountingTool {
                calls: Arc::new(AtomicUsize::new(0)),
                sleep: Duration::from_millis(400),
            }))
            .unwrap();
        agent.set_tool_timeout("get_time", Duration::from_millis(50)).unwrap();

        assert_eq!(agent.run_with_stream("s", "soru", None, 5).await.unwrap(), "bitti");
        let history = memory.get_history("s").await.unwrap();
        let observation = history[3].content.as_deref().unwrap();
        assert!(observation.contains("may still be running"), "{}", observation);
    }
}
