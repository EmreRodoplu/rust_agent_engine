use serde_json::Value;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::RwLock;

use crate::client::{LLMClient, LLMConfig};
use crate::error::{AgentError, Result};
use crate::memory::{AgentMemory, Message, Role};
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
    pub started_at: Instant,
    pub max_wall_time: Option<Duration>,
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
            started_at: Instant::now(),
            max_wall_time,
        }
    }

    fn wall_time_exceeded(&self) -> bool {
        self.max_wall_time
            .map(|limit| self.started_at.elapsed() >= limit)
            .unwrap_or(false)
    }
}

pub struct Agent {
    pub name: String,
    pub system_prompt: String,
    client: LLMClient,
    tools: Option<Arc<RwLock<ToolPool>>>,
    pub memory: Arc<dyn AgentMemory>,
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
        }
    }

    pub fn set_tools(&mut self, pool: Arc<RwLock<ToolPool>>) {
        self.tools = Some(pool);
    }

    pub fn register_tool(&mut self, tool: Box<dyn crate::tools::Tool>) -> Result<()> {
        if self.tools.is_none() {
            self.tools = Some(Arc::new(RwLock::new(crate::pool::ToolPool::new())));
        }

        let tool_name = tool.name();
        if let Some(pool_arc) = &self.tools {
            match pool_arc.try_write() {
                Ok(mut pool) => {
                    pool.register_tool(tool);
                    Ok(())
                }
                Err(_) => Err(AgentError::ToolRegisterLocked(tool_name)),
            }
        } else {
            Err(AgentError::InternalError(
                "Tool pool could not be initialized".to_string(),
            ))
        }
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
        let current_history = self.memory.get_history(session_id).await?;
        let has_system_prompt = current_history.iter().any(|m| m.role == Role::System);
        if !has_system_prompt && !self.system_prompt.is_empty() {
            self.memory
                .add_message(session_id, Message::system(&self.system_prompt))
                .await?;
        }
        self.memory
            .add_message(session_id, Message::user(user_input))
            .await?;

        let schemas = if let Some(pool) = &self.tools {
            Some(pool.read().await.get_tool_schemas())
        } else {
            None
        };

        let mut state = AgentState::new(session_id, max_steps, max_wall_time);

        while state.step < state.max_steps {
            if state.wall_time_exceeded() {
                return Err(AgentError::InternalError(format!(
                    "Agent exceeded max_wall_time ({:?})",
                    max_wall_time
                )));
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
                AgentPhase::Finished => {
                    return Ok(state.final_answer.unwrap_or_default());
                }
                AgentPhase::Failed => {
                    return Err(state.last_error.unwrap_or_else(|| {
                        AgentError::InternalError("Agent failed without a detailed error".into())
                    }));
                }
            }
        }

        Err(AgentError::MaxStepsExceeded(max_steps))
    }

    async fn phase_reason(
        &self,
        state: &mut AgentState,
        schemas: Option<Vec<Value>>,
        callback: &Option<Box<dyn Fn(String) + Send + Sync>>,
    ) -> Result<()> {
        let current_messages = self.memory.get_history(&state.session_id).await?;

        let response_msg = match self
            .client
            .send_stream_request(current_messages, schemas, callback)
            .await
        {
            Ok(msg) => msg,
            Err(e) => {
                if e.is_retriable_tool_format_error() && !e.is_critical_provider_error() {
                    println!(
                        "[API GUARDRAIL] LLM Provider rejected the malformed tool call! Self-Healing activated."
                    );
                    self.memory
                        .add_message(
                            &state.session_id,
                            Message::user(&format!(
                                "SYSTEM WARNING: Your last tool call was rejected by the API server! Details: {}. Please fix the parameter types (e.g., use integer instead of string) and try again.",
                                e
                            )),
                        )
                        .await?;

                    state.consecutive_errors += 1;
                    if state.consecutive_errors >= 3 {
                        state.phase = AgentPhase::Failed;
                        state.last_error = Some(AgentError::ToolValidation(
                            "LLM hit API validation errors 3 times in a row. Death loop prevented."
                                .into(),
                        ));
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

    async fn phase_tool_calling(&self, state: &mut AgentState) -> Result<()> {
        let tools_arc = match &self.tools {
            Some(t) => t.clone(),
            None => {
                state.phase = AgentPhase::Failed;
                state.last_error = Some(AgentError::InternalError(
                    "Agent called a tool but the tool pool is not defined.".into(),
                ));
                return Ok(());
            }
        };

        let calls = std::mem::take(&mut state.pending_tool_calls);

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

        let mut has_error_in_this_step = false;

        let mut handles = Vec::new();
        for tc in parallel_calls {
            let pool_clone = tools_arc.clone();
            let call_id = tc["id"].as_str().unwrap_or_default().to_string();
            let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = tc["function"]["arguments"]
                .as_str()
                .unwrap_or("{}")
                .to_string();

            handles.push((
                call_id,
                tokio::spawn(async move {
                    Self::execute_one_tool(pool_clone, name, args_str).await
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
            let call_id = tc["id"].as_str().unwrap_or_default().to_string();
            let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
            let args_str = tc["function"]["arguments"]
                .as_str()
                .unwrap_or("{}")
                .to_string();
            let tool_result =
                Self::execute_one_tool(tools_arc.clone(), name, args_str).await;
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

    async fn execute_one_tool(
        pool_arc: Arc<RwLock<ToolPool>>,
        name: String,
        args_str: String,
    ) -> ToolResult {
        let args_val: Value = match serde_json::from_str(&args_str) {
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