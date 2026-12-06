use pyo3::prelude::*;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::types::{PyAny, PyDict};
use std::collections::HashMap;
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use rust_agent_engine_core::memory::{count_history_tokens, AgentMemory};
use rust_agent_engine_core::memory::in_memory::InMemoryHistory;
use rust_agent_engine_core::client::LLMConfig;
use rust_agent_engine_core::agent::{Agent, CancelFlag, RunOptions};
use rust_agent_engine_core::error::AgentError;
use rust_agent_engine_core::rag::validate_collection_name;
use rust_agent_engine_core::tools::rag_tool::{tool_name_for_collection, RagSearchTool};
use tokio::sync::Notify;
use crate::utils::{build_parameters_schema, check_http_url, log_warning, non_blank, resolve_type_hints, validate_tool_name};

use crate::tools::{make_validator, PythonTool};
use crate::memory::PyAgentMemory;

use crate::guard::{PythonToolCallConfirmer, PythonToolCallGuard, PythonTraceSink};
use crate::rag::PyRagEngine;
use crate::runtime;

// History budget `run` prunes to when the caller does not pass one.
const DEFAULT_MEMORY_MAX_TOKENS: usize = 4096;
// `Tool::timeout()` default of the engine; used to reset a stale per-tool override.
const DEFAULT_TOOL_TIMEOUT: Duration = Duration::from_secs(30);
// How often a blocked main thread looks for pending signals (Ctrl+C).
const SIGNAL_POLL_INTERVAL: Duration = Duration::from_millis(100);

#[pyclass(name = "LLMConfig", module = "rust_agent_engine._rust_agent_engine")]
pub struct PyLLMConfig {
    pub inner: LLMConfig,
}

#[pymethods]
impl PyLLMConfig {
    #[new]
    #[pyo3(signature = (model, api_key=None, provider=None, base_url=None))]
    pub fn new(
        model: &str,
        api_key: Option<&str>,
        provider: Option<&str>,
        base_url: Option<&str>,
    ) -> PyResult<Self> {
        let model = model.trim();
        if model.is_empty() {
            return Err(PyValueError::new_err("'model' must not be empty."));
        }
        // Blank = not given, so that the provider's default URL applies (see `non_blank`).
        let api_key = non_blank(api_key);
        let provider = non_blank(provider);
        let base_url = non_blank(base_url);
        if let Some(url) = &base_url {
            check_http_url("base_url", url)?;
        }

        let inner = LLMConfig::new(model, api_key.as_deref(), provider.as_deref(), base_url.as_deref())
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }
}

/// First exception raised by a `stream_callback`. Once set, the callback is not
/// invoked again and the run is aborted; `run` re-raises the exception.
#[derive(Default)]
struct CallbackFailure {
    failed: AtomicBool,
    error: Mutex<Option<PyErr>>,
    abort: Notify,
    // Checked by the engine between its phases. `abort` alone only takes effect the next
    // time the run is suspended; a response that is already buffered (text + tool calls in
    // one burst, the Anthropic path) would otherwise still get its tools started.
    cancel: CancelFlag,
}

impl CallbackFailure {
    fn record(&self, error: PyErr) {
        if !self.failed.swap(true, Ordering::SeqCst) {
            *self.error.lock().unwrap_or_else(|p| p.into_inner()) = Some(error);
        }
        self.cancel.cancel();
        self.abort.notify_one();
    }

    fn take(&self) -> Option<PyErr> {
        self.error.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

enum Driven<T> {
    Finished(T),
    /// The stream callback failed; the error is in the `CallbackFailure`.
    Aborted,
    /// A Python signal handler raised (KeyboardInterrupt on Ctrl+C).
    Interrupted(PyErr),
}

// Signal handlers only ever run on the main thread; polling from any other
// thread would take the GIL ten times a second for nothing.
fn on_main_thread(py: Python<'_>) -> bool {
    py.import("threading")
        .and_then(|threading| {
            let current = threading.call_method0("current_thread")?;
            let main = threading.call_method0("main_thread")?;
            Ok(current.is(&main))
        })
        .unwrap_or(true)
}

/// Drives `work` to completion, but gives up early (dropping `work`, which
/// cancels the in-flight LLM request and releases the session lock) when the
/// stream callback failed or, with `watch_signals`, when Ctrl+C arrived.
///
/// Runs inside `runtime::block_on`, i.e. WITHOUT the GIL; it is only taken for
/// the few microseconds of each signal check.
async fn drive<F: Future>(work: F, failure: &CallbackFailure, watch_signals: bool) -> Driven<F::Output> {
    let mut work = std::pin::pin!(work);
    let mut ticker = tokio::time::interval(SIGNAL_POLL_INTERVAL);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            biased;
            output = &mut work => return Driven::Finished(output),
            _ = failure.abort.notified() => return Driven::Aborted,
            _ = ticker.tick(), if watch_signals => {
                if let Err(interrupt) = Python::attach(|py| py.check_signals()) {
                    return Driven::Interrupted(interrupt);
                }
            }
        }
    }
}

// The name `func` was given with `@tool(name="...")` (rust_agent_engine/registry.py).
// YAML configs, the scheduler's background tools and `schedule_task` all use that
// name, so the LLM has to see the same one, not `func.__name__`. The registry is
// only consulted when it is already imported; an ambiguous match counts as none.
fn registry_name_of(func: &Bound<'_, PyAny>) -> Option<String> {
    let py = func.py();
    let registry = py
        .import("sys")
        .ok()?
        .getattr("modules")
        .ok()?
        .call_method1("get", ("rust_agent_engine.registry",))
        .ok()?;
    let tools = registry.getattr("_TOOL_REGISTRY").ok()?.cast_into::<PyDict>().ok()?;

    let mut names = tools
        .iter()
        .filter(|(_, registered)| registered.is(func))
        .map(|(name, _)| name.extract::<String>().ok());
    match (names.next(), names.next()) {
        (Some(name), None) => name,
        _ => None,
    }
}

// Per-tool engine overrides this binding has set (they outlive a re-registration
// of the same name, so they have to be reset explicitly).
#[derive(Default, Clone, Copy)]
struct ToolOverrides {
    timeout: bool,
    concurrency: bool,
}

#[pyclass(name = "Agent", module = "rust_agent_engine._rust_agent_engine")]
pub struct PyAgent {
    inner: Agent,
    registered_tools: HashMap<String, ToolOverrides>,
}

impl PyAgent {
    // The engine replaces a tool of the same name without a word; the first tool
    // then silently disappears from what the LLM sees. Call it after the engine
    // accepted the tool and before `registered_tools` is updated.
    fn warn_if_overwriting(&self, py: Python<'_>, tool_name: &str) {
        if self.registered_tools.contains_key(tool_name) {
            log_warning(
                py,
                &format!(
                    "Agent '{}': a tool named '{}' was already registered and has been REPLACED. If these are two different tools, give one of them another name with register_tool(func, name=\"...\").",
                    self.inner.name, tool_name
                ),
            );
        }
    }
}

#[pymethods]
impl PyAgent {
    #[new]
    #[pyo3(signature = (name, system_prompt, config, memory=None))]
    pub fn new(
        name: &str,
        system_prompt: &str,
        config: &PyLLMConfig,
        memory: Option<PyRef<'_, PyAgentMemory>>
    ) -> PyResult<Self> {
        let mem_arc: Arc<dyn AgentMemory> = match memory {
            Some(m) => m.inner.clone(),
            None => Arc::new(InMemoryHistory::new()),
        };

        Ok(Self {
            inner: Agent::new(name, system_prompt, config.inner.clone(), mem_arc),
            registered_tools: HashMap::new(),
        })
    }

    /// Runs one user turn on `session_id` and returns the final answer.
    ///
    /// max_tokens is NOT a limit on the LLM's output. It is the MEMORY budget of
    /// the session: after the run the stored history is pruned, in whole turns and
    /// oldest first, until it fits into this many tokens (default 4096; the system
    /// prompt and the most recent turn are always kept). Same operation as
    /// `prune_memory(session_id, max_tokens)`.
    ///
    /// max_steps bounds the reason/act iterations of the run (default 15).
    ///
    /// max_wall_time (seconds) bounds the whole run: it is checked between the
    /// steps and cuts a pending LLM request, but never interrupts a running tool.
    /// Default: no limit (a single LLM response is always bounded by the client's
    /// stall / total stream timeouts).
    ///
    /// stream_callback(token: str) receives the answer as it is generated. If it
    /// raises, it is not called again, the run is cancelled and the exception is
    /// re-raised by run(): no tool of that run is STARTED any more, not even the
    /// tool calls of the response that was being streamed. Ctrl+C aborts a run on
    /// the main thread with KeyboardInterrupt. A Python tool that is already
    /// executing cannot be cancelled and finishes in the background; the
    /// interpreter's exit waits for it (see RUST_AGENT_EXIT_GRACE in the README).
    ///
    /// A run whose FIRST LLM call fails (rate limit, network, timeout, ...) leaves
    /// the session untouched: the question is not stored either, so send it again
    /// instead of "try again". Runs on one session are serialized; a session that
    /// stays busy for 10 minutes raises RuntimeError instead of waiting forever.
    #[pyo3(signature = (user_input, session_id, stream_callback=None, max_tokens=None, max_steps=None, max_wall_time=None))]
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        py: Python,
        user_input: &str,
        session_id: &str,
        stream_callback: Option<Py<PyAny>>,
        max_tokens: Option<usize>,
        max_steps: Option<usize>,
        max_wall_time: Option<f64>,
    ) -> PyResult<String> {
        let max_wall_time = match max_wall_time {
            Some(seconds) => Some(
                Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "Invalid max_wall_time {}: expected a positive number of seconds.",
                            seconds
                        ))
                    })?,
            ),
            None => None,
        };
        let failure = Arc::new(CallbackFailure::default());

        let cb = stream_callback.map(|py_cb: Py<PyAny>| {
            let py_cb = std::sync::Arc::new(py_cb);
            let failure = failure.clone();

            Box::new(move |token: String| {
                if failure.failed.load(Ordering::SeqCst) {
                    return;
                }
                Python::attach(|py| {
                    if let Err(e) = py_cb.bind(py).call1((token,)) {
                        failure.record(e);
                    }
                });
            }) as Box<dyn Fn(String) + Send + Sync>
        });

        let session_id_owned = session_id.to_string();
        let user_input_owned = user_input.to_string();
        let watch_signals = on_main_thread(py);

        // The run and the prune that follows it happen under ONE hold of the engine's
        // session lock: callers queued on the same session cannot slip in between and
        // delay this answer until the whole queue is done.
        let options = RunOptions {
            max_steps: max_steps.unwrap_or(15),
            max_wall_time,
            prune_to_tokens: Some(max_tokens.unwrap_or(DEFAULT_MEMORY_MAX_TOKENS)),
            cancel: Some(failure.cancel.clone()),
        };

        let driven = runtime::block_on(py, async {
            let work = self.inner.run_with_options(&session_id_owned, &user_input_owned, cb, options);
            drive(work, &failure, watch_signals).await
        })?;

        // The callback's exception wins even when the run finished in the same
        // poll (failure on the very last token).
        if let Some(callback_error) = failure.take() {
            return Err(callback_error);
        }

        match driven {
            Driven::Finished(run_result) => {
                run_result.map_err(|e: AgentError| PyRuntimeError::new_err(e.to_string()))
            }
            Driven::Interrupted(interrupt) => Err(interrupt),
            Driven::Aborted => Err(PyRuntimeError::new_err(
                "The run was aborted because the stream callback failed.",
            )),
        }
    }

    /// Prunes the stored history of `session_id` to at most `max_tokens` tokens
    /// (whole turns, oldest first; the system prompt and the most recent turn are
    /// always kept) and returns (old_token_count, new_token_count).
    ///
    /// Waits for a run that is in progress on the same session. Do not call it
    /// from a stream callback or a tool of a run on that very session.
    #[pyo3(signature = (session_id, max_tokens))]
    pub fn prune_memory(&self, py: Python, session_id: &str, max_tokens: usize) -> PyResult<(usize, usize)> {
        let failure = CallbackFailure::default();
        let watch_signals = on_main_thread(py);

        let driven = runtime::block_on(py, async {
            let work = async {
                let _session = self.inner.lock_session(session_id).await?;
                let memory = &self.inner.memory;
                let before = count_history_tokens(&memory.get_history(session_id).await?);
                memory.prune_by_tokens(session_id, max_tokens).await?;
                let after = count_history_tokens(&memory.get_history(session_id).await?);
                anyhow::Ok((before, after))
            };
            drive(work, &failure, watch_signals).await
        })?;

        match driven {
            Driven::Finished(result) => result.map_err(|e| {
                PyRuntimeError::new_err(format!("Could not prune session '{}': {}", session_id, e))
            }),
            Driven::Interrupted(interrupt) => Err(interrupt),
            Driven::Aborted => Err(PyRuntimeError::new_err("prune_memory was aborted.")),
        }
    }

    /// Deletes the whole stored history of `session_id` (the system prompt is
    /// written again by the next run). Waits for a run in progress on that session.
    #[pyo3(signature = (session_id))]
    pub fn clear_memory(&self, py: Python, session_id: &str) -> PyResult<()> {
        let failure = CallbackFailure::default();
        let watch_signals = on_main_thread(py);

        let driven = runtime::block_on(py, async {
            let work = async {
                let _session = self.inner.lock_session(session_id).await?;
                self.inner.memory.clear(session_id).await
            };
            drive(work, &failure, watch_signals).await
        })?;

        match driven {
            Driven::Finished(result) => result.map_err(|e| {
                PyRuntimeError::new_err(format!("Could not clear session '{}': {}", session_id, e))
            }),
            Driven::Interrupted(interrupt) => Err(interrupt),
            Driven::Aborted => Err(PyRuntimeError::new_err("clear_memory was aborted.")),
        }
    }

    /// Registers a Python callable as a tool and returns it unchanged, so it also
    /// works as a decorator (`@agent.register_tool`).
    ///
    /// name: the tool name the LLM sees and calls. Defaults, in this order, to the
    ///   callable's `__tool_name__` attribute, to the name it was registered with
    ///   by `@tool(name=...)` (rust_agent_engine.registry), to its `__name__`.
    ///   Must match ^[a-zA-Z0-9_-]{1,64}$ (ValueError otherwise).
    /// timeout: seconds the engine waits for one call of this tool (default 30).
    ///   A Python tool cannot be cancelled: after the timeout it keeps running in
    ///   the background and the LLM is told so.
    /// concurrency_safe: False runs the tool one call at a time, in call order,
    ///   instead of in parallel with the other tool calls of the same turn.
    ///
    /// The parameter schema comes from the signature and its type hints; the
    /// LLM's arguments are validated and coerced against those hints (pydantic)
    /// before the tool runs. `async def` tools are awaited.
    #[pyo3(signature = (func, name=None, *, timeout=None, concurrency_safe=None))]
    pub fn register_tool(
        &mut self,
        py: Python,
        func: Py<PyAny>,
        name: Option<String>,
        timeout: Option<f64>,
        concurrency_safe: Option<bool>,
    ) -> PyResult<Py<PyAny>> {
        let f = func.bind(py);
        if !f.is_callable() {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "register_tool expects a callable.",
            ));
        }

        let declared_name = || {
            f.getattr("__tool_name__")
                .and_then(|n| n.extract::<String>())
                .ok()
                .or_else(|| registry_name_of(f))
        };
        let name: String = match name.or_else(declared_name) {
            Some(name) => name,
            None => f
                .getattr("__name__")
                .and_then(|n| n.extract::<String>())
                .map_err(|_| {
                    PyValueError::new_err(
                        "Could not determine the tool name: the callable has no __name__. Pass one with register_tool(func, name=\"...\").",
                    )
                })?,
        };
        validate_tool_name(&name).map_err(PyValueError::new_err)?;

        let timeout = match timeout {
            Some(seconds) => Some(
                Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "Invalid timeout {} for tool '{}': expected a positive number of seconds.",
                            seconds, name
                        ))
                    })?,
            ),
            None => None,
        };

        let description = crate::tools::describe_callable(py, f);

        let hints = resolve_type_hints(f);
        let schema_params = build_parameters_schema(f, &name, hints.as_ref())?;
        let validator = make_validator(py, f, &name, hints.as_ref()).map(Arc::new);

        let python_tool = PythonTool {
            name: name.clone(),
            description,
            schema_params,
            func: Arc::new(func.clone_ref(py)),
            validator,
        };

        let previous = self.registered_tools.get(&name).copied().unwrap_or_default();

        let to_py_err = |e: AgentError| PyRuntimeError::new_err(e.to_string());
        self.inner.register_tool(Box::new(python_tool)).map_err(to_py_err)?;
        self.warn_if_overwriting(py, &name);

        // An explicit value wins over everything else in the engine; without one,
        // an override left behind by an earlier registration of this name is reset.
        if timeout.is_some() || previous.timeout {
            self.inner
                .set_tool_timeout(&name, timeout.unwrap_or(DEFAULT_TOOL_TIMEOUT))
                .map_err(to_py_err)?;
        }
        if concurrency_safe.is_some() || previous.concurrency {
            self.inner
                .set_tool_concurrency_safe(&name, concurrency_safe.unwrap_or(true))
                .map_err(to_py_err)?;
        }
        self.registered_tools.insert(
            name,
            ToolOverrides {
                timeout: timeout.is_some(),
                concurrency: concurrency_safe.is_some(),
            },
        );

        Ok(func)
    }

    /// Installs `guard(request: dict)` as the tool-call guard (None removes it).
    ///
    /// It is called for every tool call the model requested, after the response was
    /// parsed and BEFORE the tool runs, with a dict of session_id, step, call_id,
    /// tool_name, arguments (a dict when they are valid JSON) and metadata (the
    /// non-standard top-level fields of the LLM response, e.g. signals added by a
    /// local inference server; {} when there are none).
    ///
    /// Return None or True to run the call; False or a str (the reason) to block it;
    /// or a dict {"decision": "allow" | "block" | "confirm", "reason": str}. A blocked
    /// call is not executed: the model receives a tool result that says so, with the
    /// reason, and can react. "confirm" hands the call to the confirmation callback
    /// (see set_confirmation_callback); without one it is blocked. Anything else, or
    /// an exception, blocks the call (fail closed). Three blocked/failed steps in a row
    /// end the run, as for invalid tool calls. The guard runs in a worker thread and
    /// may take its time.
    #[pyo3(signature = (guard))]
    pub fn set_tool_guard(&mut self, py: Python, guard: Option<Py<PyAny>>) -> PyResult<()> {
        let guard = match guard {
            Some(func) if !func.bind(py).is_callable() => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "set_tool_guard expects a callable or None.",
                ));
            }
            Some(func) => Some(Arc::new(PythonToolCallGuard { func: Arc::new(func) })
                as Arc<dyn rust_agent_engine_core::guard::ToolCallGuard>),
            None => None,
        };
        self.inner.set_tool_call_guard(guard);
        Ok(())
    }

    /// Installs `callback(request: dict, reason: str)` as the confirmation callback
    /// (None removes it).
    ///
    /// Called for the tool calls the guard answered with {"decision": "confirm"},
    /// with the same request dict as the guard and the guard's reason; typically it
    /// asks a human. Return True to run the call. False or None declines it; a str
    /// declines it with that message, which the model sees (e.g. "use the staging
    /// database instead"). Anything else, or an exception, declines (fail closed). A
    /// declined call is handled like a blocked one. Runs in a worker thread and may
    /// wait as long as the human needs.
    #[pyo3(signature = (callback))]
    pub fn set_confirmation_callback(&mut self, py: Python, callback: Option<Py<PyAny>>) -> PyResult<()> {
        let confirmer = match callback {
            Some(func) if !func.bind(py).is_callable() => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "set_confirmation_callback expects a callable or None.",
                ));
            }
            Some(func) => Some(Arc::new(PythonToolCallConfirmer { func: Arc::new(func) })
                as Arc<dyn rust_agent_engine_core::guard::ToolCallConfirmer>),
            None => None,
        };
        self.inner.set_tool_call_confirmer(confirmer);
        Ok(())
    }

    /// Installs `callback(event: dict)` as the trace sink (None removes it).
    ///
    /// Every run then reports its steps as dicts with "event" and "session_id":
    /// "llm_response" (step, request_messages: exactly what was sent, tools: names,
    /// response: the parsed assistant message, metadata), "guard_decision" (step,
    /// call_id, tool_name, decision: "allow"/"block"/"confirm", reason),
    /// "confirmation" (step, call_id, tool_name, approved, reason) and "tool_result"
    /// (call_id, is_error, output). Called synchronously during the run: keep it fast
    /// (e.g. append a JSON line to a file). Exceptions are logged and ignored.
    #[pyo3(signature = (callback))]
    pub fn set_trace_callback(&mut self, py: Python, callback: Option<Py<PyAny>>) -> PyResult<()> {
        let sink = match callback {
            Some(func) if !func.bind(py).is_callable() => {
                return Err(pyo3::exceptions::PyTypeError::new_err(
                    "set_trace_callback expects a callable or None.",
                ));
            }
            Some(func) => Some(Arc::new(PythonTraceSink { func: Arc::new(func) })
                as Arc<dyn rust_agent_engine_core::guard::TraceSink>),
            None => None,
        };
        self.inner.set_trace_sink(sink);
        Ok(())
    }

    #[pyo3(signature = (rag_engine, collection, limit=3))]
    pub fn add_rag_tool(
        &mut self,
        py: Python,
        rag_engine: &PyRagEngine,
        collection: String,
        limit: usize,
    ) -> PyResult<()> {
        validate_collection_name(&collection).map_err(|e| PyValueError::new_err(e.to_string()))?;

        // The engine derives an always-valid tool name from the collection name.
        let tool_name = tool_name_for_collection(&collection);

        let tool = RagSearchTool::new(
            rag_engine.embedder.clone(),
            rag_engine.vector_store.clone(),
            collection,
            limit,
        );
        self.inner
            .register_tool(Box::new(tool))
            .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
        self.warn_if_overwriting(py, &tool_name);
        self.registered_tools.entry(tool_name).or_default();
        Ok(())
    }

    #[pyo3(signature = ())]
    pub fn get_active_sessions(&self, py: Python) -> PyResult<Vec<String>> {
        let result = runtime::block_on(py, async {
            self.inner.memory.get_active_sessions().await
        })?;

        match result {
            Ok(sessions) => Ok(sessions),
            Err(e) => Err(PyRuntimeError::new_err(format!("Could not read memory sessions: {}", e))),
        }
    }
}
