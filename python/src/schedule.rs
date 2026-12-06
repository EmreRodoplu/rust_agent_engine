use pyo3::prelude::*;
use pyo3::exceptions::{PyConnectionError, PyOverflowError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::types::{PyBool, PyDict};
use rust_agent_engine_core::tools::schedule::{DaemonHandle, ScheduledTask, TaskAction, TaskManager, TaskStatus};
use rust_agent_engine_core::tools::schedule::{task_not_executed, TaskFuture};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use crate::runtime;

/// Upper bound for `shutdown(grace_seconds)`. Keeps `Instant + Duration` far away from overflow.
const MAX_SHUTDOWN_GRACE_SECS: f64 = 7.0 * 24.0 * 3600.0;

#[pyclass(name = "TaskManager", module = "rust_agent_engine._rust_agent_engine")]
pub struct PyTaskManager {
    inner: TaskManager,
    /// Handle of the daemon started by `start_daemon`. Dropping it would leave the daemon
    /// running with no way to stop it, so it is kept until `shutdown()` consumes it.
    ///
    /// The lock is only ever held for a few instructions and NEVER across `runtime::block_on`
    /// (which releases the GIL): a thread waiting for this mutex while holding the GIL would
    /// otherwise deadlock against the owner waiting to get the GIL back.
    daemon: Mutex<Option<DaemonHandle>>,
}

fn lock_daemon(slot: &Mutex<Option<DaemonHandle>>) -> MutexGuard<'_, Option<DaemonHandle>> {
    slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// `delay_in_seconds` usually comes straight from an LLM. An integer that does not even fit
/// into an i64 must be the same `ValueError` as any other out-of-range delay, not an
/// `OverflowError` (and never a panic).
fn extract_delay(delay_in_seconds: Option<&Bound<'_, PyAny>>) -> PyResult<Option<i64>> {
    let Some(value) = delay_in_seconds else {
        return Ok(None);
    };
    match value.extract::<i64>() {
        Ok(secs) => Ok(Some(secs)),
        Err(e) if e.is_instance_of::<PyOverflowError>(value.py()) => Err(PyValueError::new_err(format!(
            "'delay_in_seconds' is out of range (got {}).",
            value
        ))),
        Err(e) => Err(e),
    }
}

const INTERPRETER_SHUTTING_DOWN: &str = "the Python interpreter is shutting down";

/// Runs the Python scheduler callback for one task (on a Tokio blocking thread) and maps its
/// outcome to the engine's executor contract: `Ok` -> task COMPLETED, `Err` -> task FAILED.
///
/// A task that becomes due while the interpreter is exiting is NOT a failed task: it was
/// never run, so it goes back to the queue (`task_not_executed`) for the next daemon instead
/// of being lost in the failed list. `lifecycle::enter` is what detects the shutdown; PyO3's
/// `try_attach` only notices a finalizing interpreter on non-abi3 builds for Python >= 3.13
/// and stays as a second line of defence.
fn run_python_callback(callback: &Py<PyAny>, task: ScheduledTask) -> Result<(), String> {
    let Some(_python_call) = crate::lifecycle::enter() else {
        return Err(task_not_executed(INTERPRETER_SHUTTING_DOWN));
    };

    let outcome = Python::try_attach(|py| {
        let (action_type, payload, args_str) = match task.action {
            TaskAction::AutonomousGoal { prompt } => ("autonomous_goal", prompt, "".to_string()),
            TaskAction::ExecuteTool { tool_name, args } => ("execute_tool", tool_name, args.to_string()),
        };
        match callback.call1(py, (task.id.clone(), action_type, payload, args_str)) {
            Ok(returned) => match returned.bind(py).cast::<PyBool>() {
                // Only a literal `False` reports a failure; `None`, `True` and any other value mean success.
                Ok(flag) if !flag.is_true() => Err("Python callback returned False.".to_string()),
                _ => Ok(()),
            },
            // `PyErr`'s Display is "ExceptionType: message".
            Err(e) => Err(format!("Python callback raised {}", e)),
        }
    });

    outcome.unwrap_or_else(|| Err(task_not_executed(INTERPRETER_SHUTTING_DOWN)))
}

fn failed_task_to_dict<'py>(py: Python<'py>, task: &ScheduledTask) -> PyResult<Bound<'py, PyDict>> {
    let (action_type, payload, args_json) = match &task.action {
        TaskAction::AutonomousGoal { prompt } => ("autonomous_goal", prompt.clone(), "".to_string()),
        TaskAction::ExecuteTool { tool_name, args } => ("execute_tool", tool_name.clone(), args.to_string()),
    };
    let error = match &task.status {
        TaskStatus::Failed(error) => error.clone(),
        other => format!("{:?}", other),
    };

    let dict = PyDict::new(py);
    dict.set_item("task_id", &task.id)?;
    dict.set_item("action_type", action_type)?;
    dict.set_item("payload", payload)?;
    dict.set_item("args_json", args_json)?;
    dict.set_item("error", error)?;
    dict.set_item("execute_at", task.execute_at.to_rfc3339())?;
    dict.set_item("created_at", task.created_at.to_rfc3339())?;
    dict.set_item("owner", task.owner.clone())?;
    dict.set_item("attempts", task.attempts)?;
    Ok(dict)
}

impl PyTaskManager {
    /// Queues the task and WAITS for the backend's answer (GIL released). These methods are
    /// normally called from a Python tool, i.e. on a Tokio blocking thread; `runtime::block_on`
    /// is safe there.
    fn add_task_blocking(&self, py: Python<'_>, task: ScheduledTask) -> PyResult<String> {
        let task_id = task.id.clone();
        let manager = self.inner.clone();

        runtime::block_on(py, async move { manager.add_task(task).await })?
            .map_err(|e| PyRuntimeError::new_err(format!("The task backend did not accept the task: {}", e)))?;

        Ok(task_id)
    }
}

#[pymethods]
impl PyTaskManager {
    #[new]
    #[pyo3(signature = (redis_url=None, namespace=None, max_concurrent_tasks=None))]
    pub fn new(
        py: Python<'_>,
        redis_url: Option<&str>,
        namespace: Option<&str>,
        max_concurrent_tasks: Option<usize>,
    ) -> PyResult<Self> {
        // `max_concurrent_tasks`: how many tasks the daemon runs at the same time (default 16).
        // A callback that never returns keeps its slot; when all slots are taken no new task
        // starts (the daemon logs a warning).
        if max_concurrent_tasks == Some(0) {
            return Err(PyValueError::new_err("'max_concurrent_tasks' must be at least 1."));
        }
        // `namespace` (usually the agent name) isolates the queue: `agent:{namespace}:task_queue` etc.
        // None / blank keeps the legacy global keys, exactly like the old constructor.
        let inner = match redis_url {
            Some(url) if url.trim().is_empty() => {
                return Err(PyValueError::new_err(
                    "'redis_url' must not be empty. Pass None to use the in-memory backend.",
                ));
            }
            // `connect` really pings Redis (no silent in-memory fallback) and must run inside the
            // runtime, which also keeps driving the connection manager afterwards.
            Some(url) => runtime::block_on(py, TaskManager::connect(url, namespace))?
                .map_err(PyConnectionError::new_err)?,
            None => TaskManager::in_memory(namespace),
        };
        let inner = match max_concurrent_tasks {
            Some(max) => inner.with_max_concurrent_tasks(max),
            None => inner,
        };

        Ok(Self {
            inner,
            daemon: Mutex::new(None),
        })
    }

    /// Starts the polling daemon. `callback(task_id, action_type, payload, args_str)` is called on a
    /// worker thread for every due task:
    ///   * it raises            -> the task is recorded as FAILED (with "ExceptionType: message"),
    ///   * it returns `False`   -> the task is recorded as FAILED,
    ///   * anything else (None) -> the task is COMPLETED.
    #[pyo3(signature = (callback))]
    pub fn start_daemon(&self, py: Python<'_>, callback: Py<PyAny>) -> PyResult<()> {
        if !callback.bind(py).is_callable() {
            return Err(PyTypeError::new_err("'callback' must be callable."));
        }

        let rt = runtime::get_runtime()?;
        let mut slot = lock_daemon(&self.daemon);
        if slot.as_ref().is_some_and(|handle| handle.is_running()) {
            return Err(PyRuntimeError::new_err(
                "The daemon is already running. Call shutdown() before starting it again.",
            ));
        }

        let manager = self.inner.clone();
        let callback = Arc::new(callback);
        let executor = move |task: ScheduledTask| -> TaskFuture {
            let callback = callback.clone();
            Box::pin(async move {
                let join_result = tokio::task::spawn_blocking(move || run_python_callback(&callback, task)).await;
                match join_result {
                    Ok(inner_result) => inner_result,
                    Err(join_err) => Err(format!("Task thread panicked: {}", join_err)),
                }
            })
        };

        let _guard = rt.enter();
        *slot = Some(manager.start_daemon(executor));
        Ok(())
    }

    /// Asks the daemon to stop claiming new tasks and returns immediately. Running tasks are not
    /// interrupted; use `shutdown()` to wait for them. Returns True if a running daemon was signalled.
    #[pyo3(signature = ())]
    pub fn stop_daemon(&self) -> bool {
        match lock_daemon(&self.daemon).as_ref() {
            Some(handle) if handle.is_running() => {
                handle.stop();
                true
            }
            _ => false,
        }
    }

    /// Stops the daemon and waits (GIL released) up to `grace_seconds` for the running tasks.
    /// Returns the number of tasks that were still running when the grace period ended.
    /// Do not call it from inside the scheduler callback: the calling task counts as running.
    #[pyo3(signature = (grace_seconds=30.0))]
    pub fn shutdown(&self, py: Python<'_>, grace_seconds: f64) -> PyResult<usize> {
        if !grace_seconds.is_finite() || grace_seconds < 0.0 {
            return Err(PyValueError::new_err(format!(
                "'grace_seconds' must be a finite, non-negative number (got {}).",
                grace_seconds
            )));
        }
        let grace = Duration::from_secs_f64(grace_seconds.min(MAX_SHUTDOWN_GRACE_SECS));

        // Take the handle out first: the mutex must not be held while blocking without the GIL.
        let handle = lock_daemon(&self.daemon).take();
        let manager = self.inner.clone();

        runtime::block_on(py, async move {
            match handle {
                Some(handle) => handle.shutdown(grace).await,
                // No daemon (never started, or an earlier shutdown() timed out): still wait for stragglers.
                None => {
                    let deadline = Instant::now() + grace;
                    while manager.in_flight_count() > 0 && Instant::now() < deadline {
                        tokio::time::sleep(Duration::from_millis(100)).await;
                    }
                    manager.in_flight_count()
                }
            }
        })
    }

    /// True while the daemon claims tasks, i.e. from `start_daemon()` until `stop_daemon()` /
    /// `shutdown()`. Tasks that are still running after that keep their heartbeat until they finish.
    #[pyo3(signature = ())]
    pub fn is_running(&self) -> bool {
        lock_daemon(&self.daemon).as_ref().is_some_and(|handle| handle.is_running())
    }

    /// Most recent failed tasks (oldest first), at most `limit`, as dicts with the keys
    /// task_id, action_type, payload, args_json, error, execute_at, created_at, owner, attempts.
    #[pyo3(signature = (limit=100))]
    pub fn get_failed_tasks<'py>(&self, py: Python<'py>, limit: usize) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let manager = self.inner.clone();

        let tasks = runtime::block_on(py, async move { manager.get_failed_tasks(limit).await })?
            .map_err(|e| PyRuntimeError::new_err(format!("Could not read failed tasks: {}", e)))?;

        tasks.iter().map(|task| failed_task_to_dict(py, task)).collect()
    }

    /// Returns the id of the queued task. Raises ValueError for invalid arguments and
    /// RuntimeError when the backend (Redis) did not accept the task.
    #[pyo3(signature = (prompt, execute_at_iso=None, delay_in_seconds=None))]
    pub fn add_autonomous_task(
        &self,
        py: Python<'_>,
        prompt: &str,
        execute_at_iso: Option<String>,
        delay_in_seconds: Option<Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        if prompt.trim().is_empty() {
            return Err(PyValueError::new_err("'prompt' must not be empty."));
        }
        let delay_in_seconds = extract_delay(delay_in_seconds.as_ref())?;

        let task = ScheduledTask::new_autonomous(prompt.to_string(), execute_at_iso, delay_in_seconds)
            .map_err(PyValueError::new_err)?;

        self.add_task_blocking(py, task)
    }

    /// Returns the id of the queued task. Raises ValueError for invalid arguments and
    /// RuntimeError when the backend (Redis) did not accept the task.
    #[pyo3(signature = (tool_name, args_json, execute_at_iso=None, delay_in_seconds=None))]
    pub fn add_tool_task(
        &self,
        py: Python<'_>,
        tool_name: &str,
        args_json: &str,
        execute_at_iso: Option<String>,
        delay_in_seconds: Option<Bound<'_, PyAny>>,
    ) -> PyResult<String> {
        if tool_name.trim().is_empty() {
            return Err(PyValueError::new_err("'tool_name' must not be empty."));
        }
        let delay_in_seconds = extract_delay(delay_in_seconds.as_ref())?;

        let args: serde_json::Value = serde_json::from_str(args_json)
            .map_err(|e| PyValueError::new_err(format!("Invalid JSON argument: {}", e)))?;

        let task = ScheduledTask::new_tool_execution(tool_name.to_string(), args, execute_at_iso, delay_in_seconds)
            .map_err(PyValueError::new_err)?;

        self.add_task_blocking(py, task)
    }
}
