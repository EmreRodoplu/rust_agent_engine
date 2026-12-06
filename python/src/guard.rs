//! Python callables as the engine's tool-call guard and trace sink (see
//! `rust_agent_engine_core::guard`).

use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyString};
use rust_agent_engine_core::guard::{ToolCallDecision, ToolCallGuard, ToolCallRequest, TraceSink};
use serde_json::{json, Value};
use std::sync::Arc;

use crate::utils::log_warning;

// JSON value -> Python object (dict / list / str / int / float / bool / None).
fn to_python<'py>(py: Python<'py>, value: &Value) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (value.to_string(),))
}

// Arguments arrive as a JSON string; hand the guard a dict whenever they parse.
fn arguments_value(raw: &Value) -> Value {
    match raw {
        Value::String(s) if s.trim().is_empty() => json!({}),
        Value::String(s) => serde_json::from_str::<Value>(s).unwrap_or_else(|_| raw.clone()),
        Value::Null => json!({}),
        other => other.clone(),
    }
}

pub struct PythonToolCallGuard {
    pub func: Arc<Py<PyAny>>,
}

impl PythonToolCallGuard {
    // Return value convention: None / True -> allow; False -> block; str -> block with
    // that reason. Anything else, and any exception, blocks (fail closed).
    fn decide(py: Python<'_>, func: &Bound<'_, PyAny>, request: &Value) -> ToolCallDecision {
        let outcome = to_python(py, request).and_then(|req| func.call1((req,)));
        match outcome {
            Ok(result) if result.is_none() => ToolCallDecision::Allow,
            Ok(result) if result.is_instance_of::<PyBool>() => {
                if result.is_truthy().unwrap_or(false) {
                    ToolCallDecision::Allow
                } else {
                    ToolCallDecision::Block("rejected by the guard".to_string())
                }
            }
            Ok(result) if result.is_instance_of::<PyString>() => {
                let reason = result.extract::<String>().unwrap_or_default();
                let reason = reason.trim();
                ToolCallDecision::Block(if reason.is_empty() {
                    "rejected by the guard".to_string()
                } else {
                    reason.to_string()
                })
            }
            Ok(result) => {
                let type_name = result
                    .get_type()
                    .name()
                    .map(|n| n.to_string())
                    .unwrap_or_else(|_| "?".to_string());
                log_warning(
                    py,
                    &format!(
                        "The tool-call guard returned a {} (expected None, a bool or a str); the call is blocked.",
                        type_name
                    ),
                );
                ToolCallDecision::Block("the guard returned an invalid value".to_string())
            }
            Err(error) => {
                log_warning(
                    py,
                    &format!("The tool-call guard raised {}; the call is blocked.", error),
                );
                ToolCallDecision::Block("the guard failed".to_string())
            }
        }
    }
}

#[async_trait]
impl ToolCallGuard for PythonToolCallGuard {
    async fn check(&self, request: &ToolCallRequest) -> ToolCallDecision {
        let payload = json!({
            "session_id": request.session_id,
            "step": request.step,
            "call_id": request.call_id,
            "tool_name": request.tool_name,
            "arguments": arguments_value(&request.arguments),
            "metadata": request.response_metadata,
        });
        let func = self.func.clone();
        // A guard may do real work (e.g. ask a model, prompt the user): never on a runtime worker.
        let decision = tokio::task::spawn_blocking(move || {
            let Some(_python_call) = crate::lifecycle::enter() else {
                return ToolCallDecision::Block("the Python interpreter is shutting down".to_string());
            };
            Python::attach(|py| Self::decide(py, func.bind(py), &payload))
        })
        .await;
        decision.unwrap_or_else(|_| ToolCallDecision::Block("the guard panicked".to_string()))
    }
}

pub struct PythonTraceSink {
    pub func: Arc<Py<PyAny>>,
}

impl TraceSink for PythonTraceSink {
    fn record(&self, event: Value) {
        let Some(_python_call) = crate::lifecycle::enter() else {
            return;
        };
        Python::attach(|py| {
            let outcome = to_python(py, &event).and_then(|e| self.func.bind(py).call1((e,)));
            if let Err(error) = outcome {
                // A broken trace must never break the run it observes.
                log_warning(py, &format!("The trace callback raised {}; the event was dropped.", error));
            }
        });
    }
}
