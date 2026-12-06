//! Python callables as the engine's tool-call guard, confirmer and trace sink (see
//! `rust_agent_engine_core::guard`).

use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyString};
use rust_agent_engine_core::guard::{
    ConfirmationDecision, ToolCallConfirmer, ToolCallDecision, ToolCallGuard, ToolCallRequest, TraceSink,
};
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

// The dict a guard / confirmer receives.
fn request_payload(request: &ToolCallRequest) -> Value {
    json!({
        "session_id": request.session_id,
        "step": request.step,
        "call_id": request.call_id,
        "tool_name": request.tool_name,
        "arguments": arguments_value(&request.arguments),
        "metadata": request.response_metadata,
    })
}

fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .map(|n| n.to_string())
        .unwrap_or_else(|_| "?".to_string())
}

// {"decision": "allow" | "block" | "confirm", "reason": str}; None for anything else.
fn decision_from_dict(dict: &Bound<'_, PyDict>) -> Option<ToolCallDecision> {
    let decision: String = dict.get_item("decision").ok()??.extract().ok()?;
    let reason = match dict.get_item("reason").ok()? {
        None => String::new(),
        Some(r) if r.is_none() => String::new(),
        Some(r) => r.extract::<String>().ok()?.trim().to_string(),
    };
    let or = |default: &str| if reason.is_empty() { default.to_string() } else { reason.clone() };
    match decision.trim().to_ascii_lowercase().as_str() {
        "allow" => Some(ToolCallDecision::Allow),
        "block" => Some(ToolCallDecision::Block(or("rejected by the guard"))),
        "confirm" => Some(ToolCallDecision::Confirm(or("the guard asked for confirmation"))),
        _ => None,
    }
}

pub struct PythonToolCallGuard {
    pub func: Arc<Py<PyAny>>,
}

impl PythonToolCallGuard {
    // Return value convention: None / True -> allow; False -> block; str -> block with
    // that reason; {"decision": "allow" | "block" | "confirm", "reason": str}. Anything
    // else, and any exception, blocks (fail closed).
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
                if let Some(decision) = result.cast::<PyDict>().ok().and_then(decision_from_dict) {
                    return decision;
                }
                log_warning(
                    py,
                    &format!(
                        "The tool-call guard returned an invalid {} (expected None, a bool, a str or a dict with \"decision\": \"allow\" / \"block\" / \"confirm\"); the call is blocked.",
                        type_name(&result)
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
        let payload = request_payload(request);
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

pub struct PythonToolCallConfirmer {
    pub func: Arc<Py<PyAny>>,
}

impl PythonToolCallConfirmer {
    // Approval must be explicit: True approves; False / None decline; a str declines with
    // that message for the model. Anything else, and any exception, declines.
    fn decide(py: Python<'_>, func: &Bound<'_, PyAny>, request: &Value, reason: &str) -> ConfirmationDecision {
        let outcome = to_python(py, request).and_then(|req| func.call1((req, reason)));
        match outcome {
            Ok(result) if result.is_instance_of::<PyBool>() && result.is_truthy().unwrap_or(false) => {
                ConfirmationDecision::Approve
            }
            Ok(result) if result.is_none() || result.is_instance_of::<PyBool>() => {
                ConfirmationDecision::Decline(String::new())
            }
            Ok(result) if result.is_instance_of::<PyString>() => {
                ConfirmationDecision::Decline(result.extract::<String>().unwrap_or_default())
            }
            Ok(result) => {
                log_warning(
                    py,
                    &format!(
                        "The confirmation callback returned a {} (expected a bool, None or a str); the call is declined.",
                        type_name(&result)
                    ),
                );
                ConfirmationDecision::Decline("the confirmation handler returned an invalid value".to_string())
            }
            Err(error) => {
                log_warning(
                    py,
                    &format!("The confirmation callback raised {}; the call is declined.", error),
                );
                ConfirmationDecision::Decline("the confirmation handler failed".to_string())
            }
        }
    }
}

#[async_trait]
impl ToolCallConfirmer for PythonToolCallConfirmer {
    async fn confirm(&self, request: &ToolCallRequest, reason: &str) -> ConfirmationDecision {
        let payload = request_payload(request);
        let reason = reason.to_string();
        let func = self.func.clone();
        // Usually waits for a human (input(), a GUI, a chat message): never on a runtime worker.
        let decision = tokio::task::spawn_blocking(move || {
            let Some(_python_call) = crate::lifecycle::enter() else {
                return ConfirmationDecision::Decline("the Python interpreter is shutting down".to_string());
            };
            Python::attach(|py| Self::decide(py, func.bind(py), &payload, &reason))
        })
        .await;
        decision.unwrap_or_else(|_| ConfirmationDecision::Decline("the confirmation handler panicked".to_string()))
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
