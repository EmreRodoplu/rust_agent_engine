use async_trait::async_trait;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyModule};
use serde_json::Value;
use std::sync::Arc;

use rust_agent_engine_core::error::AgentError;
use rust_agent_engine_core::tools::{Tool, ToolResult};

// Python half of the bridge. It lives in Python because the argument validator
// has to be a real Python function (pydantic inspects its signature) and because
// awaiting a coroutine / rendering a result is a few lines there.
//
// `call_tool` keeps three things apart that used to be reported to the LLM as one
// "invalid parameters" message:
//   * invalid_arguments: the arguments could not be bound / validated; the tool
//     body did NOT run,
//   * tool_error: the tool body itself raised,
//   * ok.
const HELPERS_SRC: &std::ffi::CStr = cr#"
import asyncio
import functools
import inspect
import json
import logging

logger = logging.getLogger("rust_agent_engine.tools")

_MAX_INPUT_REPR = 120


def make_validator(func, tool_name, hints):
    """kwargs -> (args, kwargs), validated and coerced against the type hints of `func`.

    The validated function is a stand-in with the signature of `func` that only
    returns its arguments, so a validation error can never be confused with an
    exception raised by the tool body. `hints` are the resolved type hints (or
    None); `functools.wraps` alone would leave a callable instance or a
    `functools.partial` without annotations. Returns None when pydantic is
    missing or cannot handle the signature (the arguments are then only bound,
    not coerced).
    """
    try:
        from pydantic import validate_call
    except Exception:
        logger.warning(
            "pydantic is not importable: the arguments of tool '%s' are not validated against its type hints.",
            tool_name,
        )
        return None

    @functools.wraps(func)
    def bound_arguments(*args, **kwargs):
        return args, kwargs

    if hints is not None:
        bound_arguments.__annotations__ = dict(hints)

    try:
        return validate_call(config={"arbitrary_types_allowed": True})(bound_arguments)
    except Exception as exc:
        logger.warning(
            "Tool '%s': pydantic cannot validate this signature (%s: %s); the arguments are only checked against the parameter names.",
            tool_name, type(exc).__name__, exc,
        )
        return None


def describe(func):
    """The docstring the LLM gets as the tool description.

    `func.__doc__` of a functools.partial is the docstring of the partial CLASS and that
    of a callable instance is its class docstring, so the wrapped function / `__call__`
    is asked first. An explicit `__doc__` set on the object itself always wins.
    """
    candidates = []
    own = getattr(func, "__dict__", {}).get("__doc__") if not inspect.isroutine(func) else None
    if own:
        candidates.append(own)
    target = func
    for _ in range(16):
        if isinstance(target, functools.partial):
            target = target.func
            continue
        wrapped = getattr(target, "__wrapped__", None)
        if wrapped is None or getattr(target, "__doc__", None):
            break
        target = wrapped
    if inspect.isroutine(target) or inspect.isclass(target):
        candidates.append(getattr(target, "__doc__", None))
    else:
        call = getattr(type(target), "__call__", None)
        candidates.append(getattr(call, "__doc__", None) if inspect.isroutine(call) else None)
        candidates.append(getattr(type(target), "__doc__", None))
    for doc in candidates:
        if isinstance(doc, str) and doc.strip():
            return inspect.cleandoc(doc)
    return None


def _is_validation_error(exc):
    try:
        from pydantic import ValidationError
    except Exception:
        return False
    return isinstance(exc, ValidationError)


def _describe_validation_error(exc):
    try:
        parts = []
        for err in exc.errors(include_url=False, include_context=False):
            loc = ".".join(str(p) for p in err.get("loc", ())) or "arguments"
            text = f"{loc}: {err.get('msg')}"
            kind = str(err.get("type", ""))
            if "missing" not in kind and "unexpected" not in kind:
                got = repr(err.get("input"))
                if len(got) > _MAX_INPUT_REPR:
                    got = got[:_MAX_INPUT_REPR] + "..."
                text += f" (got {got})"
            parts.append(text)
        return "; ".join(parts) or str(exc)
    except Exception:
        return str(exc)


def _split_positional_only(func, kwargs):
    # The LLM names every argument, but a positional-only parameter (`def f(a, /)`,
    # most builtins) cannot be passed by keyword: such a tool would be advertised
    # in the schema and fail on every single call.
    try:
        parameters = list(inspect.signature(func).parameters.values())
    except (TypeError, ValueError):
        return (), kwargs
    positional = []
    for parameter in parameters:
        if parameter.kind is not inspect.Parameter.POSITIONAL_ONLY or parameter.name not in kwargs:
            break
        positional.append(kwargs[parameter.name])
    if not positional:
        return (), kwargs
    names = [p.name for p in parameters][: len(positional)]
    return tuple(positional), {k: v for k, v in kwargs.items() if k not in names}


def _validate(validator, func, args, kwargs):
    try:
        return validator(*args, **kwargs)
    except Exception as exc:
        if not _is_validation_error(exc):
            raise
        # LLMs routinely send an explicit null for an optional parameter they do not
        # use (OpenAI's strict mode even requires it). For a parameter that has a
        # default and does not accept None, null means "not given".
        try:
            parameters = inspect.signature(func).parameters
            nulls = set()
            for err in exc.errors():
                loc = err.get("loc", ())
                if len(loc) == 1 and err.get("input") is None and kwargs.get(loc[0], ...) is None:
                    if loc[0] in parameters and parameters[loc[0]].default is not inspect.Parameter.empty:
                        nulls.add(loc[0])
        except Exception:
            nulls = set()
        if not nulls:
            raise
        return validator(*args, **{k: v for k, v in kwargs.items() if k not in nulls})


def _run_awaitable(awaitable):
    # Tools run on a worker thread that has no event loop of its own.
    async def runner():
        return await awaitable

    return asyncio.run(runner())


def _json_default(value):
    dump = getattr(value, "model_dump", None)
    if callable(dump) and not isinstance(value, type):
        return dump(mode="json")
    if isinstance(value, (set, frozenset)):
        return list(value)
    return str(value)


def _render_result(result):
    if isinstance(result, str):
        return result
    if result is None:
        return "The tool finished successfully and returned no value."
    dump_json = getattr(result, "model_dump_json", None)
    if callable(dump_json) and not isinstance(result, type):
        try:
            return dump_json()
        except Exception:
            pass
    if isinstance(result, (dict, list, tuple)):
        try:
            return json.dumps(result, ensure_ascii=False, default=_json_default)
        except Exception:
            pass
    return str(result)


def call_tool(tool_name, func, validator, args_json):
    """Returns (status, text); status is 'ok', 'invalid_arguments' or 'tool_error'."""
    try:
        kwargs = json.loads(args_json)
    except Exception as exc:
        return "invalid_arguments", f"the arguments are not valid JSON ({exc})"
    if not isinstance(kwargs, dict):
        return "invalid_arguments", f"the arguments must be a JSON object, got {type(kwargs).__name__}"

    args, kwargs = _split_positional_only(func, kwargs)
    validated = False
    if validator is not None:
        try:
            args, kwargs = _validate(validator, func, args, kwargs)
            validated = True
        except Exception as exc:
            if _is_validation_error(exc):
                return "invalid_arguments", _describe_validation_error(exc)
            # The schema is built lazily for some signatures: unsupported after all.
            logger.warning(
                "Tool '%s': argument validation is unavailable (%s: %s); calling it with unvalidated arguments.",
                tool_name, type(exc).__name__, exc,
            )
    if not validated:
        try:
            inspect.signature(func).bind(*args, **kwargs)
        except TypeError as exc:
            return "invalid_arguments", str(exc)
        except ValueError:
            pass  # no introspectable signature

    try:
        result = func(*args, **kwargs)
        if inspect.isawaitable(result):
            result = _run_awaitable(result)
    except BaseException as exc:
        logger.error(
            "Tool '%s' raised %s", tool_name, type(exc).__name__,
            exc_info=(type(exc), exc, exc.__traceback__),
        )
        return "tool_error", f"{type(exc).__name__}: {exc}"
    return "ok", _render_result(result)
"#;

static HELPERS: PyOnceLock<Py<PyModule>> = PyOnceLock::new();

fn helpers(py: Python<'_>) -> PyResult<&Bound<'_, PyModule>> {
    HELPERS
        .get_or_try_init(py, || {
            PyModule::from_code(
                py,
                HELPERS_SRC,
                c"rust_agent_engine/_tool_helpers.py",
                c"rust_agent_engine._tool_helpers",
            )
            .map(Bound::unbind)
        })
        .map(|module| module.bind(py))
}

/// The tool description the LLM sees (see `describe` in the helper source).
pub fn describe_callable(py: Python<'_>, func: &Bound<'_, PyAny>) -> String {
    helpers(py)
        .and_then(|h| h.call_method1("describe", (func,)))
        .and_then(|doc| doc.extract::<Option<String>>())
        .ok()
        .flatten()
        .unwrap_or_else(|| "No description provided.".to_string())
}

/// Builds the pydantic-backed argument validator of `func` (see `make_validator`
/// in the helper source). `None` = the tool is called with unvalidated arguments.
pub fn make_validator(
    py: Python<'_>,
    func: &Bound<'_, PyAny>,
    tool_name: &str,
    hints: Option<&Bound<'_, PyDict>>,
) -> Option<Py<PyAny>> {
    let validator = helpers(py)
        .and_then(|h| h.call_method1("make_validator", (func, tool_name, hints)))
        .ok()?;
    if validator.is_none() {
        None
    } else {
        Some(validator.unbind())
    }
}

pub struct PythonTool {
    pub name: String,
    pub description: String,
    pub schema_params: Value,
    // `Py<T>` can only be cloned while attached to the interpreter; the Arc lets
    // `execute` hand the callable to the blocking thread without touching Python.
    pub func: Arc<Py<PyAny>>,
    pub validator: Option<Arc<Py<PyAny>>>,
}

// Integers up to 2^53 survive a trip through f64 unchanged.
const MAX_EXACT_F64_INTEGER: f64 = 9_007_199_254_740_992.0;

fn schema_allows(schema: &Value, json_type: &str) -> bool {
    if schema.get("type").and_then(Value::as_str) == Some(json_type) {
        return true;
    }
    schema
        .get("anyOf")
        .and_then(Value::as_array)
        .map(|variants| variants.iter().any(|v| schema_allows(v, json_type)))
        .unwrap_or(false)
}

/// The engine parses the LLM's arguments with serde_json before the tool sees
/// them, and serde_json turns an integer beyond the u64/i64 range into an f64.
/// Returns the path of the first argument that is declared as an integer but
/// arrived as such a rounded float: the original digits are gone, so the call
/// has to be refused instead of running the tool with a silently different number.
fn find_lossy_integer(schema: &Value, value: &Value, path: &str) -> Option<String> {
    match value {
        Value::Number(number) => {
            let float = number.as_f64()?;
            let lossy = number.is_f64()
                && float.fract() == 0.0
                && float.abs() >= MAX_EXACT_F64_INTEGER
                && schema_allows(schema, "integer")
                && !schema_allows(schema, "number");
            lossy.then(|| path.to_string())
        }
        Value::Object(map) => map.iter().find_map(|(key, item)| {
            let sub_schema = schema
                .get("properties")
                .and_then(|p| p.get(key))
                .or_else(|| schema.get("additionalProperties"))
                .unwrap_or(&Value::Null);
            let sub_path = if path.is_empty() {
                key.clone()
            } else {
                format!("{}.{}", path, key)
            };
            find_lossy_integer(sub_schema, item, &sub_path)
        }),
        Value::Array(items) => items.iter().enumerate().find_map(|(index, item)| {
            let sub_schema = schema.get("items").unwrap_or(&Value::Null);
            find_lossy_integer(sub_schema, item, &format!("{}[{}]", path, index))
        }),
        _ => None,
    }
}

#[async_trait]
impl Tool for PythonTool {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn description(&self) -> String {
        self.description.clone()
    }
    fn schema(&self) -> Value {
        self.schema_params.clone()
    }

    async fn execute(&self, args: Value) -> Result<ToolResult, AgentError> {
        if let Some(path) = find_lossy_integer(&self.schema_params, &args, "") {
            return Ok(ToolResult::err(format!(
                "ERROR: Invalid arguments for tool '{}': the integer argument '{}' is too large for a JSON number (beyond the 64-bit range) and would lose digits on the way to the tool. The tool was NOT run. Send this value as a JSON string containing the exact digits instead.",
                self.name, path
            )));
        }

        let func = self.func.clone();
        let validator = self.validator.clone();
        let name = self.name.clone();
        let args_str = args.to_string();

        let result = tokio::task::spawn_blocking(move || -> ToolResult {
            // Held for as long as this (foreign) thread may touch Python: the interpreter's
            // exit waits for it instead of finalizing underneath the tool (see `lifecycle`).
            let Some(_python_call) = crate::lifecycle::enter() else {
                return ToolResult::err(format!(
                    "ERROR: Tool '{}' was NOT executed: the Python interpreter is shutting down.",
                    name
                ));
            };
            Python::attach(|py| {
                let outcome = helpers(py).and_then(|h| {
                    h.call_method1(
                        "call_tool",
                        (
                            name.as_str(),
                            func.bind(py),
                            validator.as_ref().map(|v| v.bind(py)),
                            args_str.as_str(),
                        ),
                    )?
                    .extract::<(String, String)>()
                });

                match outcome {
                    Ok((status, text)) => match status.as_str() {
                        "ok" => ToolResult::ok(text),
                        "invalid_arguments" => ToolResult::err(format!(
                            "ERROR: Invalid arguments for tool '{}': {}. The tool was NOT run. Correct the arguments so that they match the tool's parameter schema and call it again.",
                            name, text
                        )),
                        _ => ToolResult::err(format!(
                            "ERROR: Tool '{}' raised an exception while running: {}. The arguments were accepted; the failure happened inside the tool itself.",
                            name, text
                        )),
                    },
                    // The bridge itself failed (not the tool, not its arguments).
                    Err(py_err) => ToolResult::err(format!(
                        "ERROR: Tool '{}' could not be executed by the Python bridge: {}",
                        name, py_err
                    )),
                }
            })
        })
        .await
        .map_err(|e| AgentError::ToolExecutionError(format!("Thread panic: {}", e)))?;

        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn schema() -> Value {
        json!({
            "type": "object",
            "properties": {
                "n": { "type": "integer" },
                "maybe": { "anyOf": [{ "type": "integer" }, { "type": "string" }] },
                "ratio": { "type": "number" },
                "either": { "anyOf": [{ "type": "integer" }, { "type": "number" }] },
                "ids": { "type": "array", "items": { "type": "integer" } },
                "counts": { "type": "object", "additionalProperties": { "type": "integer" } },
                "free": { "type": "object", "additionalProperties": true }
            }
        })
    }

    // What serde_json (without arbitrary_precision) makes of the LLM's JSON text.
    fn parse(text: &str) -> Value {
        serde_json::from_str(text).unwrap()
    }

    #[test]
    fn integers_within_64_bits_are_exact_and_pass() {
        let args = parse(r#"{"n": 18446744073709551615, "ids": [-9223372036854775808, 7]}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), None);
    }

    #[test]
    fn integer_beyond_64_bits_is_reported_with_its_path() {
        let args = parse(r#"{"n": 123456789012345678901234567890}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), Some("n".to_string()));

        let args = parse(r#"{"maybe": 18446744073709551616}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), Some("maybe".to_string()));

        let args = parse(r#"{"ids": [1, 18446744073709551616]}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), Some("ids[1]".to_string()));

        let args = parse(r#"{"counts": {"a": -18446744073709551616}}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), Some("counts.a".to_string()));
    }

    #[test]
    fn floats_are_left_alone_where_a_float_is_legitimate() {
        // A float parameter, a small integral float for an int parameter (pydantic
        // turns 3.0 into 3) and untyped positions are not this check's business.
        let args = parse(r#"{"ratio": 1e300, "either": 1e300, "n": 3.0, "free": {"big": 1e300}, "unknown": 1e300}"#);
        assert_eq!(find_lossy_integer(&schema(), &args, ""), None);
    }
}
