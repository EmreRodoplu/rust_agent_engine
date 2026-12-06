use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyType};
use serde_json::{json, Map, Value};

/// Logger every tool-related warning of the bindings goes to.
pub const TOOLS_LOGGER: &str = "rust_agent_engine.tools";

// Generic aliases can nest arbitrarily (`list[list[...]]`) and a broken `__args__`
// could even be cyclic; the schema does not need more than a few levels.
const MAX_SCHEMA_DEPTH: usize = 8;

/// Function-name rule shared by the OpenAI-compatible providers: `^[a-zA-Z0-9_-]{1,64}$`.
/// A name that breaks it makes the provider reject EVERY request of the agent.
pub fn validate_tool_name(name: &str) -> Result<(), String> {
    let hint = "Tool names must match ^[a-zA-Z0-9_-]{1,64}$ (ASCII letters, digits, '_' and '-'); pass a valid one with register_tool(func, name=\"...\").";

    if name.is_empty() {
        return Err(format!("Invalid tool name: the name is empty. {}", hint));
    }
    if name.chars().count() > 64 {
        return Err(format!(
            "Invalid tool name '{}': longer than 64 characters. {}",
            name, hint
        ));
    }
    if let Some(bad) = name
        .chars()
        .find(|c| !(c.is_ascii_alphanumeric() || *c == '_' || *c == '-'))
    {
        return Err(format!(
            "Invalid tool name '{}': character {:?} is not allowed. {}",
            name, bad, hint
        ));
    }
    Ok(())
}

/// Optional string arguments mostly come straight from a YAML file, where "not set" is
/// routinely written as `key: ""` (the `rust-agent init` template does). The engine only
/// applies its defaults for `None`, so blank values are treated as not given.
pub fn non_blank(value: Option<&str>) -> Option<String> {
    value.map(str::trim).filter(|v| !v.is_empty()).map(str::to_string)
}

/// The HTTP client only speaks http(s). Anything else used to surface as an opaque
/// "builder error" after the engine's retries; it is rejected where it is configured.
pub fn check_http_url(what: &str, url: &str) -> PyResult<()> {
    let lower = url.to_ascii_lowercase();
    if lower.starts_with("http://") || lower.starts_with("https://") {
        Ok(())
    } else {
        Err(pyo3::exceptions::PyValueError::new_err(format!(
            "Invalid '{}' ({:?}): expected a URL starting with http:// or https://.",
            what, url
        )))
    }
}

/// Warning about a Python tool through Python's `logging`, next to the package's
/// other tool messages (visible on stderr even when the application never
/// configured logging). Falls back to the native log if Python logging fails.
pub fn log_warning(py: Python<'_>, message: &str) {
    let logged = py
        .import("logging")
        .and_then(|logging| logging.call_method1("getLogger", (TOOLS_LOGGER,)))
        .and_then(|logger| logger.call_method1("warning", ("%s", message)));
    if logged.is_err() {
        tracing::warn!("{}", message);
    }
}

// What an annotation we cannot describe falls back to (the historical default).
fn fallback_schema() -> Value {
    json!({ "type": "string" })
}

/// JSON schema of one Python type annotation.
///
/// The annotation must already be RESOLVED (see [`build_parameters_schema`]):
/// a string annotation cannot be described and yields the `string` fallback.
pub fn infer_json_schema_type(annotation: &Bound<'_, PyAny>) -> Value {
    infer_schema(annotation, 0).unwrap_or_else(|_| fallback_schema())
}

fn is_class_and_subclass_of(annotation: &Bound<'_, PyAny>, base: &Bound<'_, PyAny>) -> bool {
    annotation
        .cast::<PyType>()
        .ok()
        .and_then(|cls| cls.is_subclass(base).ok())
        .unwrap_or(false)
}

fn infer_schema(annotation: &Bound<'_, PyAny>, depth: usize) -> PyResult<Value> {
    let py = annotation.py();
    if depth > MAX_SCHEMA_DEPTH {
        return Ok(fallback_schema());
    }

    let typing = py.import("typing")?;
    let builtins = py.import("builtins")?;
    let abc = py.import("collections.abc")?;

    let none = py.None();
    let none = none.bind(py);
    if annotation.is(none) || annotation.is(none.get_type()) {
        return Ok(json!({ "type": "null" }));
    }
    if annotation.is(&typing.getattr("Any")?) {
        return Ok(fallback_schema());
    }

    let origin = typing.call_method1("get_origin", (annotation,))?;
    let args: Vec<Bound<'_, PyAny>> = typing
        .call_method1("get_args", (annotation,))?
        .try_iter()?
        .collect::<PyResult<_>>()?;

    if !origin.is_none() {
        // Annotated[X, ...] -> X (only seen when the hints could not be resolved as a whole).
        if let Ok(annotated) = typing.getattr("Annotated") {
            if origin.is(&annotated) {
                return match args.first() {
                    Some(inner) => infer_schema(inner, depth + 1),
                    None => Ok(fallback_schema()),
                };
            }
        }

        // Optional[X] / Union[X, Y] / PEP 604 `X | None` (types.UnionType, Python 3.10+).
        let is_union = origin.is(&typing.getattr("Union")?)
            || py
                .import("types")
                .and_then(|types| types.getattr("UnionType"))
                .map(|union_type| origin.is(&union_type))
                .unwrap_or(false);
        if is_union {
            let mut variants: Vec<Value> = Vec::new();
            for arg in &args {
                if arg.is(none) || arg.is(none.get_type()) {
                    continue;
                }
                let schema = infer_schema(arg, depth + 1)?;
                if !variants.contains(&schema) {
                    variants.push(schema);
                }
            }
            return Ok(match variants.len() {
                0 => json!({ "type": "null" }),
                1 => variants.remove(0),
                _ => json!({ "anyOf": variants }),
            });
        }

        if origin.is(&typing.getattr("Literal")?) {
            return enum_schema(&args);
        }

        if is_class_and_subclass_of(&origin, &abc.getattr("Mapping")?) {
            let values = match args.get(1) {
                Some(value_type) => infer_schema(value_type, depth + 1)?,
                None => Value::Bool(true),
            };
            return Ok(json!({ "type": "object", "additionalProperties": values }));
        }

        if is_class_and_subclass_of(&origin, &abc.getattr("Iterable")?) {
            // list[X], set[X], Sequence[X], tuple[X, ...], tuple[X, Y]
            let ellipsis = builtins.getattr("Ellipsis")?;
            let mut items: Vec<Value> = Vec::new();
            for arg in args.iter().filter(|a| !a.is(&ellipsis)) {
                let schema = infer_schema(arg, depth + 1)?;
                if !items.contains(&schema) {
                    items.push(schema);
                }
            }
            let items = match items.len() {
                0 => fallback_schema(),
                1 => items.remove(0),
                _ => json!({ "anyOf": items }),
            };
            return Ok(json!({ "type": "array", "items": items }));
        }

        return Ok(pydantic_schema(annotation).unwrap_or_else(fallback_schema));
    }

    // NewType("UserId", int) -> int
    if let Ok(supertype) = annotation.getattr("__supertype__") {
        return infer_schema(&supertype, depth + 1);
    }

    if annotation.cast::<PyType>().is_ok() {
        // Enum first: IntEnum / StrEnum are subclasses of int / str as well.
        let enum_base = py.import("enum")?.getattr("Enum")?;
        if is_class_and_subclass_of(annotation, &enum_base) {
            let mut values = Vec::new();
            for member in annotation.try_iter()? {
                values.push(member?.getattr("value")?);
            }
            return enum_schema(&values);
        }

        // bool before int: bool is a subclass of int.
        for (class_name, json_type) in [
            ("bool", "boolean"),
            ("int", "integer"),
            ("float", "number"),
            ("str", "string"),
        ] {
            if is_class_and_subclass_of(annotation, &builtins.getattr(class_name)?) {
                return Ok(json!({ "type": json_type }));
            }
        }

        // Bare `dict` / `list`: a schema without `additionalProperties` / `items` is
        // rejected by some providers ("array schema missing items").
        if is_class_and_subclass_of(annotation, &abc.getattr("Mapping")?) {
            return Ok(json!({ "type": "object", "additionalProperties": true }));
        }
        for class_name in ["list", "tuple", "set", "frozenset"] {
            if is_class_and_subclass_of(annotation, &builtins.getattr(class_name)?) {
                return Ok(json!({ "type": "array", "items": fallback_schema() }));
            }
        }
    }

    // pydantic models, dataclasses, TypedDict, datetime, UUID, Decimal, ...
    Ok(pydantic_schema(annotation).unwrap_or_else(fallback_schema))
}

// Literal[...] members / Enum values -> {"type": ..., "enum": [...]}.
fn enum_schema(values: &[Bound<'_, PyAny>]) -> PyResult<Value> {
    let mut members: Vec<Value> = Vec::new();
    for value in values {
        let member = if value.is_none() {
            Value::Null
        } else if let Ok(b) = value.extract::<bool>() {
            Value::Bool(b)
        } else if let Ok(i) = value.extract::<i64>() {
            json!(i)
        } else if let Ok(f) = value.extract::<f64>() {
            json!(f)
        } else if let Ok(s) = value.extract::<String>() {
            Value::String(s)
        } else {
            // e.g. a Literal of enum members: no JSON representation.
            return Ok(fallback_schema());
        };
        if !members.contains(&member) {
            members.push(member);
        }
    }
    if members.is_empty() {
        return Ok(fallback_schema());
    }

    let type_of = |v: &Value| match v {
        Value::Bool(_) => Some("boolean"),
        Value::Number(n) if n.is_f64() => Some("number"),
        Value::Number(_) => Some("integer"),
        Value::String(_) => Some("string"),
        _ => None,
    };
    let first = type_of(&members[0]);
    if first.is_some() && members.iter().all(|m| type_of(m) == first) {
        Ok(json!({ "type": first, "enum": members }))
    } else {
        Ok(json!({ "enum": members }))
    }
}

// Everything the hand-written rules above do not know is delegated to pydantic
// (already a dependency of the package). `None`: pydantic is missing or cannot
// describe the type either.
fn pydantic_schema(annotation: &Bound<'_, PyAny>) -> Option<Value> {
    let py = annotation.py();
    if annotation.cast::<PyString>().is_ok() {
        return None; // unresolved forward reference
    }
    let adapter = py
        .import("pydantic")
        .ok()?
        .getattr("TypeAdapter")
        .ok()?
        .call1((annotation,))
        .ok()?;
    let schema = adapter.call_method0("json_schema").ok()?;
    let dumped: String = py
        .import("json")
        .ok()?
        .call_method1("dumps", (schema,))
        .ok()?
        .extract()
        .ok()?;
    match serde_json::from_str::<Value>(&dumped).ok()? {
        Value::Object(map) if !map.is_empty() => Some(Value::Object(map)),
        _ => None,
    }
}

// pydantic puts shared definitions under a `$defs` key NEXT to the schema and
// refers to them as `#/$defs/Name`, i.e. relative to the document root. Inside
// `properties` those references would dangle, so the definitions are moved up.
//
// Every parameter is described by its OWN pydantic call, so two parameters can bring
// two DIFFERENT models of the same class name (`Address` from two modules). pydantic
// only disambiguates names within one call; here the second definition gets a new
// name (`Address_2`) and the references of the schema it came with are rewritten.
// Silently keeping the first one would advertise the wrong fields to the LLM.
fn hoist_defs(schema: &mut Value, defs: &mut Map<String, Value>) {
    match schema {
        Value::Object(map) => {
            if let Some(Value::Object(local)) = map.remove("$defs") {
                let mut renames: Vec<(String, String)> = Vec::new();
                for (name, definition) in &local {
                    if defs.get(name).is_some_and(|existing| existing != definition) {
                        let new_name = (2..)
                            .map(|n| format!("{}_{}", name, n))
                            .find(|candidate| {
                                !local.contains_key(candidate)
                                    && defs.get(candidate).is_none_or(|existing| existing == definition)
                            })
                            .unwrap_or_else(|| name.clone());
                        renames.push((name.clone(), new_name));
                    }
                }

                let mut local: Vec<(String, Value)> = local.into_iter().collect();
                if !renames.is_empty() {
                    for value in map.values_mut() {
                        rewrite_refs(value, &renames);
                    }
                    for (name, definition) in local.iter_mut() {
                        rewrite_refs(definition, &renames);
                        if let Some((_, new_name)) = renames.iter().find(|(old, _)| old == name) {
                            *name = new_name.clone();
                        }
                    }
                }

                for (name, mut definition) in local {
                    hoist_defs(&mut definition, defs);
                    defs.entry(name).or_insert(definition);
                }
            }
            for value in map.values_mut() {
                hoist_defs(value, defs);
            }
        }
        Value::Array(items) => {
            for item in items {
                hoist_defs(item, defs);
            }
        }
        _ => {}
    }
}

fn rewrite_refs(schema: &mut Value, renames: &[(String, String)]) {
    match schema {
        Value::Object(map) => {
            if let Some(Value::String(reference)) = map.get_mut("$ref") {
                if let Some(target) = reference.strip_prefix("#/$defs/") {
                    if let Some((_, new_name)) = renames.iter().find(|(old, _)| old == target) {
                        *reference = format!("#/$defs/{}", new_name);
                    }
                }
            }
            for (key, value) in map.iter_mut() {
                // A nested `$defs` block is a scope of its own (another pydantic call).
                if key != "$defs" {
                    rewrite_refs(value, renames);
                }
            }
        }
        Value::Array(items) => items.iter_mut().for_each(|item| rewrite_refs(item, renames)),
        _ => {}
    }
}

// `typing.get_type_hints` resolves string annotations (`from __future__ import
// annotations`, hand-written "int"). It only accepts functions/methods/classes,
// hence the extra candidates for `functools.partial` objects and callable instances.
pub fn resolve_type_hints<'py>(func: &Bound<'py, PyAny>) -> Option<Bound<'py, PyDict>> {
    let py = func.py();
    let get_type_hints = py.import("typing").ok()?.getattr("get_type_hints").ok()?;

    let is_routine = py
        .import("inspect")
        .and_then(|inspect| inspect.call_method1("isroutine", (func,)))
        .and_then(|r| r.extract::<bool>())
        .unwrap_or(true);

    let mut candidates = Vec::new();
    if !is_routine {
        if let Ok(inner) = func.getattr("func") {
            candidates.push(inner); // functools.partial
        }
        if let Ok(call) = func.get_type().getattr("__call__") {
            candidates.push(call); // callable instance
        }
    }
    candidates.push(func.clone());

    // include_extras: keep `Annotated[int, Field(gt=0)]` metadata for the validator.
    let kwargs = PyDict::new(py);
    kwargs.set_item("include_extras", true).ok()?;

    for candidate in candidates {
        if let Ok(hints) = get_type_hints.call((&candidate,), Some(&kwargs)) {
            if let Ok(hints) = hints.cast_into::<PyDict>() {
                return Some(hints);
            }
        }
    }
    None
}

// Last resort for ONE string annotation when `get_type_hints` failed as a whole
// (typically because some other annotation of the function is unresolvable).
fn eval_string_annotation<'py>(
    func: &Bound<'py, PyAny>,
    annotation: &Bound<'py, PyAny>,
) -> Option<Bound<'py, PyAny>> {
    let py = func.py();
    let unwrapped = py
        .import("inspect")
        .and_then(|inspect| inspect.call_method1("unwrap", (func,)))
        .unwrap_or_else(|_| func.clone());
    let globals = unwrapped
        .getattr("__globals__")
        .or_else(|_| unwrapped.getattr("func")?.getattr("__globals__"))
        .ok()?;
    py.import("builtins")
        .ok()?
        .call_method1("eval", (annotation, globals))
        .ok()
}

/// Builds the JSON schema (`parameters`) of a Python callable from its signature.
///
/// * `hints` are the resolved annotations ([`resolve_type_hints`]); a string
///   annotation they do not cover is evaluated on its own as a last resort,
/// * `*args` / `**kwargs` are skipped: tools are called with keyword arguments
///   only, such parameters cannot be addressed by the LLM,
/// * parameters without a default are `required`.
pub fn build_parameters_schema(
    func: &Bound<'_, PyAny>,
    tool_name: &str,
    hints: Option<&Bound<'_, PyDict>>,
) -> PyResult<Value> {
    let py = func.py();
    let inspect = py.import("inspect")?;
    let sig = inspect.getattr("signature")?.call1((func,))?;
    let empty = inspect.getattr("_empty")?;

    let mut properties = Map::new();
    let mut required = Vec::new();
    let mut defs = Map::new();

    for item in sig.getattr("parameters")?.call_method0("items")?.try_iter()? {
        let (param_name, param): (String, Bound<'_, PyAny>) = item?.extract()?;
        if param_name == "self" || param_name == "return" {
            continue;
        }

        let kind: String = param.getattr("kind")?.getattr("name")?.extract()?;
        if kind == "VAR_POSITIONAL" || kind == "VAR_KEYWORD" {
            continue;
        }

        let raw_annotation = param.getattr("annotation")?;
        let resolved = match hints.and_then(|h| h.get_item(&param_name).ok().flatten()) {
            Some(hint) => Some(hint),
            None if raw_annotation.is(&empty) => None,
            None if raw_annotation.cast::<PyString>().is_ok() => {
                let evaluated = eval_string_annotation(func, &raw_annotation);
                if evaluated.is_none() {
                    log_warning(
                        py,
                        &format!(
                            "Tool '{}': the annotation {} of parameter '{}' could not be resolved; the parameter is described to the LLM as a string.",
                            tool_name,
                            raw_annotation.repr().map(|r| r.to_string()).unwrap_or_default(),
                            param_name
                        ),
                    );
                }
                evaluated
            }
            None => Some(raw_annotation),
        };

        let mut schema = match resolved {
            Some(annotation) => infer_json_schema_type(&annotation),
            None => fallback_schema(),
        };
        hoist_defs(&mut schema, &mut defs);
        properties.insert(param_name.clone(), schema);

        if param.getattr("default")?.is(&empty) {
            required.push(Value::String(param_name));
        }
    }

    let mut schema = json!({
        "type": "object",
        "properties": properties,
        "required": required
    });
    if !defs.is_empty() {
        schema["$defs"] = Value::Object(defs);
    }
    Ok(schema)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colliding_definitions_are_renamed_instead_of_dropped() {
        let mut defs = Map::new();
        let mut person = json!({
            "$defs": {"Address": {"type": "object", "properties": {"street": {"type": "string"}}}},
            "type": "object",
            "properties": {"home": {"$ref": "#/$defs/Address"}}
        });
        let mut server = json!({
            "$defs": {
                "Address": {"type": "object", "properties": {"ip": {"type": "string"}}},
                "Route": {"type": "object", "properties": {"via": {"$ref": "#/$defs/Address"}}}
            },
            "type": "object",
            "properties": {"addr": {"$ref": "#/$defs/Address"}, "route": {"$ref": "#/$defs/Route"}}
        });
        // the same model again: identical definition, shared instead of duplicated
        let mut person_again = person.clone();

        hoist_defs(&mut person, &mut defs);
        hoist_defs(&mut server, &mut defs);
        hoist_defs(&mut person_again, &mut defs);

        assert_eq!(person["properties"]["home"]["$ref"], "#/$defs/Address");
        assert_eq!(person_again["properties"]["home"]["$ref"], "#/$defs/Address");
        assert_eq!(server["properties"]["addr"]["$ref"], "#/$defs/Address_2");
        assert_eq!(defs["Address"]["properties"]["street"]["type"], "string");
        assert_eq!(defs["Address_2"]["properties"]["ip"]["type"], "string");
        // references INSIDE the definitions of the second schema follow the rename
        assert_eq!(defs["Route"]["properties"]["via"]["$ref"], "#/$defs/Address_2");
        assert_eq!(defs.len(), 3);
        assert!(server.get("$defs").is_none());
    }

    #[test]
    fn valid_tool_names_are_accepted() {
        for name in ["a", "get_weather", "search_hr-docs", "Tool9", &"x".repeat(64)] {
            assert!(validate_tool_name(name).is_ok(), "{name} should be valid");
        }
    }

    #[test]
    fn invalid_tool_names_are_rejected_with_a_hint() {
        for name in ["", "<lambda>", "dosya_oluştur", "has space", "dot.name", &"x".repeat(65)] {
            let err = validate_tool_name(name).expect_err(name);
            assert!(err.contains("name="), "{err}");
        }
    }

    #[test]
    fn blank_optional_strings_count_as_not_given() {
        assert_eq!(non_blank(None), None);
        assert_eq!(non_blank(Some("")), None);
        assert_eq!(non_blank(Some(" \t\n")), None);
        assert_eq!(non_blank(Some(" sk-key\n")), Some("sk-key".to_string()));
    }

    #[test]
    fn only_http_urls_are_accepted() {
        for url in ["http://localhost:11434/v1/chat/completions", "https://api.openai.com/v1", "HTTPS://EXAMPLE.COM"] {
            assert!(check_http_url("base_url", url).is_ok(), "{url}");
        }
        for url in ["localhost:11434/v1", "ftp://example.com", "/v1/chat/completions", "api.openai.com"] {
            assert!(check_http_url("base_url", url).is_err(), "{url}");
        }
    }

    #[test]
    fn pydantic_defs_are_moved_to_the_root() {
        let mut property = json!({
            "type": "array",
            "items": { "$ref": "#/$defs/Inner" },
            "$defs": { "Inner": { "type": "object", "$defs": { "Leaf": { "type": "string" } } } }
        });
        let mut defs = Map::new();
        hoist_defs(&mut property, &mut defs);

        assert!(property.get("$defs").is_none());
        assert_eq!(property["items"]["$ref"], "#/$defs/Inner");
        assert_eq!(defs["Inner"], json!({ "type": "object" }));
        assert_eq!(defs["Leaf"], json!({ "type": "string" }));
    }
}
