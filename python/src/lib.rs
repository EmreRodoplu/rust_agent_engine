use pyo3::prelude::*;
use std::io::IsTerminal;
use tracing_subscriber::EnvFilter;


mod tools;
mod engine;
mod memory;
mod rag;
mod utils;
mod schedule;
mod runtime;
mod lifecycle;
mod guard;

const DEFAULT_LOG_FILTER: &str = "warn";

/// The `tracing` filter for the native side, first match wins:
///   1. `RUST_AGENT_LOG`  - full filter directive, e.g. `debug` or `warn,rust_agent_engine_core=debug`
///   2. `RUST_LOG`        - same syntax, the Rust ecosystem's conventional name
///   3. `RUST_AGENT_LOG_LEVEL` - the level name the Python side (`logging_config.py`) already reads
///      (DEBUG|INFO|WARNING|ERROR); applied to this package's crates only, dependencies stay at WARN
///   4. WARN
fn log_filter_directive() -> String {
    for var in ["RUST_AGENT_LOG", "RUST_LOG"] {
        if let Ok(value) = std::env::var(var) {
            if !value.trim().is_empty() {
                return value.trim().to_string();
            }
        }
    }

    let level = std::env::var("RUST_AGENT_LOG_LEVEL").unwrap_or_default();
    let level = match level.trim().to_ascii_uppercase().as_str() {
        "TRACE" => "trace",
        "DEBUG" => "debug",
        "INFO" => "info",
        "ERROR" | "CRITICAL" | "FATAL" => "error",
        _ => return DEFAULT_LOG_FILTER.to_string(),
    };
    format!("{DEFAULT_LOG_FILTER},rust_agent_engine_core={level},rust_agent_engine={level}")
}

/// The engine reports prune / sanitize / retry / skipped-record warnings through `tracing`.
/// Without a subscriber they are dropped, i.e. invisible from Python, so one is installed on
/// stderr when the module is imported.
fn init_tracing() {
    let directive = log_filter_directive();
    let filter = EnvFilter::try_new(&directive).unwrap_or_else(|e| {
        eprintln!(
            "[rust_agent_engine] Ignoring invalid log filter '{}' ({}); using '{}'.",
            directive, e, DEFAULT_LOG_FILTER
        );
        EnvFilter::new(DEFAULT_LOG_FILTER)
    });
    let json = matches!(
        std::env::var("RUST_AGENT_LOG_JSON").unwrap_or_default().trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes"
    );

    let builder = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_writer(std::io::stderr)
        .with_ansi(std::io::stderr().is_terminal());

    // `try_init`: the host process (or a second import of this module) may already have
    // installed a global subscriber; that one simply stays in charge.
    let _ = if json { builder.json().try_init() } else { builder.try_init() };
}

// pyo3 >= 0.28 declares modules free-threading-safe by default. This package has
// never been tested on a free-threaded (3.13t+) interpreter, so keep the
// pre-upgrade behaviour and let such an interpreter re-enable the GIL on import.
#[pymodule(gil_used = true)]
fn _rust_agent_engine(py: Python, m: &Bound<'_, PyModule>) -> PyResult<()> {
    init_tracing();
    lifecycle::register(py, m)?;

    m.add_class::<engine::PyAgent>()?;
    m.add_class::<engine::PyLLMConfig>()?;
    m.add_class::<memory::PyAgentMemory>()?;
    m.add_class::<rag::PyRagEngine>()?;
    m.add_class::<schedule::PyTaskManager>()?;

    Ok(())
}

