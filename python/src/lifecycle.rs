//! Coordination between the interpreter's exit and the FOREIGN threads that run Python code.
//!
//! Python tools and scheduler callbacks run on Tokio blocking threads. Python does not know
//! these threads and does not join them at exit. A run that was given up (Ctrl+C, a tool
//! timeout, a task that outlived the shutdown grace) leaves such a thread behind, still
//! executing Python. If the interpreter finalizes while it does, the thread's next attempt to
//! take the GIL kills it from inside C (`pthread_exit` on CPython < 3.14) and the forced unwind
//! through the Rust frames aborts the whole process: "Fatal Python error: PyGILState_Release",
//! SIGSEGV / SIGABRT, a core dump and exit code 139 / 134 instead of the real one.
//!
//! PyO3's own finalization check (`Python::try_attach`) cannot help: it is compiled in for
//! `Py_3_13` only, and an `abi3-py39` build never defines that cfg.
//!
//! So this module keeps the books itself:
//!   * every foreign-thread Python call is bracketed by [`enter`] (a counter),
//!   * an `atexit` hook ([`drain_at_exit`], registered on import) flips a "shutting down" flag,
//!     after which [`enter`] refuses new calls, and then WAITS (GIL released) until the
//!     running calls are done. `atexit` runs before finalization, so they finish normally,
//!   * calls that are still running after the grace period (`RUST_AGENT_EXIT_GRACE` seconds,
//!     default 10) cannot be stopped; the process then leaves through `os._exit`, which skips
//!     the finalization that would crash it.

use std::sync::{Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

const DEFAULT_EXIT_GRACE: Duration = Duration::from_secs(10);
const EXIT_GRACE_ENV: &str = "RUST_AGENT_EXIT_GRACE";
/// How often a waiting main thread looks for pending signals (a second Ctrl+C).
const WAIT_SLICE: Duration = Duration::from_millis(100);
/// Calls that finish within this time are waited for without a word.
const SILENT_WAIT: Duration = Duration::from_millis(1500);
/// Exit status when running Python calls force the process out through `os._exit`.
const FORCED_EXIT_STATUS: i32 = 1;

struct State {
    in_flight: usize,
    shutting_down: bool,
}

static STATE: Mutex<State> = Mutex::new(State {
    in_flight: 0,
    shutting_down: false,
});
static CHANGED: Condvar = Condvar::new();

fn state() -> MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Proof that the interpreter will not finalize while it is alive. Take it BEFORE attaching
/// to the interpreter and drop it after detaching.
pub struct PythonCall(());

impl Drop for PythonCall {
    fn drop(&mut self) {
        let mut state = state();
        state.in_flight = state.in_flight.saturating_sub(1);
        CHANGED.notify_all();
    }
}

/// `None`: the interpreter is shutting down, Python must not be touched any more.
pub fn enter() -> Option<PythonCall> {
    let mut state = state();
    if state.shutting_down {
        return None;
    }
    state.in_flight += 1;
    Some(PythonCall(()))
}

fn begin_shutdown() -> usize {
    let mut state = state();
    state.shutting_down = true;
    state.in_flight
}

fn in_flight() -> usize {
    state().in_flight
}

/// Blocks (without touching Python) until no call is running or `timeout` elapsed.
fn wait_idle(timeout: Duration) -> usize {
    let deadline = Instant::now() + timeout;
    let mut state = state();
    while state.in_flight > 0 {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let (guard, _) = CHANGED
            .wait_timeout(state, deadline - now)
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        state = guard;
    }
    state.in_flight
}

/// Waits with the GIL released, in slices, so that signal handlers keep running.
fn wait_for_calls(py: Python<'_>, timeout: Duration) -> PyResult<usize> {
    let deadline = Instant::now() + timeout;
    loop {
        let slice = WAIT_SLICE.min(deadline.saturating_duration_since(Instant::now()));
        let remaining = py.detach(|| wait_idle(slice));
        if remaining == 0 || Instant::now() >= deadline {
            return Ok(remaining);
        }
        py.check_signals()?;
    }
}

fn exit_grace() -> Duration {
    std::env::var(EXIT_GRACE_ENV)
        .ok()
        .and_then(|value| value.trim().parse::<f64>().ok())
        .filter(|seconds| seconds.is_finite() && *seconds >= 0.0)
        .map(|seconds| Duration::from_secs_f64(seconds.min(7.0 * 24.0 * 3600.0)))
        .unwrap_or(DEFAULT_EXIT_GRACE)
}

fn write_stderr(py: Python<'_>, message: &str) {
    // Through Python, so that the line keeps its place among the program's own output.
    let written = py
        .import("sys")
        .and_then(|sys| sys.getattr("stderr"))
        .and_then(|stderr| {
            stderr.call_method1("write", (format!("{}\n", message),))?;
            stderr.call_method0("flush")
        });
    if written.is_err() {
        eprintln!("{}", message);
    }
}

/// Leaves the process WITHOUT finalizing the interpreter (the only safe way out while a
/// foreign thread is still executing Python). Standard streams and logging are flushed first.
fn exit_without_finalizing(py: Python<'_>, status: i32) -> PyResult<()> {
    let _ = py.import("logging").and_then(|logging| logging.call_method0("shutdown"));
    if let Ok(sys) = py.import("sys") {
        for stream in ["stdout", "stderr"] {
            let _ = sys.getattr(stream).and_then(|s| s.call_method0("flush"));
        }
    }
    py.import("os")?.call_method1("_exit", (status,))?;
    Ok(())
}

/// Number of Python tool calls / scheduler callbacks that are running on engine threads right now.
#[pyfunction]
#[pyo3(name = "_python_calls_in_flight")]
fn python_calls_in_flight() -> usize {
    in_flight()
}

/// Waits (GIL released, Ctrl+C works) up to `timeout_seconds` for the running Python tool calls
/// and scheduler callbacks. Returns how many are still running.
#[pyfunction]
#[pyo3(name = "_wait_for_python_calls", signature = (timeout_seconds))]
fn wait_for_python_calls(py: Python<'_>, timeout_seconds: f64) -> PyResult<usize> {
    if !timeout_seconds.is_finite() || timeout_seconds < 0.0 {
        return Err(PyValueError::new_err(format!(
            "'timeout_seconds' must be a finite, non-negative number (got {}).",
            timeout_seconds
        )));
    }
    wait_for_calls(py, Duration::from_secs_f64(timeout_seconds.min(7.0 * 24.0 * 3600.0)))
}

/// Ends the process with `status` right now, without finalizing the interpreter. For a
/// program that KNOWS Python calls are still running on engine threads (see the module docs).
#[pyfunction]
#[pyo3(name = "_exit_without_finalizing", signature = (status))]
fn exit_without_finalizing_py(py: Python<'_>, status: i32) -> PyResult<()> {
    exit_without_finalizing(py, status)
}

/// The `atexit` hook (see the module docs).
#[pyfunction]
#[pyo3(name = "_drain_at_exit")]
fn drain_at_exit(py: Python<'_>) -> PyResult<()> {
    if begin_shutdown() == 0 {
        return Ok(());
    }

    // Ctrl+C while waiting means "out, now" (status 130).
    let grace = exit_grace();
    let silent = SILENT_WAIT.min(grace);
    let (remaining, status) = match wait_for_calls(py, silent) {
        Ok(0) => return Ok(()),
        Ok(running) => {
            let rest = grace.saturating_sub(silent);
            write_stderr(
                py,
                &format!(
                    "[rust_agent_engine] {} Python tool call(s) / scheduled task(s) are still running on engine threads; waiting up to {:.0} more s for them before the interpreter exits (Ctrl+C: exit now, {}=<seconds> changes the wait).",
                    running,
                    rest.as_secs_f64(),
                    EXIT_GRACE_ENV
                ),
            );
            match wait_for_calls(py, rest) {
                Ok(remaining) => (remaining, FORCED_EXIT_STATUS),
                Err(_) => (in_flight(), 130),
            }
        }
        Err(_) => (in_flight(), 130),
    };
    if remaining == 0 {
        return Ok(());
    }

    write_stderr(
        py,
        &format!(
            "[rust_agent_engine] {} Python call(s) are still running and cannot be interrupted; leaving the process without interpreter finalization (exit status {}).",
            remaining, status
        ),
    );
    exit_without_finalizing(py, status)
}

pub fn register(py: Python<'_>, module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(python_calls_in_flight, module)?)?;
    module.add_function(wrap_pyfunction!(wait_for_python_calls, module)?)?;
    module.add_function(wrap_pyfunction!(exit_without_finalizing_py, module)?)?;
    module.add_function(wrap_pyfunction!(drain_at_exit, module)?)?;

    // Private helpers: PyO3 lists every added function in `__all__`, which is the PUBLIC API.
    let exported = module.index()?;
    for name in [
        "_python_calls_in_flight",
        "_wait_for_python_calls",
        "_exit_without_finalizing",
        "_drain_at_exit",
    ] {
        exported.call_method1("remove", (name,))?;
    }

    // atexit callbacks run LIFO: registered at import time, this one runs after the
    // program's own hooks (which may still stop schedulers or finish runs).
    py.import("atexit")?
        .call_method1("register", (module.getattr("_drain_at_exit")?,))?;
    Ok(())
}
