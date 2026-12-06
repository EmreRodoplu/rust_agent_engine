//! The single Tokio runtime shared by every binding in this crate.
//!
//! All three binding modules (`engine`, `rag`, `schedule`) used to own a private
//! `static SHARED_RUNTIME`, so one process ended up with three worker pools and
//! shared resources (Redis connections, embedders, vector stores) were driven
//! by whichever runtime happened to touch them first. Everything now goes
//! through [`get_runtime`] / [`block_on`].

use std::future::Future;
use std::sync::{Mutex, OnceLock};

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use tokio::runtime::{Builder, Handle, Runtime};

static SHARED_RUNTIME: OnceLock<Runtime> = OnceLock::new();
static INIT_LOCK: Mutex<()> = Mutex::new(());

fn build_runtime() -> std::io::Result<Runtime> {
    // Same flavour as `Runtime::new()`: multi-threaded with every driver enabled.
    // It MUST stay multi-threaded, `block_on_any_context` relies on
    // `block_in_place`, which is not available on a current-thread runtime.
    Builder::new_multi_thread()
        .enable_all()
        .thread_name("rust-agent-engine")
        .build()
}

/// Returns the process-wide runtime, creating it on first use.
///
/// A creation failure (e.g. the OS refuses to spawn threads) is reported as a
/// Python `RuntimeError` instead of a panic.
pub fn get_runtime() -> PyResult<&'static Runtime> {
    if let Some(rt) = SHARED_RUNTIME.get() {
        return Ok(rt);
    }
    // Serialise initialisation so a losing thread never builds (and then has to
    // drop) a second runtime.
    let _guard = INIT_LOCK.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(rt) = SHARED_RUNTIME.get() {
        return Ok(rt);
    }
    let rt = build_runtime().map_err(|e| {
        PyRuntimeError::new_err(format!(
            "[Critical Error] Failed to create Tokio runtime! Engine cannot start: {}",
            e
        ))
    })?;
    Ok(SHARED_RUNTIME.get_or_init(|| rt))
}

/// Drives `future` to completion on `rt` from ANY calling context. GIL-agnostic
/// core of [`block_on`].
///
/// * plain thread (no Tokio context): ordinary `Runtime::block_on`;
/// * Tokio blocking-pool thread (`spawn_blocking`, e.g. a Python tool or a
///   scheduler callback calling back into a binding): a runtime handle is set
///   but the thread is not "entered", so `block_in_place` is a no-op and
///   `block_on` is allowed;
/// * re-entrantly from inside the runtime (a `stream_callback` invoked
///   synchronously under `block_on`, or code running on a worker thread):
///   a bare `block_on` would panic with "Cannot start a runtime from within a
///   runtime". `block_in_place` first hands the worker's queue to another
///   thread (if we are on a worker) and marks the thread as having left the
///   runtime, which makes the nested `block_on` legal.
fn block_on_any_context<F>(rt: &Runtime, future: F) -> F::Output
where
    F: Future,
{
    if Handle::try_current().is_ok() {
        tokio::task::block_in_place(|| rt.block_on(future))
    } else {
        rt.block_on(future)
    }
}

/// Runs `future` to completion on the shared runtime with the GIL released.
///
/// Safe to call from a plain Python thread, from a Tokio blocking thread and
/// re-entrantly from within the runtime itself (see [`block_on_any_context`]).
/// The only error this function produces on its own is the runtime failing to
/// start; the future's output is returned untouched.
pub fn block_on<F>(py: Python<'_>, future: F) -> PyResult<F::Output>
where
    F: Future + Send,
    F::Output: Send,
{
    let rt = get_runtime()?;
    Ok(py.detach(|| block_on_any_context(rt, future)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_runtime() -> Runtime {
        build_runtime().expect("runtime")
    }

    #[test]
    fn block_on_from_plain_thread() {
        let rt = test_runtime();
        assert_eq!(block_on_any_context(&rt, async { 1 + 1 }), 2);
    }

    /// Documents the bug the helper exists for (pyo3-16): a bare nested
    /// `block_on` is what the bindings used to do from a stream_callback.
    #[test]
    #[should_panic(expected = "Cannot start a runtime from within a runtime")]
    fn bare_nested_block_on_panics() {
        let rt = test_runtime();
        let rt_ref: &'static Runtime = Box::leak(Box::new(rt));
        rt_ref.block_on(async { rt_ref.block_on(async { 1 }) });
    }

    #[test]
    fn block_on_reentrant_inside_block_on() {
        let rt = test_runtime();
        let out = rt.block_on(async {
            // Synchronous call from inside a future that is being polled by
            // `block_on`: exactly what a Python stream_callback does.
            block_on_any_context(&rt, async {
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                7
            })
        });
        assert_eq!(out, 7);
    }

    #[test]
    fn block_on_reentrant_on_worker_thread() {
        let rt = test_runtime();
        let rt_ref: &'static Runtime = Box::leak(Box::new(rt));
        let out = rt_ref.block_on(async move {
            tokio::spawn(async move {
                block_on_any_context(rt_ref, async {
                    tokio::task::yield_now().await;
                    11
                })
            })
            .await
            .expect("worker task")
        });
        assert_eq!(out, 11);
    }

    #[test]
    fn block_on_from_blocking_pool_thread() {
        let rt = test_runtime();
        let rt_ref: &'static Runtime = Box::leak(Box::new(rt));
        let out = rt_ref.block_on(async move {
            tokio::task::spawn_blocking(move || block_on_any_context(rt_ref, async { 13 }))
                .await
                .expect("blocking task")
        });
        assert_eq!(out, 13);
    }

    #[test]
    fn nested_twice() {
        let rt = test_runtime();
        let out = rt.block_on(async {
            block_on_any_context(&rt, async { block_on_any_context(&rt, async { 17 }) })
        });
        assert_eq!(out, 17);
    }
}
