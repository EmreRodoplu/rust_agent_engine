from . import _rust_agent_engine as _native

# A source checkout that was built by an older version keeps its
# `_rust_agent_engine.cpython-3xx-*.so`; the current build is `_rust_agent_engine.abi3.so`,
# and CPython prefers the version-specific file. Importing would "work" and then pair this
# Python package with the OLD native module (TypeError: unexpected keyword 'namespace', ...).
if not hasattr(_native, "_python_calls_in_flight"):
    raise ImportError(
        "rust_agent_engine: the compiled module that was imported is older than this package: "
        f"{getattr(_native, '__file__', '?')}. A stale build from a previous version shadows the "
        "current one. Delete rust_agent_engine/_rust_agent_engine.cpython-*.so (or .pyd) and run "
        "'maturin develop' again."
    )

from ._rust_agent_engine import (
    Agent,
    AgentMemory,
    LLMConfig,
    RagEngine,
    TaskManager,
)

__all__ = [
    "Agent",
    "AgentMemory",
    "LLMConfig",
    "RagEngine",
    "TaskManager",
]
