# Changelog

## 0.3.0

### Added
- **Tool-call guard.** `Agent.set_tool_guard(fn)` (Rust: `Agent::set_tool_call_guard`,
  trait `guard::ToolCallGuard`) is asked about every tool call before it runs. It receives
  the session id, step, call id, tool name, parsed arguments and the response metadata.
  Return `None`/`True` to allow, `False` or a reason string to block; an exception or any
  other value blocks the call (fail-closed). A blocked call is not executed: the reason is
  written back as a tool observation so the model can choose another tool, ask the user or
  answer without it. After three consecutive steps with blocked calls the run stops.
- **Confirmation.** A guard can also return `{"decision": "confirm", "reason": ...}` (Rust:
  `ToolCallDecision::Confirm`); the call then runs only if the confirmation callback
  `Agent.set_confirmation_callback(fn)` (Rust: `Agent::set_tool_call_confirmer`, trait
  `guard::ToolCallConfirmer`) approves it. Approval must be explicit (`True`); `False`,
  `None`, an exception or a message (`str`) decline it, and without a callback such calls are
  blocked. Guards may now also return `{"decision": "allow" | "block", "reason": ...}`.
- **Response metadata.** Non-standard top-level fields of a model server's response (any
  SSE event or a non-stream JSON body) are collected and passed to the guard and the trace,
  so a server can send extra signals (e.g. the uncertainty of a tool choice) without leaving
  the OpenAI wire format. Rust: `LLMClient::send_stream_request_with_metadata`.
- **Run tracing.** `Agent.set_trace_callback(fn)` (Rust: `Agent::set_trace_sink`, trait
  `guard::TraceSink`) receives one JSON event per step: `llm_response` (messages sent,
  tool names, response, metadata), `guard_decision`, `confirmation` and `tool_result`.
- `Agent.prune_memory` / `Agent.clear_memory` bindings and the `rust-agent memory clear`
  command.
- Rust unit tests (176) and a Python test suite running against a mock LLM server.

### Fixed
- Memory pruning no longer separates an assistant tool call from its results; history is
  sanitized before every LLM request, which also repairs sessions stored by older versions.
- Concurrent runs on the same session no longer interleave their history.
- RAG chunks written by 0.2.x stay visible (`Chunk.metadata` default, `FT.ALTER` migration).
- `TaskManager::connect` checks the backend; `add_*_task` waits for it and returns the task id.
- Redis connections for memory, scheduler and vector store use finite timeouts and reconnect.

### Changed
- Python bindings use pyo3 0.29 with `abi3-py39` (one wheel per platform, Python 3.9+).
- The scheduler defaults to an in-process queue; set `resources.scheduler.redis_url` to use
  Redis. Task queues are per agent (`agent:<name>:task_queue`).
- RAG source ids are `<directory>/<relative path>`; re-ingest after upgrading. Collection
  names containing `:` are rejected.
- `serve` binds `127.0.0.1` by default; the JSON log field `msg` is now `message`.
- Rust API: `TaskManager::new` was removed (use `TaskManager::connect` / `in_memory`).
