# Rust Agent Engine

Rust Agent Engine is a Python-first agent framework powered by a high-performance Rust core. It is designed for building autonomous AI agents that can use tools, maintain memory, and retrieve knowledge with RAG while keeping the developer experience simple and fast.

## Why this project exists

This library gives you the best of both worlds:

- Python for easy application development and orchestration
- Rust for speed, concurrency, and efficient agent execution

It is useful when you want to build systems such as:

- LLM-powered assistants
- internal knowledge bots
- document-aware agents with retrieval
- tool-using workflows and automation
- multi-session agent applications

## Features

- High-performance Rust execution engine
- Python API for building agents quickly
- Custom Python functions can be registered as agent tools
- Session memory support with in-memory and Redis backends
- Retrieval-augmented generation (RAG) for document-aware answers (text, PDF and web pages)
- Background task scheduling (in-process or Redis-backed)
- CLI for creating projects, validating config, and running chat sessions
- Built-in API server support with FastAPI

## Installation

Requires **Python 3.9 or newer**. If you are using a virtual environment, activate it first and then install the package:

```bash
pip install rust-agent-engine
```

Pre-built wheels (Linux, macOS, Windows) use Python's stable ABI, so one wheel covers every supported Python version and no Rust toolchain is needed. To build from a clone of this repository instead you need Rust and [maturin](https://www.maturin.rs) >= 1.9.4, inside a virtual environment:

```bash
cd python
pip install maturin
maturin develop --release
```

If the checkout was built by an older version before, delete the old extension module first (`rm python/rust_agent_engine/_rust_agent_engine.cpython-*.so`, `.pyd` on Windows): the current build is named `_rust_agent_engine.abi3.so`, and Python would keep loading the version-specific file next to it. The package refuses to import with such a stale module and says which file to delete.

Optional services:

- **Redis** for persistent session memory and for a scheduler queue that is shared between processes.
- **Redis Stack (RediSearch module)** for the persistent vector store (`redis_vectorstore_url`). A plain `redis-server` is not enough for RAG; without a `redis_vectorstore_url` the vectors live in process memory.

Everything also works without Redis (in-memory backends), which is the easiest way to get started.

## Python usage

The main pattern is simple: create an `Agent`, configure an `LLMConfig`, optionally attach memory, and register Python functions as tools.

### Basic agent example

```python
from rust_agent_engine import Agent, AgentMemory, LLMConfig

config = LLMConfig(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="YOUR_API_KEY",
)

agent = Agent(
    name="Assistant",
    system_prompt="You are a helpful assistant.",
    config=config,
    memory=AgentMemory.in_memory(),
)

@agent.register_tool
def add_numbers(a: float, b: float) -> str:
    """Adds two numbers."""
    return str(a + b)

response = agent.run(user_input="What is 12 + 37?", session_id="demo")
print(response)
```

This is the most common usage pattern in Python: the agent reasons with the model and can call your registered Python functions when needed.

Good to know about `agent.run(user_input, session_id, stream_callback=None, max_tokens=None, max_steps=None)`:

- `session_id` is **required**. Every session has its own conversation history, so use one id per user or conversation.
- `stream_callback` is called with each piece of the answer while it is generated.
- `max_tokens` is the **memory budget** of the session (default 4096), not a limit on the model's output: after the run the oldest turns are pruned until the stored history fits. `max_steps` bounds the reason/act iterations (default 15).

### Real tool-based workflow

```python
from rust_agent_engine import Agent, LLMConfig

config = LLMConfig(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="YOUR_API_KEY",
)

agent = Agent(
    name="ToolAgent",
    system_prompt="Use tools when needed and answer precisely.",
    config=config,
)

@agent.register_tool
def multiply(a: float, b: float) -> float:
    """Multiplies two numbers."""
    return a * b

def get_weather(city: str) -> str:
    """Returns the current weather of a city."""
    return f"The weather in {city} is sunny and 24C."

# The explicit form sets the tool name the LLM sees and per-tool options.
agent.register_tool(get_weather, name="weather_lookup", timeout=10, concurrency_safe=True)

result = agent.run(
    user_input="Multiply 8 by 7 and tell me the weather in Berlin.",
    session_id="demo",
)
print(result)
```

This is one of the main strengths of the library: your Python code can become callable by the agent during runtime.

- The docstring becomes the tool description and the type hints become the parameter schema; the LLM's arguments are validated and converted against those hints before your function runs.
- `async def` tools are awaited.
- Tool names must match `^[a-zA-Z0-9_-]{1,64}$`. `timeout` is in seconds (default 30); `concurrency_safe=False` runs a tool one call at a time.
- Register tools before the first `run()`; registering while a run of the same agent is in progress raises `RuntimeError`.

### Tool-call guard, confirmation and tracing

A guard sees every tool call the model requested **before** it runs and can allow it, block it or ask a human to confirm it; a trace callback receives every step of a run (exactly what was sent to the model, its answer, guard decisions, tool results), e.g. to export agent traces for later analysis.

```python
import json
from rust_agent_engine import Agent, LLMConfig

config = LLMConfig(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="YOUR_API_KEY",
)

agent = Agent(name="GuardedAgent", system_prompt="You manage files.", config=config)

@agent.register_tool
def delete_file(path: str) -> str:
    """Deletes a file."""
    return f"{path} deleted"

def guard(request: dict):
    path = request["arguments"].get("path", "")
    if path.startswith("/etc"):
        return "deleting system files is not allowed"  # a str blocks the call
    # Non-standard fields of the LLM response, e.g. signals of a local inference server.
    entropy = request["metadata"].get("tool_signals", {}).get("entropy", 0.0)
    if entropy > 1.0:
        return f"the model is unsure about this tool choice (entropy {entropy:.2f})"
    return {"decision": "confirm", "reason": f"deletes {path}"}  # ask a human first

def confirm(request: dict, reason: str):
    if input(f"{request['tool_name']} ({reason}). Run it? [y/N] ").strip().lower() == "y":
        return True  # runs the call
    return "the user said no"  # False / None / a str (shown to the model) declines it

agent.set_tool_guard(guard)
agent.set_confirmation_callback(confirm)

with open("trace.jsonl", "a") as trace:
    agent.set_trace_callback(lambda event: trace.write(json.dumps(event) + "\n"))
    print(agent.run(user_input="Delete /etc/hosts", session_id="demo"))
    print(agent.run(user_input="Delete /tmp/cache.txt", session_id="demo"))
    agent.set_trace_callback(None)
```

- The guard gets `session_id`, `step`, `call_id`, `tool_name`, `arguments` (a dict) and `metadata` (`{}` unless the server added extra top-level fields to its response). Return `None`/`True` to run the call, `False` or a reason (`str`) to block it, or a dict `{"decision": "allow" | "block" | "confirm", "reason": ...}`; any other value or an exception blocks it too (fail closed).
- `"confirm"` hands the call to the confirmation callback (`request`, `reason`). Approval must be explicit: only `True` runs the call; `False`, `None`, an exception or a `str` (a message for the model) decline it. Without a confirmation callback such calls are blocked. Both callbacks run in a worker thread and may take their time (e.g. wait for a human).
- A blocked or declined call is not executed: the model receives a tool result with the reason and can choose another tool or answer directly. Three blocked steps in a row end the run.
- Trace events: `llm_response`, `guard_decision`, `confirmation` and `tool_result` (see the docstring of `set_trace_callback`). The callback runs synchronously during the run, so keep it fast.

### RAG example

RAG is useful when the agent needs to answer based on documents or a knowledge base instead of only the model context.

```python
from rust_agent_engine import Agent, AgentMemory, LLMConfig, RagEngine

rag = RagEngine(
    model="text-embedding-3-small",
    base_url="https://api.openai.com/v1/embeddings",
    api_key="YOUR_API_KEY",
)

stored = rag.load_document(
    collection="company_rules",
    text="Remote work is required two days per week.",
    source_name="rules.txt",
)
print(f"{stored} chunk(s) stored")

config = LLMConfig(
    model="gpt-4o-mini",
    base_url="https://api.openai.com/v1/chat/completions",
    api_key="YOUR_API_KEY",
)

agent = Agent(
    name="HR_Assistant",
    system_prompt="Answer using the available documents and memory.",
    config=config,
    memory=AgentMemory.in_memory(),
)

agent.add_rag_tool(rag, collection="company_rules", limit=3)
print(agent.run(user_input="How many days of remote work are required?", session_id="demo"))
```

This pattern is commonly used for knowledge-base assistants, company policies, documentation search, and FAQ bots.

### Ingesting PDFs and web pages

```python
from rust_agent_engine import RagEngine

rag = RagEngine(
    model="text-embedding-3-small",
    base_url="https://api.openai.com/v1/embeddings",
    api_key="YOUR_API_KEY",
    # redis_vectorstore_url="redis://localhost:6379",  # persistent store, needs Redis Stack
    chunk_size=500,     # UTF-8 bytes
    chunk_overlap=50,
)

rag.load_from_pdf("docs/handbook.pdf", "company_rules")  # source = "handbook.pdf"
rag.load_from_pdf("docs/hr/handbook.pdf", "company_rules", source_name="hr/handbook.pdf")
rag.load_from_web("https://example.com/remote-work-policy", "company_rules")  # source = the URL

hits = rag.search("company_rules", "remote work", limit=3, filter={"source_type": "pdf"})
print(hits)
print(rag.get_collection_status("company_rules"))
```

- `load_document`, `load_from_pdf` and `load_from_web` return the number of stored chunks and raise when nothing could be extracted (for example a scanned PDF or a JavaScript-only page).
- Loading the same source again **replaces** its chunks, so re-ingesting an updated file does not leave duplicates behind. The source of a PDF defaults to its file *name*; pass `source_name` (for example a relative path) when two files share a name.
- `filter` accepts only the keys `source` and `source_type` (`"text"`, `"pdf"`, `"web"`). The search tool that `add_rag_tool` gives the agent supports the same filter.
- The constructor order is `RagEngine(model, base_url, api_key, redis_vectorstore_url, chunk_size, chunk_overlap)`; keyword arguments are recommended.

### Memory

```python
from rust_agent_engine import Agent, AgentMemory, LLMConfig

memory = AgentMemory.in_memory()
# Persistent alternative (ttl_seconds=0 or None means the sessions never expire):
# memory = AgentMemory.redis("redis://localhost:6379", ttl_seconds=3600)

agent = Agent(
    name="Assistant",
    system_prompt="You are a helpful assistant.",
    config=LLMConfig(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1/chat/completions",
        api_key="YOUR_API_KEY",
    ),
    memory=memory,
)

agent.run(user_input="My name is Ada.", session_id="user-42")
print(agent.get_active_sessions())  # ['user-42']

old_tokens, new_tokens = agent.prune_memory("user-42", max_tokens=2048)
agent.clear_memory("user-42")
```

`prune_memory` removes whole turns, oldest first; the system prompt and the most recent turn are always kept.

### Scheduling background tasks

`AgentOrchestrator` gives the agent a `schedule_task` tool ("remind me in an hour", "send the report at 09:00") and runs the due tasks.

```python
import time

from rust_agent_engine import Agent, LLMConfig
from rust_agent_engine.orchestrator import AgentOrchestrator

agent = Agent(
    name="Reporter",
    system_prompt="Schedule tasks when the user asks for something in the future.",
    config=LLMConfig(
        model="gpt-4o-mini",
        base_url="https://api.openai.com/v1/chat/completions",
        api_key="YOUR_API_KEY",
    ),
)

def send_report(to: str) -> str:
    """Sends the weekly report."""
    print(f"report sent to {to}")
    return "sent"

orchestrator = AgentOrchestrator(agent, redis_url=None, namespace="Reporter")  # in-process queue
orchestrator.register_background_tool("send_report", send_report)
orchestrator.start_background_engine()

print(agent.run(user_input="Send the weekly report to ada in 2 seconds.", session_id="demo"))
time.sleep(5)  # tasks only run while a process with the background engine is alive

print(orchestrator.get_failed_tasks())  # [] when everything went well
orchestrator.stop_background_engine(grace_seconds=30)
```

How the scheduler behaves:

- **Backend.** `redis_url=None` (the default) is an in-process queue: nothing is persisted and pending tasks are lost when the process exits. With a Redis URL the queue is persistent and can be shared with a separate `rust-agent daemon`. An unreachable Redis raises `ConnectionError` right away; there is no silent fallback.
- **Tasks only run while a process with the background engine is alive** (`start_background_engine()` in your program; the CLI commands `chat`, `serve` and `daemon` start it for you). Scheduling alone does not execute anything.
- **Namespace.** Each agent should use its own `namespace` (the CLI uses the agent's name) so one agent's daemon never runs another agent's tasks. Without a namespace the legacy global queue (`agent:task_queue`) is used.
- **Results.** A task whose agent run or tool raises is recorded as FAILED (see `get_failed_tasks()`), everything else is COMPLETED; failed tasks are not retried. Pass `on_result=callable` to receive every result as a dict. An autonomous task runs in a new session (`auto_<task id>`) without the chat's history, so its prompt must be self-contained.

## CLI usage

The project also provides a command-line interface for practical project workflows.

### 1) Initialize a new project

```bash
rust-agent init
```

This creates a basic project in the current directory with:

- `agent_config.yml`
- `custom_tools.py`

The generated config uses in-process memory and reads the API key from the `OPENAI_API_KEY` environment variable, so it runs without Redis. In every command `--config` defaults to `agent_config.yml` and `--tools-file` defaults to `custom_tools.py` when that file exists (the `rag` and `memory` commands do not need a tools file).

#### Configuration file

```yaml
version: "1.0"

resources:
  llm_configs:
    - id: "main_llm"
      model: "gpt-4o-mini"
      base_url: "https://api.openai.com/v1/chat/completions"
      api_key: "${OPENAI_API_KEY}"          # read from the environment

  memories:
    - id: "chat_memory"
      type: "redis_memory"                  # or "in_memory"
      redis_url: "${REDIS_URL:-redis://localhost:6379}"
      ttl: 3600                             # seconds, 0 = never expires

  scheduler:                                # optional
    redis_url: "redis://localhost:6379"     # leave it out for an in-process queue
    # namespace: "System_Assistant"         # defaults to the agent's name

tools:
  - id: "rules_search"
    type: "rag"
    collection: "company_rules"
    limit: 3
    api_key: "${OPENAI_API_KEY}"
    redis_vectorstore_url: "redis://localhost:6379"   # needs Redis Stack
    # optional: model, base_url, chunk_size, chunk_overlap

  - id: "hello"
    type: "custom"
    name: "hello_world"                     # the name given to @tool(name=...) in custom_tools.py
    # optional: timeout (seconds), concurrency_safe (true/false)

agents:
  - name: "System_Assistant"
    system_prompt: "You are a helpful assistant."
    llm_id: "main_llm"
    memory_id: "chat_memory"
    session_id: "system_assistant_session"
    tools: ["rules_search", "hello"]
    # optional per-agent override: scheduler: {redis_url: ..., namespace: ...}
```

**Secrets.** Keep API keys out of the YAML file: string values may reference environment variables with `${VAR}` or `${VAR:-default}` (write `$${` for a literal `${`; a default cannot contain another `${...}`). A variable that is not set is reported as an error that names the variable, never its value. An empty string means "not given", so the default applies. The one exception is `system_prompt`: it is free text that goes to the LLM as it is and is **never** interpolated, so prompts may contain `${...}` of their own (shell, JavaScript or template examples).

**Unused entries.** The whole file is validated, but problems of an `llm_configs` / `memories` / `tools` entry that no agent uses (a draft, an experiment) are only warnings; they cannot stop the agents from starting.

Optional keys: a `rag` tool takes `embedding_timeout` (seconds for one embedding request, default 300; raise it for a slow local embedding server), the `scheduler` mapping takes `max_concurrent_tasks` (default 16).

### 2) Validate your setup

```bash
rust-agent validate --config agent_config.yml --tools-file custom_tools.py
```

This checks that the YAML config and Python tool file are valid without starting the agent or connecting to anything. Errors make the command exit with code 1; unknown keys (for example a misspelled `memroy_id`) are reported as warnings.

### 3) Start an interactive chat session

```bash
rust-agent chat --agent System_Assistant --config agent_config.yml --tools-file custom_tools.py
```

This is the main CLI usage for testing and interacting with the agent in real time. The session id comes from the agent's `session_id` in the config (`cli_session_001` when it has none); pass `--session <id>` to chat in another session. Input that ends (Ctrl+D or piped stdin) ends the chat.

### 4) Start a FastAPI server for your agent

```bash
export RUST_AGENT_API_KEY="a-long-random-value"
rust-agent serve --agent System_Assistant --config agent_config.yml --tools-file custom_tools.py --port 8000
```

This exposes the agent as an HTTP API (`POST /api/chat` with `{"query": ..., "session_id": ...}`, plus `GET /api/health` and `GET /api/ready`) and is useful for integrating it into a web app or backend service.

Security notes:

- The server listens on **`127.0.0.1` only** by default. Use `--host 0.0.0.0` to accept connections from other machines, and only together with an API key.
- Set an API key with `RUST_AGENT_API_KEY` (or `--api-key`). Clients must then send `Authorization: Bearer <key>` to `/api/chat`; `/api/health` and `/api/ready` stay open. Without a key, anyone who can reach the port can talk to the agent, run its tools and schedule background tasks.
- The server speaks plain HTTP; put it behind a TLS-terminating reverse proxy when it leaves your machine.
- `--timeout` (default 120 seconds) limits how long a client waits. A run that timed out is not cancelled: it finishes in the background and still writes to its session.

### 5) Run the agent as a daemon

```bash
rust-agent daemon --agent System_Assistant --config agent_config.yml --tools-file custom_tools.py
```

A daemon is useful when you want the agent to keep running in the background and process scheduled or background tasks without requiring an interactive terminal session. Instead of only responding to one manual chat, the agent stays alive in memory and can be used for long-running automation, periodic jobs, or background orchestration.

Typical daemon use cases include:

- scheduled task execution
- background assistant workers
- recurring workflows triggered by cron or orchestration systems
- long-lived agent services that monitor events or perform automated actions

This mode is especially useful when the agent acts as a worker rather than a direct interactive chatbot.

How scheduled tasks behave in the CLI:

- The agent gets a `schedule_task` tool. Scheduled tasks **only run while a process with the background engine is alive**.
- Without `resources.scheduler.redis_url` the queue lives inside one process: `chat` and `serve` run it for as long as they are open, tasks are lost when that process exits, and a separate `daemon` cannot see them.
- With a scheduler `redis_url` the tasks survive restarts and are executed by `rust-agent daemon`. `chat` and `serve` then only **queue** tasks: a short-lived interactive process that also consumed the shared queue would grab due tasks and abandon them when it exits (they are retried after the 300 s visibility timeout, so their side effects would happen twice). Pass `--run-scheduler` to `chat` / `serve` if that process really should execute the tasks as well. If that Redis is unreachable the commands fail at startup instead of silently falling back.
- At most 16 tasks run at the same time (`scheduler.max_concurrent_tasks`). A task callback that never returns keeps its slot; when all slots are taken, no new task starts and the daemon logs a warning once a minute.
- Every agent has its own queue: the namespace defaults to the agent's name, so run one daemon per agent.
- Only the custom tools assigned to the agent in the config can be scheduled as background tools.
- On SIGINT / SIGTERM the daemon waits up to `--grace` seconds (default 30) for running tasks, lists the tasks that failed while it was running, and exits with code 1 if tasks had to be abandoned. Abandoned tasks keep their heartbeat for as long as the process lives, so another daemon on the same queue does not start them a second time.

**Leaving the process.** Python tools and scheduled tasks run on engine threads that cannot be interrupted. When the process ends while one is still running (Ctrl+C during a tool, a tool that outlived its timeout, an abandoned task), the exit waits up to `RUST_AGENT_EXIT_GRACE` seconds (default 10) for it; after that the process leaves without finalizing the interpreter. The CLI keeps its own exit code in that case; a library program that ends this way exits with status 1. (Finalizing underneath such a thread used to crash with "Fatal Python error" / a segmentation fault.)

### 6) RAG management commands

```bash
rust-agent rag ingest --collection company_rules --dir ./docs --type txt --config agent_config.yml
rust-agent rag ingest --collection company_rules --dir ./docs --type pdf --config agent_config.yml
rust-agent rag ingest --collection company_rules --url https://example.com/remote-work-policy --config agent_config.yml
rust-agent rag status --collection company_rules --config agent_config.yml
rust-agent rag drop --collection company_rules --config agent_config.yml
```

These commands let you ingest documents, inspect a collection, and remove it when needed.

- The collection must be defined as a `type: "rag"` tool in the config; its embedding settings and vector store are used.
- `--type` is the file extension to pick up from `--dir` (searched recursively). `.pdf` files are parsed as PDF, everything else is read as UTF-8 text. `--url` ingests a web page and can be repeated.
- Every file is stored under the source `<--dir relative to the current directory>/<path inside --dir>`, for example `docs/hr/handbook.md` for `--dir docs` (the absolute path for a `--dir` outside the current directory; a web page under its URL). Two directories that merely share their name therefore stay separate. Ingesting a source again replaces its chunks, so the command is safe to re-run after documents change; run it from the same directory, or pin the ids with `--source-prefix`.
- In a chat, "search in handbook.md" works: when nothing is stored under exactly that source, the search tool matches the file name / path suffix (`handbook.md`, `hr/handbook.md`) and tells the model the full source id.
- Without a `redis_vectorstore_url` nothing is persisted: the vectors die with the command (it warns about this).
- The command exits with code 1 when a document could not be ingested or when nothing was ingested at all (failed documents are listed one by one; empty files are skipped).

### 7) Memory commands

```bash
rust-agent memory list --agent System_Assistant --config agent_config.yml
rust-agent memory prune --agent System_Assistant --session system_assistant_session --max-tokens 2048 --config agent_config.yml
rust-agent memory clear --agent System_Assistant --session system_assistant_session --config agent_config.yml
```

Use these commands to inspect active sessions and prune memory when needed. `memory prune` shrinks one session to the given token budget (whole turns, oldest first; the system prompt and the most recent turn are always kept) and prints the token count before and after. `memory clear` deletes the whole history of one session (`--yes` skips the confirmation). Both report an error for a session that does not exist.

These commands only see sessions of a `redis_memory`; an `in_memory` history lives inside the running `chat` / `serve` process.

### 8) List registered tools

```bash
rust-agent tools list --tools-file custom_tools.py
```

This shows the tools loaded from your custom Python file.

## Logging

Python-side logs (`rust_agent_engine.*` loggers) are configured by `rust_agent_engine.logging_config.setup_logging(level=None, json_logs=False)`; the CLI calls it for you.

The native (Rust) log level is controlled **only** by environment variables that are read once, when the package is imported, so set them before starting Python:

| Variable | Meaning |
| :--- | :--- |
| `RUST_AGENT_LOG` | tracing filter directive, for example `debug` (highest priority) |
| `RUST_LOG` | same, used when `RUST_AGENT_LOG` is not set |
| `RUST_AGENT_LOG_LEVEL` | `DEBUG`, `INFO`, `WARNING` or `ERROR` (default: warnings) |
| `RUST_AGENT_LOG_JSON` | `1` / `true` / `yes` switches to JSON lines |

JSON lines of the Python loggers have the keys `timestamp`, `level`, `logger` and `message` (plus `exception` when there is one).

## Upgrade notes

If you are upgrading from 0.2.x, these changes matter:

- **Scheduler backend.** `AgentOrchestrator` no longer connects to `redis://localhost:6379` by default. Configure `resources.scheduler.redis_url` (or pass `redis_url=`) to keep using Redis; otherwise the queue is in-process, i.e. invisible to every other process. Scheduling a task on an in-process queue whose engine is not running logs a warning.
- **Who runs scheduled tasks.** With a scheduler `redis_url`, `rust-agent chat` / `serve` only queue tasks and `rust-agent daemon` runs them (`--run-scheduler` changes that). Without one they run inside `chat` / `serve`.
- **Scheduler namespace.** Queues are now per agent (`agent:{namespace}:task_queue`). Tasks that are still waiting in the legacy global queue (`agent:task_queue`) are **not migrated**: let the old version finish them before upgrading, or schedule them again. A warning is logged when such tasks are found.
- **`TaskManager.is_running()`** is true while the daemon claims tasks, i.e. until `stop_daemon()` / `shutdown()`; it no longer stays true for the second it takes the polling loop to end.
- **Task results.** A task whose agent run or tool raises is now FAILED instead of silently "completed". `TaskManager.add_autonomous_task` / `add_tool_task` return the task id.
- **RAG tool name.** The search tool of a collection that contains `-` is now called `search_hr-docs` (it used to be `search_hr_docs`). Update system prompts that mention the tool by name.
- **RAG re-ingest.** Ingesting a source again replaces its chunks. Chunks stored by older versions have no `source` at all or, when they came from `rust-agent rag ingest`, the bare file name instead of `<directory>/<path>`, so they are not replaced and would be stored twice: run `rust-agent rag drop` on such a collection and ingest it again. (Chunks without metadata become filterable as `"unknown"` the first time the new version writes to or filters the collection.)
- **Collection names** can no longer contain `:` or leading / trailing whitespace (`a` and `a:b` would share Redis keys). Only `RagEngine.drop_collection("old:name")` still accepts such a name, so that a collection created by 0.2.x can be removed.
- **Redis Stack.** A vector store on a Redis without the RediSearch module now fails with "requires Redis Stack" in every operation.
- **RAG commands.** `rust-agent rag ingest / status / drop` now require the collection to be a `rag` tool of the config.
- **`serve` host.** The API server now listens on `127.0.0.1` by default (it used to be `0.0.0.0`); pass `--host 0.0.0.0` explicitly, with an API key.
- **Memory TTL.** `ttl: 0` / `ttl_seconds=0` now means "never expires" (it used to delete the session immediately).
- **Custom tools.** The YAML `name` of a custom tool is the name given to `@tool(name=...)`, and that is the name the LLM sees, so it has to match `^[a-zA-Z0-9_-]{1,64}$` (no spaces, no non-ASCII letters): rename `@tool(name="dosya oluştur")` and the YAML `name` together. One invalid name stops the whole tools file from loading. Two different functions with the same tool name are an error.
- **Config validation.** The config is validated as a whole before any command runs. Problems of entries no agent uses are warnings. `${VAR}` references are expanded in every string value except `system_prompt`; write `$${` where a literal `${` is meant.
- **System prompt.** A `system_prompt` edited in the YAML (or passed to `Agent(...)`) is applied to existing sessions on their next run: the stored system message is replaced, the history is kept. There is no need to clear the memory.
- **Failed runs.** A run whose first LLM call fails (rate limit, network error, timeout, a stream that broke off) no longer stores the question. Nothing of a failed turn is kept, so send the question again instead of "try again".
- **`run()` and the session lock.** Runs on one session are serialized. A stream callback that raises cancels the run, including tool calls of the response being streamed. `run(..., max_wall_time=seconds)` bounds a whole run; a single streamed response is cut after 120 s without progress (keep-alive comments do not count) or after one hour in total.
- **Embedding requests** time out after 300 s (`embedding_timeout`); they used to wait forever. A request that timed out is not sent again.
- **Return values.** `RagEngine.load_document` / `load_from_pdf` / `load_from_web` return the number of stored chunks; `get_collection_status` returns a sentence (`str`).
- **Building from source.** The extension module is now `_rust_agent_engine.abi3.so`; delete an older `_rust_agent_engine.cpython-*.so` from the checkout (see [Installation](#installation)).
- **Native log level.** It is set by `RUST_AGENT_LOG` / `RUST_LOG` / `RUST_AGENT_LOG_LEVEL` before the import, not by `setup_logging()` (see [Logging](#logging)).

## Typical workflow

A common real-world setup looks like this:

1. Run `rust-agent init` to create the starter files.
2. Define your custom Python tools in `custom_tools.py`.
3. Add your LLM settings in `agent_config.yml`.
4. Run `rust-agent validate` to confirm the project is valid.
5. Start a chat with `rust-agent chat`, expose an API with `rust-agent serve`, or keep it alive in the background with `rust-agent daemon`.
6. Add a RAG data store when the agent needs document-aware answers.

## Summary

Rust Agent Engine is designed for developers who want to build agent applications in Python without giving up performance. It is especially useful when you need:

- fast agent execution
- Python-based tool orchestration
- memory-aware conversations
- retrieval over documents
- easy CLI-driven development and testing

This combination makes it a practical framework for both experimentation and real production workflows.
