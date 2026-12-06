import asyncio
import copy
import datetime
import hmac
import ipaddress
import logging
import math
import os
import re
import signal
import sys
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, NoReturn, Optional, Tuple

import typer
import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from rich.console import Console
from rich.markup import escape
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text

from . import _rust_agent_engine as _native
from .logging_config import setup_logging
from .orchestrator import AgentOrchestrator
from .parser import (
    ConfigError,
    collect_config_issues,
    create_agent_from_yaml,
    get_agent_custom_tool_names,
    get_agent_session_id,
    get_or_create_rag_engine,
    get_rag_settings,
    get_scheduler_max_concurrent_tasks,
    get_scheduler_settings,
    load_yaml_config,
)
from .registry import _TOOL_REGISTRY, get_tool, list_tools, load_custom_tools

# emoji=False only turns off the ":name:" -> emoji replacement (an LLM answer such as
# "arr[:x:2]" must stay as it is); literal emoji characters are printed as usual.
console = Console(emoji=False)
logger = logging.getLogger("rust_agent_engine.cli")

DEFAULT_TOOLS_FILE = "custom_tools.py"
_DEFAULT_API_WORKERS = 8
_READY_PROBE_TIMEOUT = 5.0
# How long chat/serve wait at exit for a scheduled task that is running right now.
_INTERACTIVE_SHUTDOWN_GRACE = 10.0

_TOOLS_FILE_HELP = f"Custom tools file (default: {DEFAULT_TOOLS_FILE} when it exists)"


# ---------------------------------------------------------
# OUTPUT / ERROR HELPERS
# ---------------------------------------------------------

def _esc(value: object) -> str:
    """Dynamic text (LLM output, exception messages, names, paths) embedded in a Rich markup
    string: '[...]' must be printed literally instead of being parsed as a style tag."""
    return escape(str(value))


def _describe_error(exc: BaseException) -> str:
    text = str(exc).strip()
    if text and isinstance(exc, (ValueError, FileNotFoundError, ConnectionError, RuntimeError)):
        return text  # these messages are written for the user
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


def _fail(message: object, *, label: str = "Error") -> NoReturn:
    console.print(f"[bold red]{_esc(label)}:[/bold red] {_esc(message)}", soft_wrap=True)
    raise typer.Exit(code=1)


def _warn(message: object, *, label: str = "Warning") -> None:
    console.print(f"[bold yellow]{_esc(label)}:[/bold yellow] {_esc(message)}", soft_wrap=True)


@contextmanager
def _friendly_errors(prefix: str = "", *, label: str = "Error") -> Iterator[None]:
    """Expected failures become one line + exit code 1 instead of a traceback."""
    try:
        yield
    except (typer.Exit, typer.Abort):  # both are RuntimeError subclasses: never swallow them
        raise
    except Exception as e:
        logger.debug("CLI command failed", exc_info=True)
        _fail(f"{prefix}{_describe_error(e)}", label=label)


def _make_stdio_safe() -> None:
    """A redirected stdout on Windows (cp1252/cp1254) cannot encode the emoji used below:
    print '?' for such characters instead of dying with UnicodeEncodeError."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower()
        reconfigure = getattr(stream, "reconfigure", None)
        if encoding.startswith("utf") or reconfigure is None:
            continue
        try:
            reconfigure(errors="replace")
        except Exception:  # a replaced / closed stream: nothing we can do
            pass


# ---------------------------------------------------------
# SHARED BOOTSTRAP
# ---------------------------------------------------------

def _resolve_tools_file(tools_file: Optional[str]) -> Optional[str]:
    """`--tools-file` not given -> 'custom_tools.py' if it exists, else no tools file at all
    (agents without custom tools do not need one). An explicit path is returned as it is, so a
    missing file is reported. An explicit empty value means "do not load any tools file"."""
    if tools_file is None:
        return DEFAULT_TOOLS_FILE if Path(DEFAULT_TOOLS_FILE).is_file() else None
    return tools_file if tools_file.strip() else None


def _load_config(config: str) -> dict:
    if not Path(config).is_file():
        _fail(f"Configuration file '{config}' was not found. Run 'rust-agent init' or pass --config.")
    with _friendly_errors():
        return load_yaml_config(config)


def _raise_on_config_errors(data: dict) -> None:
    errors, _warnings = collect_config_issues(data, tools_loaded=False)
    if errors:
        raise ConfigError("Config validation failed:\n- " + "\n- ".join(errors))


def load_agent_runtime(
    agent_name: str,
    config: str,
    tools_file: Optional[str] = None,
    inject_scheduler: bool = True,
) -> Tuple[object, AgentOrchestrator, str]:
    """
    Common bootstrap used by chat / serve / daemon.
    Returns (agent, orchestrator, session_id).

    The scheduler backend comes from the config (`resources.scheduler` / the agent's
    `scheduler:`; no redis_url = in-process queue) and ONLY the custom tools assigned to the
    agent in the YAML become background tools the LLM can schedule.

    Raises FileNotFoundError (config / tools file), ValueError (ConfigError, ToolsFileError)
    and ConnectionError (scheduler Redis unreachable) with messages meant for the user.
    """
    data = load_yaml_config(config)
    _raise_on_config_errors(data)

    if tools_file:
        load_custom_tools(tools_file)

    # What counts is the REGISTRY, not where the tools came from: a program may have
    # registered them with @tool in its own modules and pass no tools file at all.
    allowed_tools = get_agent_custom_tool_names(data, agent_name)
    registered = set(list_tools())
    missing = [name for name in allowed_tools if name not in registered]
    if missing and not tools_file:
        raise ConfigError(
            f"Agent '{agent_name}' uses custom tool(s) {', '.join(missing)}, but no tool with "
            "that name is registered and no tools file was given. Pass --tools-file <path> "
            f"(the CLI looks for '{DEFAULT_TOOLS_FILE}' in the current directory by default) "
            "or register the tools with @tool before loading the agent."
        )

    agent = create_agent_from_yaml(data, agent_name)

    redis_url, namespace = get_scheduler_settings(data, agent_name)
    orchestrator_options: Dict[str, Any] = {}
    max_concurrent_tasks = get_scheduler_max_concurrent_tasks(data, agent_name)
    if max_concurrent_tasks is not None:
        orchestrator_options["max_concurrent_tasks"] = max_concurrent_tasks
    orchestrator = AgentOrchestrator(
        agent, redis_url, inject_scheduler=inject_scheduler, namespace=namespace, **orchestrator_options
    )
    for tool_name in allowed_tools:
        orchestrator.register_background_tool(tool_name, get_tool(tool_name))

    return agent, orchestrator, get_agent_session_id(data, agent_name)


def _bootstrap(agent_name: str, config: str, tools_file: Optional[str]) -> Tuple[Any, AgentOrchestrator, str]:
    """load_agent_runtime for the commands: every expected failure is one line + exit 1."""
    if not Path(config).is_file():
        _fail(f"'{config}' was not found. Please run 'rust-agent init' or pass --config.")
    try:
        return load_agent_runtime(agent_name, config, _resolve_tools_file(tools_file))
    except (FileNotFoundError, ValueError, ConnectionError) as e:
        # ConnectionError: the scheduler's Redis is unreachable (the message names the URL).
        _fail(e)
    except Exception as e:
        logger.debug("Agent bootstrap failed", exc_info=True)
        _fail(f"The agent could not be started. Details: {_describe_error(e)}", label="Critical error")


_RUN_SCHEDULER_HELP = (
    "Also RUN the scheduled tasks of a Redis queue in this process. Default: with a scheduler "
    "redis_url the tasks are left to 'rust-agent daemon' (this command only queues them); "
    "without one, the in-process queue always runs here."
)


def _start_scheduler_if_ours(motor: AgentOrchestrator, run_scheduler: bool) -> bool:
    """Starts the background engine unless the queue belongs to a daemon.

    The in-process queue exists in this process only, so it has to run here. A Redis queue is
    shared with the long-lived 'rust-agent daemon': an interactive / short-lived process that
    also consumed it would grab due tasks and abandon them when it exits (they are retried
    only after the 300 s visibility timeout, and their side effects happen twice).
    """
    if motor.uses_redis and not run_scheduler:
        return False
    with _friendly_errors("The background scheduler could not be started: "):
        motor.start_background_engine()
    return True


def _describe_scheduler(motor: AgentOrchestrator, runs_here: bool = True) -> str:
    if motor.uses_redis:
        where = f"Scheduler: Redis queue (namespace '{motor.namespace or '<global>'}')."
        if runs_here:
            return where
        return (
            where + " Tasks are only QUEUED here; run 'rust-agent daemon' to execute them "
            "(or pass --run-scheduler to run them in this process as well)."
        )
    return (
        "Scheduler: in-process queue. Scheduled tasks run only while this process is open and "
        "are lost when it exits (set resources.scheduler.redis_url and run 'rust-agent daemon' "
        "to keep them)."
    )


def _stop_scheduler(motor: AgentOrchestrator, grace_seconds: float) -> int:
    """Stops the in-process scheduler engine; returns the number of tasks still running."""
    try:
        if not motor.is_running():
            return 0
        remaining = motor.stop_background_engine(grace_seconds)
    except Exception as e:
        _warn(f"The background scheduler could not be stopped cleanly: {_describe_error(e)}")
        return 0
    if remaining:
        _EXIT_STATE["waited_already"] = True
        _warn(
            f"{remaining} scheduled task(s) were still running after {grace_seconds:g}s and were abandoned."
        )
    return remaining


# Set once a command has already spent its grace period on running tasks: `main` then leaves
# right away instead of waiting a second time.
_EXIT_STATE: Dict[str, bool] = {"waited_already": False}


def _exit_grace_seconds() -> float:
    try:
        value = float(os.getenv("RUST_AGENT_EXIT_GRACE", "").strip() or _INTERACTIVE_SHUTDOWN_GRACE)
    except ValueError:
        return _INTERACTIVE_SHUTDOWN_GRACE
    return value if math.isfinite(value) and value >= 0 else _INTERACTIVE_SHUTDOWN_GRACE


def _leave_process(exit_code: int) -> NoReturn:
    """Ends the CLI process with `exit_code`.

    Python tools and scheduled tasks run on engine threads Python knows nothing about. One
    that is still running (a run ended by Ctrl+C / a timeout, a task that outlived the
    shutdown grace) would crash the interpreter's finalization: "Fatal Python error",
    SIGSEGV / SIGABRT and exit status 139 / 134 instead of `exit_code`. So they get a moment
    to finish, and if they do not, the process leaves WITHOUT finalization but with the
    status the command decided on (e.g. 1 for a daemon that abandoned tasks).
    """
    running = _native._python_calls_in_flight()
    if running and not _EXIT_STATE["waited_already"]:
        grace = _exit_grace_seconds()
        console.print(
            f"[dim]Waiting up to {grace:g}s for {running} tool call(s) / task(s) that are still running "
            "(Ctrl+C: exit now)...[/dim]"
        )
        try:
            running = _native._wait_for_python_calls(grace)
        except KeyboardInterrupt:
            running = _native._python_calls_in_flight()
    if running:
        _warn(
            f"{running} tool call(s) / task(s) are still running and cannot be interrupted; "
            "leaving without waiting for them."
        )
        _native._exit_without_finalizing(exit_code)
    sys.exit(exit_code)


def _utc_stamped(text: str) -> str:
    now_utc = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"[SYSTEM_NOTE: Current UTC Time is {now_utc}]\n\n{text}"


app = typer.Typer(
    name="rust-agent",
    help="Rust-based autonomous AI agent engine CLI interface.",
    add_completion=False,
)

# ---------------------------------------------------------
# SUBCOMMAND GROUPS (Sub-apps)
# ---------------------------------------------------------
rag_app = typer.Typer(help="RAG (vector database and document) management operations.")
memory_app = typer.Typer(help="Manage agents' chat history and token limits.")
tools_app = typer.Typer(help="Show the status of tools registered in the system.")

app.add_typer(rag_app, name="rag")
app.add_typer(memory_app, name="memory")
app.add_typer(tools_app, name="tools")


# ---------------------------------------------------------
# ROOT-LEVEL COMMANDS
# ---------------------------------------------------------

_CONFIG_TEMPLATE = """version: "1.0"

# String values may read environment variables: "${VAR}" or "${VAR:-default}"
# (write "$${" for a literal "${"), so secrets do not have to live in this file.
# `system_prompt` is the exception: it is free text and is never interpolated.
# An empty value ("") means "not given": the provider / engine default applies.

resources:
  llm_configs:
    - id: "config"
      provider: "openai"              # openai | gemini | anthropic | ollama
      model: "gpt-4o-mini"            # required
      api_key: "${OPENAI_API_KEY}"    # export OPENAI_API_KEY=...  (or paste the key here)
      # Only for another OpenAI-compatible endpoint (full URL); leave it out for the provider default:
      # base_url: "https://my-llm-host/v1/chat/completions"

  memories:
    - id: "local"
      type: "in_memory"               # chat history lives only as long as the process
    # - id: "redis"
    #   type: "redis_memory"          # persistent chat history (needs a running Redis)
    #   redis_url: "redis://localhost:6379"
    #   ttl: 3600                     # seconds; 0 = never expires

  # Optional: persistent task queue for 'rust-agent daemon'. Without it, tasks scheduled in
  # chat/serve live in the process and are lost when it exits.
  # scheduler:
  #   redis_url: "redis://localhost:6379"

tools:
  - id: "example_tool_custom"
    type: "custom"
    # The name given to @tool(name="...") in custom_tools.py (not the Python function name).
    # This is also the name the LLM sees. Add more tools here as needed.
    name: "hello_world"
    # timeout: 30                     # seconds

  # - id: "example_tool_rag"
  #   type: "rag"
  #   collection: "company_docs"      # fill it with: rust-agent rag ingest --collection company_docs --dir ./docs --type md
  #   limit: 3
  #   model: "text-embedding-3-small"
  #   api_key: "${OPENAI_API_KEY}"
  #   # base_url: "https://api.openai.com/v1/embeddings"
  #   redis_vectorstore_url: "redis://localhost:6379"   # Redis Stack (RediSearch); without it nothing is persisted

agents:
  - name: "System_Assistant"
    system_prompt: >-
      You are a Rust-based autonomous AI agent.
      You can use the tools defined in the configuration to assist users.
      Always respond in a helpful and concise manner.
    llm_id: "config"
    memory_id: "local"
    session_id: "system_assistants_session"
    tools:
      - "example_tool_custom"
      # - "example_tool_rag"
"""

_TOOLS_TEMPLATE = """from rust_agent_engine.registry import tool

# The name given here is what agent_config.yml refers to (tools -> name) and what the LLM sees.
@tool(name="hello_world")
def hello_world(name: str) -> str:
    \"\"\"Greets the user by name.\"\"\"
    return f"Hello {name}, welcome to the Rust-based AI engine!"
"""


@app.command(name="init")
def init_project():
    """Creates YAML and tool templates for a new project."""
    console.print("[bold blue]⚙️ Creating project templates...[/bold blue]")

    config_path = Path("agent_config.yml")
    tools_path = Path(DEFAULT_TOOLS_FILE)

    if config_path.exists() or tools_path.exists():
        console.print("[bold red]Warning:[/bold red] 'agent_config.yml' or 'custom_tools.py' already exists in this directory. Overwrite was cancelled.")
        raise typer.Exit(code=1)

    with _friendly_errors("The templates could not be written: "):
        config_path.write_text(_CONFIG_TEMPLATE, encoding="utf-8")
        tools_path.write_text(_TOOLS_TEMPLATE, encoding="utf-8")

    console.print("[green]✓ 'agent_config.yml' and 'custom_tools.py' were created successfully.[/green]")
    console.print("[bold yellow]💡 Tip:[/bold yellow] Set your API key, then validate and test it in the terminal:")
    console.print("   👉 [bold cyan]export OPENAI_API_KEY=...[/bold cyan]  [dim](or edit llm_configs in agent_config.yml)[/dim]")
    console.print("   👉 [bold cyan]rust-agent validate[/bold cyan]")
    console.print("   👉 [bold cyan]rust-agent chat --agent System_Assistant --tools-file custom_tools.py[/bold cyan]")


@app.command(name="validate")
def validate_config(
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="YAML file to validate"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_TOOLS_FILE_HELP),
):
    """Deep-validates the YAML file and tools for CI/CD without running the agent."""
    console.print(f"[bold yellow]🔍 Validating: {_esc(config)}[/bold yellow]")

    with _friendly_errors(label="❌ Validation error"):
        tools_loaded = False
        resolved_tools = _resolve_tools_file(tools_file)
        if resolved_tools:
            # An explicitly given file that does not exist is an error, not a skipped check.
            count = load_custom_tools(resolved_tools)
            tools_loaded = True
            console.print(f"[green]✓ Tool file ({_esc(resolved_tools)}) loaded ({count} tool(s)).[/green]")
            if count:
                console.print(f"[dim]   Tools: {_esc(', '.join(list_tools()))}[/dim]")

        data = load_yaml_config(config)
        errors, warnings = collect_config_issues(data, tools_loaded=tools_loaded)

    for warning in warnings:
        _warn(warning)
    if errors:
        console.print("[bold red]❌ Validation failed:[/bold red]")
        for err in errors:
            console.print(f"  - {_esc(err)}", soft_wrap=True)
        raise typer.Exit(code=1)

    suffix = f", {len(warnings)} warning(s)" if warnings else ""
    console.print(f"[bold green]✓ All configurations are valid (Pass{suffix}).[/bold green]")


@app.command(name="chat")
def chat_mode(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Name of the agent to chat with"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_TOOLS_FILE_HELP),
    session: Optional[str] = typer.Option(
        None,
        "--session",
        "-s",
        help="Session id to chat in (default: the agent's session_id from the config). A "
        "system_prompt edited in the YAML is applied to existing sessions on their next message; "
        "the history is kept.",
    ),
    run_scheduler: bool = typer.Option(False, "--run-scheduler", help=_RUN_SCHEDULER_HELP),
):
    """Starts an interactive terminal chat with the specified agent."""
    console.print("[bold yellow]⏳ Configuring the agent (Rust Core)...[/bold yellow]")
    ajan, motor, session_id = _bootstrap(agent_name, config, tools_file)
    if session is not None and session.strip():
        session_id = session.strip()

    try:
        # The LLM can call schedule_task: without a running engine the tasks of the in-process
        # queue would never fire.
        scheduler_runs_here = _start_scheduler_if_ours(motor, run_scheduler)

        console.clear()
        console.print(f"[bold green]🤖 You started chatting with {_esc(f'[{agent_name}]')}.[/bold green]")
        console.print(f"[dim]Active Session ID: {_esc(session_id)}[/dim]")
        console.print(f"[dim]{_esc(_describe_scheduler(motor, scheduler_runs_here))}[/dim]", soft_wrap=True)
        console.print("[dim]Type 'exit' or 'quit' to end the conversation.[/dim]\n")

        while True:
            try:
                user_input = Prompt.ask("\n[bold cyan]👨‍💻 You[/bold cyan]", console=console)
            except EOFError:
                # Ctrl+D / end of piped stdin: there will never be more input.
                console.print("\n[bold green]👋 Chat ended (end of input).[/bold green]")
                break
            except KeyboardInterrupt:
                console.print("\n[bold green]👋 Chat ended (Ctrl+C).[/bold green]")
                break

            if user_input.strip().lower() in ["exit", "quit", "q"]:
                console.print("[bold green]👋 Goodbye![/bold green]")
                break
            if not user_input.strip():
                continue

            console.print("[dim]The agent is thinking...[/dim]")
            try:
                response = ajan.run(user_input=_utc_stamped(user_input), session_id=session_id)
            except KeyboardInterrupt:
                console.print("\n[bold green]👋 Chat ended (Ctrl+C).[/bold green]")
                break
            except Exception as e:
                console.print(f"[bold red]⚠️ Engine error (Rust Core):[/bold red] {_esc(e)}", soft_wrap=True)
                continue

            # Text, not markup: "[...]" in the answer (code, regexes, "[/INST]") is shown as it is.
            console.print(
                Text.assemble((f"🤖 [{agent_name}]: ", "bold magenta"), str(response)),
                soft_wrap=True,
            )
    finally:
        _stop_scheduler(motor, _INTERACTIVE_SHUTDOWN_GRACE)


@app.command(name="daemon")
def start_daemon(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent to run in the background"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_TOOLS_FILE_HELP),
    grace_seconds: float = typer.Option(
        30.0,
        "--grace",
        min=0.0,
        help="Seconds to wait for running tasks when the daemon is stopped",
    ),
):
    """Runs the agent in the background for scheduled (cron) tasks."""
    console.print(f"[bold blue]🚀 Starting '{_esc(agent_name)}' in daemon mode...[/bold blue]")

    stop_event = threading.Event()

    def _handle_signal(signum, _frame):
        logger.info("Received signal %s, shutting down daemon...", signum)
        console.print("\n[bold yellow]🛑 Shutdown signal received...[/bold yellow]")
        stop_event.set()

    previous_handlers = {
        sig: signal.signal(sig, _handle_signal) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        _run_daemon(agent_name, config, tools_file, grace_seconds, stop_event)
    finally:
        for sig, handler in previous_handlers.items():
            signal.signal(sig, handler)


def _run_daemon(
    agent_name: str,
    config: str,
    tools_file: Optional[str],
    grace_seconds: float,
    stop_event: threading.Event,
) -> None:
    _ajan, motor, _session_id = _bootstrap(agent_name, config, tools_file)

    def _failed_tasks() -> List[Dict[str, Any]]:
        try:
            return list(motor.get_failed_tasks())
        except Exception as e:
            logger.warning("Could not read the failed task list: %s", e)
            return []

    # With Redis the failed list outlives the process: report only what fails from now on.
    known_failures = {task.get("task_id") for task in _failed_tasks()}

    with _friendly_errors("Daemon could not be started. "):
        motor.start_background_engine()

    console.print("[bold green]✓ Agent loaded into memory. Waiting for background tasks.[/bold green]")
    console.print(f"[dim]{_esc(_describe_scheduler(motor))}[/dim]", soft_wrap=True)
    if not motor.uses_redis:
        _warn(
            "no scheduler redis_url is configured, so this daemon watches an in-process queue that no "
            "other process (chat / serve) can add tasks to. Set resources.scheduler.redis_url in the "
            "config to share the queue."
        )
    console.print("[dim]Send SIGINT/SIGTERM (Ctrl+C) for graceful stop.[/dim]")

    try:
        while not stop_event.is_set():
            time.sleep(0.5)
    finally:
        console.print(f"[dim]Stopping the scheduler (waiting up to {grace_seconds:g}s for running tasks)...[/dim]")
        remaining = _stop_scheduler(motor, grace_seconds)

    new_failures = [task for task in _failed_tasks() if task.get("task_id") not in known_failures]
    if new_failures:
        _warn(f"{len(new_failures)} task(s) failed while the daemon was running:")
        for task in new_failures[:10]:
            console.print(
                f"  - {_esc(task.get('task_id'))} {_esc(task.get('action_type'))}: {_esc(task.get('error'))}",
                soft_wrap=True,
            )
        if len(new_failures) > 10:
            console.print(f"  ... and {len(new_failures) - 10} more")

    if remaining:
        console.print(
            f"[bold red]🛑 Daemon stopped, but {remaining} task(s) were abandoned while still running.[/bold red]"
        )
        raise typer.Exit(code=1)
    console.print("[bold yellow]🛑 Daemon stopped gracefully.[/bold yellow]")


# ---------------------------------------------------------
# REST API (rust-agent serve)
# ---------------------------------------------------------

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1)
    session_id: str = Field(..., min_length=1)


class ChatResponse(BaseModel):
    response: str
    agent_name: str


def _api_worker_count() -> int:
    raw = os.getenv("RUST_AGENT_API_WORKERS", "").strip()
    if not raw:
        return _DEFAULT_API_WORKERS
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value < 1:
        logger.warning(
            "RUST_AGENT_API_WORKERS=%r is not a positive integer; using %d", raw, _DEFAULT_API_WORKERS
        )
        return _DEFAULT_API_WORKERS
    return value


def _is_loopback_host(host: str) -> bool:
    name = host.strip().strip("[]").lower()
    if name == "localhost":
        return True
    try:
        return ipaddress.ip_address(name).is_loopback
    except ValueError:
        return False


def create_api_app(
    ajan: Any,
    agent_name: str,
    *,
    api_key: Optional[str] = None,
    request_timeout: float = 120.0,
    executor: Optional[ThreadPoolExecutor] = None,
    ready_timeout: float = _READY_PROBE_TIMEOUT,
) -> FastAPI:
    """The FastAPI application behind `rust-agent serve`.

    Every blocking Rust call (`run`, `get_active_sessions`) happens on a worker thread, never
    on the event loop.
    """
    run_executor = executor or ThreadPoolExecutor(
        max_workers=_api_worker_count(), thread_name_prefix="rust-agent-api"
    )
    # One thread: a hanging memory backend must not pile up probe threads.
    probe_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rust-agent-ready")
    probe_state: Dict[str, Any] = {"pending": None, "started": 0.0}
    abandoned_lock = threading.Lock()
    abandoned = {"count": 0}

    api_app = FastAPI(
        title=f"{agent_name} API",
        description="REST API generated by Rust-Agent Engine.",
        version="1.0.0",
    )

    async def verify_api_key(authorization: Optional[str] = Header(default=None)):
        if not api_key:
            return
        if not authorization or not authorization.startswith("Bearer "):
            raise HTTPException(status_code=401, detail="Missing or invalid Authorization header")
        token = authorization[len("Bearer "):].strip()
        if not hmac.compare_digest(token.encode("utf-8"), api_key.encode("utf-8")):
            raise HTTPException(status_code=403, detail="Invalid API key")

    def _run_agent_blocking(query: str, session_id: str) -> str:
        return ajan.run(user_input=_utc_stamped(query), session_id=session_id)

    @api_app.post("/api/chat", response_model=ChatResponse)
    async def chat_endpoint(
        request: ChatRequest,
        _: None = Depends(verify_api_key),
    ):
        started = time.monotonic()
        future = run_executor.submit(_run_agent_blocking, request.query, request.session_id)
        try:
            cevap = await asyncio.wait_for(asyncio.wrap_future(future), timeout=request_timeout)
            return ChatResponse(response=cevap, agent_name=agent_name)
        except asyncio.TimeoutError:
            if future.done() and not future.cancelled():
                # Not our timeout: the run ended at the last moment, or raised a TimeoutError
                # of its own (the same class as asyncio.TimeoutError on Python 3.11+).
                if future.exception() is None:
                    return ChatResponse(response=future.result(), agent_name=agent_name)
                logger.error("Agent run failed: %s", future.exception())
                raise HTTPException(status_code=500, detail="Agent execution failed")
            if future.cancel():
                # Still queued behind other runs: it never started and never will.
                raise HTTPException(
                    status_code=503,
                    detail=(
                        f"No worker became free within {request_timeout:g} seconds; the request was "
                        "dropped before the agent started. Nothing was run; it is safe to retry."
                    ),
                )

            # A running Rust call cannot be cancelled from Python: be honest about it.
            with abandoned_lock:
                abandoned["count"] += 1

            def _abandoned_run_finished(done: Future, session_id: str = request.session_id) -> None:
                with abandoned_lock:
                    abandoned["count"] -= 1
                outcome = "failed" if done.exception() is not None else "finished"
                logger.warning(
                    "Agent run for session %r that timed out after %gs %s after %.1fs; "
                    "no client received its result",
                    session_id,
                    request_timeout,
                    outcome,
                    time.monotonic() - started,
                )

            future.add_done_callback(_abandoned_run_finished)
            raise HTTPException(
                status_code=504,
                detail=(
                    f"The agent did not answer within {request_timeout:g} seconds. The run was NOT "
                    "cancelled: it keeps running in the background, keeps a worker busy and will "
                    f"still write its result to session '{request.session_id}'. Requests for the "
                    "same session wait for it; retrying immediately repeats the question."
                ),
            )
        except Exception as e:
            logger.exception("Agent run failed")
            raise HTTPException(status_code=500, detail="Agent execution failed") from e

    @api_app.get("/api/health")
    async def health_check():
        """Liveness: process is up."""
        return {
            "status": "ok",
            "engine": "rust_agent_engine",
            "agent": agent_name,
            "auth_enabled": bool(api_key),
        }

    @api_app.get("/api/ready")
    async def readiness_check():
        """
        Readiness: agent is loaded and (best-effort) memory is reachable.
        Returns 503 when not ready so orchestrators can gate traffic.
        """
        with abandoned_lock:
            abandoned_runs = abandoned["count"]
        checks: Dict[str, Any] = {
            "agent_loaded": ajan is not None,
            "auth_configured": bool(api_key),
            "abandoned_runs": abandoned_runs,
        }

        # Concurrent health checks SHARE the probe that is in flight (a second one is never
        # queued behind it). Only a probe that has been running for longer than the timeout is
        # "stuck"; a healthy one that is simply still on its way answers every waiting caller.
        now = time.monotonic()
        probe = probe_state["pending"]
        if probe is None or probe.done():
            probe = probe_executor.submit(ajan.get_active_sessions)
            probe_state["pending"] = probe
            probe_state["started"] = now
        waited_already = now - probe_state["started"]

        if waited_already >= ready_timeout:
            # Still stuck in the memory backend since an earlier request: do not wait again.
            checks["memory_reachable"] = False
            checks["memory_error"] = "previous memory probe has not returned yet"
        else:
            try:
                sessions = await asyncio.wait_for(
                    asyncio.shield(asyncio.wrap_future(probe)),
                    timeout=ready_timeout - waited_already,
                )
                checks["memory_reachable"] = True
                checks["active_sessions"] = len(sessions) if sessions is not None else 0
            except asyncio.TimeoutError:
                logger.warning("Readiness memory probe timed out after %gs", ready_timeout)
                checks["memory_reachable"] = False
                checks["memory_error"] = f"memory probe timed out after {ready_timeout:g}s"
            except Exception as e:
                logger.warning("Readiness memory probe failed: %s", e)
                checks["memory_reachable"] = False

        ready = bool(checks.get("agent_loaded") and checks.get("memory_reachable", False))
        body = {
            "status": "ready" if ready else "not_ready",
            "engine": "rust_agent_engine",
            "agent": agent_name,
            "checks": checks,
        }
        if not ready:
            raise HTTPException(status_code=503, detail=body)
        return body

    return api_app


@app.command(name="serve")
def serve_api(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Name of the agent to expose"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_TOOLS_FILE_HELP),
    port: int = typer.Option(8000, "--port", "-p", min=1, max=65535, help="FastAPI server port"),
    host: str = typer.Option(
        "127.0.0.1",
        "--host",
        help="Server host address (use 0.0.0.0 to listen on every interface; set an API key then)",
    ),
    api_key: Optional[str] = typer.Option(
        None,
        "--api-key",
        help="Required API key for /api/chat. Falls back to RUST_AGENT_API_KEY env var.",
    ),
    request_timeout: float = typer.Option(
        120.0,
        "--timeout",
        min=0.1,
        help="Max seconds a client waits for a single agent.run call (the run itself is not cancelled)",
    ),
    run_scheduler: bool = typer.Option(False, "--run-scheduler", help=_RUN_SCHEDULER_HELP),
):
    """Exposes the agent as a REST API via FastAPI (non-blocking agent calls)."""
    resolved_api_key = (api_key or os.getenv("RUST_AGENT_API_KEY") or "").strip() or None

    console.print(f"[bold yellow]⏳ Preparing '{_esc(agent_name)}' for FastAPI...[/bold yellow]")
    ajan, motor, _default_session = _bootstrap(agent_name, config, tools_file)

    executor = ThreadPoolExecutor(max_workers=_api_worker_count(), thread_name_prefix="rust-agent-api")
    api_app = create_api_app(
        ajan,
        agent_name,
        api_key=resolved_api_key,
        request_timeout=request_timeout,
        executor=executor,
    )

    if resolved_api_key:
        console.print("[bold green]✓ API key auth enabled for /api/chat[/bold green]")
    elif _is_loopback_host(host):
        console.print(
            "[bold yellow]⚠️  API auth disabled (no --api-key / RUST_AGENT_API_KEY). "
            "Do not expose this publicly.[/bold yellow]"
        )
    else:
        console.print(
            f"[bold white on red] ⚠️  SECURITY WARNING [/bold white on red] [bold red]The API listens on "
            f"{_esc(host)} WITHOUT authentication (no --api-key / RUST_AGENT_API_KEY).[/bold red]\n"
            "[bold red]Anyone who can reach this port can talk to the agent, run its tools and "
            "schedule background tasks. Set an API key or use --host 127.0.0.1.[/bold red]",
            soft_wrap=True,
        )

    try:
        # The LLM can call schedule_task: without a running engine the tasks of the in-process
        # queue would never fire.
        scheduler_runs_here = _start_scheduler_if_ours(motor, run_scheduler)
        console.print(f"[dim]{_esc(_describe_scheduler(motor, scheduler_runs_here))}[/dim]", soft_wrap=True)

        console.print(f"[bold magenta]🌐 Starting FastAPI server at http://{_esc(host)}:{port}...[/bold magenta]")
        console.print(f"👉 [dim]Swagger UI: http://{_esc(host)}:{port}/docs[/dim]")
        uvicorn.run(api_app, host=host, port=port, log_level="warning")
    finally:
        _stop_scheduler(motor, _INTERACTIVE_SHUTDOWN_GRACE)
        executor.shutdown(wait=False)


# ---------------------------------------------------------
# RAG SUBCOMMANDS (rust-agent rag ...)
# ---------------------------------------------------------

_DOC_TYPE_RE = re.compile(r"[A-Za-z0-9_+-]+(\.[A-Za-z0-9_+-]+)*")


def _configured_rag_collections(data: dict) -> List[str]:
    tools = data.get("tools")
    names: List[str] = []
    for tool_data in tools if isinstance(tools, list) else []:
        if isinstance(tool_data, dict) and tool_data.get("type") == "rag":
            name = tool_data.get("collection")
            if isinstance(name, str) and name.strip() and name not in names:
                names.append(name)
    return names


def _open_rag_engine(config: str, collection: str) -> Tuple[Any, bool]:
    """(RagEngine, persistent) for a collection that MUST be a rag tool of the config.

    An unknown collection is an error: a default engine would send the documents to the
    default embedding endpoint and keep the vectors in a store that dies with this process.
    """
    data = _load_config(config)
    with _friendly_errors():
        _raise_on_config_errors(data)

    if collection not in _configured_rag_collections(data):
        available = ", ".join(_configured_rag_collections(data)) or "(none)"
        _fail(
            f"Collection '{collection}' is not defined in '{config}': add a tool with type \"rag\" and "
            f"collection \"{collection}\" first. Configured collections: {available}"
        )

    settings = get_rag_settings(data, collection)
    with _friendly_errors("Startup error (Rust Core): "):
        rag_engine = get_or_create_rag_engine(**settings)
    return rag_engine, bool(settings.get("redis_vectorstore_url"))


def _warn_not_persistent(collection: str, consequence: str) -> None:
    console.print(
        f"[bold white on red] ⚠️  NOT PERSISTENT [/bold white on red] [bold yellow]The rag tool of collection "
        f"'{_esc(collection)}' has no 'redis_vectorstore_url': its vectors live in the memory of ONE "
        f"process. {_esc(consequence)}[/bold yellow]",
        soft_wrap=True,
    )


class _EmptyDocument(Exception):
    pass


def _ingest_file(rag_engine: Any, collection: str, path: Path, source: str) -> int:
    if path.suffix.lower() == ".pdf":
        return rag_engine.load_from_pdf(str(path), collection, source_name=source)
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as e:
        raise ValueError(f"not valid UTF-8 text ({e.reason} at byte {e.start})") from None
    if not text.strip():
        raise _EmptyDocument()
    return rag_engine.load_document(collection=collection, text=text, source_name=source)


def _source_root(dir_path: Path, source_prefix: Optional[str]) -> str:
    """First part of the source ids of the files below `dir_path` (see `rag ingest --help`)."""
    if source_prefix is not None:
        return source_prefix.strip().replace("\\", "/").strip("/")
    resolved = dir_path.resolve()
    try:
        relative = resolved.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return resolved.as_posix().rstrip("/")  # outside the working directory: the full path
    # `--dir .`: there is no relative path to speak of, the directory's own name has to do.
    return resolved.name if relative in ("", ".") else relative


@rag_app.command(name="ingest")
def rag_ingest(
    collection: str = typer.Option(..., "--collection", "-c", help="Target collection (for example: omega_db)"),
    directory: Optional[str] = typer.Option(None, "--dir", "-d", help="Directory containing the documents to read"),
    doc_type: Optional[str] = typer.Option(
        None,
        "--type",
        "-t",
        help="File extension to ingest from --dir (md, txt, pdf, ...). '.pdf' files are parsed as PDF, "
        "everything else is read as UTF-8 text",
    ),
    urls: Optional[List[str]] = typer.Option(None, "--url", "-u", help="http(s) page to ingest (repeatable)"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file"),
    source_prefix: Optional[str] = typer.Option(
        None,
        "--source-prefix",
        help="Prefix of the files' source ids instead of the --dir path (use it to keep the ids "
        "stable when the same documents are ingested from another working directory)",
    ),
):
    """Ingests the documents from the specified directory (and/or web pages) into the RAG engine (Rust Core).

    Every file gets the source id '<--dir relative to the current directory>/<path inside
    --dir>' ('docs/hr/handbook.md' for --dir docs; the absolute path for a --dir outside the
    current directory), so two directories that merely share their name stay separate.
    Ingesting a source again REPLACES its previous chunks.
    """
    urls = [u.strip() for u in (urls or []) if u.strip()]
    if directory is None and not urls:
        _fail("Nothing to ingest: pass --dir with --type, and/or --url.")
    for url in urls:
        if not url.lower().startswith(("http://", "https://")):
            _fail(f"--url must start with http:// or https:// (got '{url}')")

    dosyalar: List[Path] = []
    dir_path: Optional[Path] = None
    if directory is not None:
        dir_path = Path(directory)
        if not dir_path.exists() or not dir_path.is_dir():
            _fail(f"No directory named '{directory}' was found!")
        extension = (doc_type or "").strip().lstrip(".")
        if not extension:
            _fail("--type is required with --dir (for example: md, txt, pdf).")
        if not _DOC_TYPE_RE.fullmatch(extension):
            _fail(f"--type must be a file extension such as md, txt or pdf (got '{doc_type}')")
        dosyalar = sorted(p for p in dir_path.glob(f"**/*.{extension}") if p.is_file())
        if not dosyalar and not urls:
            _fail(f"No files with the '.{extension}' extension were found in '{directory}'. Nothing was ingested.")
        if not dosyalar:
            _warn(f"No files with the '.{extension}' extension were found in '{directory}'.")

    rag_engine, persistent = _open_rag_engine(config, collection)
    if not persistent:
        _warn_not_persistent(
            collection,
            "Everything ingested now is embedded (API cost) and then LOST when this command exits; "
            "'rust-agent chat' will not see it. Add 'redis_vectorstore_url' (Redis Stack) to the tool.",
        )

    if dosyalar:
        console.print(f"[bold cyan]🔍 Found {len(dosyalar)} '.{_esc(extension)}' file(s). Starting the process...[/bold cyan]")

    # Unique per file. A source that is ingested again REPLACES its chunks, so neither the bare
    # file name (a/readme.md vs b/readme.md) nor the directory's own name (projA/docs vs
    # projB/docs) is enough: the second ingest would silently delete the first one's documents.
    jobs: List[Tuple[str, Optional[Path]]] = []
    if dir_path is not None:
        root_name = _source_root(dir_path, source_prefix)
        for document_path in dosyalar:
            relative = document_path.relative_to(dir_path).as_posix()
            jobs.append((f"{root_name}/{relative}" if root_name else relative, document_path))
    jobs.extend((url, None) for url in urls)

    ingested: List[Tuple[str, int]] = []
    skipped: List[str] = []
    failed: List[Tuple[str, str]] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        transient=True,
        console=console,
    ) as progress:
        task = progress.add_task(description="Vectorizing documents...", total=len(jobs))
        for source, document_path in jobs:
            try:
                if document_path is None:
                    chunks = rag_engine.load_from_web(source, collection)
                else:
                    chunks = _ingest_file(rag_engine, collection, document_path, source)
                ingested.append((source, int(chunks or 0)))
            except _EmptyDocument:
                skipped.append(source)
                progress.console.print(f"[yellow]⚠️ {_esc(source)} is empty; skipped.[/yellow]", soft_wrap=True)
            except Exception as e:
                failed.append((source, _describe_error(e)))
                progress.console.print(
                    f"[red]⚠️ {_esc(source)} could not be ingested: {_esc(_describe_error(e))}[/red]",
                    soft_wrap=True,
                )
            progress.advance(task)

    total_chunks = sum(chunks for _source, chunks in ingested)
    if ingested and persistent:
        console.print(
            f"[bold green]✅ Success![/bold green] A total of [bold]{len(ingested)}[/bold] document(s) "
            f"([bold]{total_chunks}[/bold] chunks) were added to the '{_esc(collection)}' collection."
        )
    elif ingested:
        console.print(
            f"[bold yellow]⚠️ {len(ingested)} document(s) ({total_chunks} chunks) were embedded for "
            f"'{_esc(collection)}' but NOT persisted (no redis_vectorstore_url).[/bold yellow]"
        )
    if skipped:
        console.print(f"[yellow]Skipped (empty): {len(skipped)}[/yellow]")
    if failed:
        console.print(f"[bold red]❌ Failed: {len(failed)} of {len(jobs)} document(s):[/bold red]")
        for source, reason in failed:
            console.print(f"  - {_esc(source)}: {_esc(reason)}", soft_wrap=True)
    if not ingested:
        console.print(f"[bold red]❌ Nothing was added to the '{_esc(collection)}' collection.[/bold red]")
    if failed or not ingested:
        raise typer.Exit(code=1)


@rag_app.command(name="status")
def rag_status(
    collection: str = typer.Option(..., "--collection", "-c", help="Collection whose status will be checked"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file")
):
    """Shows the current status and metrics of the vector collection in the system."""
    console.print(f"[bold yellow]📊 Checking collection status for '{_esc(collection)}'...[/bold yellow]")

    rag_engine, persistent = _open_rag_engine(config, collection)
    if not persistent:
        _warn_not_persistent(collection, "A separate command like this one always sees an empty collection.")

    with _friendly_errors("Could not retrieve RAG status. "):
        status = rag_engine.get_collection_status(collection)
    console.print("[bold green]✓ RAG engine is active.[/bold green]")
    console.print(f"👉 [bold cyan]{_esc(status)}[/bold cyan]", soft_wrap=True)


@rag_app.command(name="drop")
def rag_drop(
    collection: str = typer.Option(..., "--collection", "-c", help="Name of the collection to delete"),
    config: str = typer.Option("agent_config.yml", "--config", help="Configuration file")
):
    """Deletes the specified collection and resets the vector memory."""
    console.print(f"[bold red]🗑️ Deleting collection: {_esc(collection)}...[/bold red]")

    rag_engine, persistent = _open_rag_engine(config, collection)
    if not persistent:
        _warn_not_persistent(collection, "There is nothing a separate command like this one could delete.")

    with _friendly_errors("The collection could not be deleted. "):
        rag_engine.drop_collection(collection)
    console.print(f"[bold green]✓ Collection '{_esc(collection)}' was deleted.[/bold green]")


# ---------------------------------------------------------
# MEMORY SUBCOMMANDS (rust-agent memory ...)
# ---------------------------------------------------------

_IGNORED_TOOLS_FILE_HELP = "Ignored: memory commands do not need the tools file (kept for compatibility)"


def _load_agent_for_memory(agent_name: str, config: str) -> Any:
    """The agent with its memory backend only. Tools are left out on purpose: inspecting the
    chat history must not depend on custom_tools.py or on a reachable vector store."""
    data = _load_config(config)
    with _friendly_errors():
        slim = copy.deepcopy(data)
        agents = slim.get("agents")
        for agent_data in agents if isinstance(agents, list) else []:
            if isinstance(agent_data, dict):
                agent_data["tools"] = []
        ajan = create_agent_from_yaml(slim, agent_name)

    memory_type = None
    agents = data.get("agents")
    for agent_data in agents if isinstance(agents, list) else []:
        if isinstance(agent_data, dict) and agent_data.get("name") == agent_name:
            memory_id = agent_data.get("memory_id")
            resources = data.get("resources")
            memories = resources.get("memories") if isinstance(resources, dict) else None
            for memory_data in memories if isinstance(memories, list) else []:
                if isinstance(memory_data, dict) and memory_data.get("id") == memory_id:
                    memory_type = memory_data.get("type")
    if memory_type != "redis_memory":
        _warn(
            f"agent '{agent_name}' uses in-process memory: its sessions exist only inside a running "
            "chat / serve process, so this command cannot see them (use a 'redis_memory')."
        )
    return ajan


@memory_app.command(name="list")
def memory_list(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent whose memory will be inspected"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_IGNORED_TOOLS_FILE_HELP),
):
    """Shows the active sessions (session_id) for the specified agent."""
    ajan = _load_agent_for_memory(agent_name, config)
    with _friendly_errors("Memory information could not be read. Details: "):
        sessions = ajan.get_active_sessions()

    if not sessions:
        console.print(f"[bold yellow]ℹ️ No active memory session found for '{_esc(agent_name)}'.[/bold yellow]")
        return

    table = Table(title=Text(f"🧠 {agent_name} - Active Memory Sessions"))
    table.add_column("#", justify="center", style="cyan", no_wrap=True)
    table.add_column("Session ID", style="magenta")

    for index, session_id in enumerate(sorted(sessions), start=1):
        table.add_row(str(index), Text(str(session_id)))

    console.print(table)


def _require_session(ajan: Any, agent_name: str, session: str) -> None:
    sessions = ajan.get_active_sessions() or []
    if session in sessions:
        return
    shown = ", ".join(sorted(sessions)[:20]) or "(none)"
    more = f" (+{len(sessions) - 20} more)" if len(sessions) > 20 else ""
    _fail(
        f"Session '{session}' was not found in the memory of '{agent_name}'. "
        f"Active sessions: {shown}{more}"
    )


@memory_app.command(name="prune")
def memory_prune(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent whose memory will be pruned"),
    session: str = typer.Option(..., "--session", "-s", help="Session to prune (session_id)"),
    max_tokens: int = typer.Option(2048, "--max-tokens", "-m", min=1, help="Maximum token limit to leave"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_IGNORED_TOOLS_FILE_HELP),
):
    """Prunes old messages from a specific session without disturbing the system prompt/context."""
    console.print(f"[bold yellow]⏳ Analyzing session '{_esc(session)}'...[/bold yellow]")
    ajan = _load_agent_for_memory(agent_name, config)

    with _friendly_errors(
        "A problem occurred while pruning memory. Details: ", label="Critical error (Rust Core)"
    ):
        # An unknown session prunes to (0, 0) without an error: tell the user instead of "Success".
        _require_session(ajan, agent_name, session)
        old_token_count, new_token_count = ajan.prune_memory(session_id=session, max_tokens=max_tokens)

    removed_tokens = old_token_count - new_token_count
    if removed_tokens > 0:
        console.print("[bold green]✅ Success![/bold green] Memory was pruned successfully.")
    elif new_token_count <= max_tokens:
        console.print(
            f"[bold green]✓ Nothing to prune:[/bold green] the session already fits in {max_tokens} tokens."
        )
    else:
        console.print("[bold yellow]ℹ️ Nothing could be pruned.[/bold yellow]")
    console.print(f"📉 [bold cyan]Previous Tokens:[/bold cyan] {old_token_count}")
    console.print(f"📈 [bold cyan]New Tokens:[/bold cyan] {new_token_count}")
    console.print(f"🗑️ [bold magenta]Removed Tokens:[/bold magenta] {removed_tokens}")
    if new_token_count > max_tokens:
        console.print(
            "[dim]The system prompt and the most recent turn are always kept, even above the limit.[/dim]",
            soft_wrap=True,
        )


@memory_app.command(name="clear")
def memory_clear(
    agent_name: str = typer.Option(..., "--agent", "-a", help="Agent whose session will be deleted"),
    session: str = typer.Option(..., "--session", "-s", help="Session to delete (session_id)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Do not ask for confirmation"),
    config: str = typer.Option("agent_config.yml", "--config", "-c", help="Configuration file"),
    tools_file: Optional[str] = typer.Option(None, "--tools-file", "-t", help=_IGNORED_TOOLS_FILE_HELP),
):
    """Deletes the whole chat history of one session (the system prompt is written again on the next run)."""
    ajan = _load_agent_for_memory(agent_name, config)
    with _friendly_errors("Memory information could not be read. Details: "):
        _require_session(ajan, agent_name, session)

    if not yes and not typer.confirm(f"Delete the whole history of session '{session}'?"):
        console.print("[bold yellow]Cancelled. Nothing was deleted.[/bold yellow]")
        raise typer.Exit(code=1)

    with _friendly_errors("The session could not be cleared. Details: "):
        ajan.clear_memory(session)
    console.print(f"[bold green]✓ Session '{_esc(session)}' was cleared.[/bold green]")


# ---------------------------------------------------------
# TOOLS SUBCOMMANDS (rust-agent tools ...)
# ---------------------------------------------------------

@tools_app.command(name="list")
def tools_list(
    tools_file: str = typer.Option(DEFAULT_TOOLS_FILE, "--tools-file", "-t", help="Custom tools file")
):
    """Lists the custom functions and schemas registered in the system."""
    console.print(f"[bold yellow]🛠️ Loading tools from '{_esc(tools_file)}'...[/bold yellow]")

    with _friendly_errors("A problem occurred while listing the tools: "):
        load_custom_tools(tools_file)
        names = list_tools()

    if not names:
        console.print("[bold red]Warning:[/bold red] The file was loaded, but no functions marked with @tool were found.")
        return

    table = Table(title="Registered Tools")
    table.add_column("Tool Name", style="cyan", no_wrap=True)
    table.add_column("Description (Docstring)", style="green")

    for tool_name in names:
        function = _TOOL_REGISTRY[tool_name]
        description = getattr(function, "__doc__", None) or "No description provided."
        # Text: docstrings often contain "[...]" (types, examples) that is not Rich markup.
        table.add_row(Text(tool_name), Text(description.strip()))

    console.print(table)


def _exit_code_of(exit_request: SystemExit) -> int:
    code = exit_request.code
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)  # sys.exit("message") semantics
    return 1


def main():
    _make_stdio_safe()
    setup_logging()
    try:
        app()
    except SystemExit as exit_request:
        _leave_process(_exit_code_of(exit_request))
    _leave_process(0)


if __name__ == "__main__":
    main()
