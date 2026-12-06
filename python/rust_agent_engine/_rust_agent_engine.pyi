"""Type stub of the compiled extension module ``rust_agent_engine._rust_agent_engine``.

Every class, method, parameter name, parameter order and default below mirrors the
built module one to one; ``tests/test_stub_matches_module.py`` fails when the two
drift apart. None of the classes can be subclassed or pickled.

Native (Rust) log output is configured by environment variables that are read
ONCE, when this module is imported: ``RUST_AGENT_LOG`` > ``RUST_LOG`` (tracing
filter directives) > ``RUST_AGENT_LOG_LEVEL`` (DEBUG|INFO|WARNING|ERROR), default
``warn``; ``RUST_AGENT_LOG_JSON=1`` switches to JSON lines (stderr).

Python tools and scheduler callbacks run on engine threads. At interpreter exit an
``atexit`` hook (registered when this module is imported) waits up to
``RUST_AGENT_EXIT_GRACE`` seconds (default 10) for the ones that are still running
and refuses to start new ones; if some never return, the process leaves through
``os._exit(1)`` instead of crashing in the interpreter's finalization.
"""

from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar, final

__all__ = ["Agent", "LLMConfig", "AgentMemory", "RagEngine", "TaskManager"]

_ToolFunc = TypeVar("_ToolFunc", bound=Callable[..., Any])


@final
class AgentMemory:
    """Session memory backend of an ``Agent``.

    There is no constructor (``AgentMemory()`` raises ``TypeError``); use the
    ``in_memory()`` / ``redis()`` factories.
    """

    @staticmethod
    def in_memory() -> "AgentMemory":
        """In-process, non-persistent memory."""
        ...

    @staticmethod
    def redis(
        redis_url: str,
        ttl_seconds: Optional[int] = None,
    ) -> "AgentMemory":
        """Redis-backed memory.

        ``ttl_seconds`` of ``None`` or ``0`` means the sessions never expire. The
        connection is lazy: an unparsable URL raises ``ConnectionError`` here, an
        unreachable server raises ``RuntimeError`` on the first ``Agent.run()`` /
        ``Agent.get_active_sessions()``.
        """
        ...


@final
class RagEngine:
    """Embedding client + vector store used for retrieval (RAG)."""

    def __init__(
        self,
        model: Optional[str] = None,
        base_url: Optional[str] = None,
        api_key: Optional[str] = None,
        redis_vectorstore_url: Optional[str] = None,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        embedding_timeout: Optional[float] = None,
    ) -> None:
        """``model`` / ``base_url`` default to ``text-embedding-3-small`` and
        ``https://api.openai.com/v1/embeddings`` (empty strings count as not given).

        ``redis_vectorstore_url=None`` keeps the vectors in process memory (not
        persistent); a Redis URL needs Redis Stack (the RediSearch module).
        ``chunk_size`` / ``chunk_overlap`` are UTF-8 BYTES.

        ``embedding_timeout``: seconds allowed for ONE embedding request (default
        300). Up to 4 batches of 50 chunks are sent at once, so a local server that
        works through them one by one needs several times its per-batch time. A
        request that times out is not sent again.

        Raises ``ValueError`` for ``chunk_size == 0``, ``chunk_overlap >= chunk_size``,
        a non-positive ``embedding_timeout``, a ``base_url`` that is not http(s) and
        an empty / unparsable ``redis_vectorstore_url``.
        """
        ...

    def load_document(
        self,
        collection: str,
        text: str,
        source_name: str,
        source_type: Optional[str] = None,
    ) -> int:
        """Chunks, embeds and stores ``text``; returns the number of stored chunks.

        Loading the same ``source_name`` again REPLACES the chunks of that source.
        ``source_type`` defaults to ``"text"``. Raises ``ValueError`` for an invalid
        collection / source name or a text without content, ``RuntimeError`` when
        embedding or storing fails.
        """
        ...

    def load_from_web(self, url: str, collection: str) -> int:
        """Fetches an http(s) HTML page and ingests its text (source = the URL,
        source_type = ``"web"``); returns the number of stored chunks. Loading the
        same URL again replaces its chunks. Raises ``RuntimeError`` on failure.
        """
        ...

    def load_from_pdf(
        self,
        file_path: str,
        collection: str,
        source_name: Optional[str] = None,
    ) -> int:
        """Ingests the text of a PDF (source_type = ``"pdf"``); returns the number
        of stored chunks.

        The source defaults to the file NAME, so two PDFs with the same name replace
        each other within one collection; pass ``source_name`` (e.g. a relative
        path) to keep them apart. Raises ``FileNotFoundError`` for a missing file and
        ``RuntimeError`` for a PDF without extractable text.
        """
        ...

    def search(
        self,
        collection: str,
        query: str,
        limit: int = 3,
        filter: Optional[Dict[str, str]] = None,
    ) -> List[str]:
        """Returns the text of the ``limit`` most similar chunks.

        ``filter`` accepts only the keys ``"source"`` and ``"source_type"`` with
        non-empty string values; ``None`` / ``{}`` means no filter. Raises
        ``TypeError`` for a filter that is not a dict, ``ValueError`` for an invalid
        filter, empty query or invalid collection, ``RuntimeError`` when the search
        itself fails.
        """
        ...

    def get_collection_status(self, collection: str) -> str:
        """Human readable sentence (NOT a dict), e.g.
        ``"Collection 'docs' is active. It contains a total of 12 chunks."``.
        """
        ...

    def drop_collection(self, collection: str) -> None:
        """Deletes every chunk of ``collection``.

        The only method that still accepts a collection name containing ``:``, so
        that collections created by versions <= 0.2.7 can be removed.
        """
        ...


@final
class TaskManager:
    """Scheduler queue + polling daemon for background tasks."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        namespace: Optional[str] = None,
        max_concurrent_tasks: Optional[int] = None,
    ) -> None:
        """``redis_url=None`` uses an in-process, non-persistent queue.

        With a ``redis_url`` the server is contacted right away: an unreachable
        Redis raises ``ConnectionError`` (there is no silent in-memory fallback), an
        empty URL raises ``ValueError``.

        ``namespace`` selects the queue keys ``agent:{namespace}:...``; ``None`` /
        empty uses the legacy global keys (``agent:task_queue`` ...). Tasks are not
        migrated between the two.

        ``max_concurrent_tasks``: how many tasks the daemon runs at the same time
        (default 16, ``ValueError`` for 0). A callback that never returns keeps its
        slot; when every slot is taken no new task starts and the daemon logs a
        warning once a minute.
        """
        ...

    def start_daemon(
        self,
        callback: Callable[[str, str, str, str], Optional[bool]],
    ) -> None:
        """Starts the polling daemon.

        ``callback(task_id, action_type, payload, args_str)`` is called on worker
        threads, in parallel for different tasks (at most 16). ``action_type`` is
        ``"autonomous_goal"`` (payload = prompt, args_str = ``""``) or
        ``"execute_tool"`` (payload = tool name, args_str = JSON text).

        If the callback raises or returns exactly ``False`` the task is recorded as
        FAILED; any other return value means COMPLETED. Failed tasks are not
        retried. Raises ``TypeError`` for a non-callable and ``RuntimeError`` when
        the daemon is already running.
        """
        ...

    def stop_daemon(self) -> bool:
        """Asks the daemon to stop claiming tasks and returns immediately (running
        tasks are not interrupted). ``True`` if a running daemon was signalled.
        """
        ...

    def shutdown(self, grace_seconds: float = 30.0) -> int:
        """Stops the daemon and waits up to ``grace_seconds`` for the running tasks.

        Returns the number of tasks that were STILL running when the grace period
        ended (0 = clean). Must not be called from inside the scheduler callback.
        """
        ...

    def is_running(self) -> bool:
        """``True`` while the daemon claims tasks: from ``start_daemon()`` until
        ``stop_daemon()`` / ``shutdown()``. Tasks that are still running after that
        keep their heartbeat until they finish."""
        ...

    def get_failed_tasks(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Most recent failed tasks (oldest first) as dicts with the keys ``task_id``,
        ``action_type``, ``payload``, ``args_json``, ``error``, ``execute_at``,
        ``created_at``, ``owner`` and ``attempts``.
        """
        ...

    def add_autonomous_task(
        self,
        prompt: str,
        execute_at_iso: Optional[str] = None,
        delay_in_seconds: Optional[int] = None,
    ) -> str:
        """Queues a prompt for the agent and returns the task id.

        Exactly one of ``execute_at_iso`` (ISO 8601; without a timezone it is UTC)
        and ``delay_in_seconds`` must be given. Raises ``ValueError`` for invalid
        arguments and ``RuntimeError`` when the backend did not accept the task.
        """
        ...

    def add_tool_task(
        self,
        tool_name: str,
        args_json: str,
        execute_at_iso: Optional[str] = None,
        delay_in_seconds: Optional[int] = None,
    ) -> str:
        """Queues a call of a background tool (``args_json`` = JSON text of its
        keyword arguments) and returns the task id. Same timing rules and errors
        as ``add_autonomous_task``.
        """
        ...


@final
class LLMConfig:
    """Chat model settings of an ``Agent``."""

    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        provider: Optional[str] = None,
        base_url: Optional[str] = None,
    ) -> None:
        """``provider`` is one of ``openai`` (default), ``gemini``, ``ollama``,
        ``anthropic``; it is only needed when no ``base_url`` is given.

        Raises ``ValueError`` for an empty ``model`` or a ``base_url`` that does not
        start with ``http://`` / ``https://``, ``RuntimeError`` for an unknown
        provider without a ``base_url``.
        """
        ...


@final
class Agent:
    def __init__(
        self,
        name: str,
        system_prompt: str,
        config: LLMConfig,
        memory: Optional[AgentMemory] = None,
    ) -> None:
        """``memory=None`` uses a private in-process memory."""
        ...

    def run(
        self,
        user_input: str,
        session_id: str,
        stream_callback: Optional[Callable[[str], Any]] = None,
        max_tokens: Optional[int] = None,
        max_steps: Optional[int] = None,
        max_wall_time: Optional[float] = None,
    ) -> str:
        """Runs one user turn on ``session_id`` (REQUIRED) and returns the answer.

        ``max_tokens`` is NOT a limit on the LLM's output. It is the MEMORY budget
        of the session: after the run the stored history is pruned, in whole turns
        and oldest first, until it fits (default 4096; the system prompt and the
        most recent turn are always kept).

        ``max_steps`` bounds the reason/act iterations of the run (default 15).

        ``max_wall_time`` (seconds, default: no limit) bounds the whole run. It is
        checked between the steps and cuts a pending LLM request, but it never
        interrupts a tool that is already running.

        ``stream_callback(token)`` receives the answer as it is generated. If it
        raises, the run is cancelled and the same exception is re-raised by
        ``run()``; no tool of that run is STARTED any more, including the tool calls
        of the response that was being streamed. Ctrl+C on the main thread aborts
        the run with ``KeyboardInterrupt``. A Python tool that is already executing
        cannot be cancelled: it finishes in the background, and the interpreter's
        exit waits for it (``RUST_AGENT_EXIT_GRACE``, see the module docstring).
        LLM, memory and engine failures raise ``RuntimeError``.

        A run whose FIRST LLM call fails (rate limit, network error, timeout, a
        stream that broke off) leaves the session untouched: neither the question
        nor a partial answer is stored, so a retry must send the question again
        ("try again" alone would have no context).

        Runs on the same (memory, session_id) are serialized; a session that stays
        busy for 10 minutes raises ``RuntimeError`` instead of waiting forever. Do
        not call ``run`` / ``prune_memory`` / ``clear_memory`` for a session from a
        tool or stream callback of a run on that very session: it blocks until
        that timeout.
        """
        ...

    def prune_memory(self, session_id: str, max_tokens: int) -> Tuple[int, int]:
        """Prunes the stored history of ``session_id`` to at most ``max_tokens``
        tokens and returns ``(old_token_count, new_token_count)``; an unknown
        session returns ``(0, 0)``.
        """
        ...

    def clear_memory(self, session_id: str) -> None:
        """Deletes the whole stored history of ``session_id``."""
        ...

    def register_tool(
        self,
        func: _ToolFunc,
        name: Optional[str] = None,
        *,
        timeout: Optional[float] = None,
        concurrency_safe: Optional[bool] = None,
    ) -> _ToolFunc:
        """Registers a Python callable as a tool and returns it unchanged, so it
        also works as a bare decorator (``@agent.register_tool``). There is no
        ``@agent.register_tool(name=...)`` factory form.

        ``name`` is the tool name the LLM sees; it defaults to ``func.__tool_name__``,
        then to the name given to ``@tool(name=...)`` (``rust_agent_engine.registry``),
        then to ``func.__name__``, and must match ``^[a-zA-Z0-9_-]{1,64}$``.
        ``timeout`` is in seconds (default 30; a Python tool cannot be cancelled and
        keeps running in the background after it). ``concurrency_safe=False`` runs
        the tool one call at a time instead of in parallel.

        The description is the docstring, the parameter schema comes from the
        signature and its type hints, and the LLM's arguments are validated /
        coerced against them before the tool runs. ``async def`` tools are awaited.

        Raises ``ValueError`` (invalid name / timeout), ``TypeError`` (not callable)
        and ``RuntimeError`` when called while a run of this agent is in progress.
        """
        ...

    def add_rag_tool(
        self,
        rag_engine: RagEngine,
        collection: str,
        limit: int = 3,
    ) -> None:
        """Gives the agent a search tool over ``collection``.

        The tool is named ``search_<collection>`` when the collection consists of
        ``[A-Za-z0-9_-]`` (a ``-`` is kept as is) and is short enough, otherwise
        ``search_<sanitized>_<8 hex digits>``. Raises ``ValueError`` for an invalid
        collection name.
        """
        ...

    def set_tool_guard(
        self,
        guard: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> None:
        """Installs ``guard(request)`` as the tool-call guard (``None`` removes it).

        Called for every tool call the model requested, after the response was
        parsed and BEFORE the tool runs. ``request`` has ``session_id``, ``step``,
        ``call_id``, ``tool_name``, ``arguments`` (a dict when they are valid JSON)
        and ``metadata``: the non-standard top-level fields of the LLM response,
        e.g. signals added by a local inference server (``{}`` when there are none).

        Return ``None`` or ``True`` to run the call, ``False`` or a ``str`` (the
        reason) to block it, or a dict ``{"decision": "allow" | "block" | "confirm",
        "reason": str}``. A blocked call is not executed; the model gets a tool
        result that says so and can react. ``"confirm"`` hands the call to the
        confirmation callback (see :meth:`set_confirmation_callback`); without one
        it is blocked. Any other value, or an exception, blocks the call (fail
        closed). Three blocked/failed steps in a row end the run. The guard runs in
        a worker thread and may take its time. Raises ``TypeError`` for a
        non-callable.
        """
        ...

    def set_confirmation_callback(
        self,
        callback: Optional[Callable[[Dict[str, Any], str], Any]],
    ) -> None:
        """Installs ``callback(request, reason)`` as the confirmation callback
        (``None`` removes it).

        Called for the tool calls the guard answered with ``{"decision":
        "confirm"}``, with the guard's ``request`` dict and ``reason``; typically it
        asks a human. Return ``True`` to run the call. ``False`` or ``None``
        declines it; a ``str`` declines it with that message, which the model sees.
        Any other value, or an exception, declines (fail closed). A declined call is
        handled like a blocked one. Runs in a worker thread and may wait as long as
        needed. Raises ``TypeError`` for a non-callable.
        """
        ...

    def set_trace_callback(
        self,
        callback: Optional[Callable[[Dict[str, Any]], Any]],
    ) -> None:
        """Installs ``callback(event)`` as the trace sink (``None`` removes it).

        Every run reports its steps as dicts with ``event`` and ``session_id``:
        ``"llm_response"`` (``step``, ``request_messages``: exactly what was sent,
        ``tools``: names, ``response``: the parsed assistant message, ``metadata``),
        ``"guard_decision"`` (``step``, ``call_id``, ``tool_name``, ``decision``:
        ``"allow"``/``"block"``/``"confirm"``, ``reason``), ``"confirmation"``
        (``step``, ``call_id``, ``tool_name``, ``approved``, ``reason``) and
        ``"tool_result"`` (``call_id``, ``is_error``, ``output``). Called synchronously during the run: keep it
        fast. Exceptions are logged and ignored. Raises ``TypeError`` for a
        non-callable.
        """
        ...

    def get_active_sessions(self) -> List[str]:
        """Session ids known to the memory backend (``RuntimeError`` if it cannot
        be read).
        """
        ...
