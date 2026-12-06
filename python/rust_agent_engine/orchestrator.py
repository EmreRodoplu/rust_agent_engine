import asyncio
import inspect
import json
import logging
import re
import threading
from typing import Any, Callable, Dict, List, Optional, Set

from ._rust_agent_engine import TaskManager, Agent

__all__ = ["AgentOrchestrator"]

logger = logging.getLogger("rust_agent_engine.orchestrator")

_SCHEDULER_TOOL_NAME = "schedule_task"
# Some models prefix tool names with the namespace they saw in their training data.
_TOOL_NAME_PREFIXES = ("functions.", "tools.")


def _redact_url(url: str) -> str:
    """`redis://user:secret@host:6379/0` -> `redis://***@host:6379/0` (never log credentials)."""
    return re.sub(r"(?<=://)[^@/]*@", "***@", url)


def _strip_tool_prefix(tool_name: str) -> str:
    name = tool_name.strip()
    for prefix in _TOOL_NAME_PREFIXES:
        if name.startswith(prefix):
            return name[len(prefix):]
    return name


def _resolve_awaitable(value: Any) -> Any:
    """Background tools may be `async def`: run the coroutine to completion on this thread."""
    if not inspect.isawaitable(value):
        return value

    async def _await() -> Any:
        return await value

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(_await())

    # Called from inside a running event loop (not the scheduler's worker threads, but a
    # direct caller might): a second loop cannot run on this thread, so use a helper thread.
    outcome: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            outcome["value"] = asyncio.run(_await())
        except BaseException as exc:  # re-raised on the calling thread
            outcome["error"] = exc

    worker = threading.Thread(target=_runner, name="background-tool-async", daemon=True)
    worker.start()
    worker.join()
    if "error" in outcome:
        raise outcome["error"]
    return outcome.get("value")


class AgentOrchestrator:
    """Routes scheduled background tasks to the agent and to its background tools.

    Args:
        agent: the agent that runs `autonomous_goal` tasks and gets the `schedule_task` tool.
        redis_url: scheduler backend. ``None`` (default) / empty = in-process queue: nothing is
            persisted and tasks only run while THIS process runs `start_background_engine()`.
            A URL = Redis queue shared with a separate `rust-agent daemon`; an unreachable
            Redis raises ``ConnectionError`` here (there is no silent in-memory fallback).
        inject_scheduler: register the `schedule_task` tool on the agent.
        namespace: isolates the queue (``agent:{namespace}:task_queue`` ...). Use the agent's
            name so one agent's daemon never runs another agent's tasks. Defaults to
            ``agent.name`` when the agent object exposes it; otherwise ``None`` = the legacy
            global queue shared by everybody on that Redis. Tasks already waiting in the
            legacy global queue are NOT migrated when a namespace is introduced.
        max_concurrent_tasks: how many tasks the engine runs at the same time (default 16). A
            task whose tool / run never returns keeps its slot forever; when every slot is
            taken, no new task starts (the engine logs a warning once a minute).
        on_result: optional hook called after every task with one dict:
            ``{"task_id", "action_type", "payload", "session_id", "ok", "result", "error"}``
            (`result` = the agent's answer / the tool's return value, `error` = message or
            None). It runs on scheduler worker threads, possibly several at once, so it must be
            thread-safe. Exceptions raised by the hook are logged and do not change the task's
            outcome. Without a hook the result is only logged.

    Task outcome contract (what `get_failed_tasks()` reports): a task whose agent run / tool
    raises, whose tool is not registered, or whose action type is unknown is marked FAILED;
    everything else is COMPLETED. Failed tasks are not retried.
    """

    def __init__(
        self,
        agent: Agent,
        redis_url: Optional[str] = None,
        inject_scheduler: bool = True,
        *,
        namespace: Optional[str] = None,
        on_result: Optional[Callable[[Dict[str, Any]], Any]] = None,
        max_concurrent_tasks: Optional[int] = None,
    ) -> None:
        if on_result is not None and not callable(on_result):
            raise TypeError("on_result must be a callable taking one dict")
        if max_concurrent_tasks is not None and (
            isinstance(max_concurrent_tasks, bool) or not isinstance(max_concurrent_tasks, int) or max_concurrent_tasks < 1
        ):
            raise ValueError("max_concurrent_tasks must be an integer >= 1")

        self.agent = agent
        self.on_result = on_result

        redis_url = (redis_url or "").strip() or None
        if namespace is None:
            namespace = getattr(agent, "name", None)
        namespace = (str(namespace).strip() or None) if namespace is not None else None
        self.namespace: Optional[str] = namespace

        if redis_url and not namespace:
            logger.warning(
                "Scheduler uses Redis without a namespace: the task queue is shared by every "
                "agent on that Redis. Pass namespace=<agent name> to isolate it."
            )

        try:
            if max_concurrent_tasks is None:
                self.task_manager = TaskManager(redis_url, namespace=namespace)
            else:
                self.task_manager = TaskManager(
                    redis_url, namespace=namespace, max_concurrent_tasks=max_concurrent_tasks
                )
        except ConnectionError as e:
            raise ConnectionError(
                f"Scheduler Redis is unreachable at {_redact_url(redis_url or '')}: {e}. "
                "Start Redis, fix the scheduler redis_url, or remove it to use the in-process queue."
            ) from e

        self.uses_redis: bool = redis_url is not None
        self.tool_registry: Dict[str, Callable] = {}
        self._injected_tools: Set[str] = set()
        if inject_scheduler:
            self._inject_scheduler_tool()

    # ------------------------------------------------------------------ background tools

    def register_background_tool(self, name: str, func: Callable) -> None:
        """Registers tools that can be triggered by scheduled background jobs.

        Only register the tools the agent is allowed to use: whatever is registered here can
        be scheduled by the LLM through `schedule_task(action_type="execute_tool", ...)`.
        """
        if not isinstance(name, str) or not name.strip():
            raise ValueError("Background tool name must be a non-empty string")
        if not callable(func):
            raise TypeError(f"Background tool '{name}' must be callable, got {type(func).__name__}")
        self.tool_registry[name] = func

    def _check_tool_call(self, tool_name: str, tool_args: Dict[str, Any]) -> Optional[str]:
        """Returns an error message for the LLM, or None when the call can be scheduled."""
        if not tool_name:
            return "Error: 'tool_name' is required when action_type is 'execute_tool'. Nothing was scheduled."
        func = self.tool_registry.get(tool_name)
        if func is None:
            available = ", ".join(sorted(self.tool_registry)) or "(none)"
            return (
                f"Error: '{tool_name}' is not a background tool of this agent, so nothing was scheduled. "
                f"Available background tools: {available}. "
                "Use one of them, or use action_type='autonomous_goal' with a prompt instead."
            )
        try:
            inspect.signature(func).bind(**tool_args)
        except TypeError as e:
            return f"Error: invalid tool_args for '{tool_name}': {e}. Nothing was scheduled."
        except ValueError:
            pass  # no introspectable signature (some builtins): checked when the task runs
        return None

    def _warn_if_nobody_runs_the_queue(self) -> None:
        # 0.2.x defaulted to redis://localhost:6379, where a separate daemon process picked
        # the task up. The in-process queue is only ever read by THIS process.
        if self.uses_redis:
            return
        try:
            running = self.task_manager.is_running()
        except Exception:
            return
        if not running:
            logger.warning(
                "A task is being scheduled on the IN-PROCESS queue, but the background engine is "
                "not running in this process: the task will not run until start_background_engine() "
                "is called here, and it is lost when the process exits. No other process (e.g. "
                "'rust-agent daemon') can see this queue; pass redis_url=... to share one."
            )

    def _inject_scheduler_tool(self) -> None:
        """Inject schedule_task once; never register the same tool twice."""
        tool_name = _SCHEDULER_TOOL_NAME
        if tool_name in self._injected_tools:
            return

        def schedule_task(
            action_type: str,
            delay_in_seconds: Optional[int] = None,
            execute_at: Optional[str] = None,
            prompt: str = "",
            tool_name: str = "",
            tool_args: Optional[dict] = None,
        ) -> str:
            """
            Schedules tasks requested by the user to be executed in the future.
            MANDATORY RULE: If the user asks you to do something in the future, do not just reply
            "I will do it". YOU MUST CALL THIS TOOL.
            If the result starts with "Error" or "Failed", NOTHING was scheduled: tell the user.

            Args:
                action_type: 'autonomous_goal' or 'execute_tool'.
                delay_in_seconds: Preferred for relative times. Delay in seconds from now.
                execute_at: Optional exact UTC ISO 8601 datetime. Give either this or delay_in_seconds.
                prompt: If action_type is 'autonomous_goal', the task detail. It runs later in a
                    NEW conversation without this chat's history, so make it self-contained.
                tool_name: If action_type is 'execute_tool', the function name.
                tool_args: JSON arguments for the tool.
            """
            if tool_args is None:
                tool_args = {}

            try:
                self._warn_if_nobody_runs_the_queue()
                action = (action_type or "").strip()
                if action == "autonomous_goal":
                    if not (prompt or "").strip():
                        return "Error: 'prompt' is required when action_type is 'autonomous_goal'. Nothing was scheduled."
                    task_id = self.task_manager.add_autonomous_task(
                        prompt, execute_at, delay_in_seconds
                    )
                    logger.info("[Scheduled] autonomous task_id=%s", task_id)
                    return f"Autonomous task successfully scheduled in the background (task id: {task_id})."

                if action == "execute_tool":
                    if not isinstance(tool_args, dict):
                        return "Error: 'tool_args' must be a JSON object. Nothing was scheduled."
                    resolved_name = _strip_tool_prefix(tool_name or "")
                    problem = self._check_tool_call(resolved_name, tool_args)
                    if problem:
                        logger.warning("[Schedule Rejected] tool=%s reason=%s", resolved_name, problem)
                        return problem
                    args_str = json.dumps(tool_args)
                    task_id = self.task_manager.add_tool_task(
                        resolved_name, args_str, execute_at, delay_in_seconds
                    )
                    logger.info("[Scheduled] tool=%s task_id=%s", resolved_name, task_id)
                    return (
                        f"Tool execution ({resolved_name}) successfully scheduled in the background "
                        f"(task id: {task_id})."
                    )

                return "Error: Invalid action_type. Use 'autonomous_goal' or 'execute_tool'. Nothing was scheduled."
            except Exception as e:
                logger.exception("Failed to schedule task")
                return f"Failed to schedule task: {e}"

        try:
            self.agent.register_tool(schedule_task, name=tool_name)
            self._injected_tools.add(tool_name)
        except Exception as e:
            logger.error("Could not inject scheduler tool: %s", e)
            raise

    # ------------------------------------------------------------------ task execution

    def _deliver_result(
        self,
        task_id: str,
        action_type: str,
        payload: str,
        session_id: Optional[str],
        result: Any = None,
        error: Optional[BaseException] = None,
    ) -> None:
        if self.on_result is None:
            return
        report = {
            "task_id": task_id,
            "action_type": action_type,
            "payload": payload,
            "session_id": session_id,
            "ok": error is None,
            "result": result,
            "error": None if error is None else f"{type(error).__name__}: {error}",
        }
        try:
            _resolve_awaitable(self.on_result(report))
        except Exception:
            # Delivery problems must not turn a task that did run into a FAILED one.
            logger.exception("on_result hook failed task_id=%s", task_id)

    def _router_callback(
        self, task_id: str, action_type: str, payload: str, args_str: str
    ) -> Optional[bool]:
        """Runs one due task. Called by the Rust scheduler on worker threads, in parallel for
        different tasks. Contract: raising (or returning False) marks the task FAILED, any
        other return value marks it COMPLETED."""
        session_id: Optional[str] = None
        try:
            if action_type == "autonomous_goal":
                session_id = f"auto_{task_id}"
                logger.info("[Autonomous Wake] task_id=%s", task_id)
                response = self.agent.run(payload, session_id=session_id)
                logger.info(
                    "[Autonomous Report] task_id=%s response=%s", task_id, response
                )
                self._deliver_result(task_id, action_type, payload, session_id, result=response)
                return True

            if action_type == "execute_tool":
                tool_name = _strip_tool_prefix(payload)
                logger.info("[Tool Triggered] tool=%s task_id=%s", tool_name, task_id)

                func = self.tool_registry.get(tool_name)
                if func is None:
                    raise LookupError(
                        f"Background tool '{tool_name}' is not registered in this process "
                        f"(available: {', '.join(sorted(self.tool_registry)) or 'none'})"
                    )

                args = json.loads(args_str) if args_str else {}
                if not isinstance(args, dict):
                    raise TypeError(
                        f"Arguments of background tool '{tool_name}' must be a JSON object, "
                        f"got {type(args).__name__}"
                    )

                result = _resolve_awaitable(func(**args))
                logger.info("[Tool Done] tool=%s task_id=%s", tool_name, task_id)
                self._deliver_result(task_id, action_type, payload, session_id, result=result)
                return True

            raise ValueError(f"Unknown action_type '{action_type}'")
        except Exception as e:
            # Log here (the engine only stores the message), then let the scheduler mark the
            # task FAILED so it shows up in get_failed_tasks().
            logger.exception(
                "[Task Failed] task_id=%s action_type=%s payload=%s error=%s",
                task_id,
                action_type,
                payload if action_type == "execute_tool" else "<prompt>",
                e,
            )
            self._deliver_result(task_id, action_type, payload, session_id, error=e)
            raise

    # ------------------------------------------------------------------ lifecycle

    def start_background_engine(self) -> None:
        """Starts the Rust scheduler daemon in this process (idempotent).

        Task failures are logged and recorded as FAILED; they never crash the daemon.
        Call `stop_background_engine()` before the process exits.
        """
        if self.task_manager.is_running():
            logger.warning("AgentOrchestrator: background engine is already running")
            return
        self.task_manager.start_daemon(self._router_callback)
        logger.info(
            "AgentOrchestrator: background Rust engine activated (backend=%s, namespace=%s)",
            "redis" if self.uses_redis else "in-memory",
            self.namespace or "<global>",
        )

    def stop_background_engine(self, grace_seconds: float = 30.0) -> int:
        """Stops the daemon and waits up to `grace_seconds` for running tasks.

        Returns the number of tasks still running when the grace period ended (0 = clean).
        Must not be called from inside a background tool / the on_result hook.
        """
        remaining = self.task_manager.shutdown(grace_seconds)
        if remaining:
            logger.warning("AgentOrchestrator: %d task(s) still running after %.1fs", remaining, grace_seconds)
        else:
            logger.info("AgentOrchestrator: background engine stopped")
        return remaining

    def is_running(self) -> bool:
        """True while the scheduler daemon of this orchestrator is running."""
        return self.task_manager.is_running()

    def get_failed_tasks(self, limit: int = 100) -> List[Dict[str, Any]]:
        """Most recent FAILED tasks of this queue (keys: task_id, action_type, payload,
        args_json, error, execute_at, created_at, owner, attempts)."""
        return self.task_manager.get_failed_tasks(limit)
