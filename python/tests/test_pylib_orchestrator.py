"""orchestrator.py on the in-memory TaskManager: scheduling, validation, the task result
contract (raise / False => FAILED), async background tools, lifecycle, on_result hook.

No Redis: the only "Redis" URL used points at a closed local port (127.0.0.1:1).
"""
import asyncio
import inspect
import re
import threading
import time

import pytest

from _mock_llm import MockLLM, tool_call
from rust_agent_engine.orchestrator import AgentOrchestrator

UUID = r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"


def wait_until(predicate, timeout=10.0, step=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


class FakeAgent:
    """What the orchestrator needs from an agent: `register_tool` and `run`."""

    def __init__(self, name=None, answer="autonomous answer"):
        if name is not None:
            self.name = name
        self.tools = {}
        self.runs = []
        self.answer = answer

    def register_tool(self, func, name=None, **_options):
        self.tools[name or func.__name__] = func
        return func

    def run(self, user_input, session_id):
        self.runs.append((user_input, session_id))
        if isinstance(self.answer, BaseException):
            raise self.answer
        return self.answer


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


@pytest.fixture()
def make():
    """AgentOrchestrator factory that always shuts the daemon down again."""
    created = []

    def factory(agent=None, **kwargs):
        orchestrator = AgentOrchestrator(agent or FakeAgent(), **kwargs)
        created.append(orchestrator)
        return orchestrator

    yield factory
    for orchestrator in created:
        assert orchestrator.stop_background_engine(5.0) == 0


# --------------------------------------------------------------------------- backend / namespace


def test_default_backend_is_in_memory_not_a_hard_coded_redis(make):
    """pypkg-6 / build-docs-15: the default used to be redis://localhost:6379."""
    parameters = inspect.signature(AgentOrchestrator).parameters
    assert parameters["redis_url"].default is None
    assert parameters["namespace"].default is None and parameters["namespace"].kind is inspect.Parameter.KEYWORD_ONLY
    assert list(parameters)[:3] == ["agent", "redis_url", "inject_scheduler"]  # positional compatibility

    orchestrator = make()
    assert orchestrator.uses_redis is False and orchestrator.namespace is None
    assert make(redis_url="  ").uses_redis is False  # blank YAML value = not given


def test_unreachable_redis_is_a_clear_connection_error_without_credentials():
    with pytest.raises(ConnectionError) as excinfo:
        AgentOrchestrator(FakeAgent(), "redis://user:s3cret@127.0.0.1:1/0", namespace="A")
    message = str(excinfo.value)
    assert "Scheduler Redis is unreachable at redis://***@127.0.0.1:1/0" in message
    assert "s3cret" not in message


def test_namespace_is_passed_to_the_task_manager(make):
    def boom():
        raise RuntimeError("x")

    explicit = make(namespace=" Devops_Assistant ")
    assert explicit.namespace == "Devops_Assistant"
    explicit.register_background_tool("boom", boom)
    explicit.task_manager.add_tool_task("boom", "{}", None, 0)
    explicit.start_background_engine()
    assert wait_until(lambda: explicit.get_failed_tasks())
    assert explicit.get_failed_tasks()[0]["owner"] == "Devops_Assistant"

    # default: the agent's name when the agent object exposes one
    assert make(FakeAgent(name="System_Assistant")).namespace == "System_Assistant"
    assert make(FakeAgent(name="System_Assistant"), namespace="other").namespace == "other"


def test_queues_of_two_orchestrators_are_separate(make):
    ran = []
    a = make(namespace="A")
    b = make(namespace="B")
    a.register_background_tool("who", lambda: ran.append("A"))
    b.register_background_tool("who", lambda: ran.append("B"))
    a.task_manager.add_tool_task("who", "{}", None, 0)
    b.start_background_engine()  # B's daemon must not run A's task
    time.sleep(1.0)
    assert ran == []
    a.start_background_engine()
    assert wait_until(lambda: ran == ["A"]), ran


# --------------------------------------------------------------------------- schedule_task tool


def test_scheduler_tool_is_registered_under_its_name_once():
    agent = FakeAgent()
    orchestrator = AgentOrchestrator(agent)
    orchestrator._inject_scheduler_tool()
    assert list(agent.tools) == ["schedule_task"]
    assert AgentOrchestrator(FakeAgent(), inject_scheduler=False).agent.tools == {}


def test_unknown_tool_is_rejected_before_scheduling(make):
    """pypkg-7 / integration-8: used to answer 'successfully scheduled'."""
    agent = FakeAgent()
    orchestrator = make(agent)
    schedule_task = agent.tools["schedule_task"]

    answer = schedule_task("execute_tool", delay_in_seconds=0, tool_name="does_not_exist")
    assert answer.startswith("Error:") and "nothing was scheduled" in answer
    assert "Available background tools: (none)" in answer and "successfully" not in answer

    orchestrator.register_background_tool("notify", lambda text: None)
    orchestrator.register_background_tool("archive", lambda: None)
    answer = schedule_task("execute_tool", delay_in_seconds=0, tool_name="dosya_olustur")
    assert "'dosya_olustur' is not a background tool of this agent" in answer
    assert "Available background tools: archive, notify" in answer

    assert schedule_task("execute_tool", delay_in_seconds=0, tool_name="").startswith("Error: 'tool_name' is required")
    assert schedule_task("autonomous_goal", delay_in_seconds=0, prompt="  ").startswith("Error: 'prompt' is required")
    assert schedule_task("cron", delay_in_seconds=0).startswith("Error: Invalid action_type")

    # arguments that do not fit the tool's signature are refused as well
    answer = schedule_task("execute_tool", delay_in_seconds=0, tool_name="notify", tool_args={"txt": "typo"})
    assert answer.startswith("Error: invalid tool_args for 'notify'") and "Nothing was scheduled" in answer
    answer = schedule_task("execute_tool", delay_in_seconds=0, tool_name="notify", tool_args=["x"])
    assert answer.startswith("Error: 'tool_args' must be a JSON object")

    # what the engine refuses is reported, not swallowed
    answer = schedule_task("autonomous_goal", prompt="x")
    assert answer.startswith("Failed to schedule task:")
    answer = schedule_task("autonomous_goal", prompt="x", delay_in_seconds=-5)
    assert answer.startswith("Failed to schedule task:")

    # nothing of the above reached the queue
    ran = []
    orchestrator.register_background_tool("notify", lambda text: ran.append(text))
    orchestrator.start_background_engine()
    time.sleep(0.8)
    assert ran == [] and agent.runs == [] and orchestrator.get_failed_tasks() == []


def test_success_message_contains_the_real_task_id(make):
    agent = FakeAgent()
    orchestrator = make(agent)

    def failing(text):
        raise RuntimeError(f"cannot deliver {text}")

    orchestrator.register_background_tool("failing", failing)
    answer = agent.tools["schedule_task"](
        "execute_tool", delay_in_seconds=0, tool_name="functions.failing", tool_args={"text": "hi"}
    )
    match = re.fullmatch(rf"Tool execution \(failing\) successfully scheduled in the background \(task id: ({UUID})\)\.", answer)
    assert match, answer

    answer = agent.tools["schedule_task"]("autonomous_goal", delay_in_seconds=3600, prompt="later")
    assert re.fullmatch(rf"Autonomous task successfully scheduled in the background \(task id: {UUID}\)\.", answer), answer

    orchestrator.start_background_engine()
    assert wait_until(lambda: orchestrator.get_failed_tasks())
    (failed,) = orchestrator.get_failed_tasks()
    assert failed["task_id"] == match.group(1)
    assert failed["payload"] == "failing" and failed["action_type"] == "execute_tool"
    assert "RuntimeError" in failed["error"] and "cannot deliver hi" in failed["error"]


def test_llm_to_background_tool_end_to_end(llm, make):
    agent = llm.agent()
    delivered = []
    orchestrator = make(agent, namespace="A")
    orchestrator.register_background_tool("notify", lambda text: delivered.append(text))

    llm.script[:] = [
        [tool_call("schedule_task", {"action_type": "execute_tool", "delay_in_seconds": 0, "tool_name": "ghost", "tool_args": {}})],
        [tool_call("schedule_task", {"action_type": "execute_tool", "delay_in_seconds": 0, "tool_name": "notify", "tool_args": {"text": "stand-up"}}, call_id="call_1")],
        [{"content": "scheduled"}],
    ]
    assert agent.run("remind me", "s") == "scheduled"
    assert "schedule_task" in llm.tool_schemas()
    rejected, accepted = llm.tool_messages()
    assert rejected.startswith("Error: 'ghost' is not a background tool") and "notify" in rejected
    assert "successfully scheduled" in accepted and re.search(UUID, accepted)

    orchestrator.start_background_engine()
    assert wait_until(lambda: delivered == ["stand-up"]), delivered
    assert orchestrator.get_failed_tasks() == []


# --------------------------------------------------------------------------- result contract


def test_failures_are_recorded_as_failed_not_completed(make):
    """integration-9 / memtools-21: every error used to be swallowed -> 'completed'."""
    orchestrator = make(namespace="A")
    done = []

    def fine():
        done.append("fine")
        return False  # a tool's own return value never fails the task

    def explode():
        raise KeyError("kaboom")

    orchestrator.register_background_tool("fine", fine)
    orchestrator.register_background_tool("explode", explode)
    orchestrator.task_manager.add_tool_task("fine", "{}", None, 0)
    orchestrator.task_manager.add_tool_task("explode", "{}", None, 0)
    # scheduled by another process (or before a restart) for a tool this daemon does not have
    orchestrator.task_manager.add_tool_task("not_here", '{"a": 1}', None, 0)
    orchestrator.task_manager.add_tool_task("fine", '{"unexpected": 1}', None, 0)

    orchestrator.start_background_engine()
    assert wait_until(lambda: len(orchestrator.get_failed_tasks()) == 3 and done == ["fine"]), orchestrator.get_failed_tasks()
    errors = {(t["payload"], t["args_json"]): t["error"] for t in orchestrator.get_failed_tasks()}
    assert "KeyError" in errors[("explode", "{}")] and "kaboom" in errors[("explode", "{}")]
    assert "LookupError" in errors[("not_here", '{"a":1}')] and "not registered" in errors[("not_here", '{"a":1}')]
    assert "TypeError" in errors[("fine", '{"unexpected":1}')]
    assert orchestrator.is_running(), "a failing task must not stop the daemon"


def test_router_callback_contract_directly():
    agent = FakeAgent()
    orchestrator = AgentOrchestrator(agent)
    orchestrator.register_background_tool("ok", lambda **kw: kw)

    assert orchestrator._router_callback("t1", "execute_tool", "tools.ok", '{"a": 1}') is True
    assert orchestrator._router_callback("t2", "execute_tool", "ok", "") is True
    assert orchestrator._router_callback("t3", "autonomous_goal", "do it", "") is True
    assert agent.runs == [("do it", "auto_t3")]

    with pytest.raises(LookupError, match="'missing' is not registered.*available: ok"):
        orchestrator._router_callback("t4", "execute_tool", "missing", "{}")
    with pytest.raises(ValueError, match="Unknown action_type 'cron'"):
        orchestrator._router_callback("t5", "cron", "x", "")
    with pytest.raises(TypeError, match="must be a JSON object"):
        orchestrator._router_callback("t6", "execute_tool", "ok", "[1, 2]")
    with pytest.raises(ValueError):
        orchestrator._router_callback("t7", "execute_tool", "ok", "{not json")

    agent.answer = RuntimeError("LLM is down")
    with pytest.raises(RuntimeError, match="LLM is down"):
        orchestrator._router_callback("t8", "autonomous_goal", "do it", "")


def test_failed_autonomous_run_is_a_failed_task(make):
    agent = FakeAgent(answer=RuntimeError("429 rate limited"))
    orchestrator = make(agent)
    orchestrator.task_manager.add_autonomous_task("summarise", None, 0)
    orchestrator.start_background_engine()
    assert wait_until(lambda: orchestrator.get_failed_tasks())
    (failed,) = orchestrator.get_failed_tasks()
    assert failed["action_type"] == "autonomous_goal" and "429 rate limited" in failed["error"]


def test_async_background_tools_are_awaited(make):
    """They used to be called without await: the coroutine was dropped and the task 'completed'."""
    results = []

    async def async_ok(text):
        await asyncio.sleep(0.05)
        results.append((text, threading.current_thread() is not threading.main_thread()))

    async def async_fail():
        await asyncio.sleep(0.01)
        raise ValueError("async boom")

    orchestrator = make()
    orchestrator.register_background_tool("async_ok", async_ok)
    orchestrator.register_background_tool("async_fail", async_fail)
    orchestrator.task_manager.add_tool_task("async_ok", '{"text": "hi"}', None, 0)
    orchestrator.task_manager.add_tool_task("async_fail", "{}", None, 0)
    orchestrator.start_background_engine()
    assert wait_until(lambda: results and orchestrator.get_failed_tasks())
    assert results == [("hi", True)]
    (failed,) = orchestrator.get_failed_tasks()
    assert failed["payload"] == "async_fail" and "async boom" in failed["error"]


def test_async_tool_called_from_inside_a_running_loop():
    orchestrator = AgentOrchestrator(FakeAgent())

    async def tool():
        await asyncio.sleep(0)
        return "value"

    seen = []
    orchestrator.on_result = seen.append
    orchestrator.register_background_tool("tool", tool)

    async def main():
        return orchestrator._router_callback("t", "execute_tool", "tool", "{}")

    assert asyncio.run(main()) is True
    assert seen[0]["result"] == "value"


# --------------------------------------------------------------------------- on_result hook


def test_on_result_receives_answers_and_failures(make):
    """critic-4: the autonomous answer used to be visible in the log only."""
    reports = []
    lock = threading.Lock()

    def on_result(report):
        with lock:
            reports.append(report)

    agent = FakeAgent(answer="Here is your reminder")
    orchestrator = make(agent, on_result=on_result, namespace="A")
    orchestrator.register_background_tool("add", lambda a, b: a + b)
    orchestrator.register_background_tool("explode", lambda: 1 / 0)
    ids = {
        "auto": orchestrator.task_manager.add_autonomous_task("remind me", None, 0),
        "add": orchestrator.task_manager.add_tool_task("add", '{"a": 2, "b": 3}', None, 0),
        "explode": orchestrator.task_manager.add_tool_task("explode", "{}", None, 0),
    }
    orchestrator.start_background_engine()
    assert wait_until(lambda: len(reports) == 3), reports
    by_id = {r["task_id"]: r for r in reports}

    assert by_id[ids["auto"]] == {
        "task_id": ids["auto"], "action_type": "autonomous_goal", "payload": "remind me",
        "session_id": f"auto_{ids['auto']}", "ok": True, "result": "Here is your reminder", "error": None,
    }
    assert by_id[ids["add"]]["result"] == 5 and by_id[ids["add"]]["ok"] is True and by_id[ids["add"]]["session_id"] is None
    assert by_id[ids["explode"]]["ok"] is False and by_id[ids["explode"]]["result"] is None
    assert by_id[ids["explode"]]["error"].startswith("ZeroDivisionError")
    assert [t["task_id"] for t in orchestrator.get_failed_tasks()] == [ids["explode"]]


def test_a_broken_hook_does_not_fail_the_task(make, caplog):
    def on_result(_report):
        raise RuntimeError("webhook is down")

    ran = []
    orchestrator = make(on_result=on_result)
    orchestrator.register_background_tool("ok", lambda: ran.append(1))
    orchestrator.task_manager.add_tool_task("ok", "{}", None, 0)
    with caplog.at_level("ERROR", logger="rust_agent_engine.orchestrator"):
        orchestrator.start_background_engine()
        assert wait_until(lambda: ran == [1] and "on_result hook failed" in caplog.text)
    time.sleep(0.3)
    assert orchestrator.get_failed_tasks() == []

    with pytest.raises(TypeError, match="on_result must be a callable"):
        AgentOrchestrator(FakeAgent(), on_result="print")


# --------------------------------------------------------------------------- lifecycle


def test_start_is_idempotent_and_stop_waits_for_running_tasks(capsys):
    orchestrator = AgentOrchestrator(FakeAgent())
    finished = []

    def slow():
        time.sleep(0.6)
        finished.append(1)

    orchestrator.register_background_tool("slow", slow)
    assert orchestrator.is_running() is False
    orchestrator.start_background_engine()
    orchestrator.start_background_engine()  # used to raise RuntimeError("already running")
    assert orchestrator.is_running() is True

    started = threading.Event()
    orchestrator.register_background_tool("signal", started.set)
    orchestrator.task_manager.add_tool_task("slow", "{}", None, 0)
    orchestrator.task_manager.add_tool_task("signal", "{}", None, 0)
    assert started.wait(10)

    assert orchestrator.stop_background_engine(10.0) == 0
    assert finished == [1], "stop must wait for the running task"
    assert orchestrator.is_running() is False
    assert orchestrator.stop_background_engine(1.0) == 0  # stopping twice is harmless

    orchestrator.start_background_engine()  # and it can be started again
    assert orchestrator.is_running() is True
    assert orchestrator.stop_background_engine(5.0) == 0
    assert "AgentOrchestrator" not in capsys.readouterr().out, "status messages belong to the logger, not stdout"


def test_register_background_tool_validates_its_input():
    orchestrator = AgentOrchestrator(FakeAgent())
    with pytest.raises(TypeError, match="must be callable"):
        orchestrator.register_background_tool("x", "not callable")
    with pytest.raises(ValueError, match="non-empty string"):
        orchestrator.register_background_tool("", print)
