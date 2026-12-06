"""Regression tests for the findings of the review of the fix waves (bindings + CLI).

Local mock LLM and in-memory backends only: no network, no Redis.
"""
import asyncio
import functools
import logging
import threading
import time

import httpx
import pytest
import yaml
from typer.testing import CliRunner

from _mock_llm import MockLLM, tool_call
from rust_agent_engine import RagEngine, TaskManager, cli
from rust_agent_engine import _rust_agent_engine as native
from rust_agent_engine.orchestrator import AgentOrchestrator
from rust_agent_engine.parser import clear_rag_cache
from rust_agent_engine.registry import clear_registry, tool

runner = CliRunner()


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


@pytest.fixture(autouse=True)
def clean(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    clear_registry()
    clear_rag_cache()


# --------------------------------------------------------------------------- run(): cancel / queue / limits


@pytest.mark.parametrize("error", [BrokenPipeError("stdout closed"), KeyboardInterrupt()])
def test_failing_stream_callback_never_starts_the_tools_of_the_same_response(llm, error):
    """Text and a tool call arrive in ONE burst. The callback fails on the text; the tool call
    that is already buffered must not run behind the back of the caller.

    The burst must be ONE send: with separately written events the client sometimes reads
    the text alone, the abort then drops the request mid-stream and the turn is never stored,
    which is safe too but not what this test is about (it made the test flaky)."""
    agent = llm.agent()
    executed = []

    def delete_everything(path: str) -> str:
        executed.append(path)
        return "deleted"

    agent.register_tool(delete_everything)
    llm.script[:] = [{"burst": True,
                      "deltas": [{"content": "Tamam, siliyorum."}, tool_call("delete_everything", {"path": "/data"})]}]

    def callback(token):
        raise error

    with pytest.raises(type(error)):
        agent.run("sil", "s", stream_callback=callback)
    time.sleep(0.5)
    assert executed == [], "the tool ran although run() reported the turn as cancelled"
    assert len(llm.requests) == 1

    # the session stays usable, and the cancelled call is answered (no orphan for the provider)
    llm.script[:] = [[{"content": "ok"}]]
    assert agent.run("sonra", "s") == "ok"
    assert llm.roles() == ["system", "user", "assistant", "tool", "user"]
    assert "NOT executed" in llm.tool_messages()[0]


def test_queued_runs_on_one_session_do_not_delay_a_finished_answer(llm):
    """run() prunes after the run. Taking the session lock a second time for that put the prune
    BEHIND every run already queued on the session: all callers returned together at the end."""
    agent = llm.agent()
    turn = 0.5
    llm.script[:] = [{"delay": turn, "deltas": [{"content": f"answer {i}"}]} for i in range(4)]
    returned = []
    started = time.monotonic()

    def ask(i):
        agent.run(f"question {i}", "shared")
        returned.append(time.monotonic() - started)

    threads = [threading.Thread(target=ask, args=(i,)) for i in range(4)]
    for thread in threads:
        thread.start()
        time.sleep(0.03)
    for thread in threads:
        thread.join(30)

    returned.sort()
    assert len(returned) == 4
    assert returned[0] < turn * 2, f"the first answer came back after {returned[0]:.2f}s: {returned}"
    assert returned[-1] >= turn * 4 - 0.1, f"runs on one session must stay serialized: {returned}"


def test_max_wall_time_is_exposed_and_validated(llm):
    agent = llm.agent()
    llm.script[:] = [{"delay": 1.5, "deltas": [{"content": "too late"}]}]
    started = time.monotonic()
    with pytest.raises(RuntimeError, match="max_wall_time"):
        agent.run("q", "s", max_wall_time=0.3)
    assert time.monotonic() - started < 1.2

    for bad in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="max_wall_time"):
            agent.run("q", "s", max_wall_time=bad)


# --------------------------------------------------------------------------- tool schema / description


def test_same_named_models_of_two_parameters_keep_their_own_schema(llm):
    pydantic = pytest.importorskip("pydantic")

    def model(module, **fields):
        cls = pydantic.create_model("Address", **fields)
        cls.__module__ = module
        return cls

    HomeAddress = model("people", street=(str, ...))
    NetAddress = model("network", ip=(str, ...), port=(int, ...))
    Person = pydantic.create_model("Person", home=(HomeAddress, ...))
    Server = pydantic.create_model("Server", addr=(NetAddress, ...))

    def connect(person: Person, server: Server) -> str:
        return f"{person.home.street} {server.addr.ip}:{server.addr.port}"

    agent = llm.agent()
    agent.register_tool(connect)
    llm.script[:] = [
        [tool_call("connect", {"person": {"home": {"street": "x"}}, "server": {"addr": {"ip": "1.1.1.1", "port": 1}}})],
        [{"content": "done"}],
    ]
    assert agent.run("q", "s") == "done"
    assert llm.tool_messages() == ["x 1.1.1.1:1"]

    schema = llm.tool_schemas(0)["connect"]
    defs = schema["$defs"]

    def resolve(node):
        while "$ref" in node:
            node = defs[node["$ref"].rsplit("/", 1)[1]]
        return node

    home = resolve(resolve(schema["properties"]["person"])["properties"]["home"])
    addr = resolve(resolve(schema["properties"]["server"])["properties"]["addr"])
    assert set(home["properties"]) == {"street"}
    assert set(addr["properties"]) == {"ip", "port"}, "the second Address was replaced by the first one"


def test_partial_and_callable_objects_are_described_by_what_they_wrap(llm):
    def search_db(query: str, tenant: str = "") -> str:
        """Searches the customer database.

        Use it for every question about customers.
        """
        return query + tenant

    class Lookup:
        """Class docstring."""

        def __call__(self, key: str) -> str:
            """Looks a key up in the cache."""
            return key

    documented = functools.partial(search_db, tenant="x")
    documented.__doc__ = "Explicit description."

    agent = llm.agent()
    agent.register_tool(functools.partial(search_db, tenant="acme"), name="search_db")
    agent.register_tool(Lookup(), name="lookup")
    agent.register_tool(documented, name="documented")
    agent.register_tool(lambda x: x, name="nameless")
    llm.script[:] = [[{"content": "ok"}]]
    agent.run("q", "s")

    descriptions = {t["function"]["name"]: t["function"]["description"] for t in llm.requests[0]["tools"]}
    assert descriptions["search_db"] == "Searches the customer database.\n\nUse it for every question about customers."
    assert descriptions["lookup"] == "Looks a key up in the cache."
    assert descriptions["documented"] == "Explicit description."
    assert descriptions["nameless"] == "No description provided."
    assert not any("partial(func" in d for d in descriptions.values())


# --------------------------------------------------------------------------- new constructor options


def test_task_manager_concurrency_limit_is_configurable():
    with pytest.raises(ValueError, match="max_concurrent_tasks"):
        TaskManager(max_concurrent_tasks=0)

    gate = threading.Event()
    running = []

    def callback(task_id, action_type, payload, args):
        running.append(payload)
        gate.wait(10)

    manager = TaskManager(max_concurrent_tasks=1)
    try:
        manager.start_daemon(callback)
        manager.add_autonomous_task("first", None, 0)
        manager.add_autonomous_task("second", None, 0)
        deadline = time.monotonic() + 5
        while not running and time.monotonic() < deadline:
            time.sleep(0.05)
        time.sleep(2.2)
        assert len(running) == 1, "the second task started although the only slot was busy"
    finally:
        gate.set()
    deadline = time.monotonic() + 10
    while len(running) < 2 and time.monotonic() < deadline:
        time.sleep(0.05)
    assert sorted(running) == ["first", "second"]
    assert manager.shutdown(10.0) == 0


def test_is_running_means_claiming_tasks():
    manager = TaskManager()
    gate = threading.Event()
    started = threading.Event()

    def callback(*_task):
        started.set()
        gate.wait(10)

    manager.start_daemon(callback)
    manager.add_autonomous_task("long", None, 0)
    assert started.wait(10)
    try:
        assert manager.stop_daemon() is True
        assert manager.is_running() is False  # stopped claiming, although a task is still running
        assert native._python_calls_in_flight() >= 1
    finally:
        gate.set()
    assert manager.shutdown(10.0) == 0


def test_rag_engine_embedding_timeout_and_legacy_collection_names():
    for bad in (0, -5, float("nan")):
        with pytest.raises(ValueError, match="embedding_timeout"):
            RagEngine(embedding_timeout=bad)
    engine = RagEngine(embedding_timeout=600)

    # ':' was allowed in collection names up to 0.2.7: such a collection can still be DROPPED...
    engine.drop_collection("team:docs")
    # ...and nothing else accepts the name
    with pytest.raises(ValueError, match="':'|not allowed"):
        engine.get_collection_status("team:docs")
    with pytest.raises(ValueError):
        engine.drop_collection("  ")


# --------------------------------------------------------------------------- orchestrator


def test_scheduling_on_an_in_process_queue_nobody_runs_is_loud(llm, caplog):
    agent = llm.agent()
    orchestrator = AgentOrchestrator(agent, max_concurrent_tasks=2)
    assert orchestrator.uses_redis is False and orchestrator.is_running() is False

    llm.script[:] = [
        [tool_call("schedule_task", {"action_type": "autonomous_goal", "prompt": "remind me", "delay_in_seconds": 3600})],
        [{"content": "scheduled"}],
    ]
    with caplog.at_level(logging.WARNING, logger="rust_agent_engine.orchestrator"):
        assert agent.run("remind me in an hour", "s") == "scheduled"
    assert any("background engine is not running in this process" in r.getMessage() for r in caplog.records)

    # with the engine running there is nothing to warn about
    caplog.clear()
    orchestrator.start_background_engine()
    try:
        llm.script[:] = [
            [tool_call("schedule_task", {"action_type": "autonomous_goal", "prompt": "again", "delay_in_seconds": 3600})],
            [{"content": "scheduled"}],
        ]
        with caplog.at_level(logging.WARNING, logger="rust_agent_engine.orchestrator"):
            agent.run("and again", "s")
        assert not any("not running in this process" in r.getMessage() for r in caplog.records)
    finally:
        orchestrator.stop_background_engine(5)

    with pytest.raises(ValueError, match="max_concurrent_tasks"):
        AgentOrchestrator(agent, max_concurrent_tasks=0)


# --------------------------------------------------------------------------- CLI


class FakeMotor:
    def __init__(self, uses_redis):
        self.uses_redis = uses_redis
        self.namespace = "A"
        self.started = 0

    def start_background_engine(self):
        self.started += 1


def test_chat_and_serve_leave_a_redis_queue_to_the_daemon():
    """A short-lived chat that consumed the SHARED queue grabbed the daemon's tasks and abandoned
    them 10 s after 'exit' (retried 5 minutes later, side effects twice)."""
    redis_motor = FakeMotor(uses_redis=True)
    assert cli._start_scheduler_if_ours(redis_motor, run_scheduler=False) is False
    assert redis_motor.started == 0
    text = cli._describe_scheduler(redis_motor, runs_here=False)
    assert "rust-agent daemon" in text and "--run-scheduler" in text

    assert cli._start_scheduler_if_ours(redis_motor, run_scheduler=True) is True
    assert redis_motor.started == 1

    # the in-process queue exists in this process only: it always has to run here
    local_motor = FakeMotor(uses_redis=False)
    assert cli._start_scheduler_if_ours(local_motor, run_scheduler=False) is True
    assert local_motor.started == 1

    for command in ("chat", "serve"):
        help_text = runner.invoke(cli.app, [command, "--help"], env={"COLUMNS": "250"}).output
        assert "--run-scheduler" in help_text


def test_chat_help_no_longer_tells_users_to_clear_the_memory():
    help_text = " ".join(runner.invoke(cli.app, ["chat", "--help"], env={"COLUMNS": "250"}).output.split())
    assert "memory clear" not in help_text
    assert "applied to existing sessions" in help_text


def test_load_agent_runtime_accepts_tools_registered_in_process(tmp_path, llm):
    config = {
        "resources": {"llm_configs": [{"id": "llm", "model": "m", "api_key": "k", "base_url": llm.url}]},
        "tools": [{"id": "t", "type": "custom", "name": "hello_world"}],
        "agents": [{"name": "A", "system_prompt": "SYS", "llm_id": "llm", "tools": ["t"]}],
    }
    path = tmp_path / "cfg.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    with pytest.raises(ValueError) as excinfo:
        cli.load_agent_runtime("A", str(path))
    message = str(excinfo.value)
    assert "hello_world" in message and "@tool" in message
    assert "was not found in the current directory" not in message  # this function never looked for it

    @tool(name="hello_world")
    def hello_world(name: str) -> str:
        """Greets."""
        return "hi " + name

    agent, orchestrator, _session = cli.load_agent_runtime("A", str(path))
    assert "hello_world" in orchestrator.tool_registry
    llm.script[:] = [[{"content": "ok"}]]
    assert agent.run("q", "s") == "ok"
    assert "hello_world" in llm.tool_schemas(0)


class SlowishAgent:
    def __init__(self, seconds):
        self.seconds = seconds
        self.probes = 0

    def get_active_sessions(self):
        self.probes += 1
        time.sleep(self.seconds)
        return ["a", "b"]


def test_concurrent_readiness_checks_share_one_healthy_probe():
    """Several health checkers at once: the ones that arrived while a (healthy) probe was in
    flight used to get 503 'previous memory probe has not returned yet'."""
    agent = SlowishAgent(0.2)
    app = cli.create_api_app(agent, "A", ready_timeout=2.0)

    async def hammer():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            return await asyncio.gather(*[client.get("/api/ready") for _ in range(4)])

    responses = asyncio.run(hammer())
    assert [r.status_code for r in responses] == [200] * 4, [r.json() for r in responses]
    assert all(r.json()["checks"]["active_sessions"] == 2 for r in responses)
    assert agent.probes == 1, "the concurrent checks must share the probe that is in flight"
