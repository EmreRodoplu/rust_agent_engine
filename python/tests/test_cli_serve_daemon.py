"""`rust-agent serve` (FastAPI app + command) and `rust-agent daemon`.

serve
* no blocking agent call runs on the event loop (/api/ready used to call Redis from it),
* a timed-out run answers 504 and says honestly that the run continues; a request that was
  still queued is dropped (503) and never runs,
* the default host is loopback; a non-loopback host without an API key prints a loud warning,
* the in-process scheduler runs while the server runs and is stopped afterwards.

daemon
* a stop signal really shuts the scheduler down (grace period), abandoned tasks -> exit code 1,
  failed tasks are summarised.

Fake agents / the in-memory scheduler / the local mock LLM only; uvicorn is never started.
"""
import asyncio
import os
import signal
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
import yaml
from typer.testing import CliRunner

from _mock_llm import MockLLM
from rust_agent_engine import cli
from rust_agent_engine.registry import clear_registry

pytest.importorskip("httpx")  # fastapi.testclient needs it
from fastapi.testclient import TestClient  # noqa: E402

runner = CliRunner()
WIDE = {"COLUMNS": "250"}


def wait_until(predicate, timeout=10.0, step=0.02):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


class FakeAgent:
    def __init__(self, run_seconds=0.0, probe_gate=None):
        self.run_seconds = run_seconds
        self.probe_gate = probe_gate
        self.runs = []
        self.finished = []
        self.probe_threads = []
        self.on_event_loop = []

    def _note_thread(self):
        try:
            asyncio.get_running_loop()
            self.on_event_loop.append(True)
        except RuntimeError:
            self.on_event_loop.append(False)

    def run(self, user_input, session_id):
        self._note_thread()
        self.runs.append((user_input, session_id))
        time.sleep(self.run_seconds)
        self.finished.append(session_id)
        return f"answer for {session_id}"

    def get_active_sessions(self):
        self._note_thread()
        self.probe_threads.append(threading.current_thread().name)
        if self.probe_gate is not None:
            self.probe_gate.wait(10)
        return ["s1", "s2"]


# --------------------------------------------------------------------------- FastAPI app


def test_chat_and_ready_never_block_the_event_loop():
    agent = FakeAgent()
    with TestClient(cli.create_api_app(agent, "A")) as client:
        answer = client.post("/api/chat", json={"query": "hi", "session_id": "s1"})
        ready = client.get("/api/ready")
        health = client.get("/api/health")

    assert answer.status_code == 200 and answer.json() == {"response": "answer for s1", "agent_name": "A"}
    assert agent.runs[0][0].endswith("hi") and "SYSTEM_NOTE" in agent.runs[0][0]
    assert ready.status_code == 200
    assert ready.json()["checks"] == {
        "agent_loaded": True, "auth_configured": False, "abandoned_runs": 0,
        "memory_reachable": True, "active_sessions": 2,
    }
    assert health.json()["status"] == "ok"
    assert agent.on_event_loop == [False, False]
    assert agent.probe_threads[0].startswith("rust-agent-ready")


def test_hanging_memory_probe_is_not_ready_and_does_not_pile_up():
    gate = threading.Event()
    agent = FakeAgent(probe_gate=gate)
    try:
        with TestClient(cli.create_api_app(agent, "A", ready_timeout=0.1)) as client:
            started = time.monotonic()
            first = client.get("/api/ready")
            assert time.monotonic() - started < 5
            second = client.get("/api/ready")
            assert client.get("/api/health").status_code == 200  # the server still answers

            assert first.status_code == 503 and second.status_code == 503
            assert first.json()["detail"]["checks"]["memory_reachable"] is False
            assert "timed out" in first.json()["detail"]["checks"]["memory_error"]
            assert "previous memory probe" in second.json()["detail"]["checks"]["memory_error"]
            assert len(agent.probe_threads) == 1  # the second probe was not queued behind the first

            gate.set()
            assert wait_until(lambda: client.get("/api/ready").status_code == 200)
    finally:
        gate.set()


def test_memory_probe_error_is_not_ready():
    class Broken(FakeAgent):
        def get_active_sessions(self):
            raise RuntimeError("Could not read memory sessions: connection refused")

    with TestClient(cli.create_api_app(Broken(), "A")) as client:
        response = client.get("/api/ready")
    assert response.status_code == 503
    assert response.json()["detail"]["status"] == "not_ready"


def test_timeout_is_504_and_honest_and_a_queued_request_never_runs():
    agent = FakeAgent(run_seconds=0.8)
    executor = ThreadPoolExecutor(max_workers=1)
    app = cli.create_api_app(agent, "A", request_timeout=0.2, executor=executor)
    try:
        with TestClient(app) as client:
            slow = client.post("/api/chat", json={"query": "q1", "session_id": "slow"})
            queued = client.post("/api/chat", json={"query": "q2", "session_id": "queued"})
            abandoned_now = client.get("/api/ready").json()["checks"]["abandoned_runs"]

            assert slow.status_code == 504
            detail = slow.json()["detail"]
            assert "NOT cancelled" in detail and "keeps running in the background" in detail and "'slow'" in detail

            assert queued.status_code == 503
            assert "Nothing was run" in queued.json()["detail"]
            assert abandoned_now == 1

            # The abandoned run finishes on its own; the dropped one never starts.
            assert wait_until(lambda: agent.finished == ["slow"])
            assert wait_until(lambda: client.get("/api/ready").json()["checks"]["abandoned_runs"] == 0)
            time.sleep(0.3)
            assert [session for _query, session in agent.runs] == ["slow"]
    finally:
        executor.shutdown(wait=True)


def test_failing_run_is_a_500_without_details():
    class Failing(FakeAgent):
        def run(self, user_input, session_id):
            raise RuntimeError("provider said: secret-internal-detail")

    with TestClient(cli.create_api_app(Failing(), "A")) as client:
        response = client.post("/api/chat", json={"query": "hi", "session_id": "s"})
    assert response.status_code == 500
    assert "secret-internal-detail" not in response.text


def test_api_key_is_required_when_configured():
    with TestClient(cli.create_api_app(FakeAgent(), "A", api_key="s3cret")) as client:
        body = {"query": "hi", "session_id": "s"}
        assert client.post("/api/chat", json=body).status_code == 401
        assert client.post("/api/chat", json=body, headers={"Authorization": "Bearer nope"}).status_code == 403
        assert client.post("/api/chat", json=body, headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert client.get("/api/health").json()["auth_enabled"] is True


@pytest.mark.parametrize(
    "host, loopback",
    [("127.0.0.1", True), ("localhost", True), ("::1", True), ("[::1]", True), ("127.0.0.53", True),
     ("0.0.0.0", False), ("::", False), ("192.168.1.10", False), ("example.com", False)],
)
def test_loopback_detection(host, loopback):
    assert cli._is_loopback_host(host) is loopback


# --------------------------------------------------------------------------- commands


@pytest.fixture()
def project(tmp_path, monkeypatch):
    """An empty working directory with a config that uses in-memory backends + the mock LLM."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RUST_AGENT_API_KEY", raising=False)
    llm = MockLLM()
    config = {
        "resources": {
            "llm_configs": [{"id": "llm", "model": "mock-model", "api_key": "k", "base_url": llm.url}],
            "memories": [{"id": "mem", "type": "in_memory"}],
        },
        "tools": [{"id": "t_slow", "type": "custom", "name": "slow"}, {"id": "t_boom", "type": "custom", "name": "boom"}],
        "agents": [{"name": "A", "system_prompt": "SYS", "llm_id": "llm", "memory_id": "mem", "tools": ["t_slow", "t_boom"]}],
    }
    (tmp_path / "cfg.yml").write_text(yaml.safe_dump(config), encoding="utf-8")
    (tmp_path / "custom_tools.py").write_text(
        "import time\nfrom pathlib import Path\nfrom rust_agent_engine.registry import tool\n\n"
        "HERE = Path(__file__).parent\n\n"
        "@tool(name='slow')\ndef slow() -> str:\n    '''Blocks until the file 'release' appears.'''\n"
        "    (HERE / 'started').write_text('x')\n    deadline = time.monotonic() + 20\n"
        "    while not (HERE / 'release').exists() and time.monotonic() < deadline:\n        time.sleep(0.02)\n"
        "    return 'done'\n\n"
        "@tool(name='boom')\ndef boom() -> str:\n    '''Always fails.'''\n"
        "    raise RuntimeError('tool exploded [/red]')\n",
        encoding="utf-8",
    )
    yield tmp_path
    llm.close()
    clear_registry()


@pytest.fixture()
def spy_runtime(monkeypatch):
    """Captures the orchestrator the command builds."""
    captured = {}
    real = cli.load_agent_runtime

    def spy(*args, **kwargs):
        runtime = real(*args, **kwargs)
        captured["motor"] = runtime[1]
        if "after_load" in captured:
            captured["after_load"](runtime[1])
        return runtime

    monkeypatch.setattr(cli, "load_agent_runtime", spy)
    return captured


@pytest.fixture()
def fake_uvicorn(monkeypatch, spy_runtime):
    calls = {}

    def run(app, host, port, log_level):
        calls.update(host=host, port=port, scheduler_running=spy_runtime["motor"].is_running())

    monkeypatch.setattr(cli.uvicorn, "run", run)
    return calls


def test_serve_defaults_to_loopback_and_runs_the_scheduler(project, fake_uvicorn, spy_runtime):
    result = runner.invoke(cli.app, ["serve", "-a", "A", "-c", "cfg.yml"], env=WIDE)

    assert result.exit_code == 0, result.output
    assert fake_uvicorn == {"host": "127.0.0.1", "port": 8000, "scheduler_running": True}
    assert spy_runtime["motor"].is_running() is False  # stopped when the server returned
    assert "SECURITY WARNING" not in result.output and "API auth disabled" in result.output


def test_serve_on_all_interfaces_without_a_key_warns_loudly(project, fake_uvicorn):
    result = runner.invoke(cli.app, ["serve", "-a", "A", "-c", "cfg.yml", "--host", "0.0.0.0", "-p", "8123"], env=WIDE)
    assert result.exit_code == 0, result.output
    assert fake_uvicorn["host"] == "0.0.0.0" and fake_uvicorn["port"] == 8123  # still allowed
    assert "SECURITY WARNING" in result.output and "WITHOUT authentication" in result.output

    with_key = runner.invoke(
        cli.app, ["serve", "-a", "A", "-c", "cfg.yml", "--host", "0.0.0.0"], env={**WIDE, "RUST_AGENT_API_KEY": "k"}
    )
    assert with_key.exit_code == 0, with_key.output
    assert "SECURITY WARNING" not in with_key.output and "API key auth enabled" in with_key.output


def test_serve_start_failure_is_one_line(project, fake_uvicorn):
    result = runner.invoke(cli.app, ["serve", "-a", "Nobody", "-c", "cfg.yml"], env=WIDE)
    assert result.exit_code == 1 and isinstance(result.exception, SystemExit)
    assert "Nobody" in result.output and fake_uvicorn == {}


@pytest.fixture()
def restore_signals():
    saved = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
    yield
    for sig, handler in saved.items():
        signal.signal(sig, handler)


def _terminate_when(condition):
    """Sends SIGTERM to this process (the daemon command's own handler) once `condition()` holds."""

    def watch():
        wait_until(condition, timeout=15)
        os.kill(os.getpid(), signal.SIGTERM)

    thread = threading.Thread(target=watch, daemon=True)
    thread.start()
    return thread


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="POSIX signals")
def test_daemon_stops_cleanly_and_reports_failed_tasks(project, spy_runtime, restore_signals):
    handler_before = signal.getsignal(signal.SIGTERM)
    spy_runtime["after_load"] = lambda motor: motor.task_manager.add_tool_task("boom", "{}", None, 0)
    watcher = _terminate_when(lambda: "motor" in spy_runtime and spy_runtime["motor"].get_failed_tasks())

    result = runner.invoke(cli.app, ["daemon", "-a", "A", "-c", "cfg.yml", "--grace", "5"], env=WIDE)
    watcher.join(5)

    assert result.exit_code == 0, result.output
    assert "Shutdown signal received" in result.output and "Daemon stopped gracefully" in result.output
    assert "1 task(s) failed while the daemon was running" in result.output
    assert "tool exploded [/red]" in result.output  # brackets survive
    assert "in-process queue" in result.output  # no scheduler redis_url: said out loud
    assert spy_runtime["motor"].is_running() is False
    assert signal.getsignal(signal.SIGTERM) == handler_before  # the command's handlers are gone again


@pytest.mark.skipif(not hasattr(signal, "SIGTERM") or os.name == "nt", reason="POSIX signals")
def test_daemon_exits_non_zero_when_a_running_task_is_abandoned(project, spy_runtime, restore_signals):
    spy_runtime["after_load"] = lambda motor: motor.task_manager.add_tool_task("slow", "{}", None, 0)
    watcher = _terminate_when(lambda: (project / "started").exists())
    try:
        result = runner.invoke(cli.app, ["daemon", "-a", "A", "-c", "cfg.yml", "--grace", "0.3"], env=WIDE)
        watcher.join(5)
    finally:
        (project / "release").write_text("x", encoding="utf-8")  # lets the abandoned tool thread end

    assert result.exit_code == 1, result.output
    assert "1 task(s) were abandoned" in result.output
    assert "stopped gracefully" not in result.output
