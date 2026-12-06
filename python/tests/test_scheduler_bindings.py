"""Tests for the TaskManager binding (python/src/schedule.rs).

* add_*_task waits for the backend and raises instead of "succeeding" silently,
* the constructor really connects (ConnectionError, no silent in-memory fallback),
* the daemon handle is kept: stop_daemon() / shutdown(grace) / is_running(),
* the task outcome is honest: a callback that raises or returns False -> FAILED.

No Redis is needed. The Redis-backed tests only run when REDIS_TEST_URL points to a
THROW-AWAY server (they write to the `agent:pytest-*` keys), e.g.

    redis-server --port 6397 --save '' --appendonly no &
    REDIS_TEST_URL=redis://127.0.0.1:6397/ python -m pytest python/tests/test_scheduler_bindings.py
"""
import json
import os
import socket
import subprocess
import threading
import time
import uuid

import pytest

from rust_agent_engine._rust_agent_engine import TaskManager

REDIS_TEST_URL = os.environ.get("REDIS_TEST_URL")


def _wait_until(predicate, timeout=10.0, step=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


# --------------------------------------------------------------------------- construction


def test_unreachable_redis_raises_connection_error_with_namespace():
    with pytest.raises(ConnectionError):
        TaskManager(f"redis://127.0.0.1:{_free_port()}/", namespace="agent-a")


def test_empty_redis_url_is_rejected_instead_of_falling_back():
    for url in ("", "   "):
        with pytest.raises(ValueError):
            TaskManager(url)


def test_in_memory_accepts_namespace_keyword_and_positional():
    TaskManager(namespace="agent-a")
    TaskManager(None, "agent-b")
    TaskManager(None, None)


# --------------------------------------------------------------------------- add_*_task


def test_add_task_returns_the_task_id():
    manager = TaskManager()
    task_id = manager.add_autonomous_task("hello", None, 3600)
    assert str(uuid.UUID(task_id)) == task_id
    assert manager.add_tool_task("send_report", json.dumps({"a": 1}), delay_in_seconds=3600) != task_id


@pytest.mark.parametrize("delay", [10**18, 2**63 - 1, 10**30, -(10**30), -5])
def test_out_of_range_delay_is_a_value_error_not_a_panic(delay):
    manager = TaskManager()
    # PanicException derives from BaseException: `pytest.raises(ValueError)` would not swallow it.
    with pytest.raises(ValueError):
        manager.add_autonomous_task("x", None, delay)
    with pytest.raises(ValueError):
        manager.add_tool_task("t", "{}", None, delay)


def test_invalid_arguments_raise_value_error():
    manager = TaskManager()
    with pytest.raises(ValueError):
        manager.add_autonomous_task("x")  # neither delay nor execute_at
    with pytest.raises(ValueError):
        manager.add_autonomous_task("x", "not-a-date")
    with pytest.raises(ValueError):
        manager.add_autonomous_task("x", "2999-01-01T00:00:00Z", 5)  # both
    with pytest.raises(ValueError):
        manager.add_autonomous_task("   ", None, 5)
    with pytest.raises(ValueError):
        manager.add_tool_task("", "{}", None, 5)
    with pytest.raises(ValueError):
        manager.add_tool_task("t", "{not json", None, 5)
    with pytest.raises(TypeError):
        manager.add_autonomous_task("x", None, "soon")


# --------------------------------------------------------------------------- daemon lifecycle


def test_daemon_lifecycle_stop_and_restart():
    manager = TaskManager()
    assert manager.is_running() is False
    assert manager.stop_daemon() is False
    assert manager.shutdown(0.0) == 0

    manager.start_daemon(lambda *a: None)
    assert manager.is_running() is True
    with pytest.raises(RuntimeError):
        manager.start_daemon(lambda *a: None)

    assert manager.stop_daemon() is True
    assert _wait_until(lambda: not manager.is_running(), 5), "the polling loop did not stop"
    assert manager.stop_daemon() is False

    # A stopped daemon can be replaced.
    manager.start_daemon(lambda *a: None)
    assert manager.is_running() is True
    assert manager.shutdown(5.0) == 0
    assert manager.is_running() is False


def test_start_daemon_rejects_a_non_callable():
    with pytest.raises(TypeError):
        TaskManager().start_daemon("not callable")


def test_shutdown_rejects_bad_grace():
    manager = TaskManager()
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            manager.shutdown(bad)


def test_stopped_daemon_claims_no_new_tasks():
    fired = []
    manager = TaskManager()
    manager.start_daemon(lambda task_id, *a: fired.append(task_id))
    assert manager.shutdown(5.0) == 0

    manager.add_autonomous_task("after shutdown", None, 0)
    time.sleep(2.5)
    assert fired == []


def test_shutdown_waits_for_a_running_task():
    started, finished = threading.Event(), threading.Event()

    def slow(task_id, action_type, payload, args_str):
        started.set()
        time.sleep(2.0)
        finished.set()

    manager = TaskManager()
    manager.start_daemon(slow)
    manager.add_autonomous_task("slow", None, 0)
    assert started.wait(10)

    assert manager.shutdown(15.0) == 0
    assert finished.is_set(), "shutdown() returned while the task was still running"


def test_shutdown_reports_tasks_that_outlive_the_grace_period():
    started, release = threading.Event(), threading.Event()

    def stuck(task_id, action_type, payload, args_str):
        started.set()
        release.wait(20)

    manager = TaskManager()
    manager.start_daemon(stuck)
    manager.add_autonomous_task("stuck", None, 0)
    assert started.wait(10)

    assert manager.shutdown(0.5) == 1
    release.set()
    # A second shutdown() (the handle is gone) still waits for the straggler.
    assert manager.shutdown(10.0) == 0


def test_shutdown_releases_the_gil():
    started, release = threading.Event(), threading.Event()
    manager = TaskManager()
    manager.start_daemon(lambda *a: (started.set(), release.wait(20)))
    manager.add_autonomous_task("x", None, 0)
    assert started.wait(10)

    # If shutdown() held the GIL this timer could never fire and the callback (which needs
    # the GIL to return) could never finish: the call would burn the whole grace period.
    threading.Timer(0.3, release.set).start()
    began = time.monotonic()
    assert manager.shutdown(15.0) == 0
    assert time.monotonic() - began < 10


# --------------------------------------------------------------------------- honest task outcome


def _run_tasks(manager, callback, tasks):
    """Queues `tasks` [(kind, name)], runs them through `callback`, returns {payload: failed-dict}."""
    seen = []

    def wrapper(task_id, action_type, payload, args_str):
        seen.append(payload)
        return callback(task_id, action_type, payload, args_str)

    ids = {}
    manager.start_daemon(wrapper)
    for kind, name in tasks:
        if kind == "auto":
            ids[name] = manager.add_autonomous_task(name, None, 0)
        else:
            ids[name] = manager.add_tool_task(name, json.dumps({"n": 1}), None, 0)
    assert _wait_until(lambda: len(seen) == len(tasks), 15), f"only {seen} fired"
    assert manager.shutdown(10.0) == 0
    return ids, {f["payload"]: f for f in manager.get_failed_tasks()}


def _outcome_callback(task_id, action_type, payload, args_str):
    if payload == "raises":
        raise RuntimeError("tool exploded")
    if payload == "returns_false":
        return False
    if payload == "returns_true":
        return True
    if payload == "returns_zero":
        return 0  # falsy, but not the literal False
    return None


OUTCOME_TASKS = [
    ("tool", "raises"),
    ("auto", "returns_false"),
    ("auto", "returns_true"),
    ("auto", "returns_zero"),
    ("auto", "returns_none"),
]


def _assert_outcomes(ids, failed, owner):
    assert set(failed) == {"raises", "returns_false"}, failed

    raised = failed["raises"]
    assert raised["task_id"] == ids["raises"]
    assert raised["action_type"] == "execute_tool"
    assert json.loads(raised["args_json"]) == {"n": 1}
    assert "RuntimeError" in raised["error"] and "tool exploded" in raised["error"]
    assert raised["owner"] == owner
    assert raised["attempts"] == 0
    assert raised["execute_at"] and raised["created_at"]

    returned_false = failed["returns_false"]
    assert returned_false["action_type"] == "autonomous_goal"
    assert returned_false["args_json"] == ""
    assert "returned False" in returned_false["error"]


def test_callback_exception_or_false_marks_the_task_failed_in_memory():
    manager = TaskManager(namespace="outcome-agent")
    ids, failed = _run_tasks(manager, _outcome_callback, OUTCOME_TASKS)
    _assert_outcomes(ids, failed, "outcome-agent")

    assert manager.get_failed_tasks(0) == []
    assert len(manager.get_failed_tasks(1)) == 1


def test_system_exit_in_the_callback_is_a_failure_not_a_crash():
    def callback(task_id, action_type, payload, args_str):
        raise SystemExit(3)

    manager = TaskManager()
    _ids, failed = _run_tasks(manager, callback, [("auto", "exits")])
    assert "SystemExit" in failed["exits"]["error"]


def test_add_task_from_inside_the_scheduler_callback():
    """add_*_task blocks on the shared runtime; it must work on a Tokio blocking thread."""
    chained = []
    manager = TaskManager()

    def callback(task_id, action_type, payload, args_str):
        if payload == "first":
            chained.append(manager.add_autonomous_task("second", None, 0))
        else:
            chained.append(payload)

    manager.start_daemon(callback)
    manager.add_autonomous_task("first", None, 0)
    assert _wait_until(lambda: len(chained) == 2, 15), chained
    assert chained[1] == "second"
    assert manager.shutdown(10.0) == 0


# --------------------------------------------------------------------------- Redis (opt-in)

needs_redis = pytest.mark.skipif(not REDIS_TEST_URL, reason="REDIS_TEST_URL is not set")


@needs_redis
def test_redis_outcomes_and_namespace_isolation():
    ns_a, ns_b = f"pytest-{uuid.uuid4().hex[:8]}", f"pytest-{uuid.uuid4().hex[:8]}"
    manager_a = TaskManager(REDIS_TEST_URL, namespace=ns_a)
    manager_b = TaskManager(REDIS_TEST_URL, ns_b)

    fired_b = []
    manager_b.start_daemon(lambda task_id, *a: fired_b.append(task_id))

    ids, failed = _run_tasks(manager_a, _outcome_callback, OUTCOME_TASKS)
    _assert_outcomes(ids, failed, ns_a)

    assert manager_b.shutdown(5.0) == 0
    assert fired_b == [], "a daemon on another namespace executed foreign tasks"
    assert manager_b.get_failed_tasks() == []


@needs_redis
def test_redis_going_away_makes_add_task_raise():
    """The bug this file exists for: a lost Redis must not look like a scheduled task."""
    port = _free_port()
    server = subprocess.Popen(
        ["redis-server", "--port", str(port), "--save", "", "--appendonly", "no", "--bind", "127.0.0.1"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        url = f"redis://127.0.0.1:{port}/"

        def connect():
            try:
                return TaskManager(url, namespace="pytest-outage")
            except ConnectionError:
                return None

        assert _wait_until(lambda: connect() is not None, 10), "throw-away redis-server did not start"
        manager = connect()
        assert manager.add_autonomous_task("while up", None, 3600)
    finally:
        server.terminate()
        server.wait(10)

    began = time.monotonic()
    with pytest.raises(RuntimeError) as excinfo:
        manager.add_autonomous_task("while down", None, 3600)
    assert "did not accept the task" in str(excinfo.value)
    assert time.monotonic() - began < 60
