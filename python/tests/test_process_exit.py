"""What happens when the PROCESS ends while Python code still runs on engine threads.

Python tools and scheduler callbacks run on Tokio blocking threads that Python neither knows
nor joins. A run that was given up (Ctrl+C, tool timeout) or a task that outlived the shutdown
grace leaves such a thread behind; finalizing the interpreter underneath it used to end in
"Fatal Python error: PyGILState_Release", SIGSEGV / SIGABRT and exit status 139 / 134.

Only a REAL interpreter exit shows this, so every scenario runs in a subprocess (in-memory
backends and the local mock LLM only: no network, no Redis).
"""
import json
import os
import signal
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

TESTS_DIR = Path(__file__).resolve().parent

PRELUDE = """
import json, os, signal, sys, threading, time
sys.path.insert(0, {tests_dir!r})

def busy(seconds):
    # Pure-Python work: the thread keeps asking for the GIL (a sleeping thread would not crash).
    deadline = time.monotonic() + seconds
    n = 0
    while time.monotonic() < deadline:
        n += 1
    return n
"""


def run_script(body, *, env=None, timeout=60):
    source = PRELUDE.format(tests_dir=str(TESTS_DIR)) + textwrap.dedent(body)
    full_env = dict(os.environ)
    full_env.pop("RUST_AGENT_EXIT_GRACE", None)
    full_env.update(env or {})
    return subprocess.run(
        [sys.executable, "-c", source],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=full_env,
        cwd=str(TESTS_DIR),
    )


def assert_no_crash(result, expected_status):
    assert "Fatal Python error" not in result.stderr, result.stderr
    assert result.returncode >= 0, f"killed by signal {-result.returncode}: {result.stderr}"
    assert result.returncode == expected_status, (result.returncode, result.stdout, result.stderr)


needs_sigint = pytest.mark.skipif(not hasattr(signal, "SIGINT") or os.name == "nt", reason="POSIX signals")


@needs_sigint
def test_ctrl_c_while_a_python_tool_is_running_then_exit_is_clean():
    result = run_script(
        """
        from _mock_llm import MockLLM, tool_call

        llm = MockLLM()
        agent = llm.agent()

        def crunch():
            busy(2.0)
            return "done"

        agent.register_tool(crunch)
        llm.script[:] = [[tool_call("crunch", {})], [{"content": "final"}]]
        threading.Timer(0.5, lambda: os.kill(os.getpid(), signal.SIGINT)).start()
        try:
            agent.run("use the tool", "s")
            print("NOT INTERRUPTED")
        except KeyboardInterrupt:
            print("INTERRUPTED")
        sys.exit(0)   # the tool is still crunching on an engine thread
        """
    )
    assert "INTERRUPTED" in result.stdout and "NOT INTERRUPTED" not in result.stdout
    assert_no_crash(result, 0)


def test_tool_that_outlives_its_timeout_does_not_crash_the_exit():
    result = run_script(
        """
        from _mock_llm import MockLLM, tool_call

        llm = MockLLM()
        agent = llm.agent()

        def scan():
            for _ in range(40):
                os.listdir(".")
                busy(0.05)
            return "done"

        agent.register_tool(scan, timeout=0.3)
        llm.script[:] = [[tool_call("scan", {})], [{"content": "final"}]]
        print(agent.run("use the tool", "s"))
        sys.exit(5)
        """
    )
    assert "final" in result.stdout
    assert_no_crash(result, 5)  # the program's own status survives the wait


def test_abandoned_task_that_never_returns_forces_a_clean_exit():
    result = run_script(
        """
        from rust_agent_engine import TaskManager, _rust_agent_engine as native

        started = threading.Event()

        def callback(task_id, action_type, payload, args):
            started.set()
            busy(60)

        manager = TaskManager()
        manager.start_daemon(callback)
        manager.add_autonomous_task("p", None, 0)
        assert started.wait(10)
        assert native._python_calls_in_flight() == 1
        print("remaining", manager.shutdown(0.3))
        sys.exit(0)
        """,
        env={"RUST_AGENT_EXIT_GRACE": "0.5"},
    )
    assert "remaining 1" in result.stdout
    # It cannot be interrupted and must not be finalized under: forced exit, status 1.
    assert_no_crash(result, 1)
    assert "cannot be interrupted" in result.stderr


def test_task_that_becomes_due_while_the_interpreter_exits_is_not_lost():
    result = run_script(
        """
        from rust_agent_engine import TaskManager, _rust_agent_engine as native

        calls = []
        manager = TaskManager()
        manager.start_daemon(lambda *task: calls.append(task))
        native._drain_at_exit()          # what `atexit` does: no Python call may START any more
        manager.add_autonomous_task("p", None, 0)
        time.sleep(3.0)
        print(json.dumps({
            "calls": len(calls),
            "failed": manager.get_failed_tasks(),
            "claiming": manager.is_running(),
            "in_flight": native._python_calls_in_flight(),
        }))
        """
    )
    assert_no_crash(result, 0)
    state = json.loads(result.stdout.strip().splitlines()[-1])
    # Never executed is not FAILED: the task went back to the queue and the daemon stopped claiming.
    assert state == {"calls": 0, "failed": [], "claiming": False, "in_flight": 0}


@pytest.mark.parametrize("status", [0, 1])
def test_cli_leaves_with_its_own_status_while_a_task_is_still_running(status):
    result = run_script(
        f"""
        from rust_agent_engine import TaskManager, cli

        started = threading.Event()

        def callback(task_id, action_type, payload, args):
            started.set()
            busy(60)

        manager = TaskManager()
        manager.start_daemon(callback)
        manager.add_autonomous_task("p", None, 0)
        assert started.wait(10)
        manager.shutdown(0.2)
        cli._EXIT_STATE["waited_already"] = True   # what `_stop_scheduler` records
        cli._leave_process({status})
        """
    )
    assert_no_crash(result, status)


def test_cli_waits_for_a_tool_that_finishes_in_time():
    result = run_script(
        """
        from rust_agent_engine import TaskManager, cli

        started = threading.Event()

        def callback(task_id, action_type, payload, args):
            started.set()
            busy(1.0)
            print("TASK FINISHED", flush=True)

        manager = TaskManager()
        manager.start_daemon(callback)
        manager.add_autonomous_task("p", None, 0)
        assert started.wait(10)
        manager.stop_daemon()
        cli._leave_process(0)
        """
    )
    assert "TASK FINISHED" in result.stdout
    assert_no_crash(result, 0)
