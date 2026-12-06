"""Tests for `Agent.run` (memory budget, stream callback failures, Ctrl+C) and the
memory methods `prune_memory` / `clear_memory`.

Self-contained: local mock LLM (see _mock_llm.py), no real LLM, no Redis.

Run with:  python -m pytest python/tests/test_agent_run_memory.py
"""
import os
import signal
import threading
import time

import pytest

from _mock_llm import MockLLM, tool_call


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


def _fill(llm, agent, session, turns=6):
    for _ in range(turns):
        llm.script[:] = [[{"content": "answer " * 50}]]
        agent.run("question " * 30, session, max_tokens=1_000_000)


# --------------------------------------------------------------------------
# prune_memory / clear_memory (the CLI's `memory prune` calls prune_memory)
# --------------------------------------------------------------------------


def test_prune_memory_returns_old_and_new_token_counts(llm):
    agent = llm.agent()
    _fill(llm, agent, "s")

    old, new = agent.prune_memory(session_id="s", max_tokens=200)  # keyword form used by cli.py
    assert old > 200 >= new > 0

    assert agent.prune_memory("s", 200) == (new, new), "pruning twice changes nothing"
    assert agent.prune_memory("unknown-session", 10) == (0, 0)

    # The pruned history is still a valid conversation: system prompt + whole turns.
    llm.script[:] = [[{"content": "ok"}]]
    agent.run("next", "s", max_tokens=1_000_000)
    roles = llm.roles()
    assert roles[0] == "system" and roles[1] == "user" and roles[-1] == "user"
    assert len(roles) < 2 + 2 * 6


def test_prune_memory_never_splits_a_tool_call_from_its_result(llm):
    agent = llm.agent()

    def lookup(q: str):
        return "result " * 40

    agent.register_tool(lookup)
    for i in range(4):
        llm.script[:] = [[tool_call("lookup", {"q": "x"}, call_id=f"call_{i}")], [{"content": "answer " * 20}]]
        agent.run("question " * 20, "tools", max_tokens=1_000_000)

    old, new = agent.prune_memory("tools", 150)
    assert new < old

    llm.script[:] = [[{"content": "ok"}]]
    agent.run("next", "tools", max_tokens=1_000_000)
    messages = llm.requests[-1]["messages"]
    for i, message in enumerate(messages):
        if message["role"] == "tool":
            assert messages[i - 1]["role"] in ("assistant", "tool"), "orphaned tool message"
    assert messages[1]["role"] == "user"


def test_clear_memory(llm):
    agent = llm.agent()
    _fill(llm, agent, "s", turns=2)
    _fill(llm, agent, "other", turns=1)

    agent.clear_memory("s")

    assert agent.prune_memory("s", 10) == (0, 0)
    assert agent.prune_memory("other", 1_000_000)[0] > 0, "other sessions are untouched"
    llm.script[:] = [[{"content": "ok"}]]
    agent.run("fresh", "s")
    assert llm.roles() == ["system", "user"]


def test_run_max_tokens_is_the_memory_budget(llm):
    agent = llm.agent()
    _fill(llm, agent, "s", turns=4)
    assert "MEMORY budget" in agent.run.__doc__ and "NOT a limit on the LLM's output" in agent.run.__doc__

    llm.script[:] = [[{"content": "short"}]]
    assert agent.run("q", "s", max_tokens=50) == "short"
    assert "max_tokens" not in llm.requests[-1], "it is not an LLM output limit and is not sent to the LLM"

    # Only the system prompt and the most recent turn survived the run.
    llm.script[:] = [[{"content": "ok"}]]
    agent.run("next", "s", max_tokens=1_000_000)
    assert llm.roles() == ["system", "user", "assistant", "user"]


def test_prune_memory_waits_for_a_run_on_the_same_session(llm):
    """Pruning takes the engine's session lock, so it can never cut into a running turn."""
    agent = llm.agent()
    _fill(llm, agent, "busy", turns=3)

    llm.script[:] = [{"delay": 1.0, "deltas": [{"content": "late answer"}]}]
    worker = threading.Thread(target=agent.run, args=("slow question", "busy"), kwargs={"max_tokens": 1_000_000})
    worker.start()
    time.sleep(0.3)  # the run now holds the session lock

    started = time.monotonic()
    other = agent.prune_memory("another-session", 10)
    assert other == (0, 0) and time.monotonic() - started < 0.4, "other sessions are not blocked"

    agent.prune_memory("busy", 1_000_000)
    assert time.monotonic() - started > 0.5, "prune_memory did not wait for the running turn"
    worker.join(10)


# --------------------------------------------------------------------------
# stream_callback failures
# --------------------------------------------------------------------------


def test_stream_callback_exception_stops_the_run_and_is_reraised(llm):
    agent = llm.agent()
    seen = []

    def callback(token):
        seen.append(token)
        raise ValueError("client went away")

    llm.script[:] = [{"chunk_delay": 0.3, "deltas": [{"content": t} for t in "abcdef"]}]
    started = time.monotonic()
    with pytest.raises(ValueError, match="client went away"):
        agent.run("hi", "s", stream_callback=callback)

    assert seen == ["a"], "the callback must not be called again after it failed"
    assert time.monotonic() - started < 1.2, "the run kept streaming (6 x 0.3 s) instead of aborting"

    # The session is released and still usable.
    llm.script[:] = [[{"content": "fine"}]]
    assert agent.run("again", "s") == "fine"


def test_keyboard_interrupt_from_the_callback_propagates(llm):
    agent = llm.agent()
    seen = []

    def callback(token):
        seen.append(token)
        raise KeyboardInterrupt()

    llm.script[:] = [[{"content": "a"}, {"content": "b"}]]
    with pytest.raises(KeyboardInterrupt):
        agent.run("hi", "s", stream_callback=callback)
    assert seen == ["a"]


def test_healthy_callback_is_unaffected(llm):
    agent = llm.agent()
    seen = []
    llm.script[:] = [{"chunk_delay": 0.05, "deltas": [{"content": t} for t in "abc"]}]
    assert agent.run("hi", "s", stream_callback=seen.append) == "abc"
    assert seen == ["a", "b", "c"]


# --------------------------------------------------------------------------
# Ctrl+C
# --------------------------------------------------------------------------

needs_sigint = pytest.mark.skipif(
    os.name != "posix" or threading.current_thread() is not threading.main_thread(),
    reason="needs POSIX signals delivered to the main thread",
)


def _sigint_after(seconds):
    timer = threading.Timer(seconds, lambda: os.kill(os.getpid(), signal.SIGINT))
    timer.daemon = True
    timer.start()
    return timer


@needs_sigint
def test_ctrl_c_interrupts_a_run_waiting_for_the_llm(llm):
    agent = llm.agent()
    llm.script[:] = [{"delay": 6, "deltas": [{"content": "too late"}]}]

    _sigint_after(0.5)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        agent.run("slow", "s")
    assert time.monotonic() - started < 2.5, "KeyboardInterrupt only arrived after the run had finished"

    # The aborted run left nothing behind and released the session.
    llm.script[:] = [[{"content": "ok"}]]
    assert agent.run("after", "s") == "ok"
    assert llm.roles() == ["system", "user"]


@needs_sigint
def test_ctrl_c_interrupts_a_run_waiting_for_a_tool(llm):
    agent = llm.agent()
    finished = threading.Event()

    def slow_tool():
        time.sleep(1.5)
        finished.set()
        return "tool done"

    agent.register_tool(slow_tool)
    llm.script[:] = [[tool_call("slow_tool", {})], [{"content": "final"}]]

    _sigint_after(0.5)
    started = time.monotonic()
    with pytest.raises(KeyboardInterrupt):
        agent.run("use the tool", "s")
    assert time.monotonic() - started < 1.4

    # A Python tool cannot be cancelled; it finishes in the background.
    assert finished.wait(5)
    llm.script[:] = [[{"content": "ok"}]]
    assert agent.run("after", "s") == "ok"
    assert "tool" not in llm.roles(), "no orphaned tool message may reach the LLM"


def test_run_from_a_worker_thread_is_not_affected_by_signal_polling(llm):
    agent = llm.agent()
    result = {}
    llm.script[:] = [{"delay": 0.3, "deltas": [{"content": "from thread"}]}]

    worker = threading.Thread(target=lambda: result.setdefault("out", agent.run("q", "thread-session")))
    worker.start()
    worker.join(10)
    assert result == {"out": "from thread"}
