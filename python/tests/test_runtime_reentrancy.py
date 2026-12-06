"""Regression tests for the shared Tokio runtime of the native bindings.

Every binding method blocks on ONE shared runtime. They must stay callable from
any context Python code can find itself in:

* a plain Python thread,
* a ``stream_callback`` (runs synchronously inside the runtime's ``block_on``;
  used to raise ``PanicException: Cannot start a runtime from within a runtime``),
* a tool or a scheduler callback (runs on a Tokio blocking-pool thread).

Self-contained: a tiny local OpenAI-compatible mock server, no real LLM and no Redis.

Run with:  python -m pytest python/tests/test_runtime_reentrancy.py
"""
import json
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rust_agent_engine._rust_agent_engine import Agent, AgentMemory, LLMConfig, TaskManager


class _MockLLM:
    def __init__(self):
        self.script = []
        self.requests = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("content-length", 0))
                mock.requests.append(json.loads(self.rfile.read(length)))
                deltas = mock.script.pop(0) if mock.script else [{"content": "done"}]
                payload = b"".join(
                    b"data: " + json.dumps({"choices": [{"delta": d}]}).encode() + b"\n\n" for d in deltas
                ) + b"data: [DONE]\n\n"
                self.send_response(200)
                self.send_header("content-type", "text/event-stream")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions"

    def agent(self, name="A"):
        return Agent(name, "SYS", LLMConfig("mock-model", "k", None, self.url), AgentMemory.in_memory())


@pytest.fixture()
def llm():
    mock = _MockLLM()
    yield mock
    mock.server.shutdown()


def _tool_call(name, args):
    return {"tool_calls": [{"index": 0, "id": "call_0", "function": {"name": name, "arguments": json.dumps(args)}}]}


def test_stream_callback_can_call_binding_methods(llm):
    agent = llm.agent()
    seen = []
    llm.script[:] = [[{"content": "a"}, {"content": "b"}]]

    out = agent.run("hi", "s1", stream_callback=lambda tok: seen.append((tok, agent.get_active_sessions())))

    assert out == "ab"
    assert [tok for tok, _ in seen] == ["a", "b"]
    assert all(isinstance(sessions, list) for _, sessions in seen)


def test_stream_callback_can_start_a_nested_run_on_another_agent(llm):
    outer, inner = llm.agent("outer"), llm.agent("inner")
    inner_results = []

    def callback(_tok):
        if not inner_results:
            inner_results.append(inner.run("inner question", "inner-session"))

    llm.script[:] = [[{"content": "OUTER"}], [{"content": "INNER"}]]

    assert outer.run("outer question", "outer-session", stream_callback=callback) == "OUTER"
    assert inner_results == ["INNER"]


def test_tool_can_call_binding_methods(llm):
    agent = llm.agent()
    seen = []

    def probe_tool(x: str) -> str:
        """Reports the active sessions."""
        seen.append(agent.get_active_sessions())
        return "probe-ok"

    agent.register_tool(probe_tool)
    llm.script[:] = [[_tool_call("probe_tool", {"x": "1"})], [{"content": "final"}]]

    assert agent.run("use the tool", "s-tool") == "final"
    assert len(seen) == 1
    tool_messages = [m for m in llm.requests[-1]["messages"] if m["role"] == "tool"]
    assert tool_messages and "probe-ok" in tool_messages[-1]["content"]


def test_scheduler_callback_can_call_binding_methods(llm):
    agent = llm.agent()
    fired = []
    done = threading.Event()

    def on_task(task_id, action_type, payload, args_str):
        fired.append((action_type, payload, agent.get_active_sessions()))
        done.set()

    manager = TaskManager()
    manager.start_daemon(on_task)
    manager.add_autonomous_task("do it", delay_in_seconds=0)

    assert done.wait(10), "the in-memory daemon never fired the task"
    assert fired[0][:2] == ("autonomous_goal", "do it")


def test_concurrent_runs_from_python_threads(llm):
    agent = llm.agent()
    results = {}

    def worker(i):
        results[i] = agent.run(f"q{i}", f"thread-{i}")

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(30)

    assert results == {i: "done" for i in range(8)}


def test_task_manager_unreachable_redis_raises_connection_error():
    # Reserve a free port and close it again: nothing listens there.
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    with pytest.raises(ConnectionError):
        TaskManager(f"redis://127.0.0.1:{port}")
