"""Agent.set_tool_guard / Agent.set_trace_callback against the local mock LLM.

The guard sees every requested tool call (with the response metadata a local inference
server can add) BEFORE the tool runs; the trace callback sees every step of a run.
No network beyond 127.0.0.1, no Redis.
"""
import json

import pytest

from _mock_llm import MockLLM, tool_call


@pytest.fixture
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


def _agent_with_tool(llm):
    agent = llm.agent()
    executed = []

    def delete_file(path: str) -> str:
        """Deletes a file."""
        executed.append(path)
        return "deleted"

    agent.register_tool(delete_file)
    return agent, executed


def test_guard_sees_the_call_and_metadata_and_can_block_it(llm):
    agent, executed = _agent_with_tool(llm)
    seen = []

    def guard(request):
        seen.append(request)
        return f"entropy {request['metadata']['tool_signals']['entropy']} is too high"

    agent.set_tool_guard(guard)
    llm.script[:] = [
        {"deltas": [tool_call("delete_file", {"path": "/data"})], "metadata": {"tool_signals": {"entropy": 1.7}}},
        [{"content": "I did not delete it."}],
    ]

    assert agent.run("delete /data", "s") == "I did not delete it."
    assert executed == []
    assert seen == [{
        "session_id": "s",
        "step": 0,
        "call_id": "call_0",
        "tool_name": "delete_file",
        "arguments": {"path": "/data"},
        "metadata": {"tool_signals": {"entropy": 1.7}},
    }]
    observation = llm.tool_messages()[0]
    assert "NOT executed" in observation and "entropy 1.7 is too high" in observation


@pytest.mark.parametrize("verdict", [None, True])
def test_none_or_true_lets_the_call_run(llm, verdict):
    agent, executed = _agent_with_tool(llm)
    agent.set_tool_guard(lambda request: verdict)
    llm.script[:] = [[tool_call("delete_file", {"path": "/tmp/x"})], [{"content": "done"}]]

    assert agent.run("delete", "s") == "done"
    assert executed == ["/tmp/x"]


@pytest.mark.parametrize("guard", [lambda r: False, lambda r: 42, lambda r: 1 / 0])
def test_false_invalid_values_and_exceptions_block_fail_closed(llm, guard):
    agent, executed = _agent_with_tool(llm)
    agent.set_tool_guard(guard)
    llm.script[:] = [[tool_call("delete_file", {"path": "/data"})], [{"content": "ok"}]]

    assert agent.run("delete", "s") == "ok"
    assert executed == []
    assert "NOT executed" in llm.tool_messages()[0]


def test_removing_the_guard_and_rejecting_non_callables(llm):
    agent, executed = _agent_with_tool(llm)
    agent.set_tool_guard(lambda r: False)
    agent.set_tool_guard(None)
    llm.script[:] = [[tool_call("delete_file", {"path": "/a"})], [{"content": "ok"}]]
    agent.run("delete", "s")
    assert executed == ["/a"]

    with pytest.raises(TypeError):
        agent.set_tool_guard("not callable")
    with pytest.raises(TypeError):
        agent.set_trace_callback(3)


def test_trace_callback_receives_every_step_as_json_lines(llm, tmp_path):
    agent, _ = _agent_with_tool(llm)
    trace_file = tmp_path / "trace.jsonl"

    def write_line(event):
        with trace_file.open("a") as f:
            f.write(json.dumps(event) + "\n")

    agent.set_trace_callback(write_line)
    agent.set_tool_guard(lambda r: None)
    llm.script[:] = [
        {"deltas": [tool_call("delete_file", {"path": "/tmp/x"})], "metadata": {"rendered_prompt": "<|im_start|>..."}},
        [{"content": "done"}],
    ]
    agent.run("delete", "s")

    events = [json.loads(line) for line in trace_file.read_text().splitlines()]
    assert [e["event"] for e in events] == ["llm_response", "guard_decision", "tool_result", "llm_response"]
    first = events[0]
    assert first["session_id"] == "s" and first["step"] == 0
    assert first["tools"] == ["delete_file"]
    assert first["metadata"] == {"rendered_prompt": "<|im_start|>..."}
    assert first["request_messages"] == llm.requests[0]["messages"]
    assert events[1]["decision"] == "allow"
    assert events[2]["output"] == "deleted" and events[2]["is_error"] is False


def test_a_failing_trace_callback_does_not_break_the_run(llm):
    agent, executed = _agent_with_tool(llm)

    def broken(event):
        raise RuntimeError("disk full")

    agent.set_trace_callback(broken)
    llm.script[:] = [[tool_call("delete_file", {"path": "/tmp/x"})], [{"content": "done"}]]
    assert agent.run("delete", "s") == "done"
    assert executed == ["/tmp/x"]
