"""End-to-end contract tests of the built extension (`rust_agent_engine._rust_agent_engine`).

One file that walks through every promise the Python package relies on, across the
binding modules (engine.rs / tools.rs / utils.rs / schedule.rs / rag.rs / runtime.rs):

* tool schema inference, tool naming, argument validation, async tools, JSON results,
* `Agent.run` with a tool call, stream callbacks (exceptions, re-entrant binding calls),
* `prune_memory` / `clear_memory` and the "never an orphaned tool message" invariant,
* `TaskManager` (in-memory): add -> daemon -> COMPLETED / FAILED, constructor and delay errors,
* `RagEngine` (in-memory): idempotent re-ingest, filter validation,
* the pure-Python `AgentOrchestrator` on top of all of it,
* the exported signatures (the `.pyi` stub has to match these).

Self-contained: a local mock OpenAI-compatible SSE server (see _mock_llm.py) and a local
mock /embeddings endpoint. No real LLM, no network beyond 127.0.0.1 and NO Redis.

This module deliberately uses `from __future__ import annotations`: every annotation
below reaches the binding as a STRING, exactly like in a user's tools file.

Run with:  python/.venv/bin/pytest python/tests/test_integration_contract.py
"""
from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional

import pytest

from _mock_llm import MockLLM, tool_call
from rust_agent_engine import _rust_agent_engine as native
from rust_agent_engine._rust_agent_engine import Agent, AgentMemory, LLMConfig, RagEngine, TaskManager


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


class MockEmbeddings:
    """OpenAI-compatible /embeddings endpoint: deterministic bag-of-bytes vectors."""

    def __init__(self, dim=8):
        self.dim = dim
        self.calls = 0
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                mock.calls += 1
                data = [{"index": i, "embedding": mock.embed(t)} for i, t in enumerate(texts)]
                payload = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/embeddings"

    def embed(self, text):
        vector = [1.0] * self.dim
        for byte in text.encode():
            vector[byte % self.dim] += 1.0
        return vector

    def engine(self, **kwargs):
        return RagEngine(model="mock-embedding", base_url=self.url, api_key="k", **kwargs)

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture()
def embeddings():
    mock = MockEmbeddings()
    yield mock
    mock.close()


def wait_until(predicate, timeout=10.0, step=0.05):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(step)
    return predicate()


def call_once(llm, agent, name, args, session="s"):
    """One run in which the LLM calls `name(args)`; returns the tool message the LLM got back."""
    llm.script[:] = [[tool_call(name, args)], [{"content": "done"}]]
    assert agent.run("go", session, max_tokens=1_000_000) == "done"
    (message,) = llm.tool_messages()
    return message


def assert_valid_conversation(messages):
    """What every OpenAI-compatible provider enforces (HTTP 400 otherwise):
    system first, then a user message; every `tool` message answers a tool call of the
    assistant message right before its group, and every tool call is answered."""
    roles = [m["role"] for m in messages]
    assert roles[0] == "system", roles
    assert roles[1] == "user", f"the history must start with a user turn: {roles}"
    assert roles.count("system") == 1, roles

    open_calls = set()
    for index, message in enumerate(messages):
        role = message["role"]
        if role == "tool":
            assert message.get("tool_call_id") in open_calls, f"orphaned tool message at {index}: {roles}"
            open_calls.discard(message["tool_call_id"])
            continue
        assert not open_calls, f"unanswered tool call(s) {open_calls} before message {index}: {roles}"
        if role == "assistant":
            open_calls = {call["id"] for call in message.get("tool_calls") or []}
    assert not open_calls, f"unanswered tool call(s) at the end: {open_calls}"


# --------------------------------------------------------------------------- tool schemas


def schema_tool(
    count: int,
    ratio: float,
    flag: bool,
    ids: List[int],
    maybe: Optional[int] = None,
    modern: int | None = None,
    names: list = (),
    options: dict = None,
    scores: Dict[str, float] = None,
    label: str = "x",
    *extra,
    **more,
) -> str:
    """Schema probe."""
    return "ok"


def test_schema_inference_with_string_annotations(llm):
    assert isinstance(schema_tool.__annotations__["count"], str), "this module uses postponed annotations"

    agent = llm.agent()
    agent.register_tool(schema_tool)
    llm.script[:] = [[{"content": "hi"}]]
    agent.run("hi", "s")

    schema = llm.tool_schemas()["schema_tool"]
    properties = schema["properties"]
    assert properties["count"] == {"type": "integer"}
    assert properties["ratio"] == {"type": "number"}
    assert properties["flag"] == {"type": "boolean"}
    assert properties["ids"] == {"type": "array", "items": {"type": "integer"}}
    assert properties["maybe"] == {"type": "integer"}, "Optional[int] is an integer, not a string"
    if sys.version_info >= (3, 10):  # `int | None` cannot be evaluated on 3.9
        assert properties["modern"] == {"type": "integer"}, "PEP 604 `int | None`"
    assert properties["names"]["type"] == "array" and "items" in properties["names"], "bare list needs `items`"
    assert properties["options"]["type"] == "object" and "additionalProperties" in properties["options"]
    assert properties["scores"] == {"type": "object", "additionalProperties": {"type": "number"}}
    assert properties["label"] == {"type": "string"}

    assert "extra" not in properties and "more" not in properties, "*args / **kwargs are not parameters"
    assert schema["required"] == ["count", "ratio", "flag", "ids"]
    # The description is the docstring.
    (described,) = [t for t in llm.requests[-1]["tools"] if t["function"]["name"] == "schema_tool"]
    assert described["function"]["description"] == "Schema probe."


# --------------------------------------------------------------------------- tool names


def hello_world(name: str) -> str:
    """Greets."""
    return f"Hello {name}"


def test_explicit_tool_name_is_what_the_llm_sees_and_calls(llm):
    agent = llm.agent()
    assert agent.register_tool(hello_world, name="greet") is hello_world
    assert agent.register_tool(hello_world, "greet_positional") is hello_world

    assert call_once(llm, agent, "greet", {"name": "Ada"}) == "Hello Ada"
    assert set(llm.tool_schemas()) == {"greet", "greet_positional"}


@pytest.mark.parametrize("bad", ["", "has space", "dot.name", "dosya_oluştur", "x" * 65])
def test_invalid_tool_names_are_rejected_at_registration(llm, bad):
    agent = llm.agent()
    with pytest.raises(ValueError) as error:
        agent.register_tool(hello_world, name=bad)
    assert "name=" in str(error.value), "the message tells how to fix it"


def test_lambda_and_non_callable_are_rejected(llm):
    agent = llm.agent()
    with pytest.raises(ValueError):
        agent.register_tool(lambda x: x)  # "<lambda>" is not a valid function name
    with pytest.raises(TypeError):
        agent.register_tool("not callable")

    # Nothing invalid reached the engine: the agent still works and offers no tools.
    llm.script[:] = [[{"content": "hi"}]]
    assert agent.run("hi", "s") == "hi"
    assert llm.tool_schemas() == {}


# --------------------------------------------------------------------------- tool calls


async def async_double(n: int) -> int:
    await asyncio.sleep(0.01)
    return n * 2


def test_async_tool_is_awaited(llm):
    agent = llm.agent()
    agent.register_tool(async_double)
    message = call_once(llm, agent, "async_double", {"n": 21})
    assert message == "42"
    assert "coroutine" not in message


def add_numbers(a: float, b: float) -> float:
    add_numbers.calls += 1
    return a + b


add_numbers.calls = 0


def flaky(city: str) -> str:
    flaky.calls += 1
    raise ConnectionError("weather service is down")


flaky.calls = 0


def test_bad_arguments_and_tool_exceptions_are_reported_differently(llm, caplog):
    agent = llm.agent()
    agent.register_tool(add_numbers)
    agent.register_tool(flaky)

    # 1. Arguments that cannot be coerced: the tool body never runs.
    add_numbers.calls = 0
    message = call_once(llm, agent, "add_numbers", {"a": "abc", "b": 1}, session="bad")
    assert message.startswith("ERROR: Invalid arguments for tool 'add_numbers'")
    assert "NOT run" in message and "a:" in message
    assert add_numbers.calls == 0

    # 2. A missing argument is an argument problem as well.
    message = call_once(llm, agent, "add_numbers", {"a": 1}, session="missing")
    assert message.startswith("ERROR: Invalid arguments for tool 'add_numbers'") and "b" in message
    assert add_numbers.calls == 0

    # 3. Lax coercion of what LLMs actually send: numbers as strings.
    assert call_once(llm, agent, "add_numbers", {"a": "12", "b": "37"}, session="coerce") == "49.0"
    assert add_numbers.calls == 1

    # 4. An exception raised by the tool itself is NOT blamed on the arguments.
    flaky.calls = 0
    with caplog.at_level(logging.ERROR, logger="rust_agent_engine.tools"):
        message = call_once(llm, agent, "flaky", {"city": "Berlin"}, session="raise")
    assert message.startswith("ERROR: Tool 'flaky' raised an exception while running: ConnectionError: weather service is down")
    assert "Invalid arguments" not in message and "SECURITY WALL" not in message
    assert flaky.calls == 1
    assert any("flaky" in record.getMessage() and record.exc_info for record in caplog.records), "traceback is logged"

    # 5. Arguments that are not a JSON object never reach the tool either.
    llm.script[:] = [[tool_call("add_numbers", "[1, 2]")], [{"content": "done"}]]
    agent.run("go", "not-an-object", max_tokens=1_000_000)
    assert add_numbers.calls == 1
    assert all("49" not in m for m in llm.tool_messages())


def positional_only(a: int, /, b: int = 1) -> int:
    positional_only.calls += 1
    return a * b


positional_only.calls = 0


def test_positional_only_parameters_can_be_called(llm):
    """The LLM always names its arguments; `a` above cannot be passed by keyword."""
    agent = llm.agent()
    agent.register_tool(positional_only)
    positional_only.calls = 0

    assert call_once(llm, agent, "positional_only", {"a": "6", "b": 7}, session="ok") == "42"
    assert call_once(llm, agent, "positional_only", {"a": 5}, session="default") == "5"
    assert positional_only.calls == 2

    message = call_once(llm, agent, "positional_only", {"a": "six"}, session="bad")
    assert message.startswith("ERROR: Invalid arguments for tool 'positional_only'")
    message = call_once(llm, agent, "positional_only", {"b": 2}, session="missing")
    assert message.startswith("ERROR: Invalid arguments for tool 'positional_only'")
    assert positional_only.calls == 2, "invalid calls never reach the tool body"


def inventory(item: str) -> dict:
    return {"item": item, "stock": [1, 2, 3], "note": "çay \"demli\"", "nested": {"ok": True, "none": None}}


def test_dict_result_is_json_not_repr(llm):
    agent = llm.agent()
    agent.register_tool(inventory)
    message = call_once(llm, agent, "inventory", {"item": "tea"})
    assert json.loads(message) == inventory("tea")
    assert "çay" in message, "non-ASCII text is not escaped"
    assert "True" not in message and "None" not in message, "JSON literals, not Python's repr"


# --------------------------------------------------------------------------- run + stream callback


def test_run_with_a_tool_call_end_to_end(llm):
    agent = llm.agent()
    agent.register_tool(add_numbers)
    add_numbers.calls = 0
    tokens = []

    llm.script[:] = [
        [tool_call("add_numbers", {"a": 12, "b": 37}, call_id="call_sum")],
        [{"content": "The answer "}, {"content": "is 49."}],
    ]
    answer = agent.run("What is 12 + 37?", "math", stream_callback=tokens.append)

    assert answer == "The answer is 49."
    assert "".join(tokens) == answer
    assert add_numbers.calls == 1
    assert len(llm.requests) == 2
    # The second request carries the whole, well-formed exchange.
    assert llm.roles() == ["system", "user", "assistant", "tool"]
    assert llm.tool_messages() == ["49.0"]
    assert llm.requests[-1]["messages"][0]["content"] == "SYS"
    assert_valid_conversation(llm.requests[-1]["messages"])
    assert agent.get_active_sessions() == ["math"]


def test_stream_callback_exception_propagates_and_aborts_the_run(llm):
    agent = llm.agent()
    seen = []

    def broken(token):
        seen.append(token)
        raise ValueError("ui went away")

    llm.script[:] = [{"chunk_delay": 0.05, "deltas": [{"content": "a"}, {"content": "b"}, {"content": "c"}]}]
    with pytest.raises(ValueError, match="ui went away"):
        agent.run("hi", "cb", stream_callback=broken)
    assert seen == ["a"], "the callback is not called again after it failed"

    # The aborted run left the session usable and without a half-written turn.
    llm.script[:] = [[{"content": "fine"}]]
    assert agent.run("again", "cb") == "fine"
    assert llm.roles() == ["system", "user"]


def test_binding_calls_from_inside_callbacks_do_not_panic(llm, embeddings):
    """stream callback, tool and scheduler callback all run inside the shared Tokio runtime;
    calling back into the bindings from there used to be a PanicException."""
    agent = llm.agent("outer")
    helper = llm.agent("helper")
    rag = embeddings.engine()
    manager = TaskManager()
    observed = {}

    def on_token(token):
        if "sessions" not in observed:
            observed["sessions"] = agent.get_active_sessions()
            observed["status"] = rag.get_collection_status("kb")
            observed["task_id"] = manager.add_autonomous_task("later", None, 3600)

    def research(topic: str) -> str:
        stored = rag.load_document("kb", f"{topic} is documented here. It has two sentences.", "doc.md")
        nested = helper.run(f"summarise {topic}", "nested")  # a whole nested run on another agent
        return f"stored={stored} hits={len(rag.search('kb', topic))} nested={nested}"

    agent.register_tool(research)
    llm.script[:] = [
        [tool_call("research", {"topic": "tea"})],
        [{"content": "nested answer"}],  # consumed by the helper agent inside the tool
        [{"content": "final"}],
    ]
    assert agent.run("go", "outer-session", stream_callback=on_token) == "final"

    assert llm.tool_messages() == ["stored=1 hits=1 nested=nested answer"]
    assert observed["sessions"] == ["outer-session"]
    assert "kb" in observed["status"]
    assert isinstance(observed["task_id"], str) and observed["task_id"]


# --------------------------------------------------------------------------- memory


def lookup(q: str) -> str:
    return "result " * 30


def second_lookup(q: str) -> str:
    return "other " * 30


def _fill_with_tool_turns(llm, agent, session, turns=4):
    """Turns that alternate between a single tool call, two parallel tool calls and none."""
    for turn in range(turns):
        calls = [tool_call("lookup", {"q": "a"}, call_id=f"{session}_{turn}_a", index=0)]
        if turn % 2:
            calls.append(tool_call("second_lookup", {"q": "b"}, call_id=f"{session}_{turn}_b", index=1))
        llm.script[:] = [calls, [{"content": "answer " * 20}], [{"content": "plain " * 20}]]
        agent.run(f"question {turn} " * 10, session, max_tokens=1_000_000)
        agent.run(f"follow-up {turn} " * 10, session, max_tokens=1_000_000)


def test_prune_memory_and_clear_memory(llm):
    agent = llm.agent()
    agent.register_tool(lookup)
    agent.register_tool(second_lookup)
    _fill_with_tool_turns(llm, agent, "s")
    _fill_with_tool_turns(llm, agent, "other", turns=1)

    total, unchanged = agent.prune_memory("s", 1_000_000)
    assert total == unchanged > 500, "a budget that is large enough removes nothing"

    old, new = agent.prune_memory(session_id="s", max_tokens=300)  # keyword form used by cli.py
    assert (old, new) == (total, new) and 0 < new <= 300
    assert agent.prune_memory("s", 300) == (new, new), "idempotent"
    assert agent.prune_memory("never-used", 10) == (0, 0)

    agent.clear_memory("s")
    assert agent.prune_memory("s", 10) == (0, 0)
    assert sorted(agent.get_active_sessions()) == ["other"]
    assert agent.prune_memory("other", 1_000_000)[0] > 0, "other sessions are untouched"

    llm.script[:] = [[{"content": "fresh"}]]
    assert agent.run("hello again", "s") == "fresh"
    assert llm.roles() == ["system", "user"], "a cleared session starts over with the system prompt"


@pytest.mark.parametrize("budget", [1, 40, 90, 150, 220, 300, 450, 700])
def test_history_never_contains_an_orphaned_tool_message_after_pruning(llm, budget):
    agent = llm.agent()
    agent.register_tool(lookup)
    agent.register_tool(second_lookup)
    session = f"budget-{budget}"
    _fill_with_tool_turns(llm, agent, session)

    old, new = agent.prune_memory(session, budget)
    assert new <= old
    # The stored history is already clean: a second pass (which would also drop orphaned
    # tool groups, even below the budget) finds nothing left to remove.
    assert agent.prune_memory(session, budget) == (new, new)

    llm.script[:] = [[{"content": "ok"}]]
    agent.run("next", session, max_tokens=1_000_000)
    assert_valid_conversation(llm.requests[-1]["messages"])


def test_run_with_a_tiny_memory_budget_keeps_the_tool_exchange_intact(llm):
    """`run(max_tokens=...)` prunes after every run; the budget of 1 can never be met, but the
    system prompt and the last turn (INCLUDING its tool call + result) have to survive as a unit."""
    agent = llm.agent()
    agent.register_tool(lookup)

    for turn in range(3):
        llm.script[:] = [[tool_call("lookup", {"q": "a"}, call_id=f"tiny_{turn}")], [{"content": "answer"}]]
        assert agent.run(f"question {turn}", "tiny", max_tokens=1) == "answer"

    llm.script[:] = [[{"content": "ok"}]]
    agent.run("next", "tiny", max_tokens=1)
    messages = llm.requests[-1]["messages"]
    assert_valid_conversation(messages)
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert messages[3]["tool_call_id"] == "tiny_2", "only the most recent turn is kept"


# --------------------------------------------------------------------------- TaskManager


def test_task_manager_in_memory_add_daemon_complete_and_fail():
    manager = TaskManager(namespace="contract")
    handled = []

    def callback(task_id, action_type, payload, args_str):
        handled.append((task_id, action_type, payload, args_str))
        if payload == "explode":
            raise RuntimeError("tool blew up")
        if payload == "refuse":
            return False
        return None

    ok_tool = manager.add_tool_task("send_mail", json.dumps({"to": "ada"}), None, 0)
    ok_goal = manager.add_autonomous_task("write the report", delay_in_seconds=0)
    raised = manager.add_tool_task("explode", "{}", delay_in_seconds=0)
    refused = manager.add_tool_task("refuse", "{}", delay_in_seconds=0)
    later = manager.add_autonomous_task("not due yet", delay_in_seconds=3600)
    assert len({ok_tool, ok_goal, raised, refused, later}) == 5, "every task gets its own id"

    assert manager.is_running() is False
    manager.start_daemon(callback)
    assert manager.is_running() is True
    with pytest.raises(RuntimeError):
        manager.start_daemon(callback)

    assert wait_until(lambda: len(handled) == 4), handled
    assert wait_until(lambda: len(manager.get_failed_tasks()) == 2)

    by_id = {entry[0]: entry for entry in handled}
    assert by_id[ok_tool][:3] == (ok_tool, "execute_tool", "send_mail")
    assert json.loads(by_id[ok_tool][3]) == {"to": "ada"}, "args_str is JSON text (re-serialised by the engine)"
    assert by_id[ok_goal] == (ok_goal, "autonomous_goal", "write the report", "")
    assert later not in by_id

    failed = {task["task_id"]: task for task in manager.get_failed_tasks()}
    assert set(failed) == {raised, refused}, "completed tasks are not in the failed list"
    assert "RuntimeError" in failed[raised]["error"] and "tool blew up" in failed[raised]["error"]
    assert "False" in failed[refused]["error"]
    assert failed[raised]["owner"] == "contract" and failed[raised]["action_type"] == "execute_tool"
    assert set(failed[raised]) == {
        "task_id", "action_type", "payload", "args_json", "error", "execute_at", "created_at", "owner", "attempts",
    }

    assert manager.shutdown(5.0) == 0
    assert manager.is_running() is False
    assert manager.stop_daemon() is False
    time.sleep(1.2)
    assert len(handled) == 4, "neither completed nor failed tasks are executed again"


def test_task_manager_unreachable_redis_is_a_connection_error():
    started = time.monotonic()
    with pytest.raises(ConnectionError):
        TaskManager("redis://127.0.0.1:1/")  # port 1: nothing listens there; never the real Redis
    assert time.monotonic() - started < 15, "the constructor must not hang"


@pytest.mark.parametrize("delay", [10**18, 2**63 - 1, 2**63, 10**30, -1, -(10**30)])
def test_huge_or_negative_delay_is_a_value_error(delay):
    manager = TaskManager()
    with pytest.raises(ValueError):
        manager.add_autonomous_task("p", None, delay)
    with pytest.raises(ValueError):
        manager.add_tool_task("t", "{}", delay_in_seconds=delay)


def test_invalid_task_arguments():
    manager = TaskManager()
    with pytest.raises(ValueError):
        manager.add_tool_task("t", "{not json")
    with pytest.raises(ValueError):
        manager.add_autonomous_task("p")  # neither a delay nor a time
    with pytest.raises(ValueError):
        manager.add_autonomous_task("p", "2030-01-01T00:00:00Z", 5)  # both
    with pytest.raises(ValueError):
        manager.add_autonomous_task("p", "not a date")
    with pytest.raises(TypeError):
        manager.add_autonomous_task("p", None, "soon")
    with pytest.raises(ValueError):
        manager.add_autonomous_task("p", "2999-01-01T00:00:00Z")  # beyond the engine's ~10 year horizon
    tomorrow = (datetime.now(timezone.utc) + timedelta(days=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert manager.add_autonomous_task("p", tomorrow)


# --------------------------------------------------------------------------- RagEngine


# Distinct sentences: every chunk has its own text, so duplicates are visible in search results.
DOC_V1 = " ".join(f"Rule number {i} says that remote work needs approval from team lead {i}." for i in range(1, 13))
DOC_V2 = "Remote work is allowed three days a week."


def _count(rag, collection):
    status = rag.get_collection_status(collection)
    if "empty" in status:
        return 0
    return int(status.split("total of ")[1].split(" ")[0])


def test_rag_ingesting_twice_does_not_duplicate(embeddings):
    rag = embeddings.engine(chunk_size=200, chunk_overlap=20)

    first = rag.load_document("policies", DOC_V1, "remote.md")
    assert first > 1 and _count(rag, "policies") == first

    assert rag.load_document("policies", DOC_V1, "remote.md") == first
    assert _count(rag, "policies") == first, "re-ingesting the same source must not add copies"

    hits = rag.search("policies", "remote work days", limit=50)
    assert len(hits) == len(set(hits)) == first

    # A second source lives next to it; a shorter new version replaces ONLY its own source.
    other = rag.load_document("policies", "Travel needs approval.", "travel.md")
    assert rag.load_document("policies", DOC_V2, "remote.md") == 1
    assert _count(rag, "policies") == 1 + other
    assert rag.search("policies", "remote", limit=50, filter={"source": "remote.md"}) == [DOC_V2]
    assert rag.search("policies", "remote", limit=50, filter={"source_type": "text"}) != []

    rag.drop_collection("policies")
    assert _count(rag, "policies") == 0


@pytest.mark.parametrize(
    "bad_filter",
    [
        {"sorce": "remote.md"},  # unknown key (typo) must not silently mean "no filter"
        {"source": 5},
        {"source": ""},
        {"source": ["a", "b"]},
        {"source": float("nan")},
        {"source": object()},
    ],
)
def test_rag_invalid_filter_is_a_value_error_and_costs_no_embedding(embeddings, bad_filter):
    rag = embeddings.engine()
    rag.load_document("policies", DOC_V2, "remote.md")
    calls = embeddings.calls

    with pytest.raises(ValueError):
        rag.search("policies", "remote", filter=bad_filter)
    assert embeddings.calls == calls, "the query is not embedded for a filter that is rejected anyway"

    with pytest.raises(TypeError):
        rag.search("policies", "remote", filter="source=remote.md")
    assert rag.search("policies", "remote", filter={}) == [DOC_V2]
    assert rag.search("policies", "remote", filter=None) == [DOC_V2]


def test_rag_tool_on_an_agent(llm, embeddings):
    rag = embeddings.engine()
    rag.load_document("hr_docs", DOC_V2, "remote.md")
    agent = llm.agent()
    agent.add_rag_tool(rag, "hr_docs", limit=2)
    with pytest.raises(ValueError):
        agent.add_rag_tool(rag, "bad:name")

    (tool_name,) = [name for name in _tool_names(llm, agent) if name.startswith("search_")]
    assert tool_name == "search_hr_docs"
    (query_parameter,) = llm.tool_schemas()[tool_name]["required"]
    message = call_once(llm, agent, tool_name, {query_parameter: "remote work"}, session="rag")
    assert "three days a week" in message


def _tool_names(llm, agent):
    llm.script[:] = [[{"content": "hi"}]]
    agent.run("hi", "names")
    return list(llm.tool_schemas())


# --------------------------------------------------------------------------- pure-Python package on top


def test_orchestrator_schedules_and_runs_a_background_tool(llm):
    """LLM -> `schedule_task` tool -> TaskManager (in-memory) -> daemon -> background tool."""
    from rust_agent_engine.orchestrator import AgentOrchestrator

    agent = llm.agent()
    orchestrator = AgentOrchestrator(agent, redis_url=None)
    delivered = []
    orchestrator.register_background_tool("notify", lambda **kwargs: delivered.append(kwargs))

    llm.script[:] = [
        [tool_call("schedule_task", {
            "action_type": "execute_tool", "delay_in_seconds": 0, "execute_at": None,
            "prompt": None, "tool_name": "notify", "tool_args": {"text": "stand-up"},
        })],
        [{"content": "scheduled"}],
    ]
    assert agent.run("remind me", "s") == "scheduled"
    (tool_message,) = llm.tool_messages()
    assert "successfully scheduled" in tool_message, tool_message

    orchestrator.start_background_engine()
    try:
        assert wait_until(lambda: delivered == [{"text": "stand-up"}]), delivered
    finally:
        assert orchestrator.task_manager.shutdown(5.0) == 0

    # A delay the engine refuses is reported to the LLM instead of "successfully scheduled".
    llm.script[:] = [
        [tool_call("schedule_task", {"action_type": "autonomous_goal", "delay_in_seconds": 10**18, "prompt": "x"})],
        [{"content": "sorry"}],
    ]
    agent.run("remind me in a billion years", "s2")
    (tool_message,) = llm.tool_messages()
    assert "successfully" not in tool_message and "delay_in_seconds" in tool_message


# --------------------------------------------------------------------------- configuration values


def test_blank_configuration_strings_mean_not_given(llm, embeddings):
    """`rust-agent init` writes `base_url: ""` / `model: ""`; YAML values reach the bindings as they
    are. Blank used to be passed on as a real value and ended in an opaque "builder error"."""
    # Blank optional values are accepted (the provider defaults apply) ...
    LLMConfig("some-model", "", "", "")
    LLMConfig("some-model", "  ", None, " \n")
    RagEngine(model="", base_url="", api_key="")
    # ... and surrounding whitespace (a key read from a file with its newline) is ignored.
    agent = Agent("A", "SYS", LLMConfig(" mock-model ", " k\n", " ", f" {llm.url}\n"))
    llm.script[:] = [[{"content": "hi"}]]
    assert agent.run("hi", "s") == "hi"
    assert llm.requests[-1]["model"] == "mock-model"

    rag = RagEngine(model=" mock-embedding ", base_url=f"{embeddings.url}\n", api_key=" k ")
    assert rag.load_document("c", DOC_V2, "a.md") == 1

    with pytest.raises(ValueError, match="model"):
        LLMConfig("")
    with pytest.raises(ValueError, match="model"):
        LLMConfig("   ")
    for bad_url in ("localhost:11434/v1", "ftp://example.com/v1", "/v1/chat/completions"):
        with pytest.raises(ValueError, match="http"):
            LLMConfig("m", "k", None, bad_url)
        with pytest.raises(ValueError, match="http"):
            RagEngine(model="m", base_url=bad_url, api_key="k")

    # A blank Redis URL is an error, never a silent fall-back to a non-persistent backend.
    with pytest.raises(ValueError):
        RagEngine(model="m", api_key="k", redis_vectorstore_url="")
    with pytest.raises(ValueError):
        TaskManager("")
    with pytest.raises(ConnectionError):
        AgentMemory.redis("not a redis url")


# --------------------------------------------------------------------------- exported API


EXPECTED_SIGNATURES = {
    "Agent": "(name, system_prompt, config, memory=None)",
    "Agent.run": "($self, user_input, session_id, stream_callback=None, max_tokens=None, max_steps=None, max_wall_time=None)",
    "Agent.prune_memory": "($self, session_id, max_tokens)",
    "Agent.clear_memory": "($self, session_id)",
    "Agent.register_tool": "($self, func, name=None, *, timeout=None, concurrency_safe=None)",
    "Agent.add_rag_tool": "($self, rag_engine, collection, limit=3)",
    "Agent.get_active_sessions": "($self)",
    "Agent.set_tool_guard": "($self, guard)",
    "Agent.set_trace_callback": "($self, callback)",
    "Agent.set_confirmation_callback": "($self, callback)",
    "AgentMemory.in_memory": "()",
    "AgentMemory.redis": "(redis_url, ttl_seconds=None)",
    "LLMConfig": "(model, api_key=None, provider=None, base_url=None)",
    "RagEngine": "(model=None, base_url=None, api_key=None, redis_vectorstore_url=None, chunk_size=500, chunk_overlap=50, embedding_timeout=None)",
    "RagEngine.load_document": "($self, collection, text, source_name, source_type=None)",
    "RagEngine.load_from_web": "($self, url, collection)",
    "RagEngine.load_from_pdf": "($self, file_path, collection, source_name=None)",
    "RagEngine.search": "($self, collection, query, limit=3, filter=None)",
    "RagEngine.get_collection_status": "($self, collection)",
    "RagEngine.drop_collection": "($self, collection)",
    "TaskManager": "(redis_url=None, namespace=None, max_concurrent_tasks=None)",
    "TaskManager.start_daemon": "($self, callback)",
    "TaskManager.stop_daemon": "($self)",
    "TaskManager.shutdown": "($self, grace_seconds=30.0)",
    "TaskManager.is_running": "($self)",
    "TaskManager.get_failed_tasks": "($self, limit=100)",
    "TaskManager.add_autonomous_task": "($self, prompt, execute_at_iso=None, delay_in_seconds=None)",
    "TaskManager.add_tool_task": "($self, tool_name, args_json, execute_at_iso=None, delay_in_seconds=None)",
}


def test_exported_api_is_exactly_what_the_stub_has_to_describe():
    assert sorted(native.__all__) == ["Agent", "AgentMemory", "LLMConfig", "RagEngine", "TaskManager"]

    actual = {}
    for class_name in native.__all__:
        cls = getattr(native, class_name)
        if cls.__text_signature__:
            actual[class_name] = cls.__text_signature__
        for name, member in vars(cls).items():
            if not name.startswith("_"):
                actual[f"{class_name}.{name}"] = getattr(cls, name).__text_signature__
    assert actual == EXPECTED_SIGNATURES

    for class_name in native.__all__:
        cls = getattr(native, class_name)
        assert (cls.__module__, cls.__qualname__) == ("rust_agent_engine._rust_agent_engine", class_name)

    with pytest.raises(TypeError):
        AgentMemory()  # only the in_memory() / redis() factories
    assert isinstance(AgentMemory.in_memory(), AgentMemory)
    assert Agent("A", "SYS", LLMConfig("m", "k", None, "http://127.0.0.1:1/v1"), None).get_active_sessions() == []
