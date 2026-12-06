"""Tests for `Agent.register_tool`: naming, schema inference and the tool bridge.

Self-contained: local mock LLM (see _mock_llm.py), no real LLM, no Redis.

Run with:  python -m pytest python/tests/test_tool_bindings.py
"""
import asyncio
import enum
import functools
import importlib.util
import logging
import re
import textwrap
import threading
import time
from typing import Dict, List, Literal, Optional, Union

import pytest
from pydantic import BaseModel

from _mock_llm import MockLLM, tool_call

TOOLS_LOGGER = "rust_agent_engine.tools"


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


def schema_of(llm, agent, func, **register_kwargs):
    """The `parameters` schema the LLM receives for `func`."""
    agent.register_tool(func, **register_kwargs)
    llm.script[:] = [[{"content": "x"}]]
    agent.run("hi", "schema-session")
    name = register_kwargs.get("name") or func.__name__
    return llm.tool_schemas()[name]


_call_counter = iter(range(10**6))


def call(llm, agent, name, args):
    """Lets the mock LLM call tool `name` once; returns the tool message the LLM gets back."""
    llm.script[:] = [[tool_call(name, args)], [{"content": "final"}]]
    assert agent.run("go", f"call-{next(_call_counter)}") == "final"
    return llm.tool_messages()[-1]


# --------------------------------------------------------------------------
# Schema inference
# --------------------------------------------------------------------------


def _load_module(tmp_path, source, name="future_tools"):
    path = tmp_path / f"{name}.py"
    path.write_text(textwrap.dedent(source), encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_string_annotations_are_resolved(llm, tmp_path):
    """`from __future__ import annotations` used to turn every parameter into a string."""
    module = _load_module(
        tmp_path,
        """
        from __future__ import annotations
        from typing import List, Optional

        def fut(count: int, scale: float, ids: List[int], flag: bool = False, ratio: Optional[float] = None):
            "doc"
            return "ok"
        """,
    )
    schema = schema_of(llm, llm.agent(), module.fut)

    assert schema["properties"] == {
        "count": {"type": "integer"},
        "scale": {"type": "number"},
        "ids": {"type": "array", "items": {"type": "integer"}},
        "flag": {"type": "boolean"},
        "ratio": {"type": "number"},
    }
    assert schema["required"] == ["count", "scale", "ids"]


def test_hand_written_string_annotation(llm):
    def tool(n: "int", names: "List[str]" = None):
        return "ok"

    props = schema_of(llm, llm.agent(), tool)["properties"]
    assert props["n"] == {"type": "integer"}
    assert props["names"] == {"type": "array", "items": {"type": "string"}}


class Color(enum.Enum):
    RED = "red"
    BLUE = "blue"


def test_optional_union_containers_literal_and_enum(llm):
    def tool(
        a: Optional[int] = None,
        c: List[int] = None,
        d: Dict[str, float] = None,
        e: Union[int, str] = 1,
        g: Literal["x", "y"] = "x",
        h: Color = Color.RED,
        i: Literal[1, 2] = 1,
    ):
        return "ok"

    props = schema_of(llm, llm.agent(), tool)["properties"]
    assert props["a"] == {"type": "integer"}
    assert props["c"] == {"type": "array", "items": {"type": "integer"}}
    assert props["d"] == {"type": "object", "additionalProperties": {"type": "number"}}
    assert props["e"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}
    assert props["g"] == {"type": "string", "enum": ["x", "y"]}
    assert props["h"] == {"type": "string", "enum": ["red", "blue"]}
    assert props["i"] == {"type": "integer", "enum": [1, 2]}


@pytest.mark.skipif(not hasattr(__import__("types"), "UnionType"), reason="PEP 604 needs Python 3.10+")
def test_pep604_union_and_builtin_generics(llm, tmp_path):
    module = _load_module(
        tmp_path,
        """
        def tool(a: int | None = None, b: list[int] = None, c: dict[str, bool] = None, d: int | str = 1):
            return "ok"
        """,
        name="pep604_tools",
    )
    props = schema_of(llm, llm.agent(), module.tool)["properties"]
    assert props["a"] == {"type": "integer"}
    assert props["b"] == {"type": "array", "items": {"type": "integer"}}
    assert props["c"] == {"type": "object", "additionalProperties": {"type": "boolean"}}
    assert props["d"] == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_bare_list_and_dict_produce_complete_schemas(llm):
    """`{"type": "array"}` without `items` is rejected by OpenAI ("array schema missing items")."""

    def tool(tags: list, options: dict = None, pair: tuple = None):
        return "ok"

    props = schema_of(llm, llm.agent(), tool)["properties"]
    assert props["tags"] == {"type": "array", "items": {"type": "string"}}
    assert props["options"] == {"type": "object", "additionalProperties": True}
    assert props["pair"] == {"type": "array", "items": {"type": "string"}}


def test_var_args_and_kwargs_are_not_parameters(llm):
    def tool(a: int, *args, b: str = "x", **kwargs):
        return "ok"

    schema = schema_of(llm, llm.agent(), tool)
    assert set(schema["properties"]) == {"a", "b"}
    assert schema["required"] == ["a"]


def test_unannotated_parameter_stays_a_string(llm):
    def tool(q, n=3):
        return "ok"

    schema = schema_of(llm, llm.agent(), tool)
    assert schema["properties"] == {"q": {"type": "string"}, "n": {"type": "string"}}
    assert schema["required"] == ["q"]


class Address(BaseModel):
    city: str
    zip_code: int = 0


class Person(BaseModel):
    name: str
    address: Address


def test_pydantic_model_parameter_and_hoisted_defs(llm):
    def tool(person: Person):
        return person

    agent = llm.agent()
    schema = schema_of(llm, agent, tool)

    person = schema["properties"]["person"]
    assert person["type"] == "object"
    assert person["properties"]["address"] == {"$ref": "#/$defs/Address"}
    assert "$defs" not in person, "nested $defs would make the #/$defs/... references dangle"
    assert schema["$defs"]["Address"]["properties"]["zip_code"]["type"] == "integer"

    out = call(llm, agent, "tool", {"person": {"name": "Emre", "address": {"city": "Izmir", "zip_code": "35000"}}})
    assert out == '{"name":"Emre","address":{"city":"Izmir","zip_code":35000}}'


def test_unresolvable_annotation_warns_and_falls_back(llm, caplog):
    def tool(good: "int", bad: "DoesNotExist"):  # noqa: F821
        return "ok"

    with caplog.at_level(logging.WARNING, logger=TOOLS_LOGGER):
        props = schema_of(llm, llm.agent(), tool)["properties"]

    assert props == {"good": {"type": "integer"}, "bad": {"type": "string"}}
    assert any("'bad'" in r.getMessage() and "could not be resolved" in r.getMessage() for r in caplog.records)


def test_callable_object_and_partial(llm):
    class Multiplier:
        def __call__(self, q: int, r: "float" = 1.0):
            return q * r

    def base(n: int, suffix: str = "!"):
        return f"{n}{suffix}"

    agent = llm.agent()
    assert schema_of(llm, agent, Multiplier(), name="multiply")["properties"] == {
        "q": {"type": "integer"},
        "r": {"type": "number"},
    }
    agent.register_tool(functools.partial(base, suffix="?"), name="partial_tool")

    assert call(llm, agent, "multiply", {"q": "3"}) == "3.0"
    assert call(llm, agent, "partial_tool", {"n": "7"}) == "7?"


# --------------------------------------------------------------------------
# Tool names
# --------------------------------------------------------------------------


def test_explicit_name_is_what_the_llm_sees_and_calls(llm):
    """`@tool(name="greet") def hello_world` must be registrable under its registry name."""

    def hello_world(name: str):
        return f"hello {name}"

    agent = llm.agent()
    assert agent.register_tool(hello_world, name="greet") is hello_world

    assert call(llm, agent, "greet", {"name": "Emre"}) == "hello Emre"
    assert list(llm.tool_schemas()) == ["greet"]


def test_tool_name_attribute_is_honoured(llm):
    def hello_world(name: str):
        return f"hello {name}"

    hello_world.__tool_name__ = "greet"
    agent = llm.agent()
    agent.register_tool(hello_world)
    assert call(llm, agent, "greet", {"name": "x"}) == "hello x"

    # an explicit name still wins
    agent.register_tool(hello_world, name="greet2")
    assert call(llm, agent, "greet2", {"name": "y"}) == "hello y"


@pytest.fixture()
def clean_registry():
    from rust_agent_engine import registry

    registry.clear_registry()
    yield registry
    registry.clear_registry()


def test_registry_name_is_used_when_no_name_is_given(llm, clean_registry):
    """`@tool(name="greet") def hello_world`: the YAML, the scheduler and the LLM must agree on "greet"."""

    @clean_registry.tool("greet")
    def hello_world(name: str):
        return f"hello {name}"

    agent = llm.agent()
    agent.register_tool(hello_world)  # exactly what parser.py does
    assert call(llm, agent, "greet", {"name": "Emre"}) == "hello Emre"
    assert list(llm.tool_schemas()) == ["greet"]

    # An ambiguous registration (one function, two registry names) falls back to __name__.
    clean_registry.tool("greet_again")(hello_world)
    other = llm.agent("B")
    other.register_tool(hello_world)
    assert call(llm, other, "hello_world", {"name": "x"}) == "hello x"


def test_yaml_agent_exposes_the_registry_name_to_the_llm(llm, clean_registry, tmp_path):
    """The flow of the original report: tools file + YAML config + create_agent_from_yaml."""
    from rust_agent_engine.parser import create_agent_from_yaml

    tools_file = tmp_path / "custom_tools.py"
    tools_file.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations
            from rust_agent_engine.registry import tool

            @tool(name="greet")
            def hello_world(name: str, times: int = 1) -> str:
                "Greets somebody."
                return " ".join([f"hello {name}"] * times)
            """
        ),
        encoding="utf-8",
    )
    config = tmp_path / "agent_config.yml"
    config.write_text(
        textwrap.dedent(
            f"""
            version: "1.0"
            resources:
              llm_configs:
                - id: "llm"
                  model: "mock"
                  base_url: "{llm.url}"
                  api_key: "k"
              memories:
                - id: "mem"
                  type: "in_memory"
            tools:
              - id: "greeter"
                type: "custom"
                name: "greet"
            agents:
              - name: "A"
                system_prompt: "SYS"
                llm_id: "llm"
                memory_id: "mem"
                tools: ["greeter"]
            """
        ),
        encoding="utf-8",
    )

    clean_registry.load_custom_tools(str(tools_file))
    agent = create_agent_from_yaml(str(config), "A")

    assert call(llm, agent, "greet", {"name": "Emre", "times": "2"}) == "hello Emre hello Emre"
    schema = llm.tool_schemas()["greet"]
    assert schema["properties"] == {"name": {"type": "string"}, "times": {"type": "integer"}}


def test_decorator_form_still_works(llm):
    agent = llm.agent()

    @agent.register_tool
    def ping(x: int = 0) -> str:
        """Ping."""
        return "pong"

    assert ping() == "pong"
    assert call(llm, agent, "ping", {}) == "pong"


def _dosya_olustur(x: str):
    return x


_dosya_olustur.__name__ = "dosya_oluştur"


@pytest.mark.parametrize(
    "func, bad_part",
    [
        (lambda q: q, "<lambda>"),
        (_dosya_olustur, "dosya_oluştur"),
    ],
)
def test_invalid_names_are_rejected_at_registration(llm, func, bad_part):
    agent = llm.agent()
    with pytest.raises(ValueError) as exc:
        agent.register_tool(func)
    assert bad_part in str(exc.value) and "name=" in str(exc.value)

    agent.register_tool(func, name="valid_name")  # and the error message's advice works


@pytest.mark.parametrize("name", ["", "has space", "dot.name", "x" * 65])
def test_invalid_explicit_names(llm, name):
    with pytest.raises(ValueError):
        llm.agent().register_tool(lambda q: q, name=name)


def test_callable_without_name_needs_an_explicit_one(llm):
    class Nameless:
        def __call__(self, q: str):
            return q

    agent = llm.agent()
    with pytest.raises(ValueError, match="name="):
        agent.register_tool(Nameless())
    with pytest.raises(TypeError):
        agent.register_tool(42)


def test_replacing_a_registered_name_is_not_silent(llm, caplog):
    def deco(f):
        def wrapper(*args, **kw):  # no functools.wraps: both tools are called "wrapper"
            return f(*args, **kw)

        return wrapper

    @deco
    def first():
        return 1

    @deco
    def second():
        return 2

    agent = llm.agent()
    with caplog.at_level(logging.WARNING, logger=TOOLS_LOGGER):
        agent.register_tool(first)
        assert not caplog.records
        agent.register_tool(second)

    assert any("'wrapper'" in r.getMessage() and "REPLACED" in r.getMessage() for r in caplog.records)


def test_rag_tool_names_are_valid_and_collisions_are_reported(llm, caplog):
    from rust_agent_engine._rust_agent_engine import RagEngine

    rag = RagEngine(model="m", base_url="http://127.0.0.1:1/v1/embeddings")  # in-memory store, never contacted
    agent = llm.agent()

    for bad in ["", "  padded ", "a:b"]:
        with pytest.raises(ValueError, match="collection"):
            agent.add_rag_tool(rag, bad)

    with caplog.at_level(logging.WARNING, logger=TOOLS_LOGGER):
        agent.add_rag_tool(rag, "Emre_Rodoplu.pdf")
        agent.add_rag_tool(rag, "hr-docs")
        agent.add_rag_tool(rag, "hr_docs")
        assert not caplog.records
        agent.add_rag_tool(rag, "hr_docs", 5)
    assert any("'search_hr_docs'" in r.getMessage() and "REPLACED" in r.getMessage() for r in caplog.records)

    llm.script[:] = [[{"content": "x"}]]
    agent.run("hi", "s")
    names = sorted(llm.tool_schemas())
    assert len(names) == 3 and "search_hr-docs" in names and "search_hr_docs" in names
    assert all(re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", name) for name in names), names


# --------------------------------------------------------------------------
# Per-tool options
# --------------------------------------------------------------------------


def test_timeout_option_and_its_reset(llm):
    def slow(x: int = 0):
        time.sleep(1.0)
        return "slow done"

    agent = llm.agent()
    agent.register_tool(slow, timeout=0.2)
    started = time.monotonic()
    out = call(llm, agent, "slow", {})
    assert "did not finish within 0.2 seconds" in out
    assert time.monotonic() - started < 0.9

    agent.register_tool(slow)  # re-registered without a timeout: back to the default
    assert call(llm, agent, "slow", {}) == "slow done"


@pytest.mark.parametrize("bad", [0, -1, float("nan"), float("inf")])
def test_invalid_timeouts(llm, bad):
    with pytest.raises(ValueError, match="timeout"):
        llm.agent().register_tool(lambda q: q, name="t", timeout=bad)


def _two_calls(name):
    first, second = tool_call(name, {"i": 1}, "call_a", 0), tool_call(name, {"i": 2}, "call_b", 1)
    return [{"tool_calls": first["tool_calls"] + second["tool_calls"]}]


@pytest.mark.parametrize("concurrency_safe, expected_peak", [(None, 2), (False, 1)])
def test_concurrency_safe_option(llm, concurrency_safe, expected_peak):
    lock = threading.Lock()
    state = {"running": 0, "peak": 0}

    def work(i: int):
        with lock:
            state["running"] += 1
            state["peak"] = max(state["peak"], state["running"])
        time.sleep(0.4)
        with lock:
            state["running"] -= 1
        return f"done {i}"

    agent = llm.agent()
    kwargs = {} if concurrency_safe is None else {"concurrency_safe": concurrency_safe}
    agent.register_tool(work, **kwargs)

    llm.script[:] = [_two_calls("work"), [{"content": "final"}]]
    assert agent.run("go", "conc") == "final"
    assert sorted(llm.tool_messages()) == ["done 1", "done 2"]
    assert state["peak"] == expected_peak


# --------------------------------------------------------------------------
# Calling tools: validation, errors, async, results
# --------------------------------------------------------------------------


def test_arguments_are_coerced_to_the_type_hints(llm):
    """Small models send numbers as strings: "12" + "37" used to come back as "1237"."""

    def add_numbers(a: float, b: float) -> str:
        return str(a + b)

    def delete(path: str, force: bool = False):
        return f"force={force!r}"

    agent = llm.agent()
    agent.register_tool(add_numbers)
    agent.register_tool(delete)

    assert call(llm, agent, "add_numbers", {"a": "12", "b": "37"}) == "49.0"
    assert call(llm, agent, "delete", {"path": "/x", "force": "false"}) == "force=False"


def test_explicit_null_for_an_optional_parameter_means_not_given(llm):
    """LLMs send `"prompt": null` for parameters they do not use; that must not cost an error turn."""

    def schedule(action: str, prompt: str = "", retries: int = 3, note: Optional[str] = "n/a"):
        return f"{action}|{prompt!r}|{retries}|{note!r}"

    agent = llm.agent()
    agent.register_tool(schedule)

    out = call(llm, agent, "schedule", {"action": "go", "prompt": None, "retries": None, "note": None})
    assert out == "go|''|3|None"  # `note` accepts None, so None is passed on as given

    out = call(llm, agent, "schedule", {"action": None, "prompt": None})
    assert out.startswith("ERROR: Invalid arguments") and "action" in out  # required: still an error


@pytest.mark.parametrize(
    "args, expected",
    [
        ({"a": "abc", "b": 1}, "a: Input should be a valid number"),
        ({"a": 1}, "b: Missing required argument"),
        ({"a": 1, "b": 2, "zzz": 3}, "zzz: Unexpected keyword argument"),
        ("[1, 2]", "must be a JSON object"),
    ],
)
def test_invalid_arguments_are_reported_as_such_and_the_tool_does_not_run(llm, args, expected):
    ran = []

    def add_numbers(a: float, b: float) -> str:
        ran.append((a, b))
        return str(a + b)

    agent = llm.agent()
    agent.register_tool(add_numbers)
    out = call(llm, agent, "add_numbers", args)

    assert out.startswith("ERROR: Invalid arguments for tool 'add_numbers'")
    assert expected in out
    assert "NOT run" in out and not ran


def test_exception_inside_the_tool_is_not_blamed_on_the_arguments(llm, caplog):
    def query_db(sql: str):
        raise ConnectionError("db is down")

    def buggy(x: int):
        return "a" + x  # TypeError raised by the BODY, not by argument binding

    agent = llm.agent()
    agent.register_tool(query_db)
    agent.register_tool(buggy)

    with caplog.at_level(logging.ERROR, logger=TOOLS_LOGGER):
        out = call(llm, agent, "query_db", {"sql": "select 1"})
    assert out.startswith("ERROR: Tool 'query_db' raised an exception while running: ConnectionError: db is down")
    assert "PYDANTIC" not in out and "Invalid arguments" not in out
    assert any(r.exc_info for r in caplog.records), "the traceback must reach the log"

    out = call(llm, agent, "buggy", {"x": 1})
    assert "raised an exception while running: TypeError" in out
    assert "Invalid arguments" not in out


def test_system_exit_inside_a_tool_is_contained(llm):
    def quitter():
        raise SystemExit(3)

    agent = llm.agent()
    agent.register_tool(quitter)
    assert "raised an exception while running: SystemExit: 3" in call(llm, agent, "quitter", {})


def test_async_tools_are_awaited(llm):
    async def fetch(x: int) -> str:
        await asyncio.sleep(0.01)
        return f"async result {x + 1}"

    async def failing():
        raise KeyError("nope")

    agent = llm.agent()
    agent.register_tool(fetch)
    agent.register_tool(failing)

    assert call(llm, agent, "fetch", {"x": "41"}) == "async result 42"
    assert "raised an exception while running: KeyError" in call(llm, agent, "failing", {})


def test_structured_results_are_json(llm):
    def lookup():
        return {"ok": True, "value": None, "name": "o'k", "ş": [1, (2, 3)]}

    def nothing():
        return None

    def number():
        return 42

    agent = llm.agent()
    for func in (lookup, nothing, number):
        agent.register_tool(func)

    assert call(llm, agent, "lookup", {}) == '{"ok": true, "value": null, "name": "o\'k", "ş": [1, [2, 3]]}'
    assert call(llm, agent, "nothing", {}) == "The tool finished successfully and returned no value."
    assert call(llm, agent, "number", {}) == "42"


def test_integers_beyond_64_bits_are_never_silently_rounded(llm):
    seen = []

    def big(n: int):
        seen.append(n)
        return repr(n)

    agent = llm.agent()
    agent.register_tool(big)

    assert call(llm, agent, "big", '{"n": 18446744073709551615}') == "18446744073709551615"  # u64::MAX: exact

    out = call(llm, agent, "big", '{"n": 123456789012345678901234567890}')
    assert out.startswith("ERROR: Invalid arguments for tool 'big'") and "JSON string" in out
    assert seen == [18446744073709551615], "the tool must not run with a rounded number"

    # ... and following the advice of the error message works and is exact.
    assert call(llm, agent, "big", '{"n": "123456789012345678901234567890"}') == "123456789012345678901234567890"
