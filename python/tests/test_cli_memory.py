"""`rust-agent memory list | prune | clear`.

`memory prune` used to die with AttributeError (Agent.prune_memory did not exist). These tests
drive the real binding through the CLI: the config says `in_memory`, and the agent the CLI
builds is replaced by one that shares an in-process AgentMemory with the test, because a
second process could never see an in-memory history.

The full chat -> list -> prune -> clear round trip over Redis only runs when REDIS_TEST_URL
points to a THROW-AWAY server (it only touches `pytest_cli_*` sessions), e.g.

    redis-server --port 6397 --save '' --appendonly no &
    REDIS_TEST_URL=redis://127.0.0.1:6397/ python -m pytest tests/test_cli_memory.py
"""
import os
import re
import uuid

import pytest
import yaml
from typer.testing import CliRunner

from _mock_llm import MockLLM
from rust_agent_engine import cli
from rust_agent_engine._rust_agent_engine import AgentMemory
from rust_agent_engine.registry import clear_registry

runner = CliRunner()
WIDE = {"COLUMNS": "250"}
REDIS_TEST_URL = os.environ.get("REDIS_TEST_URL")


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    yield
    clear_registry()


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


def write_config(tmp_path, llm_url, memory=None, session_id="s1"):
    config = {
        "resources": {
            "llm_configs": [{"id": "llm", "model": "mock-model", "api_key": "k", "base_url": llm_url}],
            "memories": [memory or {"id": "mem", "type": "in_memory"}],
        },
        # A custom tool the agent uses, and NO custom_tools.py anywhere: memory commands must not care.
        "tools": [{"id": "t1", "type": "custom", "name": "hello_world"}],
        "agents": [
            {"name": "A", "system_prompt": "SYS", "llm_id": "llm", "memory_id": "mem",
             "session_id": session_id, "tools": ["t1"]}
        ],
    }
    path = tmp_path / "cfg.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def invoke(*args, stdin=None):
    return runner.invoke(cli.app, list(args), input=stdin, env=WIDE)


def assert_clean_exit(result, code=0):
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)


def tokens(output):
    found = dict(re.findall(r"(Previous|New|Removed) Tokens: (\d+)", output))
    return int(found["Previous"]), int(found["New"]), int(found["Removed"])


@pytest.fixture()
def shared_agent(llm, monkeypatch):
    """The agent the CLI will get, with a history of 6 long turns in session 'long'."""
    agent = llm.agent(memory=AgentMemory.in_memory())
    for i in range(6):
        llm.script.append([{"content": f"answer {i} " + "lorem ipsum dolor sit amet " * 40}])
        agent.run(f"question {i} " + "please explain in detail " * 20, session_id="long")
    monkeypatch.setattr(cli, "create_agent_from_yaml", lambda config, name: agent)
    return agent


# --------------------------------------------------------------------------- prune


def test_prune_reports_token_counts_and_is_idempotent(tmp_path, llm, shared_agent):
    config = write_config(tmp_path, llm.url)

    result = invoke("memory", "prune", "-a", "A", "-s", "long", "-m", "200", "-c", config)
    assert_clean_exit(result)
    assert "Memory was pruned successfully" in result.output
    previous, new, removed = tokens(result.output)
    assert previous > new > 0 and removed == previous - new

    again = invoke("memory", "prune", "--agent", "A", "--session", "long", "--max-tokens", "200", "--config", config)
    assert_clean_exit(again)
    assert "Nothing" in again.output and "Success" not in again.output
    assert tokens(again.output) == (new, new, 0)


def test_prune_below_the_kept_minimum_does_not_claim_the_session_fits(tmp_path, llm, shared_agent):
    config = write_config(tmp_path, llm.url)
    assert_clean_exit(invoke("memory", "prune", "-a", "A", "-s", "long", "-m", "1", "-c", config))

    again = invoke("memory", "prune", "-a", "A", "-s", "long", "-m", "1", "-c", config)
    assert_clean_exit(again)
    previous, new, removed = tokens(again.output)
    assert previous == new > 1 and removed == 0
    assert "Nothing could be pruned" in again.output and "already fits" not in again.output
    assert "always kept" in again.output


def test_prune_with_a_generous_limit_removes_nothing(tmp_path, llm, shared_agent):
    result = invoke("memory", "prune", "-a", "A", "-s", "long", "-m", "1000000", "-c", write_config(tmp_path, llm.url))
    assert_clean_exit(result)
    previous, new, removed = tokens(result.output)
    assert previous == new > 0 and removed == 0


def test_prune_unknown_session_is_an_error_not_a_success(tmp_path, llm, shared_agent):
    result = invoke("memory", "prune", "-a", "A", "-s", "lnog", "-c", write_config(tmp_path, llm.url))
    assert_clean_exit(result, code=1)
    assert "Session 'lnog' was not found" in result.output and "long" in result.output
    assert "Success" not in result.output
    assert "lnog" not in shared_agent.get_active_sessions()  # looking must not create it


@pytest.mark.parametrize("value", ["0", "-5", "many"])
def test_prune_rejects_a_bad_token_limit_before_touching_anything(tmp_path, llm, shared_agent, value):
    result = invoke("memory", "prune", "-a", "A", "-s", "long", "--max-tokens", value, "-c", write_config(tmp_path, llm.url))
    assert_clean_exit(result, code=2)  # usage error, not OverflowError from the binding
    assert "max-tokens" in result.output
    assert "OverflowError" not in result.output


def test_prune_without_tools_file_and_in_memory_config(tmp_path, llm):
    """The real path (nothing replaced): no custom_tools.py, in-process memory -> clear message."""
    result = invoke("memory", "prune", "-a", "A", "-s", "s1", "-c", write_config(tmp_path, llm.url))
    assert_clean_exit(result, code=1)
    assert "in-process memory" in result.output
    assert "Session 's1' was not found" in result.output
    assert "prune_memory" not in result.output and "AttributeError" not in result.output


# --------------------------------------------------------------------------- list / clear


def test_list_shows_sessions_and_needs_no_tools_file(tmp_path, llm, shared_agent):
    llm.script.append([{"content": "x"}])
    shared_agent.run("hi", session_id="[odd] name")  # brackets must survive the rich table
    result = invoke("memory", "list", "-a", "A", "-c", write_config(tmp_path, llm.url))
    assert_clean_exit(result)
    assert "long" in result.output and "[odd] name" in result.output


def test_list_with_nothing_stored(tmp_path, llm):
    result = invoke("memory", "list", "-a", "A", "-c", write_config(tmp_path, llm.url), "-t", "ignored.py")
    assert_clean_exit(result)
    assert "No active memory session" in result.output


def test_clear_asks_first_and_deletes_with_yes(tmp_path, llm, shared_agent):
    config = write_config(tmp_path, llm.url)

    declined = invoke("memory", "clear", "-a", "A", "-s", "long", "-c", config, stdin="n\n")
    assert_clean_exit(declined, code=1)
    assert "Nothing was deleted" in declined.output
    assert "long" in shared_agent.get_active_sessions()

    cleared = invoke("memory", "clear", "-a", "A", "-s", "long", "-c", config, "--yes")
    assert_clean_exit(cleared)
    assert "was cleared" in cleared.output
    assert "long" not in shared_agent.get_active_sessions()

    missing = invoke("memory", "clear", "-a", "A", "-s", "long", "-c", config, "--yes")
    assert_clean_exit(missing, code=1)
    assert "was not found" in missing.output


@pytest.mark.parametrize("command", [("memory", "list"), ("memory", "prune", "-s", "s1"), ("memory", "clear", "-s", "s1", "-y")])
def test_missing_or_broken_config_is_one_line(tmp_path, command):
    result = invoke(*command, "-a", "A", "-c", str(tmp_path / "nope.yml"))
    assert_clean_exit(result, code=1)
    assert "was not found" in result.output

    empty = tmp_path / "empty.yml"
    empty.write_text("", encoding="utf-8")
    result = invoke(*command, "-a", "A", "-c", str(empty))
    assert_clean_exit(result, code=1)
    assert "must be a mapping" in result.output


def test_backend_failure_is_reported_without_traceback(tmp_path, llm):
    # 127.0.0.1:1 is a closed local port: the lazy Redis connection fails on first use.
    memory = {"id": "mem", "type": "redis_memory", "redis_url": "redis://127.0.0.1:1"}
    result = invoke("memory", "list", "-a", "A", "-c", write_config(tmp_path, llm.url, memory=memory))
    assert_clean_exit(result, code=1)
    assert "Memory information could not be read" in result.output


# --------------------------------------------------------------------------- Redis round trip


@pytest.mark.skipif(not REDIS_TEST_URL, reason="REDIS_TEST_URL is not set")
def test_chat_list_prune_clear_round_trip_over_redis(tmp_path, llm):
    session = f"pytest_cli_{uuid.uuid4().hex[:8]}"
    memory = {"id": "mem", "type": "redis_memory", "redis_url": REDIS_TEST_URL, "ttl": 120}
    config = write_config(tmp_path, llm.url, memory=memory, session_id=session)
    # chat needs the agent's custom tool; the memory commands below run without it on purpose
    tools = tmp_path / "tools_for_chat.py"
    tools.write_text(
        "from rust_agent_engine.registry import tool\n\n@tool(name='hello_world')\ndef hello(name: str) -> str:\n"
        "    '''Greets.'''\n    return name\n",
        encoding="utf-8",
    )
    turns = 5
    llm.script = [[{"content": f"answer {i} " + "lorem ipsum dolor sit amet " * 40}] for i in range(turns)]
    stdin = "".join(f"question {i} " + "tell me more " * 20 + "\n" for i in range(turns))

    try:
        chatted = invoke("chat", "-a", "A", "-c", config, "-t", str(tools), stdin=stdin)
        assert_clean_exit(chatted)
        assert len(llm.requests) == turns

        listed = invoke("memory", "list", "-a", "A", "-c", config)
        assert_clean_exit(listed)
        assert session in listed.output

        pruned = invoke("memory", "prune", "-a", "A", "-s", session, "-m", "200", "-c", config)
        assert_clean_exit(pruned)
        previous, new, removed = tokens(pruned.output)
        assert previous > new > 0 and removed > 0
    finally:
        cleared = invoke("memory", "clear", "-a", "A", "-s", session, "-c", config, "-y")
    assert_clean_exit(cleared)
    assert session not in invoke("memory", "list", "-a", "A", "-c", config).output
