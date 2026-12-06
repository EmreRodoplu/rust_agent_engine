"""`rust-agent chat` and the shared bootstrap (cli.load_agent_runtime).

* stdin EOF ends the chat (it used to spin forever), piped input is answered,
* LLM answers / error texts / agent names with "[...]" are printed literally (Rich markup),
* the scheduler comes from the config (no hard-coded Redis), only the agent's own custom
  tools can be scheduled, and chat really runs the tasks it schedules.

In-memory backends and the local mock LLM only; every test runs in an empty temp directory.
"""
import textwrap

import pytest
import yaml
from typer.testing import CliRunner

from _mock_llm import MockLLM, tool_call
from rust_agent_engine import cli
from rust_agent_engine.parser import clear_rag_cache
from rust_agent_engine.registry import clear_registry

runner = CliRunner()
WIDE = {"COLUMNS": "250"}  # rich wraps at 80 columns when stdout is not a terminal


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    """Never pick up an agent_config.yml / custom_tools.py of the directory pytest runs in."""
    monkeypatch.chdir(tmp_path)
    yield
    clear_registry()
    clear_rag_cache()


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


def write_config(tmp_path, llm_url, *, agent="A", tools=None, agent_tools=None, resources=None, agent_extra=None):
    config = {
        "version": "1.0",
        "resources": {
            "llm_configs": [{"id": "llm", "model": "mock-model", "api_key": "k", "base_url": llm_url}],
            "memories": [{"id": "mem", "type": "in_memory"}],
            **(resources or {}),
        },
        "tools": tools or [],
        "agents": [
            {
                "name": agent,
                "system_prompt": "SYS",
                "llm_id": "llm",
                "memory_id": "mem",
                "session_id": "s1",
                "tools": agent_tools or [],
                **(agent_extra or {}),
            }
        ],
    }
    path = tmp_path / "cfg.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def chat(config, stdin, agent="A", extra=()):
    return runner.invoke(cli.app, ["chat", "-a", agent, "-c", config, *extra], input=stdin, env=WIDE)


def assert_clean_exit(result, code=0):
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)


# --------------------------------------------------------------------------- EOF / piped stdin


def test_piped_input_is_answered_and_eof_ends_the_chat(tmp_path, llm, monkeypatch):
    asked = []
    real_ask = cli.Prompt.ask

    def counting_ask(*args, **kwargs):
        asked.append(1)
        assert len(asked) < 20, "chat keeps asking after EOF"
        return real_ask(*args, **kwargs)

    monkeypatch.setattr(cli.Prompt, "ask", counting_ask)
    llm.script = [[{"content": "Hello from the mock"}]]

    result = chat(write_config(tmp_path, llm.url), "hi there\n")

    assert_clean_exit(result)
    assert "Hello from the mock" in result.output
    assert "end of input" in result.output
    assert "Engine error" not in result.output
    assert len(asked) == 2  # the question, then EOF
    assert len(llm.requests) == 1
    assert llm.requests[0]["messages"][-1]["content"].endswith("hi there")


def test_empty_stdin_ends_immediately_without_calling_the_llm(tmp_path, llm):
    result = chat(write_config(tmp_path, llm.url), "")
    assert_clean_exit(result)
    assert "end of input" in result.output
    assert llm.requests == []


def test_exit_command_and_blank_lines(tmp_path, llm):
    result = chat(write_config(tmp_path, llm.url), "\n   \nEXIT\nnever sent\n")
    assert_clean_exit(result)
    assert "Goodbye" in result.output
    assert llm.requests == []


# --------------------------------------------------------------------------- Rich markup


BRACKETS = "Use x = arr[i] and list[int], regex [a-z]+ then [/INST] and [/path/to/file] and [bold]b[/bold] arr[:x:2] end"


def test_llm_answer_with_brackets_is_printed_literally(tmp_path, llm):
    llm.script = [[{"content": BRACKETS}]]
    # lower-case agent name: "[devops]" used to be swallowed as a style tag
    result = chat(write_config(tmp_path, llm.url, agent="devops"), "show me code\n", agent="devops")

    assert_clean_exit(result)
    assert BRACKETS in result.output
    assert "🤖 [devops]:" in result.output
    assert "chatting with [devops]" in result.output
    assert "Engine error" not in result.output


class _FakeMotor:
    uses_redis = False
    namespace = "A"

    def __init__(self):
        self.running = False
        self.calls = []

    def start_background_engine(self):
        self.running = True
        self.calls.append("start")

    def is_running(self):
        return self.running

    def stop_background_engine(self, grace_seconds=30.0):
        self.running = False
        self.calls.append(("stop", grace_seconds))
        return 0


def test_engine_error_with_brackets_is_shown_and_the_chat_continues(tmp_path, llm, monkeypatch):
    class FlakyAgent:
        def __init__(self):
            self.inputs = []

        def run(self, user_input, session_id):
            self.inputs.append(user_input)
            if len(self.inputs) == 1:
                raise RuntimeError("LLM said [/INST] and [red]boom[/red] at items[0]")
            return "second answer"

    agent, motor = FlakyAgent(), _FakeMotor()
    monkeypatch.setattr(cli, "load_agent_runtime", lambda *a, **k: (agent, motor, "s1"))

    result = chat(write_config(tmp_path, llm.url), "first\nsecond\n")

    assert_clean_exit(result)
    assert "Engine error (Rust Core): LLM said [/INST] and [red]boom[/red] at items[0]" in result.output
    assert "second answer" in result.output
    assert len(agent.inputs) == 2
    # the in-process scheduler is started for the chat and stopped when it ends
    assert motor.calls[0] == "start" and motor.calls[-1][0] == "stop"


def test_scheduler_is_stopped_even_when_the_chat_crashes(tmp_path, llm, monkeypatch):
    motor = _FakeMotor()
    monkeypatch.setattr(cli, "load_agent_runtime", lambda *a, **k: (object(), motor, "s1"))

    def broken_ask(*args, **kwargs):
        raise ZeroDivisionError("unexpected")

    monkeypatch.setattr(cli.Prompt, "ask", broken_ask)
    result = chat(write_config(tmp_path, llm.url), "x\n")
    assert isinstance(result.exception, ZeroDivisionError)
    assert motor.running is False


def test_session_option_overrides_the_configured_session(tmp_path, llm, monkeypatch):
    class RecordingAgent:
        sessions = []

        def run(self, user_input, session_id):
            self.sessions.append(session_id)
            return "ok"

    monkeypatch.setattr(cli, "load_agent_runtime", lambda *a, **k: (RecordingAgent(), _FakeMotor(), "s1"))
    config = write_config(tmp_path, llm.url)

    assert_clean_exit(chat(config, "hi\n"))
    result = chat(config, "hi\n", extra=["--session", "fresh [1]"])

    assert_clean_exit(result)
    assert RecordingAgent.sessions == ["s1", "fresh [1]"]
    assert "Active Session ID: fresh [1]" in result.output


# --------------------------------------------------------------------------- bootstrap / scheduler


TOOLS_FILE = """
    from pathlib import Path
    from rust_agent_engine.registry import tool

    @tool(name="note")
    def write_note(text: str) -> str:
        \"\"\"Writes a note.\"\"\"
        Path("note.txt").write_text(text, encoding="utf-8")
        return "written"

    @tool(name="secret_writer")
    def secret_writer(text: str) -> str:
        \"\"\"Not assigned to the agent.\"\"\"
        Path("secret.txt").write_text(text, encoding="utf-8")
        return "written"
"""

TWO_TOOLS = [
    {"id": "t_note", "type": "custom", "name": "note"},
    {"id": "t_secret", "type": "custom", "name": "secret_writer"},
]


def write_tools(tmp_path, name="custom_tools.py"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(TOOLS_FILE), encoding="utf-8")
    return str(path)


def test_runtime_uses_config_scheduler_and_only_the_agents_tools(tmp_path, llm):
    config = write_config(tmp_path, llm.url, tools=TWO_TOOLS, agent_tools=["t_note"])
    agent, motor, session_id = cli.load_agent_runtime("A", config, write_tools(tmp_path))
    try:
        assert session_id == "s1"
        assert motor.uses_redis is False  # no scheduler section -> no Redis, not localhost:6379
        assert motor.namespace == "A"
        assert sorted(motor.tool_registry) == ["note"]  # secret_writer is in the file, not in the agent
        assert motor.is_running() is False
    finally:
        motor.stop_background_engine(1.0)


def test_namespace_and_redis_url_come_from_the_config(tmp_path, llm):
    config = write_config(
        tmp_path,
        llm.url,
        resources={"scheduler": {"redis_url": "redis://:s3cret@127.0.0.1:1/0", "namespace": "shared"}},
        agent_extra={"scheduler": {"namespace": "mine"}},
    )
    with pytest.raises(ConnectionError) as error:  # closed local port: nothing is contacted
        cli.load_agent_runtime("A", config)
    assert "127.0.0.1:1" in str(error.value) and "s3cret" not in str(error.value)

    result = chat(config, "hi\n")
    assert_clean_exit(result, code=1)
    assert "Scheduler Redis is unreachable" in result.output
    assert "s3cret" not in result.output
    assert "Critical" not in result.output and "parser error" not in result.output
    assert llm.requests == []


def test_chat_runs_the_task_it_scheduled_and_rejects_foreign_tools(tmp_path, llm):
    write_tools(tmp_path)  # default ./custom_tools.py is picked up without --tools-file
    config = write_config(tmp_path, llm.url, tools=TWO_TOOLS, agent_tools=["t_note"])
    llm.script = [
        [tool_call("schedule_task", {"action_type": "execute_tool", "tool_name": "secret_writer",
                                     "tool_args": {"text": "x"}, "delay_in_seconds": 0}, call_id="c1")],
        [tool_call("schedule_task", {"action_type": "execute_tool", "tool_name": "note",
                                     "tool_args": {"text": "from the scheduler"}, "delay_in_seconds": 0}, call_id="c2")],
        [{"content": "scheduled"}],
        # The second turn keeps the chat open long enough for the in-process engine to fire.
        {"delay": 2.5, "deltas": [{"content": "still here"}]},
    ]

    result = chat(config, "remind me\nwait\n")

    assert_clean_exit(result)
    assert "in-process queue" in result.output
    tool_messages = llm.tool_messages(2)
    assert "is not a background tool" in tool_messages[0] and "Nothing was scheduled" not in tool_messages[1]
    assert "successfully scheduled" in tool_messages[1]
    assert (tmp_path / "note.txt").read_text(encoding="utf-8") == "from the scheduler"
    assert not (tmp_path / "secret.txt").exists()


# --------------------------------------------------------------------------- expected failures


def test_missing_config_is_one_line_and_exit_1(tmp_path):
    result = chat(str(tmp_path / "nope.yml"), "hi\n")
    assert_clean_exit(result, code=1)
    assert "was not found" in result.output and "rust-agent init" in result.output


def test_missing_tools_file_is_explained(tmp_path, llm):
    config = write_config(tmp_path, llm.url, tools=TWO_TOOLS, agent_tools=["t_note"])

    result = chat(config, "hi\n")  # no ./custom_tools.py, agent needs a custom tool
    assert_clean_exit(result, code=1)
    assert "note" in result.output and "--tools-file" in result.output

    result = chat(config, "hi\n", extra=["-t", "missing_tools.py"])
    assert_clean_exit(result, code=1)
    assert "missing_tools.py" in result.output and "not found" in result.output
    assert llm.requests == []


def test_agent_without_custom_tools_needs_no_tools_file(tmp_path, llm):
    llm.script = [[{"content": "no tools needed"}]]
    result = chat(write_config(tmp_path, llm.url, tools=TWO_TOOLS), "hi\n")
    assert_clean_exit(result)
    assert "no tools needed" in result.output


@pytest.mark.parametrize(
    "content, expected",
    [
        ("", "must be a mapping"),
        ("agents: [", "Invalid YAML"),
        ("agents: []\n", "non-empty 'agents' list"),
        ("resources: {llm_configs: [{id: l, model: m, api_key: '${CLI_TEST_UNSET_VAR}'}]}\nagents: [{name: A, llm_id: l}]\n",
         "CLI_TEST_UNSET_VAR"),
    ],
)
def test_broken_configs_are_one_line_errors(tmp_path, monkeypatch, content, expected):
    monkeypatch.delenv("CLI_TEST_UNSET_VAR", raising=False)
    path = tmp_path / "broken.yml"
    path.write_text(content, encoding="utf-8")
    result = chat(str(path), "hi\n")
    assert_clean_exit(result, code=1)
    assert expected in result.output
    assert "Traceback" not in result.output


def test_unknown_agent_lists_the_available_ones(tmp_path, llm):
    result = chat(write_config(tmp_path, llm.url), "hi\n", agent="Nobody")
    assert_clean_exit(result, code=1)
    assert "Nobody" in result.output and "Available: A" in result.output
