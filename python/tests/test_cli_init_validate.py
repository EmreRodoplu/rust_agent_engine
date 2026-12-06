"""`rust-agent init`, `validate`, `tools list` and the "no raw traceback" rule.

* the init template passes `validate` and builds an agent under the new parser rules,
* expected failures (missing / empty / invalid config, missing tools file, unset env var,
  bad RUST_AGENT_API_WORKERS) are one line + exit code 1,
* emoji output does not crash on a non-UTF-8 stdout (cp1254 / cp1252 consoles and CI logs).

No network, no Redis: the template agent is only constructed, never run.
"""
import os
import subprocess
import sys

import pytest
import yaml
from typer.testing import CliRunner

from rust_agent_engine import cli
from rust_agent_engine.parser import clear_rag_cache, create_agent_from_yaml, load_yaml_config
from rust_agent_engine.registry import clear_registry, load_custom_tools

runner = CliRunner()
WIDE = {"COLUMNS": "250"}


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    yield
    clear_registry()
    clear_rag_cache()


def invoke(*args, env=None):
    return runner.invoke(cli.app, list(args), env={**WIDE, **(env or {})})


def assert_clean_exit(result, code=0):
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)


VALID = {
    "resources": {"llm_configs": [{"id": "llm", "model": "m", "api_key": "k", "base_url": "http://127.0.0.1:1/v1"}]},
    "agents": [{"name": "A", "system_prompt": "SYS", "llm_id": "llm"}],
}


def write_yaml(tmp_path, data, name="cfg.yml"):
    path = tmp_path / name
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- init -> validate


def test_init_template_round_trip(tmp_path, monkeypatch):
    created = invoke("init")
    assert_clean_exit(created)
    template = (tmp_path / "agent_config.yml").read_text(encoding="utf-8")
    assert 'base_url: ""' not in template and 'model: ""' not in template and 'collection: ""' not in template
    assert "${OPENAI_API_KEY}" in template
    assert "not the Python function name" in template

    # The key is not exported yet: a clear one-line error that names the variable.
    unset = invoke("validate")
    assert_clean_exit(unset, code=1)
    assert "OPENAI_API_KEY" in unset.output and "Pass" not in unset.output

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    valid = invoke("validate")
    assert_clean_exit(valid)
    assert "valid (Pass)" in valid.output and "Warning" not in valid.output
    assert "sk-test-not-a-real-key" not in valid.output

    # The template really builds an agent (constructed only: nothing is sent anywhere).
    load_custom_tools(str(tmp_path / "custom_tools.py"))
    agent = create_agent_from_yaml(load_yaml_config(tmp_path / "agent_config.yml"), "System_Assistant")
    assert agent.get_active_sessions() == []

    listed = invoke("tools", "list")
    assert_clean_exit(listed)
    assert "hello_world" in listed.output


def test_init_refuses_to_overwrite(tmp_path):
    (tmp_path / "custom_tools.py").write_text("# mine\n", encoding="utf-8")
    result = invoke("init")
    assert_clean_exit(result, code=1)
    assert (tmp_path / "custom_tools.py").read_text(encoding="utf-8") == "# mine\n"
    assert not (tmp_path / "agent_config.yml").exists()


# --------------------------------------------------------------------------- validate


def test_validate_shows_warnings_and_still_passes(tmp_path):
    data = {**VALID, "agents": [{**VALID["agents"][0], "memroy_id": "typo"}]}
    result = invoke("validate", "-c", write_yaml(tmp_path, data))
    assert_clean_exit(result)
    assert "did you mean 'memory_id'" in result.output
    assert "Pass, 1 warning(s)" in result.output


def test_validate_lists_every_error(tmp_path):
    data = {
        "resources": {"llm_configs": [{"id": "llm", "model": "", "base_url": "ftp://x [/red]"}]},
        "agents": [{"name": "A", "llm_id": "nope"}],
    }
    result = invoke("validate", "-c", write_yaml(tmp_path, data))
    assert_clean_exit(result, code=1)
    assert "Validation failed" in result.output
    assert "missing 'model'" in result.output and "llm_id='nope'" in result.output


@pytest.mark.parametrize(
    "content, expected",
    [(None, "not found"), ("", "must be a mapping"), ("- just\n- a list\n", "must be a mapping"), ("a: [1,\n", "Invalid YAML")],
)
def test_validate_bad_config_files(tmp_path, content, expected):
    path = tmp_path / "cfg.yml"
    if content is not None:
        path.write_text(content, encoding="utf-8")
    result = invoke("validate", "-c", str(path))
    assert_clean_exit(result, code=1)
    assert expected in result.output


def test_validate_tools_file_handling(tmp_path):
    data = {
        **VALID,
        "tools": [{"id": "t", "type": "custom", "name": "greet"}],
        "agents": [{**VALID["agents"][0], "tools": ["t"]}],
    }
    config = write_yaml(tmp_path, data)

    # No tools file at all: the names cannot be checked -> said out loud, not a silent Pass.
    unchecked = invoke("validate", "-c", config)
    assert_clean_exit(unchecked)
    assert "No tools file was loaded" in unchecked.output

    # An explicitly named file that does not exist is an error.
    missing = invoke("validate", "-c", config, "-t", "nope.py")
    assert_clean_exit(missing, code=1)
    assert "nope.py" in missing.output

    broken = tmp_path / "broken_tools.py"
    broken.write_text("def oops(:\n", encoding="utf-8")
    syntax = invoke("validate", "-c", config, "-t", str(broken))
    assert_clean_exit(syntax, code=1)
    assert "SyntaxError" in syntax.output and "line 1" in syntax.output

    (tmp_path / "custom_tools.py").write_text(
        "from rust_agent_engine.registry import tool\n\n@tool(name='other')\ndef other() -> str:\n    '''x'''\n    return 'x'\n",
        encoding="utf-8",
    )
    wrong_name = invoke("validate", "-c", config)  # default ./custom_tools.py is picked up
    assert_clean_exit(wrong_name, code=1)
    assert "name='greet' is not registered" in wrong_name.output


# --------------------------------------------------------------------------- tools list


def test_tools_list_error_paths_and_literal_docstrings(tmp_path):
    missing = invoke("tools", "list")
    assert_clean_exit(missing, code=1)
    assert "custom_tools.py" in missing.output and "not found" in missing.output

    empty = tmp_path / "empty_tools.py"
    empty.write_text("X = 1\n", encoding="utf-8")
    nothing = invoke("tools", "list", "-t", str(empty))
    assert_clean_exit(nothing)  # a warning, not "Error: ... :" + exit 1
    assert "no functions marked with @tool" in nothing.output and "Error" not in nothing.output

    tools = tmp_path / "doc_tools.py"
    tools.write_text(
        "from rust_agent_engine.registry import tool\n\n@tool(name='pick')\ndef pick(items: list) -> str:\n"
        "    '''Returns items[0] or [/none] for list[int].'''\n    return str(items[0])\n",
        encoding="utf-8",
    )
    listed = invoke("tools", "list", "-t", str(tools))
    assert_clean_exit(listed)
    assert "Returns items[0] or [/none] for list[int]." in listed.output


# --------------------------------------------------------------------------- environment


@pytest.mark.parametrize("value, expected", [("abc", 8), ("0", 8), ("-3", 8), ("", 8), ("3", 3)])
def test_api_worker_count_never_raises(monkeypatch, value, expected):
    monkeypatch.setenv("RUST_AGENT_API_WORKERS", value)
    assert cli._api_worker_count() == expected


def test_bad_worker_env_and_non_utf8_stdout_do_not_crash_the_cli(tmp_path):
    config = write_yaml(tmp_path, VALID)
    env = {**os.environ, "PYTHONIOENCODING": "cp1254", "RUST_AGENT_API_WORKERS": "abc", "COLUMNS": "200"}
    env.pop("PYTHONUTF8", None)

    done = subprocess.run(
        [sys.executable, "-m", "rust_agent_engine.cli", "validate", "-c", config],
        cwd=tmp_path, env=env, capture_output=True, timeout=120,
    )

    assert done.returncode == 0, done.stderr.decode("utf-8", "replace")
    assert b"UnicodeEncodeError" not in done.stderr and b"Traceback" not in done.stderr
    assert b"All configurations are valid (Pass)" in done.stdout
