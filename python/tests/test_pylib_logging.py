"""logging_config.py: JSON mode must emit one valid JSON object per record; package exports."""
import json
import logging
import re

import pytest

from rust_agent_engine import logging_config
from rust_agent_engine.logging_config import JsonFormatter, setup_logging


class _Stderr:
    """Accumulates what pytest captured on stderr (setup_logging() writes to sys.stderr)."""

    def __init__(self, capsys):
        self._capsys = capsys
        self._text = ""

    def getvalue(self):
        self._text += self._capsys.readouterr().err
        return self._text


@pytest.fixture()
def stream(monkeypatch, capsys):
    root = logging.getLogger("rust_agent_engine")
    saved = (list(root.handlers), root.level, root.propagate)
    monkeypatch.delenv("RUST_AGENT_LOG_LEVEL", raising=False)
    monkeypatch.delenv("RUST_AGENT_LOG_JSON", raising=False)
    yield _Stderr(capsys)
    root.handlers[:], root.level, root.propagate = saved[0], saved[1], saved[2]


def records(buffer):
    return [json.loads(line) for line in buffer.getvalue().splitlines()]  # every line must parse


def test_json_mode_escapes_quotes_newlines_and_unicode(stream):
    """pypkg-17: the message used to be pasted into a JSON-looking template unescaped."""
    setup_logging(json_logs=True)
    logging.getLogger("rust_agent_engine.orchestrator").info(
        "[Autonomous Report] task_id=%s response=%s", "t-1", 'He said "hi"\nline2 \\ {"a": 1} çğü'
    )
    (record,) = records(stream)
    assert set(record) == {"timestamp", "level", "logger", "message"}
    assert record["message"] == '[Autonomous Report] task_id=t-1 response=He said "hi"\nline2 \\ {"a": 1} çğü'
    assert record["level"] == "INFO" and record["logger"] == "rust_agent_engine.orchestrator"
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z", record["timestamp"])


def test_json_mode_includes_exc_info_and_survives_bad_format_args(stream):
    setup_logging(json_logs=True)
    logger = logging.getLogger("rust_agent_engine.cli")
    try:
        raise ValueError('bad "value"')
    except ValueError:
        logger.exception("task failed")
    logger.warning("not enough args %s %s", "only-one")
    logger.info("object: %s", object)

    failed, bad_args, _obj = records(stream)
    assert failed["level"] == "ERROR" and failed["message"] == "task failed"
    assert "Traceback (most recent call last)" in failed["exc_info"] and 'ValueError: bad "value"' in failed["exc_info"]
    assert "not enough args" in bad_args["message"] and "only-one" in bad_args["message"]


def test_json_mode_from_the_environment_and_level_handling(stream, monkeypatch):
    monkeypatch.setenv("RUST_AGENT_LOG_JSON", "TRUE")
    monkeypatch.setenv("RUST_AGENT_LOG_LEVEL", "warning")
    setup_logging()
    tools_logger = logging.getLogger("rust_agent_engine.tools")  # warnings of the native module
    tools_logger.info("hidden")
    tools_logger.warning("Tool 'x' has been REPLACED")
    (record,) = records(stream)
    assert record["logger"] == "rust_agent_engine.tools" and record["level"] == "WARNING"

    # an explicit argument wins over the environment; an unknown level is reported, not a crash
    setup_logging(level="debug")
    assert logging.getLogger("rust_agent_engine").level == logging.DEBUG
    setup_logging(level="basicConfig")
    assert logging.getLogger("rust_agent_engine").level == logging.INFO
    assert "Unknown log level" in stream.getvalue()


def test_text_mode_is_unchanged(stream):
    setup_logging()
    logging.getLogger("rust_agent_engine.parser").info("hello")
    assert re.fullmatch(
        r"\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} \| INFO    \| rust_agent_engine\.parser \| hello\n", stream.getvalue()
    )
    assert len(logging.getLogger("rust_agent_engine").handlers) == 1  # repeated setup does not stack handlers


def test_formatter_is_usable_on_its_own():
    record = logging.LogRecord("x", logging.INFO, __file__, 1, "payload %s", ({"k": {1, 2}},), None)
    assert json.loads(JsonFormatter().format(record))["message"] == "payload {'k': {1, 2}}"


def test_native_log_level_is_documented():
    doc = logging_config.__doc__ + setup_logging.__doc__
    for variable in ("RUST_AGENT_LOG", "RUST_LOG", "RUST_AGENT_LOG_LEVEL", "RUST_AGENT_LOG_JSON"):
        assert variable in doc


def test_package_exports():
    import rust_agent_engine
    from rust_agent_engine import _rust_agent_engine as native

    assert rust_agent_engine.__all__ == ["Agent", "AgentMemory", "LLMConfig", "RagEngine", "TaskManager"]
    for name in rust_agent_engine.__all__:
        assert getattr(rust_agent_engine, name) is getattr(native, name)
    from rust_agent_engine.memory import AgentMemory
    from rust_agent_engine.rag import RagEngine

    assert AgentMemory is native.AgentMemory and RagEngine is native.RagEngine
