"""The native module installs a stderr `tracing` subscriber on import (python/src/lib.rs).

Without it every engine warning (pruning, history sanitising, retries, skipped corrupt
records, ...) is dropped silently. Each case runs in a fresh interpreter because the
subscriber is process-global and configured once, from the environment, at import time.
"""
import json
import os
import subprocess
import sys

# Dropping a collection that does not exist makes the in-memory vector store emit a WARN.
PROBE = (
    "from rust_agent_engine._rust_agent_engine import RagEngine\n"
    "RagEngine(model='m', base_url='http://127.0.0.1:1/v1/embeddings').drop_collection('nope')\n"
)
LOG_VARS = ("RUST_AGENT_LOG", "RUST_LOG", "RUST_AGENT_LOG_LEVEL", "RUST_AGENT_LOG_JSON")


def _stderr(**env):
    clean = {k: v for k, v in os.environ.items() if k not in LOG_VARS}
    clean.update(env)
    done = subprocess.run([sys.executable, "-c", PROBE], env=clean, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert "does not exist" not in done.stdout, "engine logs must go to stderr, not stdout"
    return done.stderr


def test_warnings_are_visible_by_default():
    err = _stderr()
    assert "WARN" in err and "collection 'nope' does not exist" in err


def test_level_can_be_overridden():
    assert "does not exist" not in _stderr(RUST_AGENT_LOG="error")
    assert "does not exist" not in _stderr(RUST_LOG="error")
    assert "does not exist" not in _stderr(RUST_AGENT_LOG_LEVEL="ERROR")
    assert "does not exist" in _stderr(RUST_AGENT_LOG_LEVEL="DEBUG")
    # RUST_AGENT_LOG wins over RUST_LOG.
    assert "does not exist" in _stderr(RUST_AGENT_LOG="warn", RUST_LOG="error")


def test_invalid_filter_falls_back_to_warn():
    err = _stderr(RUST_AGENT_LOG="=====")
    assert "Ignoring invalid log filter" in err
    assert "does not exist" in err


def test_json_output():
    lines = [line for line in _stderr(RUST_AGENT_LOG_JSON="1").splitlines() if line.startswith("{")]
    record = json.loads(lines[-1])
    assert record["level"] == "WARN"
    assert "does not exist" in record["fields"]["message"]
