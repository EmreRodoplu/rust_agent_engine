"""Central logging setup for CLI and library users (Phase 2).

Two independent log streams exist, both on stderr:

* Python side (`logging`, loggers under ``rust_agent_engine.*``: cli, orchestrator, parser,
  registry, tools) -> configured by :func:`setup_logging`.
* Native side (Rust `tracing`, engine warnings such as retries, pruning, skipped records) ->
  configured ONLY through environment variables that the extension module reads once, when
  ``rust_agent_engine`` is first imported:

    RUST_AGENT_LOG        tracing filter directive, e.g. ``debug`` or ``rust_agent_engine_core=debug``
    RUST_LOG              same, used when RUST_AGENT_LOG is not set
    RUST_AGENT_LOG_LEVEL  DEBUG|INFO|WARNING|ERROR (this package's crates only; default ``warn``)
    RUST_AGENT_LOG_JSON   1|true|yes -> JSON lines

  ``setup_logging(level=...)`` runs after that import, so a level passed programmatically does
  NOT change the native log level: export one of the variables above before starting Python.
"""

from __future__ import annotations

import datetime
import json
import logging
import os
import sys

_LEVELS = {
    "CRITICAL": logging.CRITICAL,
    "FATAL": logging.CRITICAL,
    "ERROR": logging.ERROR,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "INFO": logging.INFO,
    "DEBUG": logging.DEBUG,
    "TRACE": logging.DEBUG,
}


class JsonFormatter(logging.Formatter):
    """One valid JSON object per record (quotes, newlines and non-ASCII text are escaped)."""

    def format(self, record: logging.LogRecord) -> str:
        try:
            message = record.getMessage()
        except Exception:  # bad %-format arguments must not lose the record
            message = f"{record.msg!r} % {record.args!r}"

        payload = {
            "timestamp": datetime.datetime.fromtimestamp(record.created, tz=datetime.timezone.utc)
            .isoformat(timespec="milliseconds")
            .replace("+00:00", "Z"),
            "level": record.levelname,
            "logger": record.name,
            "message": message,
        }
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        elif record.exc_text:
            payload["exc_info"] = record.exc_text
        if record.stack_info:
            payload["stack_info"] = self.formatStack(record.stack_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def setup_logging(level: str | None = None, *, json_logs: bool = False) -> None:
    """
    Configure the ``rust_agent_engine`` logger (Python side only, see the module docstring
    for the native log level).

    Env:
      RUST_AGENT_LOG_LEVEL=DEBUG|INFO|WARNING|ERROR  (default INFO)
      RUST_AGENT_LOG_JSON=1                           (one JSON object per line: timestamp,
                                                       level, logger, message, exc_info)
    """
    resolved = str(level or os.getenv("RUST_AGENT_LOG_LEVEL") or "INFO").strip().upper()
    json_mode = json_logs or os.getenv("RUST_AGENT_LOG_JSON", "").strip().lower() in (
        "1",
        "true",
        "yes",
    )

    root = logging.getLogger("rust_agent_engine")
    root.handlers.clear()
    root.setLevel(_LEVELS.get(resolved, logging.INFO))
    root.propagate = False

    handler = logging.StreamHandler(sys.stderr)
    if json_mode:
        formatter: logging.Formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    handler.setFormatter(formatter)
    root.addHandler(handler)

    if resolved not in _LEVELS:
        root.warning("Unknown log level %r; using INFO (expected DEBUG|INFO|WARNING|ERROR)", resolved)

    for name in (
        "rust_agent_engine.cli",
        "rust_agent_engine.orchestrator",
        "rust_agent_engine.parser",
        "rust_agent_engine.registry",
        "rust_agent_engine.tools",  # tool warnings/errors emitted by the native module
    ):
        logging.getLogger(name).setLevel(root.level)
