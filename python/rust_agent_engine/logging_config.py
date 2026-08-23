"""Central logging setup for CLI and library users (Phase 2)."""

from __future__ import annotations

import logging
import os
import sys


def setup_logging(level: str | None = None, *, json_logs: bool = False) -> None:
    """
    Configure root logger for rust_agent_engine.

    Env:
      RUST_AGENT_LOG_LEVEL=DEBUG|INFO|WARNING|ERROR  (default INFO)
      RUST_AGENT_LOG_JSON=1                           (optional simple key=value style)
    """
    resolved = (level or os.getenv("RUST_AGENT_LOG_LEVEL") or "INFO").upper()
    json_mode = json_logs or os.getenv("RUST_AGENT_LOG_JSON", "").lower() in (
        "1",
        "true",
        "yes",
    )

    root = logging.getLogger("rust_agent_engine")
    root.handlers.clear()
    root.setLevel(getattr(logging, resolved, logging.INFO))
    root.propagate = False

    handler = logging.StreamHandler(sys.stderr)
    if json_mode:
        formatter = logging.Formatter(
            '{"level":"%(levelname)s","logger":"%(name)s","msg":"%(message)s"}'
        )
    else:
        formatter = logging.Formatter(
            "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    handler.setFormatter(formatter)
    root.addHandler(handler)

    for name in (
        "rust_agent_engine.cli",
        "rust_agent_engine.orchestrator",
        "rust_agent_engine.parser",
        "rust_agent_engine.registry",
    ):
        logging.getLogger(name).setLevel(root.level)