"""Global tool registry for user-defined Python tools.

Design notes (Phase 2):
- Still process-global for CLI simplicity.
- `load_custom_tools` clears previous entries before load (deterministic reloads).
- Overwrite of an existing name is allowed but logged as a warning.
"""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from typing import Callable, Dict, List

logger = logging.getLogger("rust_agent_engine.registry")

_TOOL_REGISTRY: Dict[str, Callable] = {}


def tool(name: str):
    """
    Decorator developers use to register their Python functions with the agent engine.
    """

    def decorator(func: Callable):
        if name in _TOOL_REGISTRY:
            logger.warning(
                "Tool '%s' is being overwritten (previous function: %s, new: %s)",
                name,
                getattr(_TOOL_REGISTRY[name], "__name__", "?"),
                getattr(func, "__name__", "?"),
            )
        _TOOL_REGISTRY[name] = func
        logger.debug("Registered tool '%s' -> %s", name, getattr(func, "__name__", func))
        return func

    return decorator


def get_tool(name: str) -> Callable:
    """Returns the tool (function) with the given name from the registry."""
    if name not in _TOOL_REGISTRY:
        available = ", ".join(sorted(_TOOL_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"Error: no tool named '{name}' was found. "
            f"Did you register it with @tool? Available: {available}"
        )
    return _TOOL_REGISTRY[name]


def list_tools() -> List[str]:
    """Return registered tool names (sorted)."""
    return sorted(_TOOL_REGISTRY.keys())


def clear_registry() -> None:
    """Remove all registered tools. Used before reloading a tools file."""
    _TOOL_REGISTRY.clear()
    logger.debug("Tool registry cleared")


def load_custom_tools(tools_file_path: str, *, clear: bool = True) -> int:
    """
    Dynamically loads the user's tools file.

    Args:
        tools_file_path: Path to custom_tools.py (or equivalent).
        clear: If True (default), wipe previous registry entries first so reloads
               do not accumulate stale tools.

    Returns:
        Number of tools registered after load.
    """
    path = Path(tools_file_path)
    if not path.is_file():
        raise FileNotFoundError(f"The file '{tools_file_path}' was not found!")

    if clear:
        clear_registry()

    module_name = f"user_custom_tools_{abs(hash(str(path.resolve())))}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for '{tools_file_path}'")

    user_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = user_module
    spec.loader.exec_module(user_module)

    count = len(_TOOL_REGISTRY)
    logger.info("Loaded %d tool(s) from %s", count, path)
    return count