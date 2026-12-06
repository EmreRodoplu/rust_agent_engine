"""Global tool registry for user-defined Python tools.

Design notes (Phase 2):
- Still process-global for CLI simplicity.
- `load_custom_tools` clears previous entries before load (deterministic reloads); a tools
  file that fails to load leaves the previous registry untouched.
- Tool names are validated when the decorator runs (`^[a-zA-Z0-9_-]{1,64}$`, the rule every
  OpenAI-compatible provider and `Agent.register_tool` enforce).
- Two *different* functions under one name are an error. Re-running the same definition
  (notebook cell, module reload, the tools file loaded by `load_custom_tools` AND imported as
  a normal module) replaces the previous entry with a warning.
- Modules next to the tools file that it imports are re-imported on every (re)load, so the
  tools THEY register survive a reload.

`_TOOL_REGISTRY` (name and `Dict[str, Callable]` shape) is read by the native module as a
fallback when a function has no `__tool_name__`; do not rename it.
"""

from __future__ import annotations

import importlib.util
import inspect
import logging
import re
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Set, Union

logger = logging.getLogger("rust_agent_engine.registry")

_TOOL_REGISTRY: Dict[str, Callable] = {}

TOOL_NAME_PATTERN = r"^[a-zA-Z0-9_-]{1,64}$"
_TOOL_NAME_RE = re.compile(TOOL_NAME_PATTERN)


class ToolsFileError(ValueError):
    """The custom tools file exists but could not be loaded (not Python, syntax/import error, ...)."""


def is_valid_tool_name(name: object) -> bool:
    """True when `name` is a string the LLM providers accept as a tool/function name."""
    # `$` would also match before a trailing newline -> fullmatch.
    return isinstance(name, str) and _TOOL_NAME_RE.fullmatch(name) is not None


def validate_tool_name(name: object) -> str:
    """Returns `name` or raises ValueError/TypeError with a message that says what is allowed."""
    if not isinstance(name, str):
        raise TypeError(
            f"Tool name must be a string, got {type(name).__name__}: use @tool(name=\"my_tool\")"
        )
    if not is_valid_tool_name(name):
        raise ValueError(
            f"Invalid tool name {name!r}: only ASCII letters, digits, '_' and '-' are allowed "
            f"(1-64 characters, pattern {TOOL_NAME_PATTERN})"
        )
    return name


def _identity(func: Callable) -> tuple:
    return (getattr(func, "__module__", None), getattr(func, "__qualname__", None))


def _source_file(func: Callable) -> Optional[str]:
    code = getattr(inspect.unwrap(func, stop=lambda f: hasattr(f, "__code__")), "__code__", None)
    filename = getattr(code, "co_filename", None)
    if not filename or filename.startswith("<"):
        return None
    try:
        return str(Path(filename).resolve())
    except OSError:
        return filename


def _same_definition(previous: Callable, func: Callable) -> bool:
    """Is `func` the SAME definition as `previous`, executed again?

    `load_custom_tools` runs the tools file as module ``user_custom_tools_<hash>``, a plain
    ``import custom_tools`` runs it as ``custom_tools``: same file, same function, two module
    names. So the source file + qualified name decide, the module name only when there is no
    source file (REPL, exec).
    """
    qualname = getattr(func, "__qualname__", None)
    if qualname is None or qualname != getattr(previous, "__qualname__", None):
        return False
    file_a, file_b = _source_file(previous), _source_file(func)
    if file_a is not None and file_b is not None:
        return file_a == file_b
    return _identity(previous) == _identity(func) and _identity(func) != (None, None)


def _describe_origin(func: Callable) -> str:
    name = getattr(func, "__qualname__", None) or repr(func)
    origin = _source_file(func) or getattr(func, "__module__", None)
    return f"{name} ({origin})" if origin else str(name)


def _register(name: str, func: Callable) -> Callable:
    if not callable(func):
        raise TypeError(f"@tool(name={name!r}) must decorate a callable, got {type(func).__name__}")
    validate_tool_name(name)

    previous = _TOOL_REGISTRY.get(name)
    if previous is not None and previous is not func:
        if not _same_definition(previous, func):
            raise ValueError(
                f"Duplicate tool name '{name}': already registered by "
                f"{_describe_origin(previous)}, now also used by "
                f"{_describe_origin(func)}. Every @tool needs a unique name."
            )
        logger.warning("Tool '%s' was defined again; the previous definition is replaced", name)

    # The native `Agent.register_tool` reads `__tool_name__` when no explicit name is given, so
    # the YAML, the scheduler and the LLM all agree on the registered name (not on `__name__`).
    other_names = [n for n in _registered_names_of(func) if n != name]
    try:
        if other_names:
            # One function, several names: there is no single answer, so the caller has to
            # choose (parser.py always passes name=... explicitly).
            logger.warning(
                "Function %s is registered under several tool names (%s); "
                "pass name=... to Agent.register_tool to choose one",
                getattr(func, "__qualname__", func),
                ", ".join(sorted(other_names + [name])),
            )
            if hasattr(func, "__tool_name__"):
                delattr(func, "__tool_name__")
        else:
            func.__tool_name__ = name  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        # builtins / bound methods do not take attributes; the registry lookup still works.
        logger.debug("Could not set __tool_name__ on %r", func)

    _TOOL_REGISTRY[name] = func
    logger.debug("Registered tool '%s' -> %s", name, getattr(func, "__name__", func))
    return func


def _registered_names_of(func: Callable) -> List[str]:
    return [n for n, f in _TOOL_REGISTRY.items() if f is func]


def tool(name: Union[str, Callable, None] = None):
    """
    Decorator developers use to register their Python functions with the agent engine.

        @tool(name="greet")     # the LLM, the YAML `name:` and the scheduler all use "greet"
        def hello_world(...): ...

        @tool                   # or @tool(): registered under the function's own name
        def hello_world(...): ...

    The name must match `^[a-zA-Z0-9_-]{1,64}$`; an invalid or duplicate name raises at
    decoration time (i.e. when the tools file is loaded), not at the first LLM request.
    """
    if callable(name) and not isinstance(name, str):
        # bare `@tool` without parentheses
        func = name
        return _register(_default_name(func), func)

    if name is not None:
        validate_tool_name(name)

    def decorator(func: Callable):
        return _register(name if name is not None else _default_name(func), func)

    return decorator


def _default_name(func: Callable) -> str:
    func_name: Optional[str] = getattr(func, "__name__", None)
    if not func_name:
        raise ValueError(f"{func!r} has no __name__; use @tool(name=\"my_tool\")")
    return func_name


def get_tool(name: str) -> Callable:
    """Returns the tool (function) with the given name from the registry."""
    if name not in _TOOL_REGISTRY:
        available = ", ".join(sorted(_TOOL_REGISTRY.keys())) or "(none)"
        raise ValueError(
            f"There is no tool named '{name}'. "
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


# tools file -> names of the modules from its directory that loading it imported
_SIBLING_MODULES: Dict[str, Set[str]] = {}


def _module_file(module: object) -> Optional[str]:
    filename = getattr(module, "__file__", None)
    if not filename:
        return None
    try:
        return str(Path(filename).resolve())
    except OSError:
        return filename


def _new_sibling_modules(modules_before: Set[str], tools_dir: str, tools_module: str) -> Set[str]:
    """Modules imported since `modules_before` whose file lives in (or below) `tools_dir`."""
    found = set()
    for name in set(sys.modules) - modules_before:
        if name == tools_module:
            continue
        filename = _module_file(sys.modules.get(name))
        if filename and Path(tools_dir) in Path(filename).parents:
            found.add(name)
    return found


def _describe_load_error(exc: BaseException) -> str:
    if isinstance(exc, SyntaxError):
        where = f" (line {exc.lineno})" if exc.lineno else ""
        return f"SyntaxError: {exc.msg}{where}"
    return f"{type(exc).__name__}: {exc}"


def load_custom_tools(tools_file_path: str, *, clear: bool = True) -> int:
    """
    Dynamically loads the user's tools file.

    The file's directory is put on `sys.path` (like `python custom_tools.py` would), so
    `from helpers import x` next to the tools file works no matter how the CLI was started.

    Args:
        tools_file_path: Path to custom_tools.py (or equivalent).
        clear: If True (default), wipe previous registry entries first so reloads
               do not accumulate stale tools.

    Returns:
        Number of tools registered after load.

    Raises:
        FileNotFoundError: the path does not exist.
        ToolsFileError (a ValueError): the path is not a loadable Python file, or importing
            it failed (syntax error, missing dependency, invalid/duplicate tool name, ...).
            The registry is left exactly as it was before the call.
    """
    if not isinstance(tools_file_path, (str, Path)) or not str(tools_file_path).strip():
        raise ToolsFileError("No tools file path was given")

    path = Path(tools_file_path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"The file '{tools_file_path}' was not found!")
    if not path.is_file():
        raise ToolsFileError(f"'{tools_file_path}' is not a file (expected a Python file such as custom_tools.py)")

    resolved = path.resolve()
    module_name = f"user_custom_tools_{abs(hash(str(resolved)))}"
    spec = importlib.util.spec_from_file_location(module_name, resolved)
    if spec is None or spec.loader is None:
        raise ToolsFileError(f"'{tools_file_path}' is not a Python file (expected a '.py' file)")

    snapshot = dict(_TOOL_REGISTRY)
    previous_module = sys.modules.get(module_name)
    tools_dir = str(resolved.parent)

    # Modules next to the tools file that an EARLIER load imported (`import mail_tools`). Their
    # @tool decorators only run when the module is executed, and a cached module is not
    # executed again: after the registry was cleared their tools would simply be gone. They
    # are dropped from `sys.modules`, so this load imports (and registers) them afresh.
    siblings = _SIBLING_MODULES.pop(str(resolved), set())
    dropped_siblings = {name: sys.modules.pop(name) for name in siblings if name in sys.modules}

    if clear:
        clear_registry()
    else:
        # Re-loading the same file must not trip over its own previous registrations
        # (whatever module name they were executed under).
        reloaded_files = {str(resolved)} | {
            _module_file(module) for module in dropped_siblings.values()
        }
        for stale in [n for n, f in _TOOL_REGISTRY.items() if _source_file(f) in reloaded_files]:
            del _TOOL_REGISTRY[stale]

    added_to_path = tools_dir not in sys.path
    if added_to_path:
        sys.path.insert(0, tools_dir)

    modules_before = set(sys.modules)
    user_module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = user_module
    try:
        spec.loader.exec_module(user_module)
    except BaseException as exc:
        # Roll back: no half-imported module, no half-filled registry.
        _TOOL_REGISTRY.clear()
        _TOOL_REGISTRY.update(snapshot)
        if previous_module is not None:
            sys.modules[module_name] = previous_module
        else:
            sys.modules.pop(module_name, None)
        # Siblings imported by the failed attempt would be "cached but unregistered" for the
        # next one; the ones from before the attempt come back together with their tools.
        for name in _new_sibling_modules(modules_before, tools_dir, module_name):
            sys.modules.pop(name, None)
        sys.modules.update(dropped_siblings)
        if siblings:
            _SIBLING_MODULES[str(resolved)] = siblings
        if added_to_path:
            try:
                sys.path.remove(tools_dir)
            except ValueError:
                pass
        if not isinstance(exc, Exception):
            raise  # KeyboardInterrupt / SystemExit
        raise ToolsFileError(
            f"Could not load tools file '{tools_file_path}': {_describe_load_error(exc)}"
        ) from exc

    _SIBLING_MODULES[str(resolved)] = _new_sibling_modules(modules_before, tools_dir, module_name)

    count = len(_TOOL_REGISTRY)
    if count == 0:
        logger.warning("%s was loaded but registered no tools (is a function decorated with @tool?)", path)
    logger.info("Loaded %d tool(s) from %s", count, path)
    return count
