"""YAML → Agent factory with deep validation, ${ENV} interpolation and RAG engine cache.

Config reference (everything not listed is reported as an unknown key):

    version: "1.0"
    resources:
      llm_configs:   [{id, model, api_key?, provider?, base_url?}]
      memories:      [{id, type: redis_memory|in_memory, redis_url?, ttl?}]
      scheduler:     {redis_url?, namespace?}        # optional, see get_scheduler_settings()
    tools:
      - {id, type: custom, name, timeout?, concurrency_safe?}
      - {id, type: rag, collection, limit?, model?, base_url?, api_key?,
         redis_vectorstore_url?, chunk_size?, chunk_overlap?}
    agents:
      - {name, system_prompt?, llm_id, memory_id?, session_id?, tools?, scheduler?}

String values may reference environment variables: ``${VAR}`` or ``${VAR:-default}``
(``$${`` writes a literal ``${``), so API keys do not have to live in the YAML file.
Empty strings mean "not given" everywhere (the provider/engine default applies).
"""

from __future__ import annotations

import difflib
import logging
import math
import os
import re
import unicodedata
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple, Union

import yaml

from . import Agent, LLMConfig
from .memory import AgentMemory
from .rag import RagEngine
from .registry import get_tool, is_valid_tool_name, list_tools, TOOL_NAME_PATTERN

logger = logging.getLogger("rust_agent_engine.parser")


class ConfigError(ValueError):
    """agent_config.yml is invalid. The message is meant to be shown to the user as it is."""


ConfigSource = Union[str, Path, Dict[str, Any]]

# --------------------------------------------------------------------------- RAG engine cache

DEFAULT_CHUNK_SIZE = 500
DEFAULT_CHUNK_OVERLAP = 50

_RagCacheKey = Tuple[str, str, str, str, int, int, Optional[float]]
_RAG_CACHE: Dict[_RagCacheKey, RagEngine] = {}


def _blank_to_none(value: Optional[str]) -> Optional[str]:
    """YAML `key: ""` means "not given"; the bindings trim surrounding whitespace as well."""
    if value is None:
        return None
    value = str(value).strip()
    return value or None


def _rag_cache_key(
    model: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
    redis_vectorstore_url: Optional[str],
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    embedding_timeout: Optional[float] = None,
) -> _RagCacheKey:
    return (
        _blank_to_none(model) or "",
        _blank_to_none(base_url) or "",
        _blank_to_none(api_key) or "",
        _blank_to_none(redis_vectorstore_url) or "",
        DEFAULT_CHUNK_SIZE if chunk_size is None else chunk_size,
        DEFAULT_CHUNK_OVERLAP if chunk_overlap is None else chunk_overlap,
        None if embedding_timeout is None else float(embedding_timeout),
    )


def get_or_create_rag_engine(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    redis_vectorstore_url: Optional[str] = None,
    chunk_size: Optional[int] = None,
    chunk_overlap: Optional[int] = None,
    embedding_timeout: Optional[float] = None,
) -> RagEngine:
    """Reuse RagEngine instances with identical connection AND chunking settings.

    Blank strings are treated as "not given"; `chunk_size` / `chunk_overlap` are UTF-8 bytes
    (defaults 500 / 50). `embedding_timeout` = seconds for ONE embedding request (default 300).
    """
    key = _rag_cache_key(
        model, base_url, api_key, redis_vectorstore_url, chunk_size, chunk_overlap, embedding_timeout
    )
    if key not in _RAG_CACHE:
        logger.debug(
            "Creating new RagEngine for key=%s",
            (key[0], key[1], bool(key[2]), bool(key[3]), key[4], key[5]),
        )
        _RAG_CACHE[key] = RagEngine(
            model=key[0] or None,
            base_url=key[1] or None,
            api_key=key[2] or None,
            redis_vectorstore_url=key[3] or None,
            chunk_size=key[4],
            chunk_overlap=key[5],
            embedding_timeout=key[6],
        )
    return _RAG_CACHE[key]


def clear_rag_cache() -> None:
    _RAG_CACHE.clear()


# --------------------------------------------------------------------------- ${ENV} interpolation

_ENV_TOKEN = re.compile(r"\$\$\{|\$\{([^}]*)\}")
_ENV_REFERENCE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)(?::-(.*))?", re.DOTALL)

# Free text that is sent to the LLM as it is. It is NEVER interpolated: prompts routinely
# contain "${...}" of their own (shell / JS / template examples), which used to make every
# command fail, or - when a variable of that name happened to be set (HOME, USER, PATH) -
# silently put its value into the prompt that goes to a third-party API.
_ENV_LITERAL_KEYS = frozenset({"system_prompt"})


def _expand_env_in_string(value: str, where: str, missing: List[str], malformed: List[str]) -> str:
    def replace(match: "re.Match[str]") -> str:
        if match.group(0) == "$${":
            return "${"
        reference = _ENV_REFERENCE.fullmatch(match.group(1))
        if reference is None:
            malformed.append(where)
            return ""
        name, default = reference.group(1), reference.group(2)
        if default is not None and "${" in default:
            # "${A:-${B}}": the token ends at the first "}", the result would be a literal "${B}".
            malformed.append(where)
            return ""
        resolved = os.environ.get(name)
        if resolved:  # like the shell's `:-`: unset OR empty -> default
            return resolved
        if default is not None:
            return default
        if resolved is None:
            missing.append(f"{name} (used by {where})")
        return ""

    return _ENV_TOKEN.sub(replace, value)


def expand_env_vars(data: Any) -> Any:
    """Returns a copy of `data` with ``${VAR}`` / ``${VAR:-default}`` expanded in every string
    value (not in mapping keys), EXCEPT the free-text ``system_prompt``, which is never
    touched. ``$${`` is an escaped literal ``${``; a default cannot contain another reference.

    Raises ConfigError naming every variable that is not set and has no default. Values are
    never included in the message.
    """
    missing: List[str] = []
    malformed: List[str] = []

    def walk(node: Any, where: str) -> Any:
        if isinstance(node, str):
            return _expand_env_in_string(node, where or "<root>", missing, malformed) if "$" in node else node
        if isinstance(node, dict):
            return {
                k: v if k in _ENV_LITERAL_KEYS and isinstance(v, str)
                else walk(v, f"{where}.{k}" if where else str(k))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [walk(v, f"{where}[{i}]") for i, v in enumerate(node)]
        return node

    expanded = walk(data, "")
    problems = []
    if missing:
        problems.append(
            "Environment variable(s) not set: " + "; ".join(missing)
            + ". Export them or give a default with ${VAR:-default}; write $${ for a literal '${'."
        )
    if malformed:
        problems.append(
            "Malformed ${...} reference in: " + ", ".join(malformed)
            + ". Expected ${VAR} or ${VAR:-default} (references cannot be nested); "
            "write $${ for a literal '${'."
        )
    if problems:
        raise ConfigError(" ".join(problems))
    return expanded


def load_yaml_config(yaml_path: Union[str, Path], *, expand_env: bool = True) -> dict:
    """Reads the YAML file and (by default) expands ``${ENV_VAR}`` references.

    Raises FileNotFoundError, or ConfigError (a ValueError) for unreadable/invalid YAML and
    for environment variables that are not set.
    """
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    try:
        with open(path, "r", encoding="utf-8") as file:
            data = yaml.safe_load(file)
    except yaml.YAMLError as e:
        # Deliberately not str(e): it quotes the offending line, which may hold a secret.
        mark = getattr(e, "problem_mark", None)
        position = f" (line {mark.line + 1}, column {mark.column + 1})" if mark is not None else ""
        problem = getattr(e, "problem", None) or "could not be parsed"
        raise ConfigError(f"Invalid YAML in '{yaml_path}'{position}: {problem}") from None
    except UnicodeDecodeError as e:
        raise ConfigError(f"'{yaml_path}' is not valid UTF-8 text: {e.reason}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root of '{yaml_path}' must be a mapping/object")
    return expand_env_vars(data) if expand_env else data


def _as_config(config: ConfigSource) -> dict:
    if isinstance(config, dict):
        return config
    return load_yaml_config(config)


# --------------------------------------------------------------------------- validation

_KNOWN_PROVIDERS = ("gemini", "openai", "ollama", "anthropic")
_MEMORY_TYPES = ("redis_memory", "in_memory")

_TOP_KEYS = ("version", "resources", "tools", "agents", "scheduler")
_RESOURCE_KEYS = ("llm_configs", "memories", "scheduler")
_LLM_KEYS = ("id", "model", "api_key", "provider", "base_url")
_MEMORY_KEYS = ("id", "type", "redis_url", "ttl")
_SCHEDULER_KEYS = ("redis_url", "namespace", "max_concurrent_tasks")
_CUSTOM_TOOL_KEYS = ("id", "type", "name", "timeout", "concurrency_safe")
_RAG_TOOL_KEYS = (
    "id", "type", "collection", "limit", "model", "base_url", "api_key",
    "redis_vectorstore_url", "chunk_size", "chunk_overlap", "embedding_timeout",
)
_AGENT_KEYS = ("name", "system_prompt", "llm_id", "memory_id", "session_id", "tools", "scheduler")


def _type_name(value: Any) -> str:
    return "null" if value is None else type(value).__name__


def _is_blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def collection_name_problem(collection: Any) -> Optional[str]:
    """The engine's rule for RAG collection names (`validate_collection_name`); None = valid."""
    if not isinstance(collection, str):
        return f"must be a string (got {_type_name(collection)})"
    if not collection.strip():
        return "must not be empty"
    if collection != collection.strip():
        return "must not start or end with whitespace"
    if len(collection.encode("utf-8")) > 256:
        return "must not be longer than 256 bytes"
    for ch in collection:
        if ch == ":" or unicodedata.category(ch) == "Cc":
            return f"must not contain {ch!r} (':' and control characters are not allowed)"
    return None


class _Validation:
    def __init__(self, tools_loaded: Optional[bool]) -> None:
        self.tools_loaded = tools_loaded
        self.errors: List[str] = []
        self.warnings: List[str] = []

    @contextmanager
    def only_a_warning_unless(self, referenced: bool, what: str) -> Iterator[None]:
        """Problems of an entry NO agent uses cannot break a run: inside this block they are
        reported as warnings. (An unused draft / work-in-progress entry used to be fine, and a
        single one must not stop every agent of the file from starting.)"""
        if referenced:
            yield
            return
        first_new = len(self.errors)
        yield
        demoted = self.errors[first_new:]
        del self.errors[first_new:]
        self.warnings.extend(f"{message} [{what} is not used by any agent: warning only]" for message in demoted)

    def positive_number(self, mapping: dict, key: str, where: str) -> None:
        value = mapping.get(key)
        if value is None:
            return
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if not is_number or not math.isfinite(value) or value <= 0:
            self.errors.append(f"{where}: '{key}' must be a number of seconds > 0")

    # -- small typed accessors: report the problem, return a usable value or None ----------

    def unknown_keys(self, mapping: dict, known: Tuple[str, ...], where: str) -> None:
        for key in mapping:
            if key in known:
                continue
            hint = difflib.get_close_matches(str(key), known, n=1, cutoff=0.6)
            suggestion = f" (did you mean '{hint[0]}'?)" if hint else ""
            self.warnings.append(f"{where}: unknown key '{key}' is ignored{suggestion}")

    def string(self, mapping: dict, key: str, where: str, *, required: bool = False) -> Optional[str]:
        value = mapping.get(key)
        if _is_blank(value):
            if required:
                self.errors.append(f"{where} is missing '{key}'")
            return None
        if not isinstance(value, str):
            self.errors.append(
                f"{where}: '{key}' must be a string (got {_type_name(value)}); put the value in quotes"
            )
            return None
        return value.strip()

    def integer(self, mapping: dict, key: str, where: str, *, minimum: int) -> Optional[int]:
        value = mapping.get(key)
        if value is None:
            return None
        if not _is_int(value):
            self.errors.append(f"{where}: '{key}' must be an integer >= {minimum} (got {_type_name(value)})")
            return None
        if value < minimum:
            self.errors.append(f"{where}: '{key}' must be >= {minimum} (got {value})")
            return None
        return value

    def http_url(self, mapping: dict, key: str, where: str) -> Optional[str]:
        value = self.string(mapping, key, where)
        if value is not None and not value.lower().startswith(("http://", "https://")):
            self.errors.append(f"{where}: '{key}' must start with http:// or https://")
            return None
        return value

    def items_by_id(self, section: Any, where: str) -> Dict[Any, dict]:
        """`[{id: ...}, ...]` -> {id: item}; reports wrong shapes, missing and duplicate ids."""
        result: Dict[Any, dict] = {}
        if section is None:
            return result
        if not isinstance(section, list):
            self.errors.append(f"'{where}' must be a list (got {_type_name(section)})")
            return result
        for idx, item in enumerate(section):
            if not isinstance(item, dict):
                self.errors.append(f"{where}[{idx}] must be a mapping (got {_type_name(item)})")
                continue
            item_id = item.get("id")
            if _is_blank(item_id):
                self.errors.append(f"{where}[{idx}] is missing 'id'")
                continue
            if not (isinstance(item_id, str) or _is_int(item_id)):
                self.errors.append(f"{where}[{idx}]: 'id' must be a string (got {_type_name(item_id)})")
                continue
            if item_id in result:
                self.errors.append(f"Duplicate id '{item_id}' in {where}: ids must be unique")
                continue
            result[item_id] = item
        return result

    # -- sections ---------------------------------------------------------------------------

    def llm_config(self, llm_id: Any, llm: dict) -> None:
        where = f"llm_configs id='{llm_id}'"
        self.unknown_keys(llm, _LLM_KEYS, where)
        self.string(llm, "model", where, required=True)
        self.string(llm, "api_key", where)
        provider = self.string(llm, "provider", where)
        self.http_url(llm, "base_url", where)
        # The engine matches provider names exactly (lower case).
        if provider and _is_blank(llm.get("base_url")) and provider not in _KNOWN_PROVIDERS:
            self.errors.append(
                f"{where}: unknown provider '{provider}' (known: {', '.join(_KNOWN_PROVIDERS)}); "
                "set 'base_url' to use any other OpenAI-compatible endpoint"
            )

    def memory(self, memory_id: Any, mem: dict) -> None:
        where = f"memory id='{memory_id}'"
        self.unknown_keys(mem, _MEMORY_KEYS, where)
        mem_type = mem.get("type")
        if mem_type not in _MEMORY_TYPES:
            self.errors.append(
                f"{where} has unknown type '{mem_type}' (expected {'|'.join(_MEMORY_TYPES)})"
            )
        if mem_type == "redis_memory":
            if _is_blank(mem.get("redis_url")):
                self.errors.append(f"{where} (redis_memory) should define 'redis_url'")
            else:
                self.string(mem, "redis_url", where)  # reports a non-string value
        ttl = mem.get("ttl")
        if ttl is not None and (not _is_int(ttl) or ttl < 0):
            self.errors.append(
                f"{where}: 'ttl' must be a whole number of seconds >= 0 (0 = never expires), "
                f"got {ttl if _is_int(ttl) else _type_name(ttl)}"
            )

    def scheduler(self, section: Any, where: str) -> dict:
        if section is None:
            return {}
        if not isinstance(section, dict):
            self.errors.append(f"'{where}' must be a mapping with redis_url / namespace (got {_type_name(section)})")
            return {}
        self.unknown_keys(section, _SCHEDULER_KEYS, where)
        self.string(section, "redis_url", where)
        self.string(section, "namespace", where)
        self.integer(section, "max_concurrent_tasks", where, minimum=1)
        return section

    def tool(self, tool_id: Any, tool: dict, referenced: bool) -> None:
        where = f"tools id='{tool_id}'"
        ttype = tool.get("type")
        if ttype == "custom":
            self.unknown_keys(tool, _CUSTOM_TOOL_KEYS, where)
            tname = self.string(tool, "name", f"{where} (custom)", required=True)
            if tname is not None:
                if not is_valid_tool_name(tname):
                    self.errors.append(
                        f"{where}: tool name '{tname}' is invalid: only ASCII letters, digits, '_' and '-' "
                        f"are allowed, 1-64 characters ({TOOL_NAME_PATTERN})"
                    )
                elif self.tools_loaded and tname not in list_tools():
                    message = (
                        f"{where} name='{tname}' is not registered in the tools file "
                        f"(available: {', '.join(list_tools()) or 'none'})"
                    )
                    # A tool no agent uses cannot break a run: warn only.
                    (self.errors if referenced else self.warnings).append(message)
            timeout = tool.get("timeout")
            if timeout is not None:
                is_number = isinstance(timeout, (int, float)) and not isinstance(timeout, bool)
                if not is_number or not math.isfinite(timeout) or timeout <= 0:
                    self.errors.append(f"{where}: 'timeout' must be a number of seconds > 0")
            safe = tool.get("concurrency_safe")
            if safe is not None and not isinstance(safe, bool):
                self.errors.append(f"{where}: 'concurrency_safe' must be true or false (got {_type_name(safe)})")
        elif ttype == "rag":
            self.unknown_keys(tool, _RAG_TOOL_KEYS, where)
            if _is_blank(tool.get("collection")):
                self.errors.append(f"{where} (rag) is missing 'collection'")
            else:
                problem = collection_name_problem(tool.get("collection"))
                if problem:
                    self.errors.append(f"{where} (rag): 'collection' {problem}")
            self.integer(tool, "limit", where, minimum=1)
            self.string(tool, "model", where)
            self.http_url(tool, "base_url", where)
            self.string(tool, "api_key", where)
            self.string(tool, "redis_vectorstore_url", where)
            self.positive_number(tool, "embedding_timeout", where)
            size = self.integer(tool, "chunk_size", where, minimum=1)
            overlap = self.integer(tool, "chunk_overlap", where, minimum=0)
            effective_size = size if size is not None else DEFAULT_CHUNK_SIZE
            effective_overlap = overlap if overlap is not None else DEFAULT_CHUNK_OVERLAP
            if (size is not None or overlap is not None) and effective_overlap >= effective_size:
                self.errors.append(
                    f"{where}: 'chunk_overlap' ({effective_overlap}) must be smaller than "
                    f"'chunk_size' ({effective_size})"
                )
        else:
            self.errors.append(f"{where} has unknown type '{ttype}' (expected custom|rag)")

    # -- whole document ---------------------------------------------------------------------

    def run(self, config: Any) -> None:
        if not isinstance(config, dict):
            self.errors.append("YAML root must be a mapping/object")
            return
        self.unknown_keys(config, _TOP_KEYS, "top level")

        agents = config.get("agents")
        if not agents or not isinstance(agents, list):
            self.errors.append("YAML must define a non-empty 'agents' list")
            return

        resources = config.get("resources")
        if resources is None:
            resources = {}
        if not isinstance(resources, dict):
            self.errors.append(f"'resources' must be a mapping (got {_type_name(resources)})")
            resources = {}
        self.unknown_keys(resources, _RESOURCE_KEYS, "resources")

        llm_configs = self.items_by_id(resources.get("llm_configs"), "resources.llm_configs")
        memories = self.items_by_id(resources.get("memories"), "resources.memories")
        tools_section = self.items_by_id(config.get("tools"), "tools")

        def referenced_ids(key: str) -> set:
            ids = set()
            for agent in agents:
                value = agent.get(key) if isinstance(agent, dict) else None
                if isinstance(value, (str, int)) and not isinstance(value, bool):
                    ids.add(value)
            return ids

        used_llms, used_memories = referenced_ids("llm_id"), referenced_ids("memory_id")
        for llm_id, llm in llm_configs.items():
            with self.only_a_warning_unless(llm_id in used_llms, f"llm_configs id='{llm_id}'"):
                self.llm_config(llm_id, llm)
        for memory_id, mem in memories.items():
            with self.only_a_warning_unless(memory_id in used_memories, f"memory id='{memory_id}'"):
                self.memory(memory_id, mem)

        if config.get("scheduler") is not None and resources.get("scheduler") is not None:
            self.errors.append("'scheduler' is defined twice (top level and resources.scheduler): keep one")
        global_scheduler = self.scheduler(resources.get("scheduler"), "resources.scheduler")
        global_scheduler = global_scheduler or self.scheduler(config.get("scheduler"), "scheduler")
        if not _is_blank(global_scheduler.get("namespace")) and len(agents) > 1:
            self.warnings.append(
                "scheduler.namespace is set globally: all agents share ONE task queue and a daemon "
                "runs the other agents' tasks too. Remove it (default = the agent's name) or set "
                "'scheduler.namespace' per agent."
            )

        referenced_tools = set()
        agent_names = set()
        custom_tools_unchecked = False
        for idx, agent in enumerate(agents):
            if not isinstance(agent, dict):
                self.errors.append(f"agents[{idx}] must be a mapping (got {_type_name(agent)})")
                continue

            name = self.string(agent, "name", f"agents[{idx}]", required=True)
            where = f"Agent '{name}'" if name else f"agents[{idx}]"
            self.unknown_keys(agent, _AGENT_KEYS, where)
            if name is not None:
                if name in agent_names:
                    self.errors.append(f"Duplicate agent name: '{name}'")
                agent_names.add(name)

            prompt = agent.get("system_prompt")
            if prompt is None:
                self.warnings.append(f"{where} has no 'system_prompt'; an empty prompt is used")
            elif not isinstance(prompt, str):
                self.errors.append(f"{where}: 'system_prompt' must be a string (got {_type_name(prompt)})")

            llm_id = agent.get("llm_id")
            if _is_blank(llm_id):
                self.errors.append(f"{where} is missing 'llm_id'")
            elif not isinstance(llm_id, (str, int)) or isinstance(llm_id, bool) or llm_id not in llm_configs:
                self.errors.append(
                    f"{where} references llm_id='{llm_id}' which is not defined under resources.llm_configs"
                )

            memory_id = agent.get("memory_id")
            if not _is_blank(memory_id):
                if not isinstance(memory_id, (str, int)) or isinstance(memory_id, bool) or memory_id not in memories:
                    self.errors.append(
                        f"{where} references memory_id='{memory_id}' which is not defined under resources.memories"
                    )

            if "session_id" in agent and not _is_blank(agent.get("session_id")):
                self.string(agent, "session_id", where)

            self.scheduler(agent.get("scheduler"), f"{where}: scheduler")

            agent_tools = agent.get("tools")
            if agent_tools is None:
                agent_tools = []
            if not isinstance(agent_tools, list):
                self.errors.append(f"{where}: 'tools' must be a list of tool ids (got {_type_name(agent_tools)})")
                agent_tools = []
            seen = set()
            for tool_id in agent_tools:
                if not (isinstance(tool_id, str) or _is_int(tool_id)) or tool_id not in tools_section:
                    self.errors.append(
                        f"{where} references tool id='{tool_id}' which is not in the top-level 'tools' section"
                    )
                    continue
                if tool_id in seen:
                    self.warnings.append(f"{where} lists tool id='{tool_id}' more than once")
                seen.add(tool_id)
                referenced_tools.add(tool_id)
                if tools_section[tool_id].get("type") == "custom":
                    custom_tools_unchecked = True

        for tool_id, tool in tools_section.items():
            used = tool_id in referenced_tools
            with self.only_a_warning_unless(used, f"tools id='{tool_id}'"):
                self.tool(tool_id, tool, referenced=used)

        if custom_tools_unchecked and self.tools_loaded is False:
            self.warnings.append(
                "No tools file was loaded: custom tool names could not be checked against @tool registrations"
            )


def collect_config_issues(config: Any, *, tools_loaded: bool = False) -> Tuple[List[str], List[str]]:
    """Deep validation of a loaded config. Returns ``(errors, warnings)``; never raises for bad
    input shapes. Unknown keys (typos such as `memroy_id`) are warnings with a suggestion."""
    validation = _Validation(tools_loaded)
    validation.run(config)
    return validation.errors, validation.warnings


def validate_config_deep(config: dict, *, tools_loaded: bool = False) -> List[str]:
    """
    Deep structural validation of agent_config.yml.
    Returns a list of human-readable error strings (empty => OK). Warnings (unknown keys, ...)
    are logged; use `collect_config_issues` to get them as a list.
    """
    errors, warnings = collect_config_issues(config, tools_loaded=tools_loaded)
    for warning in warnings:
        logger.warning("Config warning: %s", warning)
    return errors


# --------------------------------------------------------------------------- lookups for the CLI


def _dict_items(section: Any) -> List[dict]:
    return [item for item in section if isinstance(item, dict)] if isinstance(section, list) else []


def _find_by_id(section: Any, item_id: Any) -> Optional[dict]:
    for item in _dict_items(section):
        if item.get("id") == item_id:
            return item
    return None


def _resources(config: dict) -> dict:
    resources = config.get("resources")
    return resources if isinstance(resources, dict) else {}


def get_agent_config(config: ConfigSource, agent_name: str) -> dict:
    """The agent's mapping from the (path or loaded) config; ConfigError lists the known names."""
    data = _as_config(config)
    agents = _dict_items(data.get("agents"))
    for agent in agents:
        if agent.get("name") == agent_name:
            return agent
    available = [str(a.get("name")) for a in agents if a.get("name")]
    raise ConfigError(
        f"Agent '{agent_name}' was not found in the YAML file! "
        f"Available: {', '.join(available) or '(none)'}"
    )


def get_scheduler_settings(config: ConfigSource, agent_name: str) -> Tuple[Optional[str], str]:
    """``(redis_url, namespace)`` of the task scheduler for one agent -> AgentOrchestrator.

    YAML (both optional)::

        resources:
          scheduler: {redis_url: "redis://...", namespace: "..."}   # shared default
        agents:
          - name: A
            scheduler: {redis_url: "...", namespace: "..."}         # per-agent override

    `redis_url` None = in-process queue (nothing persisted, tasks run only while the same
    process runs the background engine). `namespace` defaults to the agent's name so every
    agent has its own queue. A top-level ``scheduler:`` is accepted instead of
    ``resources.scheduler``. Blank values mean "not given" (the shared default applies).
    """
    data = _as_config(config)
    agent = get_agent_config(data, agent_name)

    shared = _resources(data).get("scheduler")
    if not isinstance(shared, dict):
        shared = data.get("scheduler")
    layers = [agent.get("scheduler"), shared]

    def pick(key: str) -> Optional[str]:
        for layer in layers:
            if isinstance(layer, dict) and not _is_blank(layer.get(key)):
                return str(layer[key]).strip()
        return None

    return pick("redis_url"), pick("namespace") or agent_name


def get_scheduler_max_concurrent_tasks(config: ConfigSource, agent_name: str) -> Optional[int]:
    """`scheduler.max_concurrent_tasks` (agent override, then the shared default); None = the
    engine's default of 16 tasks at the same time."""
    data = _as_config(config)
    agent = get_agent_config(data, agent_name)
    shared = _resources(data).get("scheduler")
    if not isinstance(shared, dict):
        shared = data.get("scheduler")
    for layer in (agent.get("scheduler"), shared):
        if isinstance(layer, dict) and _is_int(layer.get("max_concurrent_tasks")):
            return layer["max_concurrent_tasks"]
    return None


def get_agent_custom_tool_names(config: ConfigSource, agent_name: str) -> List[str]:
    """Registered names (`@tool(name=...)` == YAML `name:`) of the custom tools assigned to the
    agent, in YAML order. Only these may be registered as background tools of that agent."""
    data = _as_config(config)
    agent = get_agent_config(data, agent_name)
    agent_tools = agent.get("tools")
    names: List[str] = []
    for tool_id in agent_tools if isinstance(agent_tools, list) else []:
        tool = _find_by_id(data.get("tools"), tool_id)
        if tool is None or tool.get("type") != "custom" or _is_blank(tool.get("name")):
            continue
        name = str(tool["name"]).strip()
        if name not in names:
            names.append(name)
    return names


def get_agent_session_id(config: ConfigSource, agent_name: str, default: str = "cli_session_001") -> str:
    """The agent's `session_id` from YAML, or `default` when it is missing/blank."""
    session_id = get_agent_config(config, agent_name).get("session_id")
    return default if _is_blank(session_id) else str(session_id).strip()


def _rag_settings_of(tool: dict) -> Dict[str, Any]:
    def text(key: str) -> Optional[str]:
        value = tool.get(key)
        return None if _is_blank(value) else str(value).strip()

    return {
        "model": text("model"),
        "base_url": text("base_url"),
        "api_key": text("api_key"),
        "redis_vectorstore_url": text("redis_vectorstore_url"),
        "chunk_size": tool.get("chunk_size"),
        "chunk_overlap": tool.get("chunk_overlap"),
        "embedding_timeout": tool.get("embedding_timeout"),
    }


def get_rag_settings(config: ConfigSource, collection: str) -> Dict[str, Any]:
    """Keyword arguments for `get_or_create_rag_engine` of the first rag tool that uses
    `collection` (all None when the collection is not configured), so ingest/status/drop use
    exactly the engine settings the agent will search with."""
    data = _as_config(config)
    for tool in _dict_items(data.get("tools")):
        if tool.get("type") == "rag" and tool.get("collection") == collection:
            return _rag_settings_of(tool)
    return _rag_settings_of({})


# --------------------------------------------------------------------------- agent factory


def create_agent_from_yaml(yaml_path: ConfigSource, target_agent_name: str) -> Agent:
    """Builds the agent (LLM, memory, custom + RAG tools) described in the YAML.

    `yaml_path` is the config path, or an already loaded config (`load_yaml_config`).
    Raises FileNotFoundError / ConfigError / ValueError with messages meant for the user.
    """
    config = _as_config(yaml_path)

    # tools_loaded=None: whether a custom tool is registered is checked below, for THIS agent only.
    validation = _Validation(None)
    validation.run(config)
    for warning in validation.warnings:
        logger.warning("Config warning: %s", warning)
    if validation.errors:
        raise ConfigError("Config validation failed:\n- " + "\n- ".join(validation.errors))

    agent_data = get_agent_config(config, target_agent_name)
    resources = _resources(config)

    llm_id = agent_data.get("llm_id")
    llm_data = _find_by_id(resources.get("llm_configs"), llm_id)
    if not llm_data:
        raise ConfigError(f"LLM configuration '{llm_id}' was not found under resources!")

    memory_id = agent_data.get("memory_id")
    agent_memory = None

    if not _is_blank(memory_id):
        memory_data = _find_by_id(resources.get("memories"), memory_id)
        if not memory_data:
            raise ConfigError(
                f"Memory configuration '{memory_id}' was not found under resources!"
            )

        mem_type = memory_data.get("type")
        if mem_type == "redis_memory":
            try:
                agent_memory = AgentMemory.redis(
                    redis_url=str(memory_data.get("redis_url")).strip(),
                    ttl_seconds=memory_data.get("ttl"),
                )
            except (ConnectionError, ValueError, TypeError, OverflowError) as e:
                raise ConfigError(f"memory id='{memory_id}': {e}") from e
        elif mem_type == "in_memory":
            agent_memory = AgentMemory.in_memory()
        else:
            raise ConfigError(f"Unknown memory type: '{mem_type}'")

    try:
        llm_config = LLMConfig(
            model=str(llm_data.get("model")).strip(),
            api_key=_blank_to_none(llm_data.get("api_key")),
            provider=_blank_to_none(llm_data.get("provider")),
            base_url=_blank_to_none(llm_data.get("base_url")),
        )
    except (ValueError, RuntimeError, TypeError) as e:
        raise ConfigError(f"llm_configs id='{llm_id}': {e}") from e

    ajan = Agent(
        name=target_agent_name,
        system_prompt=agent_data.get("system_prompt") or "",
        config=llm_config,
        memory=agent_memory,
    )

    for tool_id in agent_data.get("tools") or []:
        tool_data = _find_by_id(config.get("tools"), tool_id)
        if tool_data is None:
            raise ConfigError(
                f"Tool referenced by '{tool_id}' was not found in the YAML 'tools' section!"
            )

        if tool_data.get("type") == "custom":
            registered_name = _blank_to_none(tool_data.get("name"))
            if not registered_name:
                raise ConfigError(f"Tool '{tool_id}' (custom) is missing 'name'")
            tool_func = get_tool(registered_name)
            timeout = tool_data.get("timeout")
            try:
                # name=...: the LLM must see the @tool/YAML name, not the function's __name__.
                ajan.register_tool(
                    tool_func,
                    name=registered_name,
                    timeout=None if timeout is None else float(timeout),
                    concurrency_safe=tool_data.get("concurrency_safe"),
                )
            except (ValueError, TypeError) as e:
                raise ConfigError(f"Tool '{tool_id}' (custom, name='{registered_name}'): {e}") from e
            logger.info("Attached custom tool '%s' to agent '%s'", registered_name, target_agent_name)

        elif tool_data.get("type") == "rag":
            collection_name = tool_data.get("collection")
            if _is_blank(collection_name):
                raise ConfigError(f"Tool '{tool_id}' (rag) is missing 'collection'")
            limit_value = tool_data.get("limit")
            if limit_value is None:
                limit_value = 3
            try:
                rag_engine = get_or_create_rag_engine(**_rag_settings_of(tool_data))
                ajan.add_rag_tool(rag_engine, collection_name, limit_value)
            except (ValueError, TypeError, OverflowError) as e:
                raise ConfigError(f"Tool '{tool_id}' (rag): {e}") from e
            logger.info(
                "Attached RAG tool collection='%s' limit=%s to agent '%s'",
                collection_name,
                limit_value,
                target_agent_name,
            )
        else:
            raise ConfigError(
                f"Unknown tool type '{tool_data.get('type')}' for tool id '{tool_id}'"
            )

    return ajan
