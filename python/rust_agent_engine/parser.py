"""YAML → Agent factory with deep validation and RAG engine cache (Phase 2)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from . import Agent, LLMConfig
from .memory import AgentMemory
from .rag import RagEngine
from .registry import get_tool, list_tools

logger = logging.getLogger("rust_agent_engine.parser")

_RAG_CACHE: Dict[Tuple[str, str, str, str], RagEngine] = {}


def _rag_cache_key(
    model: Optional[str],
    base_url: Optional[str],
    api_key: Optional[str],
    redis_vectorstore_url: Optional[str],
) -> Tuple[str, str, str, str]:
    return (
        model or "",
        base_url or "",
        api_key or "",
        redis_vectorstore_url or "",
    )


def get_or_create_rag_engine(
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    api_key: Optional[str] = None,
    redis_vectorstore_url: Optional[str] = None,
) -> RagEngine:
    """Reuse RagEngine instances with identical connection settings."""
    key = _rag_cache_key(model, base_url, api_key, redis_vectorstore_url)
    if key not in _RAG_CACHE:
        logger.debug("Creating new RagEngine for key=%s", (model, base_url, bool(api_key)))
        _RAG_CACHE[key] = RagEngine(
            model=model,
            base_url=base_url,
            api_key=api_key,
            redis_vectorstore_url=redis_vectorstore_url,
        )
    return _RAG_CACHE[key]


def clear_rag_cache() -> None:
    _RAG_CACHE.clear()


def load_yaml_config(yaml_path: str) -> dict:
    path = Path(yaml_path)
    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {yaml_path}")
    with open(path, "r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if not isinstance(data, dict):
        raise ValueError("YAML root must be a mapping/object")
    return data


def validate_config_deep(config: dict, *, tools_loaded: bool = False) -> List[str]:
    """
    Deep structural validation of agent_config.yml.
    Returns a list of human-readable error strings (empty => OK).
    """
    errors: List[str] = []

    agents = config.get("agents")
    if not agents or not isinstance(agents, list):
        errors.append("YAML must define a non-empty 'agents' list")
        return errors

    resources = config.get("resources") or {}
    if not isinstance(resources, dict):
        errors.append("'resources' must be a mapping")
        resources = {}

    llm_configs = {
        item.get("id"): item
        for item in (resources.get("llm_configs") or [])
        if isinstance(item, dict) and item.get("id")
    }
    memories = {
        item.get("id"): item
        for item in (resources.get("memories") or [])
        if isinstance(item, dict) and item.get("id")
    }
    tools_section = {
        item.get("id"): item
        for item in (config.get("tools") or [])
        if isinstance(item, dict) and item.get("id")
    }

    agent_names = set()
    for idx, agent in enumerate(agents):
        if not isinstance(agent, dict):
            errors.append(f"agents[{idx}] must be a mapping")
            continue

        name = agent.get("name")
        if not name:
            errors.append(f"agents[{idx}] is missing 'name'")
        elif name in agent_names:
            errors.append(f"Duplicate agent name: '{name}'")
        else:
            agent_names.add(name)

        llm_id = agent.get("llm_id")
        if not llm_id:
            errors.append(f"Agent '{name or idx}' is missing 'llm_id'")
        elif llm_id not in llm_configs:
            errors.append(
                f"Agent '{name}' references llm_id='{llm_id}' which is not defined under resources.llm_configs"
            )
        else:
            llm = llm_configs[llm_id]
            if not llm.get("model"):
                errors.append(f"llm_configs id='{llm_id}' is missing 'model'")

        memory_id = agent.get("memory_id")
        if memory_id:
            if memory_id not in memories:
                errors.append(
                    f"Agent '{name}' references memory_id='{memory_id}' which is not defined under resources.memories"
                )
            else:
                mem = memories[memory_id]
                mem_type = mem.get("type")
                if mem_type not in ("redis_memory", "in_memory"):
                    errors.append(
                        f"memory id='{memory_id}' has unknown type '{mem_type}' "
                        f"(expected redis_memory|in_memory)"
                    )
                if mem_type == "redis_memory" and not mem.get("redis_url"):
                    errors.append(
                        f"memory id='{memory_id}' (redis_memory) should define 'redis_url'"
                    )

        for tool_id in agent.get("tools") or []:
            if tool_id not in tools_section:
                errors.append(
                    f"Agent '{name}' references tool id='{tool_id}' which is not in the top-level 'tools' section"
                )
                continue
            tool = tools_section[tool_id]
            ttype = tool.get("type")
            if ttype == "custom":
                tname = tool.get("name")
                if not tname:
                    errors.append(f"tools id='{tool_id}' (custom) is missing 'name'")
                elif tools_loaded and tname not in list_tools():
                    errors.append(
                        f"tools id='{tool_id}' name='{tname}' is not registered in the tools file "
                        f"(available: {', '.join(list_tools()) or 'none'})"
                    )
            elif ttype == "rag":
                if not tool.get("collection"):
                    errors.append(f"tools id='{tool_id}' (rag) is missing 'collection'")
            else:
                errors.append(
                    f"tools id='{tool_id}' has unknown type '{ttype}' (expected custom|rag)"
                )

    return errors


def create_agent_from_yaml(yaml_path: str, target_agent_name: str) -> Agent:
    config = load_yaml_config(yaml_path)

    deep_errors = validate_config_deep(config, tools_loaded=bool(list_tools()))
    structural = [e for e in deep_errors if "not registered in the tools file" not in e]
    if structural:
        raise ValueError("Config validation failed:\n- " + "\n- ".join(structural))

    agent_data = None
    for a in config.get("agents", []):
        if a.get("name") == target_agent_name:
            agent_data = a
            break

    if not agent_data:
        available = [a.get("name") for a in config.get("agents", []) if a.get("name")]
        raise ValueError(
            f"Agent '{target_agent_name}' was not found in the YAML file! "
            f"Available: {', '.join(available) or '(none)'}"
        )

    llm_id = agent_data.get("llm_id")
    llm_data = None
    for l in config.get("resources", {}).get("llm_configs", []):
        if l.get("id") == llm_id:
            llm_data = l
            break

    if not llm_data:
        raise ValueError(f"LLM configuration '{llm_id}' was not found under resources!")

    memory_id = agent_data.get("memory_id")
    agent_memory = None

    if memory_id:
        memory_data = None
        for m in config.get("resources", {}).get("memories", []):
            if m.get("id") == memory_id:
                memory_data = m
                break

        if not memory_data:
            raise ValueError(
                f"Memory configuration '{memory_id}' was not found under resources!"
            )

        mem_type = memory_data.get("type")
        if mem_type == "redis_memory":
            redis_url = memory_data.get("redis_url", "redis://localhost:6379")
            ttl = memory_data.get("ttl")
            agent_memory = AgentMemory.redis(redis_url=redis_url, ttl_seconds=ttl)
        elif mem_type == "in_memory":
            agent_memory = AgentMemory.in_memory()
        else:
            raise ValueError(f"Unknown memory type: '{mem_type}'")

    model = llm_data.get("model")
    if not model:
        raise ValueError(f"LLM config '{llm_id}' is missing required field 'model'")

    llm_config = LLMConfig(
        model=model,
        api_key=llm_data.get("api_key"),
        provider=llm_data.get("provider"),
        base_url=llm_data.get("base_url"),
    )

    ajan = Agent(
        name=agent_data.get("name"),
        system_prompt=agent_data.get("system_prompt", ""),
        config=llm_config,
        memory=agent_memory,
    )

    yaml_tools = {t.get("id"): t for t in config.get("tools", []) if t.get("id")}

    for tool_id in agent_data.get("tools", []):
        if tool_id not in yaml_tools:
            raise ValueError(
                f"Tool referenced by '{tool_id}' was not found in the YAML 'tools' section!"
            )

        tool_data = yaml_tools[tool_id]

        if tool_data.get("type") == "custom":
            actual_function_name = tool_data.get("name")
            if not actual_function_name:
                raise ValueError(f"Tool '{tool_id}' (custom) is missing 'name'")
            tool_func = get_tool(actual_function_name)
            ajan.register_tool(tool_func)
            logger.info("Attached custom tool '%s' to agent '%s'", actual_function_name, target_agent_name)

        elif tool_data.get("type") == "rag":
            collection_name = tool_data.get("collection")
            if not collection_name:
                raise ValueError(f"Tool '{tool_id}' (rag) is missing 'collection'")
            rag_engine = get_or_create_rag_engine(
                model=tool_data.get("model"),
                base_url=tool_data.get("base_url"),
                api_key=tool_data.get("api_key"),
                redis_vectorstore_url=tool_data.get("redis_vectorstore_url"),
            )
            limit_value = tool_data.get("limit", 3)
            ajan.add_rag_tool(rag_engine, collection_name, limit_value)
            logger.info(
                "Attached RAG tool collection='%s' limit=%s to agent '%s'",
                collection_name,
                limit_value,
                target_agent_name,
            )
        else:
            raise ValueError(
                f"Unknown tool type '{tool_data.get('type')}' for tool id '{tool_id}'"
            )

    return ajan