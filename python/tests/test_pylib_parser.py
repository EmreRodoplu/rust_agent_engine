"""parser.py: deep validation, ${ENV} interpolation, scheduler/tool lookups, agent factory.

No network beyond the local mock LLM, no Redis (`AgentMemory.redis` connects lazily and the
tests never run such an agent).
"""
import copy
import logging
import textwrap

import pytest

from _mock_llm import MockLLM, tool_call
from rust_agent_engine import parser, registry
from rust_agent_engine.parser import (
    ConfigError,
    collect_config_issues,
    create_agent_from_yaml,
    expand_env_vars,
    get_agent_custom_tool_names,
    get_agent_session_id,
    get_rag_settings,
    get_scheduler_settings,
    load_yaml_config,
    validate_config_deep,
)


@pytest.fixture()
def llm():
    mock = MockLLM()
    yield mock
    mock.close()


@pytest.fixture()
def clean_registry():
    registry.clear_registry()
    parser.clear_rag_cache()
    yield registry
    registry.clear_registry()
    parser.clear_rag_cache()


def base_config():
    return {
        "version": "1.0",
        "resources": {
            "llm_configs": [{"id": "llm", "model": "m", "api_key": "k", "base_url": "http://127.0.0.1:1/v1"}],
            "memories": [{"id": "mem", "type": "in_memory"}],
        },
        "tools": [
            {"id": "greeter", "type": "custom", "name": "greet"},
            {"id": "docs", "type": "rag", "collection": "hr-docs", "limit": 3},
        ],
        "agents": [
            {"name": "A", "system_prompt": "SYS", "llm_id": "llm", "memory_id": "mem", "tools": ["greeter", "docs"]},
            {"name": "B", "system_prompt": "SYS", "llm_id": "llm", "tools": ["docs"]},
        ],
    }


def write_yaml(tmp_path, text, name="agent_config.yml"):
    path = tmp_path / name
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return str(path)


# --------------------------------------------------------------------------- validation


def test_valid_config_has_no_issues():
    errors, warnings = collect_config_issues(base_config(), tools_loaded=False)
    assert errors == []
    # the only remark: custom tools could not be checked without a tools file
    assert len(warnings) == 1 and "No tools file was loaded" in warnings[0]


@pytest.mark.parametrize("bad_root", [None, [], "text", 3])
def test_non_mapping_root_is_an_error_not_a_traceback(bad_root):
    assert validate_config_deep(bad_root) == ["YAML root must be a mapping/object"]


def test_null_sections_are_tolerated_by_validation_and_creation(llm, clean_registry, tmp_path):
    """pypkg-3: `tools:` left empty used to pass `validate` and crash agent creation."""
    path = write_yaml(
        tmp_path,
        f"""
        resources:
          llm_configs:
            - id: llm
              model: mock
              base_url: "{llm.url}"
          memories:
        tools:
        agents:
          - name: A
            system_prompt: SYS
            llm_id: llm
            tools:
        """,
    )
    assert validate_config_deep(load_yaml_config(path)) == []
    agent = create_agent_from_yaml(path, "A")
    llm.script[:] = [[{"content": "hi"}]]
    assert agent.run("hi", "s") == "hi"
    assert get_agent_custom_tool_names(path, "A") == []


def test_duplicate_ids_are_errors():
    config = base_config()
    config["resources"]["llm_configs"].append({"id": "llm", "model": "other"})
    config["resources"]["memories"].append({"id": "mem", "type": "in_memory"})
    config["tools"].append({"id": "docs", "type": "rag", "collection": "x"})
    config["agents"].append(copy.deepcopy(config["agents"][0]))
    errors = validate_config_deep(config)
    assert "Duplicate id 'llm' in resources.llm_configs: ids must be unique" in errors
    assert "Duplicate id 'mem' in resources.memories: ids must be unique" in errors
    assert "Duplicate id 'docs' in tools: ids must be unique" in errors
    assert "Duplicate agent name: 'A'" in errors


@pytest.mark.parametrize(
    "mutate, expected",
    [
        (lambda c: c.update(agents={"name": "A"}), "non-empty 'agents' list"),
        (lambda c: c.update(resources=["x"]), "'resources' must be a mapping"),
        (lambda c: c["resources"].update(llm_configs={"id": "llm"}), "'resources.llm_configs' must be a list"),
        (lambda c: c.update(tools="greeter"), "'tools' must be a list"),
        (lambda c: c["tools"].append("oops"), "tools[2] must be a mapping"),
        (lambda c: c["tools"].append({"type": "custom", "name": "x"}), "tools[2] is missing 'id'"),
        (lambda c: c["tools"].append({"id": ["a"], "type": "custom", "name": "x"}), "'id' must be a string"),
        (lambda c: c["agents"].append("oops"), "agents[2] must be a mapping"),
        (lambda c: c["agents"][0].update(name=123), "'name' must be a string (got int)"),
        (lambda c: c["agents"][0].update(name=""), "agents[0] is missing 'name'"),
        (lambda c: c["agents"][0].update(system_prompt=["a"]), "'system_prompt' must be a string"),
        (lambda c: c["agents"][0].update(session_id=42), "'session_id' must be a string"),
        (lambda c: c["agents"][0].update(tools="greeter"), "'tools' must be a list of tool ids"),
        (lambda c: c["agents"][0].update(tools=["nope"]), "references tool id='nope'"),
        (lambda c: c["agents"][0].update(tools=[["x"]]), "references tool id='['x']'"),
        (lambda c: c["agents"][0].update(llm_id="nope"), "references llm_id='nope'"),
        (lambda c: c["agents"][0].update(llm_id=None), "Agent 'A' is missing 'llm_id'"),
        (lambda c: c["agents"][0].update(memory_id="nope"), "references memory_id='nope'"),
        (lambda c: c["resources"]["llm_configs"][0].update(model=""), "is missing 'model'"),
        (lambda c: c["resources"]["llm_configs"][0].update(api_key=12345), "'api_key' must be a string (got int)"),
        (lambda c: c["resources"]["llm_configs"][0].update(base_url="localhost:1/v1"), "must start with http:// or https://"),
        (lambda c: c["resources"]["llm_configs"][0].update(base_url="", provider="groq"), "unknown provider 'groq'"),
        (lambda c: c["resources"]["memories"][0].update(type="sqlite"), "unknown type 'sqlite'"),
        (lambda c: c["resources"]["memories"][0].update(type="redis_memory", redis_url=""), "should define 'redis_url'"),
        (lambda c: c["resources"]["memories"][0].update(ttl=-1), "'ttl' must be a whole number of seconds >= 0"),
        (lambda c: c["resources"]["memories"][0].update(ttl="60"), "'ttl' must be a whole number"),
        (lambda c: c["resources"]["memories"][0].update(ttl=True), "'ttl' must be a whole number"),
        (lambda c: c["resources"].update(scheduler="redis://x"), "'resources.scheduler' must be a mapping"),
        (lambda c: c["resources"].update(scheduler={"redis_url": 6379}), "'redis_url' must be a string"),
        (lambda c: (c["resources"].update(scheduler={}), c.update(scheduler={})), "'scheduler' is defined twice"),
        (lambda c: c["tools"][0].update(type="plugin"), "unknown type 'plugin'"),
        (lambda c: c["tools"][0].update(name=""), "(custom) is missing 'name'"),
        (lambda c: c["tools"][0].update(name="dosya_oluştur"), "tool name 'dosya_oluştur' is invalid"),
        (lambda c: c["tools"][0].update(name="x" * 65), "is invalid"),
        (lambda c: c["tools"][0].update(timeout=0), "'timeout' must be a number of seconds > 0"),
        (lambda c: c["tools"][0].update(timeout="5"), "'timeout' must be a number"),
        (lambda c: c["tools"][0].update(concurrency_safe="yes"), "'concurrency_safe' must be true or false"),
        (lambda c: c["tools"][1].update(collection=""), "(rag) is missing 'collection'"),
        (lambda c: c["tools"][1].update(collection="a:b"), "'collection' must not contain ':'"),
        (lambda c: c["tools"][1].update(collection=" padded "), "must not start or end with whitespace"),
        (lambda c: c["tools"][1].update(collection="a\tb"), "control characters are not allowed"),
        (lambda c: c["tools"][1].update(collection="ü" * 129), "longer than 256 bytes"),
        (lambda c: c["tools"][1].update(collection=7), "'collection' must be a string (got int)"),
        (lambda c: c["tools"][1].update(limit="3"), "'limit' must be an integer >= 1 (got str)"),
        (lambda c: c["tools"][1].update(limit=0), "'limit' must be >= 1 (got 0)"),
        (lambda c: c["tools"][1].update(limit=True), "'limit' must be an integer"),
        (lambda c: c["tools"][1].update(chunk_size=0), "'chunk_size' must be >= 1"),
        (lambda c: c["tools"][1].update(chunk_size=40), "'chunk_overlap' (50) must be smaller than 'chunk_size' (40)"),
        (lambda c: c["tools"][1].update(chunk_overlap=500), "'chunk_overlap' (500) must be smaller than 'chunk_size' (500)"),
        (lambda c: c["tools"][1].update(base_url="ftp://x"), "must start with http:// or https://"),
    ],
)
def test_wrong_shapes_and_values_give_clear_messages(mutate, expected):
    config = base_config()
    mutate(config)
    errors, _warnings = collect_config_issues(config)  # must not raise
    assert any(expected in e for e in errors), errors


def test_collection_rule_matches_the_engine():
    """Everything validate accepts/rejects must be what `add_rag_tool` accepts/rejects."""
    from rust_agent_engine import Agent, LLMConfig, RagEngine

    rag = RagEngine(model="m", base_url="http://127.0.0.1:1/v1/embeddings")
    for name in ["docs", "hr-docs", "with space", "ünïcode", "x" * 256, "", "  ", " a", "a:b", "a\nb", "x" * 257, "\x7f"]:
        agent = Agent("A", "SYS", LLMConfig("m", "k", None, "http://127.0.0.1:1/v1"))
        try:
            agent.add_rag_tool(rag, name, 3)
            engine_accepts = True
        except ValueError:
            engine_accepts = False
        assert (parser.collection_name_problem(name) is None) == engine_accepts, repr(name)


def test_unknown_keys_are_warnings_with_a_suggestion(caplog):
    config = base_config()
    config["agents"][0]["memroy_id"] = "mem"
    config["resources"]["llm_configs"][0]["modle"] = "x"
    config["tols"] = []
    errors, warnings = collect_config_issues(config, tools_loaded=False)
    assert errors == []
    assert "Agent 'A': unknown key 'memroy_id' is ignored (did you mean 'memory_id'?)" in warnings
    assert "llm_configs id='llm': unknown key 'modle' is ignored (did you mean 'model'?)" in warnings
    assert "top level: unknown key 'tols' is ignored (did you mean 'tools'?)" in warnings

    with caplog.at_level(logging.WARNING, logger="rust_agent_engine.parser"):
        assert validate_config_deep(config) == []
    assert "memroy_id" in caplog.text


def test_unreferenced_entries_are_checked_but_cannot_stop_the_agents():
    """An entry NO agent uses (a draft, a work-in-progress tool type, the rag tool of the old
    `init` template with `collection: ""`) used to be fine; it is reported, as a warning."""
    config = base_config()
    config["tools"].append({"id": "unused", "type": "rag", "collection": "a:b"})
    config["tools"].append({"id": "template_rag", "type": "rag", "collection": ""})
    config["tools"].append({"id": "wip_mcp", "type": "mcp"})
    config["resources"]["llm_configs"].append({"id": "draft"})
    config["resources"]["llm_configs"].append({"id": "experimental", "provider": "groq", "model": "m"})
    config["resources"]["memories"].append({"id": "later", "type": "redis_memory"})
    config["resources"]["memories"].append({"id": "wip_sqlite", "type": "sqlite"})

    errors, warnings = collect_config_issues(config)
    assert errors == []
    for entry in ("tools id='unused'", "tools id='template_rag'", "tools id='wip_mcp'",
                  "llm_configs id='draft'", "llm_configs id='experimental'",
                  "memory id='later'", "memory id='wip_sqlite'"):
        assert any(entry in w and "not used by any agent" in w for w in warnings), entry
    assert validate_config_deep(config) == []

    # ... while the very same problems stay errors as soon as an agent uses the entry
    config["agents"][0]["tools"].append("unused")
    config["agents"][1]["llm_id"] = "draft"
    config["agents"][1]["memory_id"] = "later"
    errors, _ = collect_config_issues(config)
    assert any("tools id='unused'" in e for e in errors)
    assert any("llm_configs id='draft' is missing 'model'" in e for e in errors)
    assert any("memory id='later'" in e for e in errors)
    assert not any("not used by any agent" in e for e in errors)

    # structural problems are errors wherever they are
    config = base_config()
    config["tools"].append({"type": "rag", "collection": "x"})
    assert any("is missing 'id'" in e for e in validate_config_deep(config))


def test_new_timeout_and_concurrency_keys_are_known_and_validated():
    config = base_config()
    config["tools"][1]["embedding_timeout"] = 600
    config["resources"]["scheduler"] = {"max_concurrent_tasks": 4}
    errors, warnings = collect_config_issues(config)
    assert errors == [] and not any("unknown key" in w for w in warnings)
    assert parser.get_scheduler_max_concurrent_tasks(config, "A") == 4
    assert parser.get_rag_settings(config, "hr-docs")["embedding_timeout"] == 600
    config["agents"][0]["scheduler"] = {"max_concurrent_tasks": 2}
    assert parser.get_scheduler_max_concurrent_tasks(config, "A") == 2
    assert parser.get_scheduler_max_concurrent_tasks(config, "B") == 4

    config["tools"][1]["embedding_timeout"] = 0
    config["resources"]["scheduler"] = {"max_concurrent_tasks": 0}
    errors, _ = collect_config_issues(config)
    assert any("'embedding_timeout' must be a number of seconds > 0" in e for e in errors)
    assert any("'max_concurrent_tasks' must be >= 1" in e for e in errors)


def test_registry_check_only_fails_for_tools_an_agent_uses(clean_registry):
    config = base_config()
    config["tools"].append({"id": "unused", "type": "custom", "name": "not_there"})
    errors, warnings = collect_config_issues(config, tools_loaded=True)
    assert any("name='greet' is not registered in the tools file" in e for e in errors)
    assert not any("not_there" in e for e in errors)
    assert any("not_there" in w for w in warnings)

    clean_registry.tool("greet")(lambda name: name)
    errors, _ = collect_config_issues(config, tools_loaded=True)
    assert errors == []


# --------------------------------------------------------------------------- ${ENV} interpolation


def test_env_interpolation(monkeypatch):
    monkeypatch.setenv("PYLIB_KEY", "sk-secret")
    monkeypatch.setenv("PYLIB_EMPTY", "")
    monkeypatch.delenv("PYLIB_UNSET", raising=False)
    data = {
        "a": "${PYLIB_KEY}",
        "b": ["Bearer ${PYLIB_KEY}!", 3, None, True],
        "c": {"d": "${PYLIB_UNSET:-fallback}", "e": "${PYLIB_EMPTY:-used-when-empty}", "f": "${PYLIB_UNSET:-}"},
        "g": "literal $${PYLIB_UNSET} and $5 and $HOME",
        "${PYLIB_UNSET}": "keys are not expanded",
        "h": "${PYLIB_EMPTY}",
        "i": "${PYLIB_UNSET:-http://host:1/v1}",
    }
    original = copy.deepcopy(data)
    assert expand_env_vars(data) == {
        "a": "sk-secret",
        "b": ["Bearer sk-secret!", 3, None, True],
        "c": {"d": "fallback", "e": "used-when-empty", "f": ""},
        "g": "literal ${PYLIB_UNSET} and $5 and $HOME",
        "${PYLIB_UNSET}": "keys are not expanded",
        "h": "",
        "i": "http://host:1/v1",
    }
    assert data == original, "the input must not be modified"


def test_missing_env_var_names_the_variable_and_never_a_value(monkeypatch, tmp_path):
    monkeypatch.setenv("PYLIB_KEY", "sk-very-secret")
    monkeypatch.delenv("PYLIB_MISSING_1", raising=False)
    monkeypatch.delenv("PYLIB_MISSING_2", raising=False)
    path = write_yaml(
        tmp_path,
        """
        resources:
          llm_configs:
            - id: llm
              model: m
              api_key: "${PYLIB_MISSING_1}"
              base_url: "${PYLIB_KEY}${PYLIB_MISSING_2}"
        agents:
          - {name: A, llm_id: llm}
        """,
    )
    with pytest.raises(ConfigError) as excinfo:
        load_yaml_config(path)
    message = str(excinfo.value)
    assert "PYLIB_MISSING_1 (used by resources.llm_configs[0].api_key)" in message
    assert "PYLIB_MISSING_2 (used by resources.llm_configs[0].base_url)" in message
    assert "sk-very-secret" not in message
    # the raw document is still reachable for tooling that must not need the secrets
    assert load_yaml_config(path, expand_env=False)["resources"]["llm_configs"][0]["api_key"] == "${PYLIB_MISSING_1}"


def test_system_prompt_is_free_text_and_never_interpolated(monkeypatch, tmp_path):
    """Prompts contain "${...}" of their own (shell / JS / template examples). They used to make
    EVERY command fail, or leak the value of a variable that happened to be set into the prompt."""
    monkeypatch.setenv("HOME", "/home/somebody")
    monkeypatch.setenv("PYLIB_MODEL", "from-env")
    monkeypatch.delenv("customer_name", raising=False)
    prompt = 'Quote variables like "${file}", use ${HOME}, loop ${files[@]} / ${f%.txt}. Reply: Hello ${customer_name}! $${x}'
    path = write_yaml(
        tmp_path,
        """
        resources:
          llm_configs:
            - {id: llm, model: "${PYLIB_MODEL}", base_url: "http://127.0.0.1:1/v1"}
        agents:
          - name: A
            llm_id: llm
            system_prompt: 'PROMPT'
        """.replace("PROMPT", prompt),
    )
    config = load_yaml_config(path)
    assert config["agents"][0]["system_prompt"] == prompt
    assert config["resources"]["llm_configs"][0]["model"] == "from-env"
    assert collect_config_issues(config)[0] == []

    # only the prompt is exempt; a list / mapping under that key is walked like anything else
    assert expand_env_vars({"system_prompt": ["${PYLIB_MODEL}"], "name": "${PYLIB_MODEL}"}) == {
        "system_prompt": ["from-env"], "name": "from-env",
    }


def test_unset_variable_message_explains_the_escape_and_nested_defaults_are_rejected(monkeypatch):
    monkeypatch.delenv("PYLIB_UNSET", raising=False)
    monkeypatch.delenv("PYLIB_OTHER", raising=False)
    with pytest.raises(ConfigError) as excinfo:
        expand_env_vars({"tools": [{"name": "${PYLIB_UNSET}"}]})
    message = str(excinfo.value)
    assert "PYLIB_UNSET (used by tools[0].name)" in message and "$${" in message

    # "${A:-${B}}" used to produce a literal "${B}" without a word
    with pytest.raises(ConfigError) as excinfo:
        expand_env_vars({"x": "${PYLIB_UNSET:-${PYLIB_OTHER}}"})
    assert "Malformed ${...} reference in: x" in str(excinfo.value)


@pytest.mark.parametrize("bad", ["${}", "${1ABC}", "${A B}", "${VAR:default}", "${VAR-default}"])
def test_malformed_reference_is_an_error_that_does_not_echo_the_text(bad):
    with pytest.raises(ConfigError) as excinfo:
        expand_env_vars({"resources": {"x": f"prefix {bad}"}})
    message = str(excinfo.value)
    assert "Malformed ${...} reference in: resources.x" in message and "$${" in message
    assert "default" not in message.replace("${VAR:-default}", "")


def test_api_key_from_the_environment_reaches_the_llm_config(llm, clean_registry, monkeypatch, tmp_path):
    monkeypatch.setenv("PYLIB_MODEL", "mock-from-env")
    monkeypatch.setenv("PYLIB_URL", llm.url)
    path = write_yaml(
        tmp_path,
        """
        resources:
          llm_configs:
            - id: llm
              model: "${PYLIB_MODEL}"
              api_key: "${PYLIB_API_KEY:-k}"
              base_url: "${PYLIB_URL}"
        agents:
          - {name: A, system_prompt: SYS, llm_id: llm}
        """,
    )
    agent = create_agent_from_yaml(path, "A")
    llm.script[:] = [[{"content": "hi"}]]
    assert agent.run("hi", "s") == "hi"
    assert llm.requests[-1]["model"] == "mock-from-env"


def test_invalid_yaml_is_reported_without_quoting_the_file(tmp_path):
    path = write_yaml(tmp_path, 'resources:\n  api_key: "sk-unterminated-secret\nagents: [\n')
    with pytest.raises(ConfigError) as excinfo:
        load_yaml_config(path)
    assert "Invalid YAML" in str(excinfo.value) and "line" in str(excinfo.value)
    assert "sk-unterminated-secret" not in str(excinfo.value)

    with pytest.raises(ConfigError, match="must be a mapping"):
        load_yaml_config(write_yaml(tmp_path, "- just\n- a list\n", "list.yml"))
    with pytest.raises(FileNotFoundError):
        load_yaml_config(str(tmp_path / "missing.yml"))


# --------------------------------------------------------------------------- lookups used by cli.py


def test_scheduler_settings_default_to_in_memory_and_the_agent_name():
    config = base_config()
    assert get_scheduler_settings(config, "A") == (None, "A")
    assert get_scheduler_settings(config, "B") == (None, "B")
    with pytest.raises(ConfigError, match="Available: A, B"):
        get_scheduler_settings(config, "nope")


def test_scheduler_settings_shared_default_and_agent_override():
    config = base_config()
    config["resources"]["scheduler"] = {"redis_url": " redis://shared:6379 ", "namespace": ""}
    config["agents"][1]["scheduler"] = {"redis_url": "redis://own:6390/2", "namespace": "team-b"}
    assert validate_config_deep(config) == []
    assert get_scheduler_settings(config, "A") == ("redis://shared:6379", "A")
    assert get_scheduler_settings(config, "B") == ("redis://own:6390/2", "team-b")

    # blank override values inherit the shared default
    config["agents"][1]["scheduler"] = {"redis_url": "", "namespace": None}
    assert get_scheduler_settings(config, "B") == ("redis://shared:6379", "B")

    # top-level `scheduler:` is accepted instead of resources.scheduler
    config = base_config()
    config["scheduler"] = {"redis_url": "redis://top:6379", "namespace": "everyone"}
    errors, warnings = collect_config_issues(config)
    assert errors == []
    assert any("all agents share ONE task queue" in w for w in warnings)
    assert get_scheduler_settings(config, "A") == ("redis://top:6379", "everyone")


def test_lookups_accept_a_path(tmp_path, monkeypatch):
    monkeypatch.setenv("PYLIB_SCHED", "redis://from-env:6379")
    path = write_yaml(
        tmp_path,
        """
        resources:
          llm_configs: [{id: llm, model: m}]
          scheduler: {redis_url: "${PYLIB_SCHED}"}
        tools:
          - {id: t1, type: custom, name: greet}
          - {id: t2, type: custom, name: other}
          - {id: t3, type: rag, collection: docs, model: emb, api_key: "", chunk_size: 200, chunk_overlap: 20}
        agents:
          - {name: A, llm_id: llm, session_id: "  my-session ", tools: [t1, t3, t1]}
          - {name: B, llm_id: llm, session_id: "", tools: [t2]}
        """,
    )
    assert get_scheduler_settings(path, "A") == ("redis://from-env:6379", "A")
    assert get_agent_custom_tool_names(path, "A") == ["greet"]
    assert get_agent_custom_tool_names(path, "B") == ["other"]
    assert get_agent_session_id(path, "A") == "my-session"
    assert get_agent_session_id(path, "B") == "cli_session_001"
    assert get_agent_session_id(path, "B", default="d") == "d"
    assert get_rag_settings(path, "docs") == {
        "model": "emb", "base_url": None, "api_key": None, "redis_vectorstore_url": None,
        "chunk_size": 200, "chunk_overlap": 20, "embedding_timeout": None,
    }
    assert set(get_rag_settings(path, "unknown").values()) == {None}


# --------------------------------------------------------------------------- agent factory


def test_rag_cache_key_includes_chunking_and_normalises_blanks(clean_registry):
    a = parser.get_or_create_rag_engine(model="m", base_url="", api_key=None)
    assert parser.get_or_create_rag_engine(model=" m ", base_url=None, api_key="") is a
    assert parser.get_or_create_rag_engine(model="m", chunk_size=500, chunk_overlap=50) is a
    assert parser.get_or_create_rag_engine(model="m", chunk_size=200, chunk_overlap=20) is not a
    assert parser.get_or_create_rag_engine(model="m", chunk_overlap=10) is not a
    with pytest.raises(ValueError):
        parser.get_or_create_rag_engine(model="m", chunk_size=10, chunk_overlap=10)


def test_create_agent_reports_config_problems_as_one_clear_error(clean_registry, tmp_path):
    path = write_yaml(
        tmp_path,
        """
        resources:
          llm_configs:
            - {id: llm}
            - {id: llm, model: second}
        agents:
          - name: A
            system_prompt:
            llm_id: llm
            memroy_id: whatever
        """,
    )
    with pytest.raises(ConfigError) as excinfo:
        create_agent_from_yaml(path, "A")
    message = str(excinfo.value)
    assert message.startswith("Config validation failed:")
    assert "Duplicate id 'llm'" in message and "is missing 'model'" in message

    with pytest.raises(ConfigError, match="Agent 'nope' was not found.*Available: A"):
        create_agent_from_yaml(write_yaml(tmp_path, "resources: {llm_configs: [{id: l, model: m}]}\nagents: [{name: A, llm_id: l}]\n", "ok.yml"), "nope")


def test_blank_strings_mean_not_given_and_custom_tool_options_are_passed(llm, clean_registry, tmp_path):
    """`rust-agent init` writes `base_url: ""` / `model: ""` for the rag tool; the registered
    tool name (not `__name__`) is what the LLM sees; timeout / concurrency_safe reach the binding."""
    import time

    @clean_registry.tool(name="slow-greet")
    def hello_world(name: str) -> str:
        "Greets, slowly."
        time.sleep(1.5)
        return f"hello {name}"

    # The same function under a second name: only an explicit name= keeps this unambiguous.
    clean_registry.tool(name="alias")(hello_world)

    path = write_yaml(
        tmp_path,
        f"""
        resources:
          llm_configs:
            - id: llm
              model: mock
              provider: ""
              api_key: ""
              base_url: "{llm.url}"
          memories:
            - {{id: mem, type: in_memory, ttl: 0}}
        tools:
          - {{id: t, type: custom, name: slow-greet, timeout: 0.2, concurrency_safe: true}}
          - {{id: r, type: rag, collection: hr-docs, limit: 2, model: "", base_url: "", api_key: "", redis_vectorstore_url: "", chunk_size: 300}}
        agents:
          - name: A
            llm_id: llm
            memory_id: mem
            tools: [t, r]
        """,
    )
    agent = create_agent_from_yaml(path, "A")
    llm.script[:] = [[tool_call("slow-greet", {"name": "Emre"})], [{"content": "done"}]]
    assert agent.run("hi", "s") == "done"
    assert sorted(llm.tool_schemas()) == ["search_hr-docs", "slow-greet"]
    (tool_message,) = llm.tool_messages()
    assert "did not finish within 0.2 seconds" in tool_message, tool_message  # YAML `timeout: 0.2`

    # a tool the tools file does not define: clear error naming what is available
    broken = write_yaml(
        tmp_path,
        f"""
        resources: {{llm_configs: [{{id: llm, model: mock, base_url: "{llm.url}"}}]}}
        tools: [{{id: t, type: custom, name: missing_tool}}]
        agents: [{{name: A, llm_id: llm, tools: [t]}}]
        """,
        "broken.yml",
    )
    with pytest.raises(ValueError, match="no tool named 'missing_tool'.*Available: alias, slow-greet"):
        create_agent_from_yaml(broken, "A")


def test_a_loaded_config_can_be_passed_instead_of_a_path(llm, clean_registry):
    config = base_config()
    config["resources"]["llm_configs"][0].update(model="mock", base_url=llm.url)
    config["agents"][0]["tools"] = []
    agent = create_agent_from_yaml(config, "A")
    llm.script[:] = [[{"content": "hi"}]]
    assert agent.run("hi", "s") == "hi"
