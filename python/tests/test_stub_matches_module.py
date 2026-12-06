"""The hand-written stub `_rust_agent_engine.pyi` and the Readme must describe the built extension exactly.

The package ships `py.typed`, so IDEs and type checkers trust the stub. It used to drift
(`RagEngine.__init__` with a different positional order, a missing `search`, `-> dict` for a
method that returns `str`, `register_tool(tool=...)` instead of `func`). These tests parse the
stub with `ast` and compare it with the compiled module:

* the same classes, the same public members, the same staticmethods,
* per callable the same parameter names, order, kinds and defaults,
* every parameter and return value is annotated,
* the declared return types are what the methods really return (called against local mocks).

The Readme drifted the same way (every `agent.run(...)` example raised `TypeError` because the
required `session_id` was missing), so the last test runs every Python example of `Readme.md`
as written; only the endpoint URLs are pointed at the local mocks.

Self-contained: a local mock LLM / embedding / web server on 127.0.0.1 and in-memory backends.
No Redis, no real API.
"""
import ast
import inspect
import json
import re
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

import rust_agent_engine
import rust_agent_engine._rust_agent_engine as native
from _mock_llm import MockLLM, tool_call

STUB_PATH = Path(rust_agent_engine.__file__).with_name("_rust_agent_engine.pyi")
EMPTY = inspect.Parameter.empty


# --------------------------------------------------------------------------- the stub side


def _stub_tree():
    return ast.parse(STUB_PATH.read_text(encoding="utf-8"), filename=str(STUB_PATH))


def _stub_classes():
    return {node.name: node for node in _stub_tree().body if isinstance(node, ast.ClassDef)}


def _stub_functions(class_node):
    functions = {}
    for node in class_node.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            assert node.name not in functions, f"{class_node.name}.{node.name} is declared twice (overloads are not used)"
            functions[node.name] = node
    return functions


def _decorators(func_node):
    return {ast.unparse(d) for d in func_node.decorator_list}


def _stub_parameters(func_node, drop_first):
    """[(name, kind, default)] in declaration order, defaults as Python values."""
    spec = func_node.args
    positional = list(spec.posonlyargs) + list(spec.args)
    defaults = [EMPTY] * (len(positional) - len(spec.defaults)) + [ast.literal_eval(d) for d in spec.defaults]
    params = []
    for index, (arg, default) in enumerate(zip(positional, defaults)):
        kind = inspect.Parameter.POSITIONAL_ONLY if index < len(spec.posonlyargs) else inspect.Parameter.POSITIONAL_OR_KEYWORD
        params.append((arg.arg, kind, default))
    if spec.vararg:
        params.append((spec.vararg.arg, inspect.Parameter.VAR_POSITIONAL, EMPTY))
    for arg, default in zip(spec.kwonlyargs, spec.kw_defaults):
        params.append((arg.arg, inspect.Parameter.KEYWORD_ONLY, EMPTY if default is None else ast.literal_eval(default)))
    if spec.kwarg:
        params.append((spec.kwarg.arg, inspect.Parameter.VAR_KEYWORD, EMPTY))
    if drop_first:
        assert params and params[0][0] in ("self", "cls"), f"{func_node.name}: the first parameter must be self"
        params = params[1:]
    return params


# --------------------------------------------------------------------------- the module side


def _runtime_members(cls):
    return {name: member for name, member in vars(cls).items() if not name.startswith("_")}


def _runtime_parameters(obj, drop_self):
    params = list(inspect.signature(obj).parameters.values())
    if drop_self:
        assert params[0].name == "self"
        params = params[1:]
    return [(p.name, p.kind, p.default) for p in params]


def _typed(params):
    """30 == 30.0 and 1 == True in Python: compare the default's type as well."""
    return [(name, kind, type(default).__name__, default) for name, kind, default in params]


def _callables():
    """[(label, stub function node, stub params, runtime params)] for every callable of the module."""
    stub_classes = _stub_classes()
    rows = []
    for class_name in native.__all__:
        cls = getattr(native, class_name)
        functions = _stub_functions(stub_classes[class_name])
        if cls.__text_signature__:
            node = functions["__init__"]
            rows.append((class_name, node, _stub_parameters(node, drop_first=True), _runtime_parameters(cls, drop_self=False)))
        for name, member in _runtime_members(cls).items():
            node = functions[name]
            static = isinstance(member, staticmethod)
            rows.append(
                (
                    f"{class_name}.{name}",
                    node,
                    _stub_parameters(node, drop_first=not static),
                    _runtime_parameters(getattr(cls, name), drop_self=not static),
                )
            )
    return rows


# --------------------------------------------------------------------------- structure


def test_stub_declares_exactly_the_exported_classes():
    tree = _stub_tree()
    assert sorted(_stub_classes()) == sorted(native.__all__)

    # Nothing public next to the classes: the module has no functions or constants.
    runtime_public = sorted(name for name in dir(native) if not name.startswith("_"))
    assert runtime_public == sorted(native.__all__)
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pytest.fail(f"the stub declares a module level function {node.name!r}; the module has none")
        if isinstance(node, ast.Assign):
            for target in node.targets:
                name = ast.unparse(target)
                if name == "__all__":
                    assert ast.literal_eval(node.value) == list(native.__all__)
                else:
                    assert name.startswith("_"), f"public module level name {name!r} does not exist in the module"
        if isinstance(node, ast.AnnAssign):
            pytest.fail(f"unexpected module level annotation {ast.unparse(node)!r}")

    # The package re-exports the same classes.
    assert sorted(rust_agent_engine.__all__) == sorted(native.__all__)


def test_stub_members_are_exactly_the_runtime_members():
    stub_classes = _stub_classes()
    for class_name in native.__all__:
        cls = getattr(native, class_name)
        expected = set(_runtime_members(cls))
        if cls.__text_signature__:
            expected.add("__init__")  # no text signature == no constructor (AgentMemory)
        declared = set(_stub_functions(stub_classes[class_name]))
        assert declared == expected, (
            f"{class_name}: only in the stub {sorted(declared - expected)}, missing from the stub {sorted(expected - declared)}"
        )

        # Attributes / properties: the classes expose none, so the stub must not invent any.
        for node in stub_classes[class_name].body:
            assert not isinstance(node, (ast.Assign, ast.AnnAssign)), f"{class_name}: {ast.unparse(node)!r} does not exist"

        # The classes cannot be subclassed.
        assert "final" in {ast.unparse(d) for d in stub_classes[class_name].decorator_list}, class_name
        with pytest.raises(TypeError):
            type("Sub", (cls,), {})


def test_staticmethods_match():
    stub_classes = _stub_classes()
    for class_name in native.__all__:
        functions = _stub_functions(stub_classes[class_name])
        for name, member in _runtime_members(getattr(native, class_name)).items():
            is_static = isinstance(member, staticmethod)
            assert ("staticmethod" in _decorators(functions[name])) == is_static, f"{class_name}.{name}"
            assert "classmethod" not in _decorators(functions[name]), f"{class_name}.{name}"
            assert "property" not in _decorators(functions[name]), f"{class_name}.{name}"


def test_parameter_names_order_kinds_and_defaults_match():
    rows = _callables()
    assert len(rows) >= 25  # guards against a helper that silently compares nothing
    mismatches = []
    for label, _node, stub_params, runtime_params in rows:
        if _typed(stub_params) != _typed(runtime_params):
            mismatches.append(f"{label}:\n    stub:   {stub_params}\n    module: {runtime_params}")
    assert not mismatches, "stub and module disagree:\n" + "\n".join(mismatches)


def test_everything_is_annotated():
    for label, node, _stub_params, _runtime_params in _callables():
        spec = node.args
        named = list(spec.posonlyargs) + list(spec.args) + list(spec.kwonlyargs)
        for arg in named:
            if arg.arg in ("self", "cls"):
                continue
            assert arg.annotation is not None, f"{label}: parameter {arg.arg!r} has no annotation"
        assert node.returns is not None, f"{label}: no return annotation"
        if node.name == "__init__":
            assert ast.unparse(node.returns) == "None", label


# --------------------------------------------------------------------------- return types


class _LocalServices:
    """POST -> OpenAI-compatible /embeddings, GET -> one HTML page."""

    def __init__(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, content_type, payload):
                self.send_response(200)
                self.send_header("content-type", content_type)
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                data = [{"index": i, "embedding": [1.0 + (len(t) % 7), 1.0, 2.0, 3.0]} for i, t in enumerate(texts)]
                self._send("application/json", json.dumps({"data": data}).encode())

            def do_GET(self):
                self._send("text/html; charset=utf-8", b"<html><body><p>Remote work is allowed two days a week.</p></body></html>")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def _minimal_pdf(text):
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>",
    ]
    out = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += str(number).encode() + b" 0 obj\n" + body + b"\nendobj\n"
    xref_at = len(out)
    out += b"xref\n0 " + str(len(objects) + 1).encode() + b"\n0000000000 65535 f \n"
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += b"trailer\n<< /Size " + str(len(objects) + 1).encode() + b" /Root 1 0 R >>\n"
    out += b"startxref\n" + str(xref_at).encode() + b"\n%%EOF\n"
    return out


def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


# Stub return annotation (as written) -> check of a real return value.
RETURN_CHECKS = {
    "str": lambda v: isinstance(v, str),
    "int": _is_int,
    "bool": lambda v: isinstance(v, bool),
    "None": lambda v: v is None,
    "List[str]": lambda v: isinstance(v, list) and len(v) > 0 and all(isinstance(i, str) for i in v),
    "List[Dict[str, Any]]": lambda v: isinstance(v, list) and len(v) > 0 and all(isinstance(i, dict) and all(isinstance(k, str) for k in i) for i in v),
    "Tuple[int, int]": lambda v: isinstance(v, tuple) and len(v) == 2 and all(_is_int(i) for i in v),
    "'AgentMemory'": lambda v: isinstance(v, native.AgentMemory),
}


def test_declared_return_types_are_what_the_methods_return(tmp_path):
    services = _LocalServices()
    llm = MockLLM()
    manager = native.TaskManager()  # in-process queue
    try:
        rag = native.RagEngine(model="mock-embedding", base_url=services.base + "/v1/embeddings", api_key="k")
        pdf_path = tmp_path / "handbook.pdf"
        pdf_path.write_bytes(_minimal_pdf("Expense reports are due on Friday."))

        agent = llm.agent()

        def echo(text: str) -> str:
            """Echo."""
            return text

        results = {}
        results["AgentMemory.in_memory"] = native.AgentMemory.in_memory()
        # Lazy connection: nothing is contacted (port 1 is closed anyway).
        results["AgentMemory.redis"] = native.AgentMemory.redis("redis://127.0.0.1:1/0", 60)

        results["RagEngine.load_document"] = rag.load_document("c", "Remote work is allowed two days a week.", "rules.txt")
        results["RagEngine.load_from_web"] = rag.load_from_web(services.base + "/article", "c")
        results["RagEngine.load_from_pdf"] = rag.load_from_pdf(str(pdf_path), "c")
        results["RagEngine.search"] = rag.search("c", "remote work", 3, {"source_type": "text"})
        results["RagEngine.get_collection_status"] = rag.get_collection_status("c")
        results["RagEngine.drop_collection"] = rag.drop_collection("c")

        registered = agent.register_tool(echo, "echo_tool", timeout=5.0, concurrency_safe=True)
        assert registered is echo  # `-> _ToolFunc`: the very same callable
        results["Agent.register_tool"] = registered
        results["Agent.add_rag_tool"] = agent.add_rag_tool(rag, "c", 2)
        results["Agent.set_tool_guard"] = agent.set_tool_guard(None)
        results["Agent.set_trace_callback"] = agent.set_trace_callback(None)
        results["Agent.set_confirmation_callback"] = agent.set_confirmation_callback(None)
        llm.script = [[{"content": "hello"}]]
        results["Agent.run"] = agent.run("hi", "s1", None, 4096, 3)
        results["Agent.get_active_sessions"] = agent.get_active_sessions()
        results["Agent.prune_memory"] = agent.prune_memory("s1", 4096)
        results["Agent.clear_memory"] = agent.clear_memory("s1")

        def failing_callback(task_id, action_type, payload, args_str):
            raise RuntimeError("boom")

        results["TaskManager.add_autonomous_task"] = manager.add_autonomous_task("p", None, 3600)
        results["TaskManager.add_tool_task"] = manager.add_tool_task("some_tool", "{}", None, 0)
        results["TaskManager.start_daemon"] = manager.start_daemon(failing_callback)
        results["TaskManager.is_running"] = manager.is_running()
        deadline = time.monotonic() + 15
        failed = manager.get_failed_tasks(10)
        while not failed and time.monotonic() < deadline:
            time.sleep(0.1)
            failed = manager.get_failed_tasks(10)
        results["TaskManager.get_failed_tasks"] = failed
        results["TaskManager.stop_daemon"] = manager.stop_daemon()
        results["TaskManager.shutdown"] = manager.shutdown(5.0)
    finally:
        manager.shutdown(0.0)
        llm.close()
        services.close()

    # The keys the stub / Readme document for a failed task.
    assert sorted(results["TaskManager.get_failed_tasks"][0]) == sorted(
        ["task_id", "action_type", "payload", "args_json", "error", "execute_at", "created_at", "owner", "attempts"]
    )

    checked = 0
    for label, node, _stub_params, _runtime_params in _callables():
        if node.name == "__init__":
            continue
        assert label in results, f"{label}: add a call to this test so that its return type is verified"
        annotation = ast.unparse(node.returns)
        if annotation == "_ToolFunc":
            continue  # identity asserted above
        assert annotation in RETURN_CHECKS, f"{label}: no runtime check for the return annotation {annotation!r}"
        assert RETURN_CHECKS[annotation](results[label]), f"{label}: the stub says {annotation}, the module returned {results[label]!r}"
        checked += 1
    assert checked >= 20


# --------------------------------------------------------------------------- Readme examples

README_PATH = Path(__file__).resolve().parents[2] / "Readme.md"

CHAT_URL = "https://api.openai.com/v1/chat/completions"
EMBEDDINGS_URL = "https://api.openai.com/v1/embeddings"
WEB_PAGE_URL = "https://example.com/remote-work-policy"


def _readme_python_blocks():
    return re.findall(r"```python\n(.*?)```", README_PATH.read_text(encoding="utf-8"), flags=re.DOTALL)


def _check_basic(llm, out):
    assert "add_numbers" in llm.tool_schemas(0)
    assert llm.tool_messages() == ["49.0"]
    assert "The sum is 49." in out


def _check_tools(llm, out):
    assert sorted(llm.tool_schemas(0)) == ["multiply", "weather_lookup"]  # name= wins over __name__
    assert sorted(llm.tool_messages()) == ["56.0", "The weather in Berlin is sunny and 24C."]
    assert "56 and sunny." in out


def _check_rag(llm, out):
    assert "1 chunk(s) stored" in out
    assert "search_company_rules" in llm.tool_schemas(0)
    assert any("Remote work is required two days per week." in m for m in llm.tool_messages())
    assert "Two days." in out


def _check_ingest(llm, out):
    assert llm.requests == []  # no agent involved
    assert "Expense reports are due on Friday." in out  # the filtered hits (pdf only)
    assert "Remote work is allowed" not in out  # the web page is filtered out
    assert "Collection 'company_rules' is active. It contains a total of 3 chunks." in out


def _check_memory(llm, out):
    assert "['user-42']" in out


def _check_scheduler(llm, out):
    assert "schedule_task" in llm.tool_schemas(0)
    assert "successfully scheduled" in llm.tool_messages()[0]
    assert "report sent to ada" in out  # the background tool really ran
    assert "[]" in out  # no failed tasks


def _check_guard(llm, out):
    blocked = llm.tool_messages(1)[0]
    assert "NOT executed" in blocked and "deleting system files is not allowed" in blocked
    assert "I cannot delete system files." in out and "Deleted." in out
    assert any("/tmp/cache.txt deleted" in m for m in llm.tool_messages(3))  # confirmed (input() answered "y")
    events = [json.loads(line) for line in Path("trace.jsonl").read_text().splitlines()]
    assert [e["event"] for e in events] == [
        "llm_response", "guard_decision", "tool_result", "llm_response",
        "llm_response", "guard_decision", "confirmation", "tool_result", "llm_response",
    ]
    assert events[1]["decision"] == "block"
    assert events[5]["decision"] == "confirm" and events[6]["approved"] is True


# marker that identifies the example -> (scripted LLM responses, checks)
README_EXAMPLES = {
    "def add_numbers": ([[tool_call("add_numbers", {"a": 12, "b": 37})], [{"content": "The sum is 49."}]], _check_basic),
    "weather_lookup": (
        [
            [tool_call("multiply", {"a": 8, "b": 7}, "call_0", 0), tool_call("weather_lookup", {"city": "Berlin"}, "call_1", 1)],
            [{"content": "56 and sunny."}],
        ],
        _check_tools,
    ),
    "agent.set_tool_guard(": (
        [
            [tool_call("delete_file", {"path": "/etc/hosts"})],
            [{"content": "I cannot delete system files."}],
            [tool_call("delete_file", {"path": "/tmp/cache.txt"}, "call_1")],
            [{"content": "Deleted."}],
        ],
        _check_guard,
    ),
    "agent.add_rag_tool(": ([[tool_call("search_company_rules", {"search_text": "remote work"})], [{"content": "Two days."}]], _check_rag),
    "rag.load_from_pdf(": ([], _check_ingest),
    "agent.prune_memory(": ([[{"content": "Nice to meet you."}]], _check_memory),
    "AgentOrchestrator(": (
        [
            [
                tool_call(
                    "schedule_task",
                    {"action_type": "execute_tool", "delay_in_seconds": 2, "tool_name": "send_report", "tool_args": {"to": "ada"}},
                )
            ],
            [{"content": "Scheduled."}],
        ],
        _check_scheduler,
    ),
}


@pytest.mark.skipif(not README_PATH.exists(), reason="Readme.md is only present in a repository checkout")
def test_readme_python_examples_run_as_written(tmp_path, monkeypatch, capsys):
    blocks = _readme_python_blocks()
    assert len(blocks) == len(README_EXAMPLES), "a Python example was added to / removed from the Readme: update README_EXAMPLES"

    # The files the ingestion example refers to, relative to the working directory.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs" / "hr").mkdir(parents=True)
    (tmp_path / "docs" / "handbook.pdf").write_bytes(_minimal_pdf("Expense reports are due on Friday."))
    (tmp_path / "docs" / "hr" / "handbook.pdf").write_bytes(_minimal_pdf("Expense reports are due on Friday."))

    # The confirmation example asks with input(): answer "y".
    monkeypatch.setattr("builtins.input", lambda prompt="": "y")

    services = _LocalServices()
    used = set()
    try:
        for block in blocks:
            matching = [marker for marker in README_EXAMPLES if marker in block]
            assert len(matching) == 1, f"cannot identify this Readme example (markers {matching}):\n{block}"
            marker = matching[0]
            used.add(marker)
            script, check = README_EXAMPLES[marker]

            llm = MockLLM()
            try:
                code = (
                    block.replace(CHAT_URL, llm.url)
                    .replace(EMBEDDINGS_URL, services.base + "/v1/embeddings")
                    .replace(WEB_PAGE_URL, services.base + "/remote-work-policy")
                )
                # Nothing but the local mocks may be contacted (comments are not executed).
                for line in code.splitlines():
                    executable = line.split("#", 1)[0]
                    assert "://" not in executable or "://127.0.0.1:" in executable, f"example would leave this machine: {line}"

                llm.script = list(script)
                capsys.readouterr()
                exec(compile(code, f"Readme.md example {marker!r}", "exec"), {"__name__": "__main__"})
                check(llm, capsys.readouterr().out)
                assert llm.script == [], f"{marker}: the example made fewer LLM requests than expected"
            finally:
                llm.close()
    finally:
        services.close()
    assert used == set(README_EXAMPLES)
