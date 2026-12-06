"""registry.py: tool naming rules and loading of the user's tools file."""
import logging
import subprocess
import sys
import textwrap

import pytest

from rust_agent_engine import registry
from rust_agent_engine.registry import ToolsFileError, get_tool, list_tools, load_custom_tools, tool


@pytest.fixture(autouse=True)
def clean_registry():
    registry.clear_registry()
    saved_path = list(sys.path)
    yield
    registry.clear_registry()
    sys.path[:] = saved_path


# --------------------------------------------------------------------------- naming


def test_decorator_sets_tool_name_and_returns_the_function_unchanged():
    def hello_world(name: str) -> str:
        return name

    decorated = tool(name="greet")(hello_world)
    assert decorated is hello_world
    assert hello_world.__tool_name__ == "greet"
    assert hello_world.__name__ == "hello_world"
    assert get_tool("greet") is hello_world and list_tools() == ["greet"]


def test_bare_decorator_and_empty_call_use_the_function_name():
    @tool
    def first():
        "doc"

    @tool()
    def second():
        "doc"

    assert list_tools() == ["first", "second"]
    assert first.__tool_name__ == "first" and second.__tool_name__ == "second"
    assert callable(first) and first.__doc__ == "doc"


@pytest.mark.parametrize("bad", ["", " ", "has space", "dosya_oluştur", "a.b", "x" * 65, "new\nline", "ok\n"])
def test_invalid_names_fail_at_decoration_time(bad):
    with pytest.raises(ValueError, match="Invalid tool name"):
        tool(name=bad)
    assert list_tools() == []


def test_non_string_name_and_non_callable_target():
    with pytest.raises(TypeError, match="must be a string"):
        tool(name=123)
    with pytest.raises(TypeError, match="must decorate a callable"):
        tool(name="x")(42)
    with pytest.raises(ValueError, match="Invalid tool name '<lambda>'"):
        tool(lambda: None)  # bare decorator on a lambda: its __name__ is not a valid tool name


@pytest.mark.parametrize("good", ["a", "A-b_9", "x" * 64])
def test_valid_names(good):
    tool(name=good)(lambda: None)
    assert list_tools() == [good]


def test_duplicate_name_for_a_different_function_is_an_error():
    @tool(name="send")
    def send_email():
        pass

    with pytest.raises(ValueError, match="Duplicate tool name 'send'.*send_email.*send_sms"):
        @tool(name="send")
        def send_sms():
            pass

    assert get_tool("send") is send_email


def test_redefining_the_same_function_replaces_it_with_a_warning(caplog):
    def define():
        @tool(name="send")
        def send_email():
            pass

        return send_email

    define()
    with caplog.at_level(logging.WARNING, logger="rust_agent_engine.registry"):
        second = define()  # e.g. a notebook cell that is run again
    assert get_tool("send") is second
    assert "defined again" in caplog.text

    tool(name="send")(second)  # registering the very same object again is a no-op
    assert get_tool("send") is second


def test_one_function_under_two_names_has_no_single_tool_name(caplog):
    def hello_world():
        pass

    tool(name="greet")(hello_world)
    with caplog.at_level(logging.WARNING, logger="rust_agent_engine.registry"):
        tool(name="greet_again")(hello_world)
    assert "several tool names (greet, greet_again)" in caplog.text
    assert not hasattr(hello_world, "__tool_name__")
    assert get_tool("greet") is hello_world and get_tool("greet_again") is hello_world


def test_get_tool_lists_what_is_available():
    tool(name="b")(lambda: None)
    tool(name="a")(len)  # builtins cannot take attributes: still registered
    with pytest.raises(ValueError, match="no tool named 'zzz'.*Available: a, b"):
        get_tool("zzz")


# --------------------------------------------------------------------------- tools file


def write(tmp_path, name, text):
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text), encoding="utf-8")
    return path


def test_sibling_modules_of_the_tools_file_can_be_imported(tmp_path, monkeypatch):
    """pypkg-18: with the console script, sys.path[0] is the venv's bin dir, not the project."""
    write(tmp_path, "proj/pylib_helpers_for_test.py", "def shout(text):\n    return text.upper()\n")
    tools_file = write(
        tmp_path,
        "proj/custom_tools.py",
        """
        from pylib_helpers_for_test import shout
        from rust_agent_engine.registry import tool

        @tool(name="shout")
        def shout_tool(text: str) -> str:
            return shout(text)
        """,
    )
    monkeypatch.chdir(tmp_path)  # NOT the project directory
    try:
        assert load_custom_tools(str(tools_file)) == 1
        assert get_tool("shout")("hi") == "HI"
        assert sys.path.count(str(tools_file.parent.resolve())) == 1
        # loading again does not add the directory twice
        assert load_custom_tools(str(tools_file)) == 1
        assert sys.path.count(str(tools_file.parent.resolve())) == 1
    finally:
        sys.modules.pop("pylib_helpers_for_test", None)


def test_sibling_import_works_from_a_console_script_like_entry_point(tmp_path):
    write(tmp_path, "proj/pylib_helpers_for_test.py", "VALUE = 41\n")
    write(
        tmp_path,
        "proj/custom_tools.py",
        """
        from pylib_helpers_for_test import VALUE
        from rust_agent_engine.registry import tool

        @tool(name="answer")
        def answer() -> int:
            return VALUE + 1
        """,
    )
    entry = write(
        tmp_path,
        "bin/entry.py",  # sys.path[0] == .../bin, like the `rust-agent` console script
        """
        from rust_agent_engine.registry import get_tool, load_custom_tools
        load_custom_tools("custom_tools.py")
        print(get_tool("answer")())
        """,
    )
    done = subprocess.run([sys.executable, str(entry)], cwd=tmp_path / "proj", capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "42"


def test_missing_and_invalid_files_give_clear_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.py"):
        load_custom_tools(str(tmp_path / "nope.py"))
    with pytest.raises(ToolsFileError, match="is not a file"):
        load_custom_tools(str(tmp_path))
    with pytest.raises(ToolsFileError, match="is not a Python file"):
        load_custom_tools(str(write(tmp_path, "tools.txt", "hello")))
    with pytest.raises(ToolsFileError, match="No tools file path"):
        load_custom_tools("")
    assert issubclass(ToolsFileError, ValueError)  # the CLI prints ValueErrors without a traceback


@pytest.mark.parametrize(
    "source, expected",
    [
        ("def broken(:\n    pass\n", r"SyntaxError: .*\(line 1\)"),
        ("import pylib_module_that_does_not_exist\n", "ModuleNotFoundError: No module named 'pylib_module_that_does_not_exist'"),
        ("raise RuntimeError('boom at import')\n", "RuntimeError: boom at import"),
        (
            "from rust_agent_engine.registry import tool\n@tool(name='bad name')\ndef f():\n    pass\n",
            "Invalid tool name 'bad name'",
        ),
        (
            "from rust_agent_engine.registry import tool\n@tool(name='x')\ndef f():\n    pass\n@tool(name='x')\ndef g():\n    pass\n",
            "Duplicate tool name 'x'",
        ),
    ],
)
def test_a_failing_tools_file_keeps_the_previous_registry(tmp_path, source, expected):
    good = write(
        tmp_path,
        "good.py",
        "from rust_agent_engine.registry import tool\n@tool(name='kept')\ndef kept():\n    return 1\n",
    )
    assert load_custom_tools(str(good)) == 1
    modules_before = set(sys.modules)
    path_before = list(sys.path)

    bad = write(tmp_path, "other/bad.py", source)
    with pytest.raises(ToolsFileError, match=expected) as excinfo:
        load_custom_tools(str(bad))
    assert str(bad) in str(excinfo.value)
    assert list_tools() == ["kept"], "the registry must not be left empty/half-filled"
    assert {m for m in set(sys.modules) - modules_before if m.startswith("user_custom_tools_")} == set()
    assert sys.path == path_before


def test_reload_is_deterministic_with_and_without_clear(tmp_path, caplog):
    first = write(
        tmp_path,
        "first.py",
        "from rust_agent_engine.registry import tool\n@tool(name='one')\ndef one():\n    return 1\n",
    )
    second = write(
        tmp_path,
        "second.py",
        "from rust_agent_engine.registry import tool\n@tool(name='two')\ndef two():\n    return 2\n",
    )
    assert load_custom_tools(str(first)) == 1
    assert load_custom_tools(str(second)) == 1 and list_tools() == ["two"]  # clear=True
    assert load_custom_tools(str(first), clear=False) == 2 and list_tools() == ["one", "two"]
    # loading the same file again without clearing must not trip over its own registrations
    assert load_custom_tools(str(first), clear=False) == 2
    assert get_tool("one").__tool_name__ == "one"

    empty = write(tmp_path, "empty.py", "x = 1\n")
    with caplog.at_level(logging.WARNING, logger="rust_agent_engine.registry"):
        assert load_custom_tools(str(empty)) == 0
    assert "registered no tools" in caplog.text


# --------------------------------------------------------------------------- same file, two module names


def test_tools_file_that_is_also_imported_normally_is_one_definition(tmp_path, caplog):
    """`load_custom_tools` executes the file as `user_custom_tools_<hash>`, `import my_tools`
    executes it as `my_tools`: the SAME definition, not a duplicate tool name."""
    tools = tmp_path / "my_tools.py"
    tools.write_text(
        "from rust_agent_engine.registry import tool\n"
        "@tool(name='hello_world')\n"
        "def hello_world(name: str) -> str:\n"
        "    return 'hi ' + name\n",
        encoding="utf-8",
    )
    try:
        assert registry.load_custom_tools(str(tools)) == 1
        import my_tools  # noqa: F401  (the tools directory is on sys.path now)

        assert registry.list_tools() == ["hello_world"]
        assert registry.get_tool("hello_world")("x") == "hi x"

        # ... and the other way round, without clearing the registry
        assert registry.load_custom_tools(str(tools), clear=False) == 1
        assert registry.list_tools() == ["hello_world"]
    finally:
        sys.modules.pop("my_tools", None)

    # two DIFFERENT functions under one name are still an error, and the message says where they live
    other = tmp_path / "other_tools.py"
    other.write_text(
        "from rust_agent_engine.registry import tool\n"
        "@tool(name='hello_world')\n"
        "def something_else():\n"
        "    return 1\n",
        encoding="utf-8",
    )
    with pytest.raises(registry.ToolsFileError) as excinfo:
        registry.load_custom_tools(str(other), clear=False)
    assert "Duplicate tool name 'hello_world'" in str(excinfo.value)
    assert "my_tools.py" in str(excinfo.value) and "other_tools.py" in str(excinfo.value)


def test_tools_registered_by_sibling_modules_survive_a_reload(tmp_path):
    (tmp_path / "mail_tools.py").write_text(
        "from rust_agent_engine.registry import tool\n"
        "@tool(name='send_mail')\n"
        "def send_mail(to: str) -> str:\n"
        "    return 'sent to ' + to\n",
        encoding="utf-8",
    )
    tools = tmp_path / "custom_tools.py"
    tools.write_text(
        "import mail_tools\n"
        "from rust_agent_engine.registry import tool\n"
        "@tool(name='hello_world')\n"
        "def hello_world() -> str:\n"
        "    return 'hi'\n",
        encoding="utf-8",
    )
    try:
        for _ in range(3):  # `import mail_tools` is cached after the first load
            assert registry.load_custom_tools(str(tools)) == 2
            assert registry.list_tools() == ["hello_world", "send_mail"]

        # a load that FAILS does not leave the sibling cached-but-unregistered either
        good = tools.read_text(encoding="utf-8")
        tools.write_text(good + "raise RuntimeError('boom')\n", encoding="utf-8")
        with pytest.raises(registry.ToolsFileError):
            registry.load_custom_tools(str(tools))
        assert registry.list_tools() == ["hello_world", "send_mail"]
        tools.write_text(good, encoding="utf-8")
        assert registry.load_custom_tools(str(tools)) == 2
        assert registry.get_tool("send_mail")("a@b") == "sent to a@b"
    finally:
        sys.modules.pop("mail_tools", None)
