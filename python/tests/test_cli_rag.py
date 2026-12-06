"""`rust-agent rag ingest | status | drop`.

* a collection that is not a rag tool of the config is an ERROR (it used to build a default
  RagEngine: documents went to the default embedding endpoint and into a throw-away store),
* every file gets its own source id (path, not basename): re-ingesting a source replaces its
  chunks, so `a/readme.md` and `b/readme.md` must not share one,
* .pdf -> load_from_pdf, --url -> load_from_web, anything else -> UTF-8 text,
* per-file errors, exit code 1 when a file fails or nothing was ingested, no "Success" then.

Local mock embedding/web servers and the in-process vector store only (no Redis).
"""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from pathlib import Path

import yaml
from typer.testing import CliRunner

from rust_agent_engine import cli
from rust_agent_engine.parser import clear_rag_cache, get_or_create_rag_engine, get_rag_settings, load_yaml_config

runner = CliRunner()
WIDE = {"COLUMNS": "250"}


class MockEmbedder:
    """OpenAI-compatible /embeddings endpoint with a deterministic bag-of-bytes embedding."""

    def __init__(self):
        self.inputs = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("content-length", 0))))
                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                mock.inputs.extend(texts)
                data = [{"index": i, "embedding": mock.embed(t)} for i, t in enumerate(texts)]
                payload = json.dumps({"data": data}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                page = b"<html><body><h1>Remote work</h1><p>Remote work is allowed two days a week.</p></body></html>"
                found = self.path == "/article"
                payload = page if found else b"not found"
                self.send_response(200 if found else 404)
                self.send_header("content-type", "text/html; charset=utf-8")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        self.url = f"{self.base}/v1/embeddings"

    @staticmethod
    def embed(text):
        vector = [1.0] * 8
        for byte in text.encode():
            vector[byte % 8] += 1.0
        return vector

    def close(self):
        self.server.shutdown()
        self.server.server_close()


def minimal_pdf(text):
    """A tiny single-page PDF with a correct xref table."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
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


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    clear_rag_cache()
    yield
    clear_rag_cache()


@pytest.fixture()
def embedder():
    mock = MockEmbedder()
    yield mock
    mock.close()


def write_config(tmp_path, embedder, collection="docs", **tool_extra):
    config = {
        "resources": {"llm_configs": [{"id": "llm", "model": "m", "api_key": "k", "base_url": "http://127.0.0.1:1/v1"}]},
        "tools": [
            {"id": "kb", "type": "rag", "collection": collection, "model": "mock-embedding",
             "base_url": embedder.url, "api_key": "k", **tool_extra}
        ],
        "agents": [{"name": "A", "system_prompt": "SYS", "llm_id": "llm", "tools": ["kb"]}],
    }
    path = tmp_path / "cfg.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return str(path)


def invoke(*args):
    return runner.invoke(cli.app, list(args), env=WIDE)


def assert_clean_exit(result, code=0):
    assert result.exit_code == code, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit), repr(result.exception)


def engine_of(config, collection="docs"):
    """The very RagEngine the CLI used (parser cache): the in-process store is only visible there."""
    return get_or_create_rag_engine(**get_rag_settings(load_yaml_config(config), collection))


def paragraph(word):
    return f"{word} policy. " + f"{word} rule applies to everyone. " * 10


# --------------------------------------------------------------------------- unknown collection / config


@pytest.mark.parametrize("command", ["ingest", "status", "drop"])
def test_unknown_collection_is_an_error_and_embeds_nothing(tmp_path, embedder, command):
    config = write_config(tmp_path, embedder)
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.md").write_text(paragraph("alpha"), encoding="utf-8")
    extra = ["--dir", str(tmp_path / "in"), "--type", "md"] if command == "ingest" else []

    result = invoke("rag", command, "--collection", "dcos", "--config", config, *extra)

    assert_clean_exit(result, code=1)
    assert "'dcos' is not defined" in result.output and "Configured collections: docs" in result.output
    assert "Success" not in result.output
    assert embedder.inputs == []


@pytest.mark.parametrize("command", ["ingest", "status", "drop"])
@pytest.mark.parametrize(
    "content, expected",
    [(None, "was not found"), ("", "must be a mapping"), ("tools:\nagents: [{name: A", "Invalid YAML"),
     ("tools:\nagents: [{name: A, llm_id: l}]\nresources: {llm_configs: [{id: l, model: m}]}\n", "is not defined")],
)
def test_missing_empty_or_broken_config_is_one_line(tmp_path, command, content, expected):
    config = tmp_path / "broken.yml"
    if content is not None:
        config.write_text(content, encoding="utf-8")
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "a.md").write_text("text", encoding="utf-8")
    extra = ["-d", str(tmp_path / "in"), "-t", "md"] if command == "ingest" else []

    result = invoke("rag", command, "-c", "docs", "--config", str(config), *extra)

    assert_clean_exit(result, code=1)
    assert expected in result.output


# --------------------------------------------------------------------------- ingest


def test_same_file_name_in_two_directories_keeps_both_documents(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    root = tmp_path / "handbook"
    (root / "a").mkdir(parents=True)
    (root / "b").mkdir()
    (root / "a" / "readme.md").write_text(paragraph("alpha"), encoding="utf-8")
    (root / "b" / "readme.md").write_text(paragraph("beta"), encoding="utf-8")
    (root / "notes.txt").write_text("not an md file", encoding="utf-8")

    result = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "md", "--config", config)

    assert_clean_exit(result)
    assert "NOT PERSISTENT" in result.output and "Success" not in result.output  # no redis_vectorstore_url
    assert "2 document(s)" in result.output
    engine = engine_of(config)
    alpha = engine.search("docs", "policy", 50, {"source": "handbook/a/readme.md"})
    beta = engine.search("docs", "policy", 50, {"source": "handbook/b/readme.md"})
    assert alpha and all("alpha" in chunk for chunk in alpha)
    assert beta and all("beta" in chunk for chunk in beta)
    assert engine.search("docs", "policy", 50, {"source": "readme.md"}) == []
    assert not any("not an md file" in text for text in embedder.inputs)

    # Ingesting again replaces instead of duplicating, also when --dir is spelled differently.
    before = engine.get_collection_status("docs")
    again = invoke("rag", "ingest", "-c", "docs", "-d", str(root) + "/./", "-t", ".md", "--config", config)
    assert_clean_exit(again)
    assert engine.get_collection_status("docs") == before


def test_two_directories_with_the_same_name_do_not_delete_each_other(tmp_path, embedder):
    """The source id used to start with the directory's OWN name only: `projA/docs` and
    `projB/docs` shared 'docs/readme.md', and the second ingest silently REPLACED the first."""
    config = write_config(tmp_path, embedder)
    for project, word in (("projA", "alpha"), ("projB", "bravo")):
        (tmp_path / project / "docs").mkdir(parents=True)
        (tmp_path / project / "docs" / "readme.md").write_text(paragraph(word), encoding="utf-8")

    for project in ("projA", "projB"):
        assert_clean_exit(invoke("rag", "ingest", "-c", "docs", "-d", f"{project}/docs", "-t", "md", "--config", config))

    engine = engine_of(config)
    alpha = engine.search("docs", "policy", 50, {"source": "projA/docs/readme.md"})
    bravo = engine.search("docs", "policy", 50, {"source": "projB/docs/readme.md"})
    assert alpha and all("alpha" in chunk for chunk in alpha)
    assert bravo and all("bravo" in chunk for chunk in bravo)

    # a sub-directory of an ingested directory names the SAME documents, not new ones
    before = engine.get_collection_status("docs")
    assert_clean_exit(invoke("rag", "ingest", "-c", "docs", "-d", "projA/docs/.", "-t", "md", "--config", config))
    assert engine.get_collection_status("docs") == before

    # --source-prefix pins the ids, wherever the command runs from
    assert_clean_exit(invoke(
        "rag", "ingest", "-c", "docs", "-d", str(tmp_path / "projB" / "docs"), "-t", "md",
        "--source-prefix", "handbook/", "--config", config,
    ))
    assert engine.search("docs", "policy", 50, {"source": "handbook/readme.md"})


def test_source_root_of_a_directory(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "docs" / "hr").mkdir(parents=True)
    outside = tmp_path.parent
    assert cli._source_root(Path("docs"), None) == "docs"
    assert cli._source_root(tmp_path / "docs" / "hr", None) == "docs/hr"
    assert cli._source_root(Path("."), None) == tmp_path.name
    assert cli._source_root(outside, None) == outside.resolve().as_posix()
    assert cli._source_root(Path("docs"), " team/handbook/ ") == "team/handbook"


def test_pdf_files_go_through_the_pdf_loader(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    root = tmp_path / "pdfs"
    (root / "hr").mkdir(parents=True)
    (root / "hr" / "handbook.pdf").write_bytes(minimal_pdf("Expense reports are due on Friday."))
    (root / "broken.pdf").write_bytes(b"%PDF-1.4 this is [not] a pdf")

    result = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "pdf", "--config", config)

    assert_clean_exit(result, code=1)  # one file failed
    assert "pdfs/broken.pdf could not be ingested" in result.output
    assert "Failed: 1 of 2" in result.output
    assert "codec can't decode" not in result.output
    found = engine_of(config).search("docs", "expense", 50, {"source_type": "pdf"})
    assert len(found) == 1 and "Expense reports" in found[0]
    assert engine_of(config).search("docs", "expense", 50, {"source": "pdfs/hr/handbook.pdf"}) == found


def test_url_goes_through_the_web_loader(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    url = f"{embedder.base}/article"

    result = invoke("rag", "ingest", "-c", "docs", "--url", url, "--config", config)

    assert_clean_exit(result)
    found = engine_of(config).search("docs", "remote", 50, {"source": url})
    assert found and "Remote work" in found[0]

    bad = invoke("rag", "ingest", "-c", "docs", "--url", "ftp://example.invalid/x", "--config", config)
    assert_clean_exit(bad, code=1)
    assert "http://" in bad.output

    missing = invoke("rag", "ingest", "-c", "docs", "--url", f"{embedder.base}/nope", "--config", config)
    assert_clean_exit(missing, code=1)
    assert "could not be ingested" in missing.output and "Nothing was added" in missing.output


def test_failed_and_empty_files_are_reported_and_fail_the_command(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    root = tmp_path / "mixed"
    root.mkdir()
    (root / "good.txt").write_text(paragraph("gamma"), encoding="utf-8")
    (root / "latin1.txt").write_bytes("caf\xe9 [/red]".encode("latin-1"))
    (root / "empty.txt").write_text("  \n", encoding="utf-8")

    result = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "txt", "--config", config)

    assert_clean_exit(result, code=1)
    assert "mixed/latin1.txt could not be ingested" in result.output and "UTF-8" in result.output
    assert "mixed/empty.txt is empty; skipped" in result.output
    assert "1 document(s)" in result.output and "Failed: 1 of 3" in result.output


def test_nothing_ingested_is_never_a_success(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    root = tmp_path / "only_bad"
    root.mkdir()
    (root / "latin1.txt").write_bytes(b"\xff\xfe\xfa")

    result = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "txt", "--config", config)
    assert_clean_exit(result, code=1)
    assert "Nothing was added" in result.output and "Success" not in result.output

    no_match = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "md", "--config", config)
    assert_clean_exit(no_match, code=1)
    assert "No files with the '.md' extension" in no_match.output

    for args in (["-d", str(tmp_path / "missing_dir"), "-t", "md"], ["-d", str(root)], ["-d", str(root), "-t", "*/x"], []):
        bad = invoke("rag", "ingest", "-c", "docs", "--config", config, *args)
        assert_clean_exit(bad, code=1)
    assert embedder.inputs == []


def test_embedding_failure_is_a_per_file_error(tmp_path, embedder):
    config = write_config(tmp_path, embedder, chunk_size=200, chunk_overlap=20)
    root = tmp_path / "in"
    root.mkdir()
    (root / "a.md").write_text(paragraph("delta"), encoding="utf-8")
    embedder.close()  # the endpoint is gone: connection refused on a local port

    result = invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "md", "--config", config)

    assert_clean_exit(result, code=1)
    assert "in/a.md could not be ingested" in result.output
    assert "Nothing was added" in result.output and "Success" not in result.output


# --------------------------------------------------------------------------- status / drop


def test_status_and_drop_use_the_configured_engine(tmp_path, embedder):
    config = write_config(tmp_path, embedder)
    root = tmp_path / "in"
    root.mkdir()
    (root / "a.md").write_text(paragraph("alpha"), encoding="utf-8")
    assert_clean_exit(invoke("rag", "ingest", "-c", "docs", "-d", str(root), "-t", "md", "--config", config))

    status = invoke("rag", "status", "-c", "docs", "--config", config)
    assert_clean_exit(status)
    assert "is active" in status.output and "NOT PERSISTENT" in status.output

    dropped = invoke("rag", "drop", "-c", "docs", "--config", config)
    assert_clean_exit(dropped)
    assert "was deleted" in dropped.output
    assert "is empty" in invoke("rag", "status", "-c", "docs", "--config", config).output
