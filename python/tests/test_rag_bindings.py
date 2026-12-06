"""Tests for the RagEngine binding (python/src/rag.rs).

* re-ingesting a source REPLACES its chunks (no duplicates, no stale chunks),
* an invalid `filter` raises ValueError instead of silently returning unfiltered results,
* every ingest path writes `source_type` (text / web / pdf),
* "no extractable text" is an exception, not a silent success,
* chunk size / overlap are configurable (defaults 500 / 50).

Self-contained: a local mock embedding server and a local web server. The vector store is the
in-memory one; no Redis and no real embedding API are involved.

The Redis vector store test only runs when REDIS_TEST_URL points to a THROW-AWAY Redis Stack
server (RediSearch is required; it is skipped on a plain Redis). It only touches `pytest_*` collections.
"""
import json
import os
import re
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from rust_agent_engine._rust_agent_engine import RagEngine


class _MockEmbedder:
    """OpenAI-compatible /embeddings endpoint with a deterministic bag-of-bytes embedding."""

    def __init__(self):
        self.dim = 8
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

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1/embeddings"

    def embed(self, text):
        vector = [1.0] * self.dim
        for byte in text.encode():
            vector[byte % self.dim] += 1.0
        return vector

    def engine(self, **kwargs):
        return RagEngine(model="mock-embedding", base_url=self.url, api_key="k", **kwargs)


class _MockWeb:
    PAGES = {
        "/article": "<html><body><h1>Remote work</h1><p>Remote work is allowed two days a week.</p></body></html>",
        "/empty": "<html><body><script>render()</script></body></html>",
    }

    def __init__(self):
        pages = dict(self.PAGES)
        self.pages = pages

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                page = pages.get(self.path)
                payload = (page or "not found").encode()
                self.send_response(200 if page else 404)
                self.send_header("content-type", "text/html; charset=utf-8")
                self.send_header("content-length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_port}"


@pytest.fixture()
def embedder():
    mock = _MockEmbedder()
    yield mock
    mock.server.shutdown()


@pytest.fixture()
def web():
    mock = _MockWeb()
    yield mock
    mock.server.shutdown()


def _count(engine, collection):
    status = engine.get_collection_status(collection)
    if "is empty" in status:
        return 0
    return int(re.search(r"total of (\d+) chunks", status).group(1))


def _paragraphs(prefix, n):
    return "\n\n".join(f"{prefix} paragraph {i}: " + f"{prefix}-{i} " * 20 for i in range(n))


def _minimal_pdf(text):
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


# --------------------------------------------------------------------------- re-ingest


def test_load_returns_the_number_of_stored_chunks(embedder):
    engine = embedder.engine()
    stored = engine.load_document("c", _paragraphs("alpha", 6), "alpha.txt")
    assert isinstance(stored, int) and stored > 1
    assert _count(engine, "c") == stored


def test_reingesting_the_same_content_does_not_duplicate(embedder):
    engine = embedder.engine()
    text = _paragraphs("alpha", 6)
    first = engine.load_document("c", text, "alpha.txt")
    for _ in range(2):
        assert engine.load_document("c", text, "alpha.txt") == first
    assert _count(engine, "c") == first

    hits = engine.search("c", "alpha paragraph 0", 50)
    assert len(hits) == len(set(hits)) == first


def test_reingesting_a_changed_document_leaves_no_stale_chunks(embedder):
    engine = embedder.engine()
    other = engine.load_document("c", _paragraphs("other", 3), "other.txt")
    old = engine.load_document("c", _paragraphs("oldversion", 8), "doc.txt")
    assert _count(engine, "c") == other + old

    new = engine.load_document("c", "The new version is a single short sentence.", "doc.txt")
    assert new == 1
    assert _count(engine, "c") == other + 1, "chunks of the previous version were left behind"

    doc_hits = engine.search("c", "oldversion", 50, {"source": "doc.txt"})
    assert doc_hits == ["The new version is a single short sentence."]
    # Other sources in the collection are untouched.
    assert len(engine.search("c", "other", 50, {"source": "other.txt"})) == other


def test_failed_reingest_keeps_the_previous_chunks(embedder):
    """A changed embedding model must not delete the source and then fail to store its replacement."""
    engine = embedder.engine()
    keep = engine.load_document("c", _paragraphs("keep", 3), "keep.txt")
    doc = engine.load_document("c", _paragraphs("doc", 4), "doc.txt")

    embedder.dim = 16
    with pytest.raises(RuntimeError) as excinfo:
        engine.load_document("c", "replacement text", "doc.txt")
    assert "dimension mismatch" in str(excinfo.value)

    embedder.dim = 8
    assert _count(engine, "c") == keep + doc
    assert len(engine.search("c", "doc", 50, {"source": "doc.txt"})) == doc


# --------------------------------------------------------------------------- filter


def test_valid_filters(embedder):
    engine = embedder.engine()
    engine.load_document("c", "Cats sleep most of the day.", "a.txt")
    engine.load_document("c", "Dogs love long walks.", "b.txt")

    assert engine.search("c", "cats", 5, {"source": "a.txt"}) == ["Cats sleep most of the day."]
    assert engine.search("c", "cats", 5, {"source": "missing.txt"}) == []
    assert len(engine.search("c", "cats", 5, {})) == 2
    assert len(engine.search("c", "cats", 5, None)) == 2
    assert len(engine.search("c", "cats", 5)) == 2


@pytest.mark.parametrize(
    "bad_filter",
    [
        {"source": float("nan")},
        {"source": float("inf")},
        {"source": 3},
        {"source": ["a.txt", "b.txt"]},
        {"source": ""},
        {"source": "   "},
        {"page": "3"},
        {"source": "a.txt", "lang": "tr"},
    ],
)
def test_invalid_filter_raises_value_error_instead_of_searching_unfiltered(embedder, bad_filter):
    engine = embedder.engine()
    engine.load_document("c", "Cats sleep most of the day.", "a.txt")
    engine.load_document("c", "Dogs love long walks.", "b.txt")
    embedder.inputs.clear()

    with pytest.raises(ValueError):
        engine.search("c", "cats", 5, bad_filter)
    assert embedder.inputs == [], "the query was embedded although the filter is invalid"


def test_filter_that_is_not_a_dict_or_not_json_is_rejected(embedder):
    engine = embedder.engine()
    with pytest.raises(TypeError):
        engine.search("c", "cats", 5, "a.txt")
    with pytest.raises(ValueError):
        engine.search("c", "cats", 5, {"source": {1, 2}})  # not JSON serialisable
    assert embedder.inputs == []


# --------------------------------------------------------------------------- source_type


def test_every_ingest_path_writes_a_source_type(embedder, web, tmp_path):
    engine = embedder.engine()
    pdf_path = tmp_path / "handbook.pdf"
    pdf_path.write_bytes(_minimal_pdf("Expense reports are due on Friday."))

    engine.load_document("c", "Plain text about vacation days.", "notes.txt")
    engine.load_document("c", "# Markdown about onboarding.", "guide.md", "markdown")
    engine.load_from_web(f"{web.base}/article", "c")
    engine.load_from_pdf(str(pdf_path), "c")

    def sources(source_type):
        return engine.search("c", "anything", 50, {"source_type": source_type})

    assert sources("text") == ["Plain text about vacation days."]
    assert sources("markdown") == ["# Markdown about onboarding."]
    assert len(sources("web")) == 1 and "Remote work" in sources("web")[0]
    assert len(sources("pdf")) == 1 and "Expense reports" in sources("pdf")[0]
    assert sources("unknown") == [], "an ingest path stored chunks without a source_type"

    # Sources: URL for web pages, the file NAME for PDFs unless `source_name` is given.
    assert len(engine.search("c", "x", 50, {"source": f"{web.base}/article"})) == 1
    assert len(engine.search("c", "x", 50, {"source": "handbook.pdf"})) == 1

    # Re-ingest of web / pdf replaces as well.
    before = _count(engine, "c")
    engine.load_from_web(f"{web.base}/article", "c")
    engine.load_from_pdf(str(pdf_path), "c")
    assert _count(engine, "c") == before

    # The same file under an explicit source name is a separate source.
    engine.load_from_pdf(str(pdf_path), "c", source_name="hr/handbook.pdf")
    assert _count(engine, "c") == before + 1
    assert len(engine.search("c", "x", 50, {"source": "hr/handbook.pdf"})) == 1


# --------------------------------------------------------------------------- no extractable text


def test_empty_text_is_an_error(embedder):
    engine = embedder.engine()
    for text in ("", "   \n\t "):
        with pytest.raises(ValueError) as excinfo:
            engine.load_document("c", text, "empty.txt")
        assert "no extractable text" in str(excinfo.value)
    assert embedder.inputs == []
    assert _count(engine, "c") == 0


def test_web_page_without_text_is_an_error(embedder, web):
    engine = embedder.engine()
    with pytest.raises(RuntimeError):
        engine.load_from_web(f"{web.base}/empty", "c")
    assert _count(engine, "c") == 0


def test_pdf_without_text_or_missing_file_is_an_error(embedder, tmp_path):
    engine = embedder.engine()
    with pytest.raises(FileNotFoundError):
        engine.load_from_pdf(str(tmp_path / "missing.pdf"), "c")

    blank = tmp_path / "scanned.pdf"
    blank.write_bytes(_minimal_pdf(""))
    with pytest.raises(RuntimeError):
        engine.load_from_pdf(str(blank), "c")
    assert _count(engine, "c") == 0


def test_invalid_names_raise_value_error(embedder):
    engine = embedder.engine()
    with pytest.raises(ValueError):
        engine.load_document("c", "text", "   ")
    with pytest.raises(ValueError):
        engine.load_document("c", "text", "a\nb.txt")
    with pytest.raises(ValueError):
        engine.load_document("c", "text", "a.txt", "  ")
    with pytest.raises(ValueError):
        engine.load_document("bad:name", "text", "a.txt")
    with pytest.raises(ValueError):
        engine.search("", "q")
    with pytest.raises(ValueError):
        engine.search("c", "   ")
    with pytest.raises(ValueError):
        engine.get_collection_status("bad:name")
    with pytest.raises(ValueError):
        engine.drop_collection(" ")
    assert embedder.inputs == []


# --------------------------------------------------------------------------- chunking options


def test_chunk_size_and_overlap_are_configurable(embedder):
    text = _paragraphs("size", 12)
    default = embedder.engine().load_document("c", text, "doc.txt")
    explicit_default = embedder.engine(chunk_size=500, chunk_overlap=50).load_document("c", text, "doc.txt")
    small = embedder.engine(chunk_size=120, chunk_overlap=10).load_document("c", text, "doc.txt")
    large = embedder.engine(chunk_size=100_000, chunk_overlap=0).load_document("c", text, "doc.txt")

    assert default == explicit_default
    assert small > default > large == 1
    assert max(len(t.encode()) for t in embedder.inputs[-(small + 1):-1]) <= 120


def test_invalid_chunk_settings_raise_value_error(embedder):
    for kwargs in ({"chunk_size": 0}, {"chunk_size": 50, "chunk_overlap": 50}, {"chunk_size": 50, "chunk_overlap": 80}):
        with pytest.raises(ValueError):
            embedder.engine(**kwargs)
    with pytest.raises((OverflowError, TypeError)):
        embedder.engine(chunk_size=-1)


def test_constructor_argument_order_is_unchanged(embedder):
    # (model, base_url, api_key, redis_vectorstore_url, chunk_size, chunk_overlap)
    engine = RagEngine("mock-embedding", embedder.url, "k", None, 200, 20)
    assert engine.load_document("c", "hello world", "a.txt") == 1


# --------------------------------------------------------------------------- Redis vector store (opt-in)


@pytest.mark.skipif(not os.environ.get("REDIS_TEST_URL"), reason="REDIS_TEST_URL is not set")
def test_redis_store_reingest_filter_and_failed_reingest(embedder):
    engine = embedder.engine(redis_vectorstore_url=os.environ["REDIS_TEST_URL"])
    collection = f"pytest_{uuid.uuid4().hex[:8]}"
    try:
        try:
            other = engine.load_document(collection, _paragraphs("other", 3), "other.txt")
        except RuntimeError as e:
            if "RediSearch" in str(e):
                pytest.skip("the test Redis has no RediSearch module")
            raise

        url_like_source = "https://example.com/a?b=c&d=1 (v2).txt"
        old = engine.load_document(collection, _paragraphs("oldversion", 8), url_like_source)
        assert _count(engine, collection) == other + old

        assert engine.load_document(collection, "Only one sentence is left.", url_like_source) == 1
        assert _count(engine, collection) == other + 1
        assert engine.search(collection, "oldversion", 50, {"source": url_like_source}) == ["Only one sentence is left."]
        assert len(engine.search(collection, "x", 50, {"source_type": "text"})) == other + 1
        assert engine.search(collection, "x", 50, {"source_type": "unknown"}) == []

        with pytest.raises(ValueError):
            engine.search(collection, "x", 5, {"source": float("nan")})

        embedder.dim = 16
        with pytest.raises(RuntimeError) as excinfo:
            engine.load_document(collection, "replacement", "other.txt")
        assert "dimension mismatch" in str(excinfo.value)
        embedder.dim = 8
        assert _count(engine, collection) == other + 1, "a failed re-ingest deleted the old chunks"
    finally:
        embedder.dim = 8
        try:
            engine.drop_collection(collection)
        except RuntimeError as e:
            # A plain Redis (no RediSearch): nothing was created, and the skip above must stay a skip.
            if "RediSearch" not in str(e):
                raise


@pytest.mark.skipif(not os.environ.get("REDIS_TEST_URL"), reason="REDIS_TEST_URL is not set")
def test_redis_store_separator_only_source_cannot_wipe_the_collection(embedder):
    """`source` is a TAG field with separator '|'. A value made of separators used to turn the
    filter into the match-all query: filtered searches returned everything, and ingesting a
    document named '|' deleted every other document of the collection."""
    engine = embedder.engine(redis_vectorstore_url=os.environ["REDIS_TEST_URL"])
    collection = f"pytest_{uuid.uuid4().hex[:8]}"
    try:
        try:
            for i in range(3):
                engine.load_document(collection, _paragraphs(f"belge{i}", 2), f"doc{i}.txt")
        except RuntimeError as e:
            if "RediSearch" in str(e):
                pytest.skip("the test Redis has no RediSearch module")
            raise
        before = _count(engine, collection)

        assert engine.search(collection, "belge", 50, {"source": "|"}) == []
        assert engine.search(collection, "belge", 50, {"source_type": ","}) == []
        assert engine.load_document(collection, "Küçük not.", "|") == 1
        assert _count(engine, collection) == before + 1, "ingesting the source '|' deleted other documents"
        assert engine.search(collection, "not", 50, {"source": "|"}) == ["Küçük not."]

        # a source that CONTAINS the separator is one value, not the tags `x` and `doc0.txt`
        engine.load_document(collection, "Pipe sayfası.", "https://ex.com/q?a=x|doc0.txt")
        assert engine.load_document(collection, "Yeni sürüm.", "doc0.txt") == 1  # re-ingest of doc0.txt
        assert engine.search(collection, "pipe", 50, {"source": "https://ex.com/q?a=x|doc0.txt"}) == ["Pipe sayfası."]
    finally:
        try:
            engine.drop_collection(collection)
        except RuntimeError as e:
            if "RediSearch" not in str(e):
                raise


@pytest.mark.skipif(not os.environ.get("REDIS_PLAIN_TEST_URL"), reason="REDIS_PLAIN_TEST_URL is not set")
def test_plain_redis_without_redisearch_is_named_as_the_problem(embedder):
    """A vector store on a Redis WITHOUT the RediSearch module (the most likely setup mistake:
    reusing the memory / scheduler Redis) used to fail with 'parse error ... invalid utf-8'."""
    engine = embedder.engine(redis_vectorstore_url=os.environ["REDIS_PLAIN_TEST_URL"])
    collection = f"pytest_{uuid.uuid4().hex[:8]}"
    calls = {
        "load_document": lambda: engine.load_document(collection, _paragraphs("x", 2), "a.txt"),
        "search": lambda: engine.search(collection, "x", 3),
        "status": lambda: engine.get_collection_status(collection),
        "drop": lambda: engine.drop_collection(collection),
    }
    for name, call in calls.items():
        with pytest.raises(RuntimeError) as excinfo:
            call()
        message = str(excinfo.value)
        assert "Redis Stack" in message, f"{name}: {message}"
        assert "utf-8" not in message, f"{name}: {message}"
