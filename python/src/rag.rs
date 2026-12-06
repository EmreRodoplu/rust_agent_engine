use pyo3::prelude::*;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::types::PyDict;
use serde_json::Value;
use std::sync::Arc;
use rust_agent_engine_core::rag::{Document, Chunker, Embedder, VectorStore, Parser, SearchFilter};
use rust_agent_engine_core::rag::{validate_collection_name, validate_collection_name_for_drop, validate_embedding};
use rust_agent_engine_core::rag::chunker::SemanticChunker;
use rust_agent_engine_core::rag::embedder::UniversalEmbedder;
use rust_agent_engine_core::rag::parser::{PdfParser, WebParser};
use rust_agent_engine_core::rag::vector_store::in_memory::InMemoryVectorStore;
use rust_agent_engine_core::rag::vector_store::redis_store::RedisVectorStore;

use crate::runtime;
use crate::utils::{check_http_url, non_blank};

/// `metadata.source_type` written by each ingest path, so a `{"source_type": ...}` filter
/// behaves the same for every document (it used to be missing for `load_document`).
const SOURCE_TYPE_TEXT: &str = "text";
const SOURCE_TYPE_WEB: &str = "web";
const SOURCE_TYPE_PDF: &str = "pdf";

#[pyclass(name = "RagEngine", module = "rust_agent_engine._rust_agent_engine")]
pub struct PyRagEngine {
    pub embedder: Arc<dyn Embedder>,
    pub vector_store: Arc<dyn VectorStore>,
    // One parser for the engine's lifetime: its User-Agent rotation and cookie store only
    // work across calls when the instance survives them.
    web_parser: Arc<WebParser>,
    chunk_size: usize,
    chunk_overlap: usize,
}

fn check_collection(collection: &str) -> PyResult<()> {
    validate_collection_name(collection).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// `source` / `source_type` are indexed as tags: the vector stores can only filter on (and
/// `delete_by_source` can only match) non-empty values without control characters.
/// Checked BEFORE any embedding is paid for.
fn check_tag_value(what: &str, value: &str) -> PyResult<()> {
    if value.trim().is_empty() {
        return Err(PyValueError::new_err(format!("'{}' must not be empty.", what)));
    }
    if value.chars().any(|c| c.is_control()) {
        return Err(PyValueError::new_err(format!("'{}' must not contain control characters.", what)));
    }
    Ok(())
}

/// Chunk -> embed -> replace the previous version of the same source. Returns the number of stored chunks.
async fn ingest_document(
    embedder: &dyn Embedder,
    vector_store: &dyn VectorStore,
    chunker: &SemanticChunker,
    collection: &str,
    source: &str,
    document: &Document,
) -> anyhow::Result<usize> {
    // Fails for a document without any text instead of "successfully" storing nothing.
    let mut chunks = chunker.chunk(document)
        .map_err(|e| anyhow::anyhow!("Chunking failed: {}", e))?;

    embedder.embed_chunks(&mut chunks).await?;

    // The old chunks of this source are only dropped once the new ones are known to be
    // storable: everything `add_chunks` would reject is checked first (a search with a new
    // vector is the stores' dimension check), so a changed embedding model cannot wipe the
    // source and then fail to write its replacement.
    for chunk in &chunks {
        let embedding = chunk.embedding.as_deref()
            .ok_or_else(|| anyhow::anyhow!("The embedder returned no vector for chunk '{}'.", chunk.id))?;
        validate_embedding(embedding, &format!("chunk '{}'", chunk.id))?;
    }
    if let Some(probe) = chunks.first().and_then(|chunk| chunk.embedding.clone()) {
        vector_store.search(collection, probe, 1, None).await?;
    }

    // Re-ingest: chunk ids are deterministic, so unchanged chunks would simply be overwritten,
    // but the chunks of a document that got shorter or was edited would stay behind as stale hits.
    let removed = vector_store.delete_by_source(collection, source).await?;
    if removed > 0 {
        tracing::info!("[RAG] Replacing {} existing chunk(s) of source '{}' in collection '{}'.", removed, source, collection);
    }

    let stored = chunks.len();
    vector_store.add_chunks(collection, chunks).await?;
    Ok(stored)
}

#[pymethods]
impl PyRagEngine {
    #[new]
    #[pyo3(signature = (model=None, base_url=None, api_key=None, redis_vectorstore_url=None, chunk_size=500, chunk_overlap=50, embedding_timeout=None))]
    fn new(
        model: Option<String>,
        base_url: Option<String>,
        api_key: Option<String>,
        redis_vectorstore_url: Option<String>,
        chunk_size: usize,
        chunk_overlap: usize,
        embedding_timeout: Option<f64>,
    ) -> PyResult<Self> {
        // `embedding_timeout`: seconds allowed for ONE embedding request (default 300). Up to 4
        // batches of 50 chunks are in flight at once; a slow local server needs a larger value.
        let embedding_timeout = match embedding_timeout {
            Some(seconds) => Some(
                std::time::Duration::try_from_secs_f64(seconds)
                    .ok()
                    .filter(|d| !d.is_zero())
                    .ok_or_else(|| {
                        PyValueError::new_err(format!(
                            "'embedding_timeout' must be a positive number of seconds (got {}).",
                            seconds
                        ))
                    })?,
            ),
            None => None,
        };
        // `chunk_size` / `chunk_overlap` are BYTES of UTF-8 text (the engine caps the overlap at chunk_size / 2).
        if chunk_size == 0 {
            return Err(PyValueError::new_err("'chunk_size' must be greater than 0."));
        }
        if chunk_overlap >= chunk_size {
            return Err(PyValueError::new_err(format!(
                "'chunk_overlap' ({}) must be smaller than 'chunk_size' ({}).",
                chunk_overlap, chunk_size
            )));
        }

        // Blank = not given, so that the embedder's defaults apply. `redis_vectorstore_url` is
        // deliberately NOT treated that way: a blank URL must not silently mean "in-memory".
        let (model, base_url, api_key) = (
            non_blank(model.as_deref()),
            non_blank(base_url.as_deref()),
            non_blank(api_key.as_deref()),
        );
        if let Some(url) = &base_url {
            check_http_url("base_url", url)?;
        }

        let mut embedder = UniversalEmbedder::new(api_key, model, base_url)
            .map_err(|e| PyValueError::new_err(e.to_string()))?;
        if let Some(timeout) = embedding_timeout {
            embedder = embedder
                .with_request_timeout(timeout)
                .map_err(|e| PyValueError::new_err(e.to_string()))?;
        }

        let vector_store: Arc<dyn VectorStore> = match redis_vectorstore_url {
            Some(url) => {
                let store = RedisVectorStore::new(&url)
                    .map_err(|e| PyValueError::new_err(format!("Redis connection error: {}", e)))?;
                Arc::new(store)
            }
            None => Arc::new(InMemoryVectorStore::new()),
        };

        Ok(Self {
            embedder: Arc::new(embedder) as Arc<dyn Embedder>,
            vector_store,
            web_parser: Arc::new(WebParser::new()),
            chunk_size,
            chunk_overlap,
        })
    }

    /// Returns the number of stored chunks. Loading the same `source_name` again REPLACES its chunks.
    #[pyo3(signature = (collection, text, source_name, source_type=None))]
    fn load_document(
        &self,
        py: Python,
        collection: String,
        text: String,
        source_name: String,
        source_type: Option<String>,
    ) -> PyResult<usize> {
        let source_type = source_type.unwrap_or_else(|| SOURCE_TYPE_TEXT.to_string());
        check_collection(&collection)?;
        check_tag_value("source_name", &source_name)?;
        check_tag_value("source_type", &source_type)?;
        if text.trim().is_empty() {
            return Err(PyValueError::new_err(format!(
                "Document '{}' has no extractable text: nothing to index.",
                source_name
            )));
        }

        let embedder = self.embedder.clone();
        let vector_store = self.vector_store.clone();
        let chunker = SemanticChunker::new(self.chunk_size, self.chunk_overlap);

        let result = runtime::block_on(py, async move {
            let doc = Document {
                id: uuid::Uuid::new_v4().to_string(),
                content: text,
                metadata: serde_json::json!({"source_type": source_type, "source": source_name})
            };

            ingest_document(embedder.as_ref(), vector_store.as_ref(), &chunker, &collection, &source_name, &doc).await
        })?;

        result.map_err(|e| PyRuntimeError::new_err(format!("RAG loading error: {}", e)))
    }

    #[pyo3(signature = (collection, query, limit=3, filter=None))]
    fn search(
        &self,
        py: Python,
        collection: String,
        query: String,
        limit: usize,
        filter: Option<&Bound<'_, PyDict>>
    ) -> PyResult<Vec<String>> {
        check_collection(&collection)?;
        if query.trim().is_empty() {
            return Err(PyValueError::new_err("'query' must not be empty."));
        }

        let embedder = self.embedder.clone();
        let vector_store = self.vector_store.clone();

        // 1. PyO3 Güvenli Dönüşüm: Python Dict -> JSON String -> Rust serde_json::Value
        // A filter that cannot be understood must never degrade into "no filter": that returns
        // UNFILTERED results to a caller who believes they are scoped to one source.
        let filter_value: Option<Value> = match filter {
            Some(py_dict) => {
                let json_module = py.import("json")?;
                let kwargs = PyDict::new(py);
                // NaN / Infinity are not JSON; without this `dumps` emits text serde_json rejects.
                kwargs.set_item("allow_nan", false)?;
                let json_str: String = json_module
                    .call_method("dumps", (py_dict,), Some(&kwargs))
                    .map_err(|e| PyValueError::new_err(format!("Invalid filter: {}", e.value(py))))?
                    .extract()?;
                let value: Value = serde_json::from_str(&json_str)
                    .map_err(|e| PyValueError::new_err(format!("Invalid filter: {}", e)))?;
                // Same validation the vector stores apply (allowed keys, non-empty string values),
                // surfaced as ValueError before the query is embedded.
                SearchFilter::parse(Some(&value))
                    .map_err(|e| PyValueError::new_err(e.to_string()))?;
                Some(value)
            },
            None => None,
        };

        // 2. Ajanın beklemesini engellemek için thread kilidini (GIL) kaldırıyoruz
        let result = runtime::block_on(py, async {
            let query_vector = embedder.embed_query(&query).await?;

            // YENİ: filter_value parametresini core motora aktarıyoruz
            let search_results = vector_store.search(&collection, query_vector, limit, filter_value).await?;

            let texts: Vec<String> = search_results.into_iter().map(|res| res.chunk.content).collect();
            Ok::<Vec<String>, anyhow::Error>(texts)
        })?;

        match result {
            Ok(texts) => Ok(texts),
            Err(e) => Err(PyRuntimeError::new_err(format!("RAG search error: {}", e))),
        }
    }

    #[pyo3(signature = (collection))]
    fn get_collection_status(&self, py: Python, collection: String) -> PyResult<String> {
        check_collection(&collection)?;
        let vector_store = self.vector_store.clone();

        let result = runtime::block_on(py, async {
            vector_store.get_chunk_count(&collection).await
        })?;

        match result {
            Ok(count) => {
                if count == 0 {
                    Ok(format!("Collection '{}' is empty (0 chunks). There is currently no data in the database.", collection))
                } else {
                    Ok(format!("Collection '{}' is active. It contains a total of {} chunks.", collection, count))
                }
            }
            Err(e) => Err(PyRuntimeError::new_err(format!("Status query error: {}", e))),
        }
    }

    /// Deletes the collection's index and every chunk of it. The only method that also
    /// accepts a name with ':' in it, so that a collection created by version <= 0.2.7
    /// (which allowed such names) can still be removed.
    #[pyo3(signature = (collection))]
    fn drop_collection(&self, py: Python, collection: String) -> PyResult<()> {
        validate_collection_name_for_drop(&collection).map_err(|e| PyValueError::new_err(e.to_string()))?;
        let vector_store = self.vector_store.clone();

        let result = runtime::block_on(py, async {
            vector_store.clear_collection(&collection).await
        })?;

        match result {
            Ok(_) => Ok(()),
            Err(e) => Err(PyRuntimeError::new_err(format!("Collection deletion error: {}", e))),
        }
    }

    /// Returns the number of stored chunks. The URL is the source: loading it again REPLACES its chunks.
    #[pyo3(signature = (url, collection))]
    fn load_from_web(&self, py: Python, url: String, collection: String) -> PyResult<usize> {
        check_collection(&collection)?;
        check_tag_value("url", &url)?;

        let embedder = self.embedder.clone();
        let vector_store = self.vector_store.clone();
        let parser = self.web_parser.clone();
        let chunker = SemanticChunker::new(self.chunk_size, self.chunk_overlap);

        let result = runtime::block_on(py, async move {
            // 1. WebParser: metni çek (metin çıkarılamayan sayfa -> hata)
            let metadata = serde_json::json!({"source_type": SOURCE_TYPE_WEB, "source": url});

            let document = parser.parse(&url, metadata).await
                .map_err(|e| anyhow::anyhow!("Web scraping failed: {}", e))?;

            // 2-3. Chunker -> Embedder -> VectorStore
            ingest_document(embedder.as_ref(), vector_store.as_ref(), &chunker, &collection, &url, &document).await
        })?;

        result.map_err(|e| PyRuntimeError::new_err(format!("Web loader error: {}", e)))
    }

    /// Returns the number of stored chunks. The source defaults to the file NAME (as before), so two
    /// PDFs with the same name in different directories replace each other within one collection;
    /// pass `source_name` (e.g. a relative path) to keep them apart.
    #[pyo3(signature = (file_path, collection, source_name=None))]
    fn load_from_pdf(&self, py: Python, file_path: String, collection: String, source_name: Option<String>) -> PyResult<usize> {
        check_collection(&collection)?;
        let source = match source_name {
            Some(name) => name,
            None => std::path::Path::new(&file_path)
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or(&file_path)
                .to_string(),
        };
        check_tag_value("source_name", &source)?;
        if !std::path::Path::new(&file_path).is_file() {
            return Err(PyFileNotFoundError::new_err(format!("PDF file not found: {}", file_path)));
        }

        let embedder = self.embedder.clone();
        let vector_store = self.vector_store.clone();
        let chunker = SemanticChunker::new(self.chunk_size, self.chunk_overlap);

        let result = runtime::block_on(py, async move {
            // 1. PdfParser: metni çek (taranmış / metinsiz PDF -> hata)
            let metadata = serde_json::json!({"source_type": SOURCE_TYPE_PDF, "source": source});

            let document = PdfParser.parse(&file_path, metadata).await
                .map_err(|e| anyhow::anyhow!("PDF parsing failed: {}", e))?;

            // 2-3. Chunker -> Embedder -> VectorStore
            ingest_document(embedder.as_ref(), vector_store.as_ref(), &chunker, &collection, &source, &document).await
        })?;

        result.map_err(|e| PyRuntimeError::new_err(format!("PDF loader error: {}", e)))
    }
}
