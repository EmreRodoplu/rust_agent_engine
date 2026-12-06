use async_trait::async_trait;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use tokio::sync::RwLock;

use crate::rag::{
    dimension_mismatch_error, metadata_tag_value, tag_values_equal, validate_collection_name,
    validate_collection_name_for_drop,
    validate_embedding, Chunk, SearchFilter, SearchResult, VectorStore,
};

// Çağıran taraf boyutların eşit olduğunu önceden doğrular (add_chunks / search).
fn cosine_similarity(v1: &[f32], v2: &[f32]) -> f32 {
    let mut dot_product = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;

    for (a, b) in v1.iter().zip(v2.iter()) {
        dot_product += a * b;
        norm_a += a * a;
        norm_b += b * b;
    }

    if norm_a == 0.0 || norm_b == 0.0 {
        return 0.0;
    }

    dot_product / (norm_a.sqrt() * norm_b.sqrt())
}

pub struct InMemoryVectorStore {
    collections: Arc<RwLock<HashMap<String, Vec<Chunk>>>>,
}

impl InMemoryVectorStore {
    pub fn new() -> Self {
        Self {
            collections: Arc::new(RwLock::new(HashMap::new())),
        }
    }
}

impl Default for InMemoryVectorStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Koleksiyondaki vektör boyutu (ilk embedding'li chunk'tan okunur).
fn collection_dim(chunks: &[Chunk]) -> Option<usize> {
    chunks.iter().find_map(|c| c.embedding.as_ref().map(|e| e.len()))
}

#[async_trait]
impl VectorStore for InMemoryVectorStore {
    async fn add_chunks(&self, collection: &str, chunks: Vec<Chunk>) -> anyhow::Result<()> {
        validate_collection_name(collection)?;

        let mut map = self.collections.write().await;

        // BOYUT DOĞRULAMA: Redis store ile aynı sözleşme. Önce tüm batch doğrulanır,
        // hata varsa koleksiyona hiçbir şey yazılmaz.
        let mut expected_dim = map.get(collection).and_then(|existing| collection_dim(existing));
        let mut accepted = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let Some(ref embedding) = chunk.embedding else {
                tracing::warn!("[Vector Store] Chunk '{}' has no embedding; skipped.", chunk.id);
                continue;
            };
            validate_embedding(embedding, &format!("chunk '{}'", chunk.id))?;
            match expected_dim {
                Some(dim) if dim != embedding.len() => {
                    return Err(dimension_mismatch_error(collection, dim, embedding.len(), &format!("chunk '{}'", chunk.id)));
                }
                Some(_) => {}
                None => expected_dim = Some(embedding.len()),
            }
            accepted.push(chunk);
        }
        if accepted.is_empty() {
            return Ok(());
        }

        // UPSERT: aynı id'li chunk varsa üzerine yaz (Redis'teki HSET davranışıyla aynı).
        // Deterministik chunk id'leri sayesinde aynı dokümanı tekrar yüklemek kopya üretmez.
        let coll = map.entry(collection.to_string()).or_insert_with(Vec::new);
        let incoming_ids: HashSet<&str> = accepted.iter().map(|c| c.id.as_str()).collect();
        coll.retain(|existing| !incoming_ids.contains(existing.id.as_str()));
        coll.extend(accepted);

        Ok(())
    }

    async fn search(
        &self,
        collection: &str,
        query_embedding: Vec<f32>,
        limit: usize,
        filter: Option<serde_json::Value> // YENİ: Filtre parametresi
    ) -> anyhow::Result<Vec<SearchResult>> {
        validate_collection_name(collection)?;
        // Desteklenmeyen filtre biçimleri sessizce yok sayılmaz, hata döner (Redis store ile aynı)
        let filter = SearchFilter::parse(filter.as_ref())?;
        validate_embedding(&query_embedding, "the search query")?;

        let map = self.collections.read().await;

        let Some(chunks) = map.get(collection) else {
            return Ok(Vec::new());
        };

        if let Some(dim) = collection_dim(chunks) {
            if dim != query_embedding.len() {
                return Err(dimension_mismatch_error(collection, dim, query_embedding.len(), "the search query"));
            }
        }
        if limit == 0 {
            return Ok(Vec::new());
        }

        // Önce yalnızca (skor, indeks) hesaplanır; chunk'lar (embedding'leriyle birlikte)
        // ancak ilk `limit` sonuç için klonlanır.
        let mut scored: Vec<(f32, usize)> = Vec::new();
        for (idx, chunk) in chunks.iter().enumerate() {
            // YENİ: METADATA ÖN-FİLTRELEME (PRE-FILTERING) KONTROLÜ
            if !filter.matches(&chunk.metadata) {
                continue; // Şartları sağlamıyorsa vektör hesabına hiç girme (Performans!)
            }

            if let Some(ref embedding) = chunk.embedding {
                let score = cosine_similarity(&query_embedding, embedding);
                if score.is_nan() {
                    continue;
                }
                scored.push((score, idx));
            }
        }

        scored.sort_by(|a, b| b.0.total_cmp(&a.0));
        scored.truncate(limit);

        Ok(scored
            .into_iter()
            .map(|(score, idx)| SearchResult { chunk: chunks[idx].clone(), score })
            .collect())
    }

    async fn clear_collection(&self, collection: &str) -> anyhow::Result<()> {
        validate_collection_name_for_drop(collection)?;
        let mut map = self.collections.write().await;
        if map.contains_key(collection) {
            map.remove(collection);
        }
        else {
            tracing::warn!("collection '{}' does not exist; delete operation skipped.", collection);
        }

        Ok(())
    }

    async fn get_chunk_count(&self, collection: &str) -> anyhow::Result<usize> {
        validate_collection_name(collection)?;
        let store = self.collections.read().await;
        if let Some(chunks) = store.get(collection) {
            Ok(chunks.len())
        } else {
            Ok(0)
        }

    }

    async fn delete_by_source(&self, collection: &str, source: &str) -> anyhow::Result<usize> {
        validate_collection_name(collection)?;
        if source.trim().is_empty() {
            return Err(anyhow::anyhow!("delete_by_source: source must not be empty."));
        }

        let mut map = self.collections.write().await;
        let Some(chunks) = map.get_mut(collection) else {
            return Ok(0);
        };

        let before = chunks.len();
        chunks.retain(|chunk| !tag_values_equal(&metadata_tag_value(&chunk.metadata, "source"), source));
        Ok(before - chunks.len())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn chunk(id: &str, embedding: Vec<f32>, metadata: serde_json::Value) -> Chunk {
        Chunk {
            id: id.to_string(),
            document_id: "doc".to_string(),
            content: format!("content of {}", id),
            embedding: Some(embedding),
            metadata,
        }
    }

    #[tokio::test]
    async fn rejects_dimension_mismatch_on_add_and_search() {
        let store = InMemoryVectorStore::new();
        store.add_chunks("col", vec![chunk("a", vec![1.0, 0.0, 0.0, 0.0], json!({}))]).await.unwrap();

        // Farklı boyutlu ekleme reddedilir ve hiçbir şey yazılmaz
        let err = store
            .add_chunks("col", vec![chunk("ok", vec![0.0, 1.0, 0.0, 0.0], json!({})), chunk("b", vec![1.0, 0.0], json!({}))])
            .await
            .unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"), "{}", err);
        assert_eq!(store.get_chunk_count("col").await.unwrap(), 1);

        // Aynı batch içindeki tutarsızlık da (boş koleksiyonda) yakalanır
        assert!(store
            .add_chunks("fresh", vec![chunk("x", vec![1.0, 0.0], json!({})), chunk("y", vec![1.0, 0.0, 0.0], json!({}))])
            .await
            .is_err());
        assert_eq!(store.get_chunk_count("fresh").await.unwrap(), 0);

        // Eskiden kısa vektöre kırpıp sahte 1.0 skor dönüyordu
        let err = store.search("col", vec![1.0, 0.0], 5, None).await.unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"), "{}", err);
    }

    #[tokio::test]
    async fn rejects_zero_and_nan_vectors() {
        let store = InMemoryVectorStore::new();
        assert!(store.add_chunks("col", vec![chunk("z", vec![0.0, 0.0], json!({}))]).await.is_err());
        assert!(store.add_chunks("col", vec![chunk("n", vec![f32::NAN, 1.0], json!({}))]).await.is_err());
        store.add_chunks("col", vec![chunk("a", vec![1.0, 0.0], json!({}))]).await.unwrap();
        assert!(store.search("col", vec![0.0, 0.0], 3, None).await.is_err());
        assert!(store.search("col", vec![f32::NAN, 0.0], 3, None).await.is_err());
    }

    #[tokio::test]
    async fn search_orders_by_score_and_respects_limit() {
        let store = InMemoryVectorStore::new();
        let chunks = (0..15)
            .map(|i| chunk(&format!("c{}", i), vec![1.0, i as f32], json!({})))
            .collect();
        store.add_chunks("col", chunks).await.unwrap();

        let results = store.search("col", vec![1.0, 0.0], 12, None).await.unwrap();
        assert_eq!(results.len(), 12);
        assert_eq!(results[0].chunk.id, "c0");
        assert!(results.windows(2).all(|w| w[0].score >= w[1].score));
        assert!(store.search("col", vec![1.0, 0.0], 0, None).await.unwrap().is_empty());
        assert!(store.search("missing", vec![1.0, 0.0], 3, None).await.unwrap().is_empty());
    }

    #[tokio::test]
    async fn filter_semantics_match_redis_store() {
        let store = InMemoryVectorStore::new();
        store
            .add_chunks(
                "col",
                vec![
                    chunk("pdf", vec![1.0, 0.0], json!({"source": "IK_Raporu.pdf", "source_type": "pdf"})),
                    chunk("web", vec![1.0, 0.1], json!({"source": "https://example.com/a?b=c", "source_type": "web"})),
                    chunk("txt", vec![1.0, 0.2], json!({"source": "notlar.txt"})),
                ],
            )
            .await
            .unwrap();

        let ids = |results: Vec<SearchResult>| results.into_iter().map(|r| r.chunk.id).collect::<Vec<_>>();
        let q = vec![1.0, 0.0];

        assert_eq!(ids(store.search("col", q.clone(), 5, Some(json!({"source": "ik_raporu.PDF"}))).await.unwrap()), vec!["pdf"]);
        assert_eq!(ids(store.search("col", q.clone(), 5, Some(json!({"source": "https://example.com/a?b=c"}))).await.unwrap()), vec!["web"]);
        assert_eq!(ids(store.search("col", q.clone(), 5, Some(json!({"source_type": "unknown"}))).await.unwrap()), vec!["txt"]);
        assert_eq!(store.search("col", q.clone(), 5, Some(json!({}))).await.unwrap().len(), 3);
        assert_eq!(store.search("col", q.clone(), 5, Some(serde_json::Value::Null)).await.unwrap().len(), 3);

        // Desteklenmeyen biçimler filtresiz sonuç dönmek yerine hata verir
        for bad in [json!("a.pdf"), json!(["a.pdf"]), json!({"page": 3}), json!({"lang": "tr"})] {
            assert!(store.search("col", q.clone(), 5, Some(bad.clone())).await.is_err(), "{}", bad);
        }
    }

    #[tokio::test]
    async fn reingest_with_same_ids_upserts_and_delete_by_source_removes() {
        let store = InMemoryVectorStore::new();
        let batch = || {
            vec![
                chunk("a-0", vec![1.0, 0.0], json!({"source": "a.txt"})),
                chunk("a-1", vec![0.0, 1.0], json!({"source": "a.txt"})),
                chunk("b-0", vec![1.0, 1.0], json!({"source": "b.txt"})),
            ]
        };
        store.add_chunks("col", batch()).await.unwrap();
        store.add_chunks("col", batch()).await.unwrap();
        assert_eq!(store.get_chunk_count("col").await.unwrap(), 3);

        assert_eq!(store.delete_by_source("col", "A.TXT").await.unwrap(), 2);
        assert_eq!(store.get_chunk_count("col").await.unwrap(), 1);
        assert_eq!(store.delete_by_source("col", "a.txt").await.unwrap(), 0);
        assert_eq!(store.delete_by_source("missing", "a.txt").await.unwrap(), 0);
        assert!(store.delete_by_source("col", "  ").await.is_err());
    }

    #[tokio::test]
    async fn rejects_colliding_collection_names() {
        let store = InMemoryVectorStore::new();
        assert!(store.add_chunks("a:b", vec![chunk("a", vec![1.0], json!({}))]).await.is_err());
        assert!(store.search("a:b", vec![1.0], 1, None).await.is_err());
    }
}
