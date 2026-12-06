use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;


pub mod parser;
pub mod chunker;
pub mod embedder;
pub mod vector_store;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Document {
    pub id: String,
    pub content: String,
    pub metadata: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Chunk {
    pub id: String,
    pub document_id: String,
    pub content: String,
    #[serde(default)]
    pub embedding: Option<Vec<f32>>,
    // GERİYE DÖNÜK UYUMLULUK: 0.2.7 ve öncesinde Redis'e yazılan chunk JSON'larında
    // `metadata` alanı yok; `default` olmadan bu kayıtlar deserialize edilemiyordu.
    #[serde(default)]
    pub metadata: Value, // YENİ EKLENDİ: Artık her parçanın bir kimliği var
}

#[derive(Debug, Clone)]
pub struct SearchResult {
    pub chunk: Chunk,
    pub score: f32,
}

#[async_trait]
pub trait Parser: Send + Sync {
    async fn parse(&self, file_path: &str, metadata: Value) -> anyhow::Result<Document>;
}

pub trait Chunker: Send + Sync {
    fn chunk(&self, document: &Document) -> anyhow::Result<Vec<Chunk>>;
}

#[async_trait]
pub trait Embedder: Send + Sync {
    async fn embed_chunks(&self, chunks: &mut [Chunk]) -> anyhow::Result<()>;

    async fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>>;
}

#[async_trait]
pub trait VectorStore: Send + Sync {

    async fn add_chunks(&self, collection: &str, chunks: Vec<Chunk>) -> anyhow::Result<()>;

    async fn search(
        &self,
        collection: &str,
        query_embedding: Vec<f32>,
        limit: usize,
        filter: Option<Value> // YENİ EKLENDİ: Arama yaparken filtre verebilmek için
    ) -> anyhow::Result<Vec<SearchResult>>;

    async fn clear_collection(&self, collection: &str) -> anyhow::Result<()>;

    async fn get_chunk_count(&self, collection: &str) -> anyhow::Result<usize>;

    /// Bir kaynağa (`metadata.source`) ait tüm chunk'ları siler ve silinen chunk sayısını döner.
    /// Aynı kaynağı yeniden yüklemeden önce çağrılırsa kopya/bayat chunk birikmez.
    /// Eşleşme, `search` filtresiyle aynı kuralı kullanır (trim + büyük/küçük harf duyarsız).
    async fn delete_by_source(&self, _collection: &str, _source: &str) -> anyhow::Result<usize> {
        Err(anyhow::anyhow!("delete_by_source is not supported by this vector store"))
    }
}

// ==========================================
// ORTAK DOĞRULAMA YARDIMCILARI
// (Tüm VectorStore implementasyonları aynı sözleşmeyi uygulasın diye burada duruyor)
// ==========================================

/// Aramada filtre olarak kullanılabilen metadata alanları (Redis indeksindeki TAG alanları).
pub const FILTERABLE_FIELDS: &[&str] = &["source", "source_type"];

/// Metadata'da ilgili alan yoksa (veya string değilse) indekse yazılan varsayılan değer.
pub const UNKNOWN_TAG_VALUE: &str = "unknown";

/// Doğrulanmış, tipli arama filtresi: `(alan, değer)` çiftleri. Hepsi AND'lenir.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SearchFilter {
    pub conditions: Vec<(String, String)>,
}

impl SearchFilter {
    pub fn is_empty(&self) -> bool {
        self.conditions.is_empty()
    }

    /// Ham JSON filtreyi doğrular. `None`, `null` ve `{}` "filtre yok" demektir.
    /// Desteklenmeyen her biçim (obje olmayan filtre, bilinmeyen anahtar, string olmayan
    /// ya da boş değer) sessizce yok sayılmak yerine HATA döner; aksi halde çağıran
    /// sonuçların filtrelendiğini sanırken filtresiz sonuç alırdı.
    pub fn parse(filter: Option<&Value>) -> anyhow::Result<Self> {
        let obj = match filter {
            None | Some(Value::Null) => return Ok(Self::default()),
            Some(Value::Object(obj)) => obj,
            Some(other) => {
                return Err(anyhow::anyhow!(
                    "Invalid filter: expected a JSON object like {{\"source\": \"file.pdf\"}}, got: {}",
                    other
                ));
            }
        };

        let mut conditions = Vec::with_capacity(obj.len());
        for (key, value) in obj {
            if !FILTERABLE_FIELDS.contains(&key.as_str()) {
                return Err(anyhow::anyhow!(
                    "Invalid filter key '{}': only {:?} can be used as filter keys.",
                    key, FILTERABLE_FIELDS
                ));
            }
            let Some(text) = value.as_str() else {
                return Err(anyhow::anyhow!(
                    "Invalid filter value for '{}': expected a string, got: {}",
                    key, value
                ));
            };
            let text = text.trim();
            if text.is_empty() {
                return Err(anyhow::anyhow!("Invalid filter value for '{}': value must not be empty.", key));
            }
            if text.chars().any(|c| c.is_control()) {
                return Err(anyhow::anyhow!("Invalid filter value for '{}': control characters are not allowed.", key));
            }
            conditions.push((key.clone(), text.to_string()));
        }
        Ok(Self { conditions })
    }

    /// Bir chunk'ın metadata'sı bu filtreyi sağlıyor mu? (In-memory store ve testler için.)
    pub fn matches(&self, metadata: &Value) -> bool {
        self.conditions
            .iter()
            .all(|(key, expected)| tag_values_equal(&metadata_tag_value(metadata, key), expected))
    }
}

/// Bir metadata alanının indekslenen TAG değerini verir; alan yoksa `"unknown"`.
/// Redis store HSET'e bu değeri yazar, in-memory store aynı değerle karşılaştırır.
pub fn metadata_tag_value(metadata: &Value, key: &str) -> String {
    metadata
        .get(key)
        .and_then(|v| v.as_str())
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .unwrap_or(UNKNOWN_TAG_VALUE)
        .to_string()
}

/// RediSearch TAG alanlarının eşleşme kuralı: baştaki/sondaki boşluk önemsiz, büyük/küçük harf duyarsız.
pub fn tag_values_equal(a: &str, b: &str) -> bool {
    a.trim().to_lowercase() == b.trim().to_lowercase()
}

/// Koleksiyon adını doğrular. `:` yasaktır çünkü Redis anahtar öneki `rag:{collection}:` olduğundan
/// `a` koleksiyonunun indeksi `a:b` koleksiyonunun anahtarlarını da kapsar (arama sızıntısı ve
/// `clear_collection("a")` ile `a:b` verisinin silinmesi).
pub fn validate_collection_name(collection: &str) -> anyhow::Result<()> {
    if collection.trim().is_empty() {
        return Err(anyhow::anyhow!("Invalid collection name: name must not be empty."));
    }
    if collection != collection.trim() {
        return Err(anyhow::anyhow!("Invalid collection name '{}': leading/trailing whitespace is not allowed.", collection));
    }
    if collection.len() > 256 {
        return Err(anyhow::anyhow!("Invalid collection name: longer than 256 bytes."));
    }
    if let Some(bad) = collection.chars().find(|c| *c == ':' || c.is_control()) {
        return Err(anyhow::anyhow!(
            "Invalid collection name '{}': character {:?} is not allowed (':' would collide with other collections' key prefixes).",
            collection, bad
        ));
    }
    Ok(())
}

/// The only operation that accepts names `validate_collection_name` rejects today: versions
/// up to 0.2.7 allowed ':' (and surrounding whitespace) in collection names, and such a
/// collection must still be removable after the upgrade.
pub fn validate_collection_name_for_drop(collection: &str) -> anyhow::Result<()> {
    if collection.trim().is_empty() {
        return Err(anyhow::anyhow!("Invalid collection name: name must not be empty."));
    }
    if collection.len() > 256 {
        return Err(anyhow::anyhow!("Invalid collection name: longer than 256 bytes."));
    }
    if let Some(bad) = collection.chars().find(|c| c.is_control()) {
        return Err(anyhow::anyhow!(
            "Invalid collection name '{}': character {:?} is not allowed.",
            collection, bad
        ));
    }
    Ok(())
}

/// Embedding vektörünü doğrular: boş olamaz, NaN/sonsuz içeremez, sıfır vektör olamaz
/// (kosinüs benzerliği tanımsız -> Redis'te NaN skor). `what` hata mesajında kullanılır.
pub fn validate_embedding(embedding: &[f32], what: &str) -> anyhow::Result<()> {
    if embedding.is_empty() {
        return Err(anyhow::anyhow!("Invalid embedding for {}: vector is empty.", what));
    }
    if embedding.iter().any(|v| !v.is_finite()) {
        return Err(anyhow::anyhow!("Invalid embedding for {}: vector contains NaN or infinite values.", what));
    }
    if embedding.iter().all(|v| *v == 0.0) {
        return Err(anyhow::anyhow!(
            "Invalid embedding for {}: zero vector (the embedding model returned an unusable vector).",
            what
        ));
    }
    Ok(())
}

/// Boyut uyuşmazlığı için ortak, aksiyon alınabilir hata mesajı.
pub fn dimension_mismatch_error(collection: &str, expected: usize, got: usize, what: &str) -> anyhow::Error {
    anyhow::anyhow!(
        "Embedding dimension mismatch in collection '{}': the collection uses {}-dimensional vectors but {} has {} dimensions. \
         The embedding model was probably changed; use the original model or drop the collection and ingest it again.",
        collection, expected, what, got
    )
}

/// Süreçler/sürümler arası KARARLI 64-bit hash (FNV-1a). `std` hasher'ları kararlılık garantisi
/// vermediği için kalıcı kimlik üretiminde (chunk id, araç adı eki) bu kullanılır.
pub fn stable_hash64(seed: u64, data: &[u8]) -> u64 {
    let mut hash = 0xcbf29ce484222325u64 ^ seed;
    for byte in data {
        hash ^= *byte as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Aynı (kaynak, sıra, içerik) üçlüsü için her zaman aynı chunk id'sini üretir (UUID biçiminde).
/// Böylece aynı dokümanı tekrar yüklemek yeni kopyalar eklemek yerine mevcut kayıtların üzerine yazar.
pub fn deterministic_chunk_id(source: &str, index: usize, content: &str) -> String {
    let mut data = Vec::with_capacity(source.len() + content.len() + 24);
    data.extend_from_slice(&(source.len() as u64).to_le_bytes());
    data.extend_from_slice(source.as_bytes());
    data.extend_from_slice(&(index as u64).to_le_bytes());
    data.extend_from_slice(content.as_bytes());

    let high = stable_hash64(0, &data);
    let low = stable_hash64(0x9e3779b97f4a7c15, &data);
    uuid::Uuid::from_u128(((high as u128) << 64) | low as u128).to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn legacy_chunk_json_without_metadata_deserializes() {
        // 0.2.7'nin Redis'e yazdığı biçim: `metadata` alanı yok.
        let legacy = r#"{"id":"c1","document_id":"d1","content":"eski kayıt","embedding":[0.1,0.2]}"#;
        let chunk: Chunk = serde_json::from_str(legacy).expect("legacy chunk must deserialize");
        assert_eq!(chunk.content, "eski kayıt");
        assert!(chunk.metadata.is_null());
        assert_eq!(metadata_tag_value(&chunk.metadata, "source"), UNKNOWN_TAG_VALUE);

        // `embedding` alanı da olmayabilir (yeni sürüm Redis'e embedding'siz JSON yazıyor).
        let slim = r#"{"id":"c2","document_id":"d1","content":"x","metadata":{"source":"a.pdf"}}"#;
        let chunk: Chunk = serde_json::from_str(slim).unwrap();
        assert!(chunk.embedding.is_none());
        assert_eq!(metadata_tag_value(&chunk.metadata, "source"), "a.pdf");
    }

    #[test]
    fn filter_parse_accepts_empty_shapes() {
        assert!(SearchFilter::parse(None).unwrap().is_empty());
        assert!(SearchFilter::parse(Some(&Value::Null)).unwrap().is_empty());
        assert!(SearchFilter::parse(Some(&json!({}))).unwrap().is_empty());
    }

    #[test]
    fn filter_parse_rejects_unsupported_shapes() {
        for bad in [
            json!("a.pdf"),
            json!(["a.pdf"]),
            json!(3),
            json!({"page": 3}),
            json!({"lang": "tr"}),
            json!({"source": 3}),
            json!({"source": ["a", "b"]}),
            json!({"source": "   "}),
            json!({"source": "a\nb"}),
            json!({"source_type:{pdf} | @source_type": "web"}),
        ] {
            assert!(SearchFilter::parse(Some(&bad)).is_err(), "must be rejected: {}", bad);
        }
    }

    #[test]
    fn filter_matches_like_a_redis_tag() {
        let filter = SearchFilter::parse(Some(&json!({"source": " IK_Raporu.PDF ", "source_type": "pdf"}))).unwrap();
        assert!(filter.matches(&json!({"source": "ik_raporu.pdf", "source_type": "PDF"})));
        assert!(!filter.matches(&json!({"source": "ik_raporu.pdf", "source_type": "web"})));
        assert!(!filter.matches(&json!({"source": "baska.pdf", "source_type": "pdf"})));

        // Alan yoksa Redis'e "unknown" yazılıyor; in-memory de aynı şekilde eşleşmeli.
        let unknown = SearchFilter::parse(Some(&json!({"source_type": "unknown"}))).unwrap();
        assert!(unknown.matches(&json!({"source": "notlar.txt"})));
        assert!(unknown.matches(&Value::Null));
    }

    #[test]
    fn collection_name_validation() {
        for ok in ["hr_collection", "swe-collection", "şirket kuralları", "docs.v2"] {
            assert!(validate_collection_name(ok).is_ok(), "{}", ok);
        }
        for bad in ["", "   ", "a:b", " lead", "trail ", "a\nb"] {
            assert!(validate_collection_name(bad).is_err(), "{:?}", bad);
        }
    }

    #[test]
    fn embedding_validation() {
        assert!(validate_embedding(&[0.1, -0.2], "x").is_ok());
        assert!(validate_embedding(&[], "x").is_err());
        assert!(validate_embedding(&[0.0, 0.0], "x").is_err());
        assert!(validate_embedding(&[f32::NAN, 1.0], "x").is_err());
        assert!(validate_embedding(&[f32::INFINITY, 1.0], "x").is_err());
    }

    #[test]
    fn deterministic_chunk_ids_are_stable_and_distinct() {
        let a = deterministic_chunk_id("a.pdf", 0, "merhaba");
        assert_eq!(a, deterministic_chunk_id("a.pdf", 0, "merhaba"));
        assert_ne!(a, deterministic_chunk_id("a.pdf", 1, "merhaba"));
        assert_ne!(a, deterministic_chunk_id("b.pdf", 0, "merhaba"));
        assert_ne!(a, deterministic_chunk_id("a.pdf", 0, "merhaba!"));
        // (kaynak, içerik) sınırı karışmamalı
        assert_ne!(deterministic_chunk_id("ab", 0, "c"), deterministic_chunk_id("a", 0, "bc"));
        assert!(uuid::Uuid::parse_str(&a).is_ok());
        // Değer sürümler arası sabit kalmalı (Redis anahtarlarına yazılıyor).
        assert_eq!(stable_hash64(0, b""), 0xcbf29ce484222325);
        assert_eq!(stable_hash64(0, b"a"), 0xaf63dc4c8601ec8c);
    }
}
