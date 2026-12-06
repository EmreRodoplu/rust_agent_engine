use std::time::Duration;

use async_trait::async_trait;
use redis::aio::ConnectionManager;
use tokio::sync::OnceCell;

use crate::rag::{
    dimension_mismatch_error, metadata_tag_value, tag_values_equal, validate_collection_name,
    validate_collection_name_for_drop, validate_embedding, Chunk, SearchFilter, SearchResult,
    VectorStore, UNKNOWN_TAG_VALUE,
};

/// İndeks şemasındaki TAG alanları: (alan adı, TAG ayırıcısı).
/// `crate::rag::FILTERABLE_FIELDS` ile aynı alanlar olmalıdır.
const TAG_FIELDS: &[(&str, char)] = &[("source", '|'), ("source_type", ',')];

/// Tek pipeline'da gönderilecek HSET sayısı.
const WRITE_BATCH_SIZE: usize = 200;

/// Bağlantı kurulum zaman aşımı (Redis erişilemezken çağrı süresiz asılı kalmasın).
const REDIS_CONNECT_TIMEOUT: Duration = Duration::from_secs(5);
/// Tek bir komut/pipeline için yanıt zaman aşımı. 200'lük vektör pipeline'ları ve büyük
/// FT.SEARCH yanıtları için scheduler/memory'deki değerlerden bilinçli olarak daha uzun.
const REDIS_RESPONSE_TIMEOUT: Duration = Duration::from_secs(30);
const REDIS_RECONNECT_RETRIES: usize = 2;

pub struct RedisVectorStore {
    client: redis::Client,
    // ConnectionManager: bağlantı koptuğunda (Redis restart, broken pipe, reset) kendiliğinden
    // yeniden bağlanır. Eski OnceCell<MultiplexedConnection> ilk kopmadan sonra süreç yeniden
    // başlatılana kadar kalıcı olarak bozuk kalıyordu ve hiçbir zaman aşımı yoktu.
    conn: OnceCell<ConnectionManager>,
}

impl RedisVectorStore {
    pub fn new(redis_url: &str) -> anyhow::Result<Self> {
        let client = redis::Client::open(redis_url)?;
        Ok(Self {
            client,
            conn: OnceCell::new()
        })
    }

    async fn get_conn(&self) -> anyhow::Result<ConnectionManager> {
        // Başarısız kurulum OnceCell'e yazılmaz; bir sonraki çağrı yeniden dener.
        let conn = self.conn.get_or_try_init(|| async {
            ConnectionManager::new_with_backoff_and_timeouts(
                self.client.clone(),
                2,
                100,
                REDIS_RECONNECT_RETRIES,
                REDIS_RESPONSE_TIMEOUT,
                REDIS_CONNECT_TIMEOUT,
            ).await
        }).await.map_err(|e| anyhow::anyhow!("Failed to establish Redis connection: {}", e))?;

        Ok(conn.clone())
    }

    /// Mevcut indeksin şemasını okur. İndeks yoksa `Ok(None)`.
    async fn read_index_schema(&self, collection: &str) -> anyhow::Result<Option<IndexSchema>> {
        let mut conn = self.get_conn().await?;
        let info: redis::RedisResult<redis::Value> = redis::cmd("FT.INFO")
            .arg(index_name(collection))
            .query_async(&mut conn).await;

        match info {
            Ok(value) => Ok(Some(parse_index_schema(&value))),
            Err(e) if is_missing_index_error(&e.to_string()) => Ok(None),
            Err(e) => Err(describe_redis_error(e)),
        }
    }

    /// ŞEMA GÖÇÜ: 0.2.7 ve öncesinin oluşturduğu indekslerde `source`/`source_type` TAG alanları
    /// yok; bu durumda filtreli aramalar sessizce boş dönüyordu. Eksik alanlar FT.ALTER ile eklenir.
    async fn migrate_tag_fields(&self, collection: &str, schema: &IndexSchema) -> anyhow::Result<()> {
        if schema.fields.is_empty() {
            return Ok(()); // FT.INFO çıktısı tanınmadı; şemaya dokunma
        }
        let mut conn = self.get_conn().await?;
        let mut migrated = false;
        for (field, separator) in TAG_FIELDS {
            if schema.has_field(field) {
                continue;
            }
            let result: redis::RedisResult<()> = redis::cmd("FT.ALTER")
                .arg(index_name(collection))
                .arg("SCHEMA").arg("ADD")
                .arg(*field).arg("TAG").arg("SEPARATOR").arg(separator.to_string())
                .query_async(&mut conn).await;

            match result {
                Ok(()) => {
                    migrated = true;
                    tracing::info!(
                        "[Vector Store] Migrated legacy index {}: added TAG field '{}'.",
                        index_name(collection), field
                    );
                }
                Err(e) if is_duplicate_field_error(&e.to_string()) => {}
                Err(e) => {
                    return Err(anyhow::anyhow!(
                        "Collection '{}' was created by an older version and its index has no '{}' field, so metadata filters cannot work. \
                         Automatic migration (FT.ALTER) failed: {}. Drop the collection and ingest it again.",
                        collection, field, e
                    ));
                }
            }
        }
        if migrated {
            self.backfill_unknown_tags(collection).await?;
        }
        Ok(())
    }

    /// Hashes written before the TAG fields existed carry no `source` / `source_type` at all,
    /// and RediSearch does not index a missing field: those chunks would match NO filter,
    /// not even "unknown". Right after the schema migration every such hash gets the
    /// documented default (HSETNX: existing values are never overwritten).
    async fn backfill_unknown_tags(&self, collection: &str) -> anyhow::Result<()> {
        let mut conn = self.get_conn().await?;
        let pattern = format!("{}*", escape_glob(&key_prefix(collection)));
        let mut cursor: u64 = 0;
        let mut touched = 0usize;
        loop {
            let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH").arg(&pattern)
                .arg("COUNT").arg(1000)
                .query_async(&mut conn).await?;
            if !keys.is_empty() {
                let mut pipe = redis::pipe();
                for key in &keys {
                    for (field, _) in TAG_FIELDS {
                        pipe.cmd("HSETNX").arg(key).arg(*field).arg(UNKNOWN_TAG_VALUE).ignore();
                    }
                }
                let _: () = pipe.query_async(&mut conn).await?;
                touched += keys.len();
            }
            if next == 0 {
                break;
            }
            cursor = next;
        }
        tracing::info!(
            "[Vector Store] Collection '{}': {} legacy chunk(s) without metadata are now filterable as \"{}\". Re-ingest them to get real source values.",
            collection, touched, UNKNOWN_TAG_VALUE
        );
        Ok(())
    }

    async fn ensure_index(&self, collection: &str, dim: usize) -> anyhow::Result<()> {
        // İki deneme: FT.CREATE yarışını kaybedersek ("Index already exists") mevcut indeksi doğrula
        for _ in 0..2 {
            if let Some(schema) = self.read_index_schema(collection).await? {
                // BOYUT DOĞRULAMA: farklı boyutlu vektörde HSET başarılı olur ama RediSearch
                // dokümanı indekslemez (aranamayan, DROPINDEX DD ile de silinmeyen yetim kayıt).
                if let Some(index_dim) = schema.vector_dim {
                    if index_dim != dim {
                        return Err(dimension_mismatch_error(collection, index_dim, dim, "the new chunks' embedding"));
                    }
                }
                return self.migrate_tag_fields(collection, &schema).await;
            }

            let mut conn = self.get_conn().await?;
            let prefix = key_prefix(collection);
            // SCHEMA'ya "source" ve "source_type" alanlarını TAG olarak ekledik!
            let create_result: redis::RedisResult<()> = redis::cmd("FT.CREATE")
                .arg(index_name(collection))
                .arg("ON").arg("HASH")
                .arg("PREFIX").arg("1").arg(&prefix)
                .arg("SCHEMA")
                .arg("content").arg("TEXT")
                .arg("source").arg("TAG").arg("SEPARATOR").arg("|")
                .arg("source_type").arg("TAG")
                .arg("vector").arg("VECTOR").arg("HNSW")
                .arg("6")
                .arg("TYPE").arg("FLOAT32")
                .arg("DIM").arg(dim)
                .arg("DISTANCE_METRIC").arg("COSINE")
                .query_async(&mut conn).await;

            match create_result {
                Ok(()) => {
                    tracing::info!("[Vector Store] Created HNSW index with Metadata tags: {}", index_name(collection));
                    return Ok(());
                }
                Err(e) if is_index_exists_error(&e.to_string()) => continue,
                Err(e) => return Err(describe_redis_error(e)),
            }
        }
        Err(anyhow::anyhow!("Could not create or verify the index for collection '{}'.", collection))
    }
}

fn index_name(collection: &str) -> String {
    format!("idx:{}", collection)
}

fn key_prefix(collection: &str) -> String {
    format!("rag:{}:", collection)
}

fn f32_vec_to_bytes(vec: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    bytes
}

// ==========================================
// HATA METNİ EŞLEŞTİRME
// ==========================================
// redis crate (0.25) sunucu hatasının ilk kelimesini "kod" sayıp `"{kod}: {detay}"` basıyor:
//   "Unknown Index name"   -> "Unknown: Index name"
//   "No such index idx:x"  -> "No: such index idx:x"
//   "Index already exists" -> "Index: already exists"
// RediSearch sürümleri arasında büyük/küçük harf de değişiyor. Bu yüzden karşılaştırma,
// harf/rakam dışındaki her şey tek boşluğa indirgenmiş küçük harfli metin üzerinde yapılır.

fn normalize_error_text(message: &str) -> String {
    let mut normalized = String::with_capacity(message.len());
    for c in message.chars() {
        if c.is_alphanumeric() {
            normalized.extend(c.to_lowercase());
        } else if !normalized.ends_with(' ') && !normalized.is_empty() {
            normalized.push(' ');
        }
    }
    normalized.trim_end().to_string()
}

fn is_missing_index_error(message: &str) -> bool {
    let text = normalize_error_text(message);
    text.contains("unknown index name") || text.contains("no such index")
}

fn is_index_exists_error(message: &str) -> bool {
    normalize_error_text(message).contains("index already exists")
}

fn is_duplicate_field_error(message: &str) -> bool {
    normalize_error_text(message).contains("duplicate field")
}

fn is_vector_size_error(message: &str) -> bool {
    let text = normalize_error_text(message);
    text.contains("does not match index") && text.contains("expected size")
}

fn is_unknown_command_error(message: &str) -> bool {
    normalize_error_text(message).contains("unknown command")
}

/// Redis hatasını, mümkünse ne yapılacağını söyleyen bir hataya çevirir.
fn describe_redis_error(e: redis::RedisError) -> anyhow::Error {
    if is_unknown_command_error(&e.to_string()) {
        return anyhow::anyhow!(
            "The Redis server does not support RediSearch commands ({}). The Redis vector store requires Redis Stack / the RediSearch module.",
            e
        );
    }
    e.into()
}

// ==========================================
// FİLTRE SORGUSU
// ==========================================

/// RediSearch TAG sorgusu için değeri escape eder: harf/rakam olmayan HER ASCII karakterin
/// (boşluk, `: / ? = & ( ) { } | * ' " \ @ !` ...) önüne `\` konur. Böylece URL'ler ve
/// parantezli dosya adları sözdizimi hatası vermez ve değer sorguya yapı enjekte edemez.
fn escape_tag_value(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len() * 2);
    for c in value.chars() {
        if c.is_ascii() && !c.is_ascii_alphanumeric() {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

/// A TAG field splits its value at the separator into SEVERAL tags, so a source like
/// `https://ex.com/q?a=x|b` would also be tagged `b` and match (and be deleted with!) a
/// different document whose source is `b`. The separator is therefore percent-encoded in
/// what is written to the TAG field; the readable value stays in the chunk's `data` JSON.
fn encode_tag_value(value: &str, separator: char) -> String {
    if !value.contains(separator) {
        return value.to_string();
    }
    let mut encoded = String::with_capacity(value.len() + 8);
    for c in value.chars() {
        if c == separator {
            encoded.push_str(&format!("%{:02X}", c as u32));
        } else {
            encoded.push(c);
        }
    }
    encoded
}

/// Doğrulanmış filtreden FT.SEARCH ön-filtre ifadesini üretir. Filtre yoksa (ve YALNIZCA o zaman) `*`.
/// Alan adları yalnızca `TAG_FIELDS` içinden gelebilir (SearchFilter::parse allow-list uygular).
fn build_filter_query(filter: &SearchFilter) -> anyhow::Result<String> {
    if filter.is_empty() {
        return Ok(String::from("*"));
    }

    let mut conditions = Vec::new();
    for (key, value) in &filter.conditions {
        let Some((field, separator)) = TAG_FIELDS.iter().find(|(field, _)| field == key) else {
            return Err(anyhow::anyhow!("Invalid filter key '{}': not an indexed TAG field.", key));
        };
        let exact = format!("@{}:{{{}}}", field, escape_tag_value(&encode_tag_value(value, *separator)));

        // Chunks written before the separator was encoded were split into several tags by the
        // index; they still match when ALL of their parts are present.
        let legacy: Vec<String> = if value.contains(*separator) {
            value
                .split(*separator)
                .map(|p| p.trim())
                .filter(|p| !p.is_empty())
                .map(|part| format!("@{}:{{{}}}", field, escape_tag_value(part)))
                .collect()
        } else {
            Vec::new()
        };

        if legacy.is_empty() {
            conditions.push(exact);
        } else {
            conditions.push(format!("({} | ({}))", exact, legacy.join(" ")));
        }
    }
    // Every condition yields at least its exact term: a non-empty filter can never
    // degrade to the match-all query.
    Ok(conditions.join(" "))
}

/// What is written to the TAG field `field` of a chunk (see [`encode_tag_value`]).
fn stored_tag_value(metadata: &serde_json::Value, field: &str) -> String {
    let separator = TAG_FIELDS
        .iter()
        .find(|(name, _)| *name == field)
        .map(|(_, separator)| *separator)
        .unwrap_or('\0');
    encode_tag_value(&metadata_tag_value(metadata, field), separator)
}

/// SCAN MATCH deseninde özel anlamı olan karakterleri escape eder.
fn escape_glob(text: &str) -> String {
    let mut escaped = String::with_capacity(text.len());
    for c in text.chars() {
        if matches!(c, '*' | '?' | '[' | ']' | '\\') {
            escaped.push('\\');
        }
        escaped.push(c);
    }
    escaped
}

// ==========================================
// YANIT AYRIŞTIRMA
// ==========================================

#[derive(Debug, Default, PartialEq)]
struct IndexSchema {
    fields: Vec<String>,
    vector_dim: Option<usize>,
}

impl IndexSchema {
    fn has_field(&self, name: &str) -> bool {
        self.fields.iter().any(|f| f == name)
    }
}

fn value_to_string(value: &redis::Value) -> Option<String> {
    match value {
        redis::Value::Data(bytes) => Some(String::from_utf8_lossy(bytes).into_owned()),
        redis::Value::Status(s) => Some(s.clone()),
        redis::Value::Int(n) => Some(n.to_string()),
        redis::Value::Okay => Some("OK".to_string()),
        _ => None,
    }
}

/// Düz `[anahtar, değer, anahtar, değer...]` dizisinde anahtarın değerini bulur.
fn lookup<'a>(pairs: &'a [redis::Value], key: &str) -> Option<&'a redis::Value> {
    let mut i = 0;
    while i + 1 < pairs.len() {
        if value_to_string(&pairs[i]).is_some_and(|k| k.eq_ignore_ascii_case(key)) {
            return Some(&pairs[i + 1]);
        }
        i += 2;
    }
    None
}

/// FT.INFO çıktısından alan adlarını ve vektör boyutunu çıkarır.
fn parse_index_schema(info: &redis::Value) -> IndexSchema {
    let mut schema = IndexSchema::default();
    let redis::Value::Bulk(top) = info else { return schema; };
    let attributes = lookup(top, "attributes").or_else(|| lookup(top, "fields"));
    let Some(redis::Value::Bulk(attributes)) = attributes else { return schema; };

    for attribute in attributes {
        let redis::Value::Bulk(props) = attribute else { continue; };
        let name = lookup(props, "attribute")
            .or_else(|| lookup(props, "identifier"))
            .or_else(|| props.first())
            .and_then(value_to_string);
        let Some(name) = name else { continue; };

        let is_vector = lookup(props, "type")
            .and_then(value_to_string)
            .is_some_and(|t| t.eq_ignore_ascii_case("VECTOR"));
        if is_vector && schema.vector_dim.is_none() {
            schema.vector_dim = lookup(props, "dim")
                .and_then(value_to_string)
                .and_then(|d| d.parse().ok());
        }
        schema.fields.push(name);
    }
    schema
}

/// FT.INFO çıktısından `num_docs` değerini okur.
fn parse_num_docs(info: &redis::Value) -> usize {
    let redis::Value::Bulk(top) = info else { return 0; };
    lookup(top, "num_docs")
        .and_then(value_to_string)
        .and_then(|s| s.parse::<f64>().ok())
        .map_or(0, |n| n.max(0.0) as usize)
}

/// `FT.SEARCH ... RETURN 2 data score` yanıtını ayrıştırır: `[toplam, anahtar, [alan, değer...], ...]`.
fn parse_search_response(result: &redis::Value) -> Vec<SearchResult> {
    let mut matches = Vec::new();
    let redis::Value::Bulk(arr) = result else { return matches; };

    let mut i = 1;
    while i + 1 < arr.len() {
        let key = value_to_string(&arr[i]).unwrap_or_default();
        if let redis::Value::Bulk(ref fields) = arr[i + 1] {
            let data = lookup(fields, "data").and_then(value_to_string);
            let distance = lookup(fields, "score").and_then(value_to_string);

            // Hatalar `.ok()` ile yutulmaz: aranabilir görünen ama sonuçlardan düşen kayıtlar loglanır
            match (data, distance) {
                (Some(json_str), Some(score_str)) => {
                    match (serde_json::from_str::<Chunk>(&json_str), score_str.trim().parse::<f32>()) {
                        (Ok(chunk), Ok(distance)) if !distance.is_nan() => {
                            matches.push(SearchResult { chunk, score: 1.0 - distance });
                        }
                        (Err(e), _) => tracing::warn!("[Vector Store] Skipping '{}': stored chunk JSON could not be parsed: {}", key, e),
                        (_, _) => tracing::warn!("[Vector Store] Skipping '{}': invalid similarity score '{}'", key, score_str),
                    }
                }
                _ => tracing::warn!("[Vector Store] Skipping '{}': search result has no 'data'/'score' field", key),
            }
        }
        i += 2;
    }
    matches.sort_by(|a, b| b.score.total_cmp(&a.score));
    matches
}

/// `FT.SEARCH ... RETURN 1 source` yanıtı: `[toplam, anahtar, [source, değer], ...]` -> (anahtar, source).
fn parse_key_sources(result: &redis::Value) -> Vec<(String, Option<String>)> {
    let redis::Value::Bulk(arr) = result else { return Vec::new(); };
    let mut found = Vec::new();
    let mut i = 1;
    while i < arr.len() {
        let Some(key) = value_to_string(&arr[i]) else {
            i += 1;
            continue;
        };
        let source = match arr.get(i + 1) {
            Some(redis::Value::Bulk(fields)) => {
                i += 1;
                lookup(fields, "source").and_then(value_to_string)
            }
            _ => None,
        };
        found.push((key, source));
        i += 1;
    }
    found
}

#[async_trait]
impl VectorStore for RedisVectorStore {
    async fn add_chunks(&self, collection: &str, chunks: Vec<Chunk>) -> anyhow::Result<()> {
        validate_collection_name(collection)?;

        // Önce tüm batch doğrulanır; hata varsa Redis'e hiçbir şey yazılmaz.
        let mut dim: Option<usize> = None;
        let mut accepted = Vec::with_capacity(chunks.len());
        for chunk in chunks {
            let Some(ref embedding) = chunk.embedding else {
                tracing::warn!("[Vector Store] Chunk '{}' has no embedding; skipped.", chunk.id);
                continue;
            };
            validate_embedding(embedding, &format!("chunk '{}'", chunk.id))?;
            match dim {
                Some(d) if d != embedding.len() => {
                    return Err(dimension_mismatch_error(collection, d, embedding.len(), &format!("chunk '{}'", chunk.id)));
                }
                Some(_) => {}
                None => dim = Some(embedding.len()),
            }
            accepted.push(chunk);
        }
        let Some(dim) = dim else { return Ok(()); };

        self.ensure_index(collection, dim).await?;

        let mut conn = self.get_conn().await?;
        for batch in accepted.chunks_mut(WRITE_BATCH_SIZE) {
            let mut pipe = redis::pipe();
            for chunk in batch.iter_mut() {
                if chunk.id.is_empty() {
                    chunk.id = uuid::Uuid::new_v4().to_string();
                }
                let key = format!("{}{}", key_prefix(collection), chunk.id);

                // Vektör yalnızca ikili `vector` alanında tutulur; `data` JSON'una tekrar yazılmaz
                // (768-1536 boyutlu vektörün JSON hali chunk metninin onlarca katı yer kaplıyordu).
                let vector_bytes = f32_vec_to_bytes(chunk.embedding.as_deref().unwrap_or_default());
                let embedding = chunk.embedding.take();
                let chunk_json = serde_json::to_string(&chunk);
                chunk.embedding = embedding;
                let chunk_json = chunk_json?;

                pipe.cmd("HSET")
                    .arg(&key)
                    .arg("content").arg(&chunk.content)
                    .arg("source").arg(stored_tag_value(&chunk.metadata, "source"))           // DİNAMİK: PDF adı veya web URL'si
                    .arg("source_type").arg(stored_tag_value(&chunk.metadata, "source_type")) // DİNAMİK: 'pdf' veya 'web'
                    .arg("vector").arg(vector_bytes)
                    .arg("data").arg(chunk_json)
                    .ignore();
            }
            let _: () = pipe.query_async(&mut conn).await?;
        }
        Ok(())
    }

    async fn search(
        &self,
        collection: &str,
        query_vector: Vec<f32>,
        limit: usize,
        filter: Option<serde_json::Value> // YENİ EKLENDİ
    ) -> anyhow::Result<Vec<SearchResult>> {
        validate_collection_name(collection)?;
        // Desteklenmeyen filtre biçimleri sessizce yok sayılmaz, hata döner (in-memory store ile aynı)
        let filter = SearchFilter::parse(filter.as_ref())?;
        validate_embedding(&query_vector, "the search query")?;
        if limit == 0 {
            return Ok(Vec::new());
        }

        // 1. Ön Filtreleme (Pre-filtering) Sorgusunu Oluşturma
        let base_query = build_filter_query(&filter)?;
        if !filter.is_empty() {
            // Eski sürümün indeksinde TAG alanları yoksa filtre sessizce 0 sonuç döner; önce göç ettir
            match self.read_index_schema(collection).await? {
                Some(schema) => self.migrate_tag_fields(collection, &schema).await?,
                None => return Ok(Vec::new()),
            }
        }

        let mut conn = self.get_conn().await?;
        let query_bytes = f32_vec_to_bytes(&query_vector);

        // 2. Hibrit Sorguyu Birleştirme: Önce filtrele, sonra K-Nearest Neighbor (KNN) bul
        let search_query = format!("({})=>[KNN {} @vector $query_vec AS score]", base_query, limit);

        // LIMIT verilmezse FT.SEARCH varsayılan olarak en fazla 10 sonuç döner (KNN k'dan bağımsız)
        let result: redis::RedisResult<redis::Value> = redis::cmd("FT.SEARCH")
            .arg(index_name(collection))
            .arg(&search_query) // DİNAMİK SORGU
            .arg("PARAMS").arg("2")
            .arg("query_vec").arg(query_bytes)
            .arg("SORTBY").arg("score")
            .arg("LIMIT").arg(0).arg(limit)
            .arg("DIALECT").arg("2")
            .arg("RETURN").arg("2").arg("data").arg("score")
            .query_async(&mut conn).await;

        let result = match result {
            Ok(val) => val,
            Err(e) => {
                let message = e.to_string();
                if is_missing_index_error(&message) {
                    return Ok(Vec::new());
                }
                if is_vector_size_error(&message) {
                    if let Ok(Some(IndexSchema { vector_dim: Some(dim), .. })) = self.read_index_schema(collection).await {
                        return Err(dimension_mismatch_error(collection, dim, query_vector.len(), "the search query"));
                    }
                }
                if !is_unknown_command_error(&message) {
                    // A server WITHOUT RediSearch answers "unknown command ... with args beginning
                    // with: <args>" and echoes the binary query vector; the redis crate then fails
                    // with "parse error ... invalid utf-8" and the real cause is lost. FT.INFO has
                    // ASCII-only arguments, so its error is the readable one.
                    self.read_index_schema(collection).await?;
                }
                return Err(describe_redis_error(e));
            }
        };

        Ok(parse_search_response(&result))
    }

    async fn clear_collection(&self, collection: &str) -> anyhow::Result<()> {
        // Looser than everywhere else: a collection created by an older version (which
        // accepted ':' in names) must still be removable.
        validate_collection_name_for_drop(collection)?;
        let mut conn = self.get_conn().await?;

        let result: redis::RedisResult<()> = redis::cmd("FT.DROPINDEX")
            .arg(index_name(collection))
            .arg("DD")
            .query_async(&mut conn).await;

        if let Err(e) = result {
            if !is_missing_index_error(&e.to_string()) {
                return Err(describe_redis_error(e));
            }
        }

        // DD yalnızca indekslenmiş dokümanları siler. İndekslenememiş yetim kayıtları
        // (ör. eski sürümün yazdığı farklı boyutlu vektörler) önekten tarayıp temizle.
        let pattern = format!("{}*", escape_glob(&key_prefix(collection)));
        let mut cursor: u64 = 0;
        loop {
            let (next, keys): (u64, Vec<String>) = redis::cmd("SCAN")
                .arg(cursor)
                .arg("MATCH").arg(&pattern)
                .arg("COUNT").arg(1000)
                .query_async(&mut conn).await?;
            if !keys.is_empty() {
                let _: () = redis::cmd("UNLINK").arg(&keys).query_async(&mut conn).await?;
            }
            if next == 0 {
                break;
            }
            cursor = next;
        }

        Ok(())
    }

    async fn get_chunk_count(&self, collection: &str) -> anyhow::Result<usize> {
        validate_collection_name(collection)?;
        let mut conn = self.get_conn().await?;

        let info_result: redis::RedisResult<redis::Value> = redis::cmd("FT.INFO")
            .arg(index_name(collection))
            .query_async(&mut conn).await;

        match info_result {
            Ok(info) => Ok(parse_num_docs(&info)),
            Err(e) => {
                if is_missing_index_error(&e.to_string()) {
                    Ok(0)
                } else {
                    Err(anyhow::anyhow!("Redis FT.INFO error: {}", describe_redis_error(e)))
                }
            }
        }
    }

    async fn delete_by_source(&self, collection: &str, source: &str) -> anyhow::Result<usize> {
        validate_collection_name(collection)?;
        let filter = SearchFilter::parse(Some(&serde_json::json!({ "source": source })))
            .map_err(|e| anyhow::anyhow!("delete_by_source: {}", e))?;
        let query = build_filter_query(&filter)?;
        if filter.is_empty() || query.trim() == "*" {
            // Never reachable through `parse` above; a match-all delete must stay impossible.
            return Err(anyhow::anyhow!("delete_by_source: refusing to delete with a match-all query."));
        }
        let (_, separator) = TAG_FIELDS[0];
        let wanted = [source.trim().to_string(), encode_tag_value(source.trim(), separator)];

        match self.read_index_schema(collection).await? {
            Some(schema) => self.migrate_tag_fields(collection, &schema).await?,
            None => return Ok(0),
        }

        let mut conn = self.get_conn().await?;
        let mut deleted = 0usize;
        // Keys that matched the query but belong to ANOTHER source stay in the index,
        // so the next page has to start behind them.
        let mut skipped = 0usize;
        loop {
            let result: redis::RedisResult<redis::Value> = redis::cmd("FT.SEARCH")
                .arg(index_name(collection))
                .arg(&query)
                .arg("RETURN").arg("1").arg("source")
                .arg("LIMIT").arg(skipped).arg(1000)
                .arg("DIALECT").arg("2")
                .query_async(&mut conn).await;

            let found = match result {
                Ok(value) => parse_key_sources(&value),
                Err(e) if is_missing_index_error(&e.to_string()) => break,
                Err(e) => return Err(describe_redis_error(e)),
            };
            if found.is_empty() {
                break;
            }

            // The index only says "one of the tags matches". A destructive operation needs the
            // EXACT stored value: a legacy chunk of `x|b` is also tagged `b`.
            let (keys, others): (Vec<_>, Vec<_>) = found.into_iter().partition(|(_, stored)| {
                stored
                    .as_deref()
                    .is_some_and(|stored| wanted.iter().any(|w| tag_values_equal(stored, w)))
            });
            skipped += others.len();
            if keys.is_empty() {
                if others.is_empty() {
                    break;
                }
                continue;
            }

            let keys: Vec<String> = keys.into_iter().map(|(key, _)| key).collect();
            let removed: usize = redis::cmd("UNLINK").arg(&keys).query_async(&mut conn).await?;
            if removed == 0 {
                break; // ilerleme yok: sonsuz döngüye girme
            }
            deleted += removed;
        }
        Ok(deleted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn data(s: &str) -> redis::Value {
        redis::Value::Data(s.as_bytes().to_vec())
    }

    #[test]
    fn matches_error_strings_as_printed_by_redis_crate() {
        // redis 0.25'in gerçekte bastığı metinler ("kod: detay")
        for msg in [
            "Unknown: Index name",
            "Unknown: index name",
            "No: such index idx:missing",
            "Redis FT.INFO error: Unknown: index name",
            // sunucunun ham metinleri
            "Unknown Index name",
            "Unknown index name",
            "No such index idx:x",
            "idx:x: no such index",
        ] {
            assert!(is_missing_index_error(msg), "{}", msg);
        }
        for msg in ["Index: already exists", "Index already exists", "ERR index already exists"] {
            assert!(is_index_exists_error(msg), "{}", msg);
            assert!(!is_missing_index_error(msg), "{}", msg);
        }
        for msg in ["Syntax: error at offset 15 near https", "Connection refused (os error 111)", ""] {
            assert!(!is_missing_index_error(msg), "{}", msg);
            assert!(!is_index_exists_error(msg), "{}", msg);
        }
        assert!(is_duplicate_field_error("Duplicate: field in schema - source"));
        assert!(is_vector_size_error("Error: parsing vector similarity query: query vector blob size (32) does not match index's expected size (16)."));
        assert!(is_unknown_command_error("unknown: command 'FT.INFO', with args beginning with: 'idx:x'"));
    }

    #[test]
    fn escapes_every_tag_special_character() {
        assert_eq!(escape_tag_value("ik_raporu.pdf"), "ik\\_raporu\\.pdf");
        assert_eq!(
            escape_tag_value("https://example.com/a?b=c&d=%20"),
            "https\\:\\/\\/example\\.com\\/a\\?b\\=c\\&d\\=\\%20"
        );
        assert_eq!(escape_tag_value("rapor (2024).pdf"), "rapor\\ \\(2024\\)\\.pdf");
        assert_eq!(escape_tag_value("Ahmet'in \"raporu\""), "Ahmet\\'in\\ \\\"raporu\\\"");
        assert_eq!(escape_tag_value("a\\b"), "a\\\\b");
        assert_eq!(escape_tag_value("ik*"), "ik\\*");
        // ASCII dışı harfler olduğu gibi kalır
        assert_eq!(escape_tag_value("şirket kuralları.pdf"), "şirket\\ kuralları\\.pdf");

        // Hiçbir ASCII noktalama/boşluk karakteri escape edilmeden kalmamalı
        let all_ascii: String = (0x20u8..0x7f).map(|b| b as char).collect();
        let escaped = escape_tag_value(&all_ascii);
        let chars: Vec<char> = escaped.chars().collect();
        let mut i = 0;
        while i < chars.len() {
            if chars[i] == '\\' {
                i += 2; // escape + karakter
            } else {
                assert!(chars[i].is_ascii_alphanumeric(), "unescaped {:?}", chars[i]);
                i += 1;
            }
        }
    }

    #[test]
    fn filter_query_cannot_be_injected() {
        let query = |v: serde_json::Value| build_filter_query(&SearchFilter::parse(Some(&v)).unwrap()).unwrap();

        assert_eq!(query(json!({})), "*");
        assert_eq!(query(json!({"source": "d3.txt"})), "@source:{d3\\.txt}");
        assert_eq!(
            query(json!({"source": "a.pdf", "source_type": "pdf"})),
            "@source:{a\\.pdf} @source_type:{pdf}"
        );
        // Değer TAG bloğunu kapatıp yeni koşul ekleyemez ('|' kodlanır; eski, etiketlere
        // bölünmüş kayıtlar için parçaların TAMAMI da aranır)
        assert_eq!(
            query(json!({"source": "zzz}|@source:{giz*"})),
            "(@source:{zzz\\}\\%7C\\@source\\:\\{giz\\*} | (@source:{zzz\\}} @source:{\\@source\\:\\{giz\\*}))"
        );
        // Yalnızca ayırıcıdan oluşan değer ASLA filtresiz `*` sorgusuna düşmez
        assert_eq!(query(json!({"source": "|"})), "@source:{\\%7C}");
        assert_eq!(query(json!({"source": " || "})), "@source:{\\%7C\\%7C}");
        assert_eq!(query(json!({"source_type": ","})), "@source_type:{\\%2C}");
        for value in ["|", "||", " | ", ",", "a|", "|a"] {
            for key in ["source", "source_type"] {
                assert_ne!(query(json!({ key: value })).trim(), "*", "{} = {:?}", key, value);
            }
        }
        // Anahtar enjeksiyonu allow-list'te reddedilir
        assert!(SearchFilter::parse(Some(&json!({"source_type:{pdf} | @source_type": "web"}))).is_err());
        // String olmayan değer artık filtresiz `*` sorgusuna düşmez
        assert!(SearchFilter::parse(Some(&json!({"page": 3}))).is_err());
        assert!(SearchFilter::parse(Some(&json!("not an object"))).is_err());
    }

    #[test]
    fn separators_are_encoded_in_stored_tag_values() {
        assert_eq!(encode_tag_value("a.pdf", '|'), "a.pdf");
        assert_eq!(encode_tag_value("https://ex.com/q?a=x|b", '|'), "https://ex.com/q?a=x%7Cb");
        assert_eq!(encode_tag_value("a,b", ','), "a%2Cb");
        assert_eq!(stored_tag_value(&json!({"source": "x|b"}), "source"), "x%7Cb");
        assert_eq!(stored_tag_value(&json!({"source_type": "pdf"}), "source_type"), "pdf");
        assert_eq!(stored_tag_value(&json!({}), "source"), "unknown");
    }

    #[test]
    fn parses_ft_info_schema() {
        let attr = |items: Vec<redis::Value>| redis::Value::Bulk(items);
        let legacy = redis::Value::Bulk(vec![
            data("index_name"), data("idx:legacy"),
            data("attributes"), redis::Value::Bulk(vec![
                attr(vec![data("identifier"), data("content"), data("attribute"), data("content"), data("type"), data("TEXT")]),
                attr(vec![
                    data("identifier"), data("vector"), data("attribute"), data("vector"), data("type"), data("VECTOR"),
                    data("algorithm"), data("HNSW"), data("data_type"), data("FLOAT32"), data("dim"), redis::Value::Int(768),
                ]),
            ]),
            data("num_docs"), data("17"),
        ]);
        let schema = parse_index_schema(&legacy);
        assert_eq!(schema.vector_dim, Some(768));
        assert!(schema.has_field("content") && schema.has_field("vector"));
        assert!(!schema.has_field("source") && !schema.has_field("source_type"));
        assert_eq!(parse_num_docs(&legacy), 17);

        // Tanınmayan çıktı: alan listesi boş -> göç denenmez
        assert_eq!(parse_index_schema(&redis::Value::Nil), IndexSchema::default());
        assert_eq!(parse_num_docs(&redis::Value::Nil), 0);
    }

    #[test]
    fn parses_search_response_tolerantly() {
        let hit = |key: &str, json: &str, score: &str| {
            vec![data(key), redis::Value::Bulk(vec![data("score"), data(score), data("data"), data(json)])]
        };
        let mut arr = vec![redis::Value::Int(5)];
        // 0.2.7 biçimi: metadata yok, embedding JSON'un içinde
        arr.extend(hit("rag:c:legacy", r#"{"id":"legacy","document_id":"d","content":"eski","embedding":[0.5,0.5]}"#, "0.25"));
        arr.extend(hit("rag:c:new", r#"{"id":"new","document_id":"d","content":"yeni","embedding":null,"metadata":{"source":"a.pdf"}}"#, "0.1"));
        arr.extend(hit("rag:c:nan", r#"{"id":"nan","document_id":"d","content":"x"}"#, "nan"));
        arr.extend(hit("rag:c:badscore", r#"{"id":"bad","document_id":"d","content":"x"}"#, "abc"));
        arr.extend(hit("rag:c:badjson", "{not json", "0.0"));

        let results = parse_search_response(&redis::Value::Bulk(arr));
        let ids: Vec<&str> = results.iter().map(|r| r.chunk.id.as_str()).collect();
        assert_eq!(ids, vec!["new", "legacy"]); // skora göre sıralı; bozuk kayıtlar sahte 1.0 skorla dönmez
        assert!((results[0].score - 0.9).abs() < 1e-6);
        assert!(results[1].chunk.metadata.is_null());

        assert!(parse_search_response(&redis::Value::Bulk(vec![redis::Value::Int(0)])).is_empty());
        assert!(parse_search_response(&redis::Value::Nil).is_empty());
        assert_eq!(
            parse_key_sources(&redis::Value::Bulk(vec![
                redis::Value::Int(3),
                data("rag:c:1"), redis::Value::Bulk(vec![data("source"), data("a.pdf")]),
                data("rag:c:2"), redis::Value::Bulk(vec![]),
                data("rag:c:3"),
            ])),
            vec![
                ("rag:c:1".to_string(), Some("a.pdf".to_string())),
                ("rag:c:2".to_string(), None),
                ("rag:c:3".to_string(), None),
            ]
        );
    }

    #[test]
    fn glob_escaping_for_scan() {
        assert_eq!(escape_glob("rag:a*b?[c]:"), "rag:a\\*b\\?\\[c\\]:");
    }

    /// Gerçek RediSearch'e karşı uçtan uca test. Varsayılan olarak çalışmaz; ATILABİLİR bir
    /// redis-stack örneğiyle çalıştırın (test, `ragtest_` önekli koleksiyonları siler):
    ///   REDIS_TEST_URL=redis://127.0.0.1:6390 cargo test -p rust_agent_engine_core redis_store -- --ignored
    #[tokio::test]
    #[ignore]
    async fn redis_integration() {
        let Ok(url) = std::env::var("REDIS_TEST_URL") else {
            eprintln!("REDIS_TEST_URL is not set; skipping");
            return;
        };
        let store = RedisVectorStore::new(&url).unwrap();
        let chunk = |id: &str, embedding: Vec<f32>, metadata: serde_json::Value| Chunk {
            id: id.to_string(),
            document_id: "doc".to_string(),
            content: format!("content of {}", id),
            embedding: Some(embedding),
            metadata,
        };
        let ids = |results: Vec<SearchResult>| results.into_iter().map(|r| r.chunk.id).collect::<Vec<_>>();

        // --- Olmayan koleksiyon: hata değil, boş sonuç ---
        let col = "ragtest_main";
        store.clear_collection(col).await.unwrap();
        store.clear_collection(col).await.unwrap();
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 0);
        assert!(store.search(col, vec![1.0, 0.0, 0.0, 0.0], 5, None).await.unwrap().is_empty());
        assert!(store.search(col, vec![1.0, 0.0, 0.0, 0.0], 5, Some(json!({"source": "x"}))).await.unwrap().is_empty());
        assert_eq!(store.delete_by_source(col, "x").await.unwrap(), 0);

        // --- LIMIT: 10'dan fazla sonuç dönebilmeli ---
        let mut chunks: Vec<Chunk> = (0..25)
            .map(|i| chunk(&format!("c{}", i), vec![1.0, i as f32 * 0.1, 0.0, 0.0], json!({"source": "bulk.txt"})))
            .collect();
        chunks.push(chunk("web", vec![0.0, 0.0, 1.0, 0.0], json!({"source": "https://example.com/a?b=c&d=1", "source_type": "web"})));
        chunks.push(chunk("paren", vec![0.0, 0.0, 0.9, 0.1], json!({"source": "rapor (2024).pdf", "source_type": "pdf"})));
        chunks.push(chunk("quote", vec![0.0, 0.0, 0.8, 0.2], json!({"source": "Ahmet'in raporu.pdf", "source_type": "pdf"})));
        chunks.push(chunk("secret", vec![0.0, 0.0, 0.7, 0.3], json!({"source": "gizli.pdf", "source_type": "pdf"})));
        store.add_chunks(col, chunks.clone()).await.unwrap();
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 29);
        let results = store.search(col, vec![1.0, 0.0, 0.0, 0.0], 20, None).await.unwrap();
        assert_eq!(results.len(), 20);
        assert_eq!(results[0].chunk.id, "c0");
        assert!(results[0].chunk.embedding.is_none(), "embedding must not be duplicated into the data JSON");

        // --- Filtre escaping ---
        let q = vec![0.0, 0.0, 1.0, 0.0];
        assert_eq!(ids(store.search(col, q.clone(), 5, Some(json!({"source": "https://example.com/a?b=c&d=1"}))).await.unwrap()), vec!["web"]);
        assert_eq!(ids(store.search(col, q.clone(), 5, Some(json!({"source": "rapor (2024).pdf"}))).await.unwrap()), vec!["paren"]);
        assert_eq!(ids(store.search(col, q.clone(), 5, Some(json!({"source": "AHMET'in raporu.pdf"}))).await.unwrap()), vec!["quote"]);
        assert_eq!(store.search(col, q.clone(), 50, Some(json!({"source_type": "unknown"}))).await.unwrap().len(), 25);
        // wildcard / enjeksiyon artık eşleşmez
        assert!(store.search(col, q.clone(), 5, Some(json!({"source": "giz*"}))).await.unwrap().is_empty());
        assert!(store.search(col, q.clone(), 5, Some(json!({"source": "zzz}|@source:{giz*"}))).await.unwrap().is_empty());
        assert!(store.search(col, q.clone(), 5, Some(json!({"page": 3}))).await.is_err());

        // --- Tekrar yükleme kopya üretmez; delete_by_source temizler ---
        store.add_chunks(col, chunks).await.unwrap();
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 29);
        assert_eq!(store.delete_by_source(col, "bulk.txt").await.unwrap(), 25);
        assert_eq!(store.delete_by_source(col, "https://example.com/a?b=c&d=1").await.unwrap(), 1);
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 3);

        // --- Boyut doğrulama ---
        let err = store.add_chunks(col, vec![chunk("dim8", vec![1.0; 8], json!({}))]).await.unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"), "{}", err);
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 3);
        let err = store.search(col, vec![1.0; 8], 5, None).await.unwrap_err();
        assert!(err.to_string().contains("dimension mismatch"), "{}", err);
        assert!(store.search(col, vec![0.0; 4], 5, None).await.is_err());

        // --- 0.2.7 indeksi + metadata'sız eski kayıt ---
        let legacy = "ragtest_legacy";
        store.clear_collection(legacy).await.unwrap();
        let mut conn = store.get_conn().await.unwrap();
        let _: () = redis::cmd("FT.CREATE")
            .arg(index_name(legacy)).arg("ON").arg("HASH").arg("PREFIX").arg("1").arg(key_prefix(legacy))
            .arg("SCHEMA").arg("content").arg("TEXT")
            .arg("vector").arg("VECTOR").arg("HNSW").arg("6").arg("TYPE").arg("FLOAT32").arg("DIM").arg(4).arg("DISTANCE_METRIC").arg("COSINE")
            .query_async(&mut conn).await.unwrap();
        let _: () = redis::cmd("HSET")
            .arg(format!("{}old", key_prefix(legacy)))
            .arg("content").arg("eski kayıt")
            .arg("vector").arg(f32_vec_to_bytes(&[1.0, 0.0, 0.0, 0.0]))
            .arg("data").arg(r#"{"id":"old","document_id":"d","content":"eski kayıt","embedding":[1.0,0.0,0.0,0.0]}"#)
            .query_async(&mut conn).await.unwrap();

        assert_eq!(ids(store.search(legacy, vec![1.0, 0.0, 0.0, 0.0], 5, None).await.unwrap()), vec!["old"]);
        store.add_chunks(legacy, vec![chunk("fresh", vec![0.9, 0.1, 0.0, 0.0], json!({"source": "new.txt"}))]).await.unwrap();
        let schema = store.read_index_schema(legacy).await.unwrap().unwrap();
        assert!(schema.has_field("source") && schema.has_field("source_type"), "legacy index must be migrated");
        assert_eq!(ids(store.search(legacy, vec![1.0, 0.0, 0.0, 0.0], 5, Some(json!({"source": "new.txt"}))).await.unwrap()), vec!["fresh"]);
        assert_eq!(store.search(legacy, vec![1.0, 0.0, 0.0, 0.0], 5, None).await.unwrap().len(), 2);
        // The migration backfilled the legacy hash: it is filterable as "unknown", as documented.
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(ids(store.search(legacy, vec![1.0, 0.0, 0.0, 0.0], 5, Some(json!({"source_type": "unknown"}))).await.unwrap()), vec!["old", "fresh"]);
        assert_eq!(ids(store.search(legacy, vec![1.0, 0.0, 0.0, 0.0], 5, Some(json!({"source": "unknown"}))).await.unwrap()), vec!["old"]);

        // --- Separator-only values never degrade to the match-all query ---
        let sep = "ragtest_separators";
        store.clear_collection(sep).await.unwrap();
        store.add_chunks(sep, vec![
            chunk("pipe-url", vec![1.0, 0.0, 0.0, 0.0], json!({"source": "https://ex.com/q?a=x|b", "source_type": "web"})),
            chunk("b", vec![0.9, 0.1, 0.0, 0.0], json!({"source": "b", "source_type": "text"})),
            chunk("other", vec![0.8, 0.2, 0.0, 0.0], json!({"source": "other.txt", "source_type": "text"})),
        ]).await.unwrap();
        let q4 = vec![1.0, 0.0, 0.0, 0.0];
        for bad in [json!({"source": "|"}), json!({"source": " || "}), json!({"source_type": ","})] {
            assert!(store.search(sep, q4.clone(), 50, Some(bad.clone())).await.unwrap().is_empty(), "{}", bad);
        }
        assert_eq!(store.delete_by_source(sep, "|").await.unwrap(), 0);
        assert_eq!(store.get_chunk_count(sep).await.unwrap(), 3);

        // --- A source containing the TAG separator is ONE value ---
        assert_eq!(ids(store.search(sep, q4.clone(), 5, Some(json!({"source": "b"}))).await.unwrap()), vec!["b"]);
        assert_eq!(ids(store.search(sep, q4.clone(), 5, Some(json!({"source": "https://ex.com/q?a=x|b"}))).await.unwrap()), vec!["pipe-url"]);
        assert_eq!(store.delete_by_source(sep, "b").await.unwrap(), 1);
        assert_eq!(ids(store.search(sep, q4.clone(), 5, None).await.unwrap()), vec!["pipe-url", "other"]);

        // A chunk written by an OLDER version (raw '|' in the TAG field, i.e. tagged `x` and `b`)
        // is found by its full source, but never deleted together with source `b`.
        let mut conn = store.get_conn().await.unwrap();
        let _: () = redis::cmd("HSET")
            .arg(format!("{}oldpipe", key_prefix(sep)))
            .arg("content").arg("eski")
            .arg("source").arg("x|b")
            .arg("source_type").arg("web")
            .arg("vector").arg(f32_vec_to_bytes(&[0.0, 1.0, 0.0, 0.0]))
            .arg("data").arg(r#"{"id":"oldpipe","document_id":"d","content":"eski","metadata":{"source":"x|b"}}"#)
            .query_async(&mut conn).await.unwrap();
        store.add_chunks(sep, vec![chunk("b2", vec![0.9, 0.1, 0.0, 0.0], json!({"source": "b"}))]).await.unwrap();
        tokio::time::sleep(Duration::from_millis(300)).await;
        assert_eq!(ids(store.search(sep, vec![0.0, 1.0, 0.0, 0.0], 5, Some(json!({"source": "x|b"}))).await.unwrap()), vec!["oldpipe"]);
        assert_eq!(store.delete_by_source(sep, "b").await.unwrap(), 1);
        assert_eq!(store.get_chunk_count(sep).await.unwrap(), 3);
        assert_eq!(store.delete_by_source(sep, "x|b").await.unwrap(), 1);

        // --- A legacy collection name (':' was allowed up to 0.2.7) can still be dropped ---
        let legacy_name = "ragtest_team:docs";
        let _: () = redis::cmd("HSET")
            .arg(format!("{}orphan", key_prefix(legacy_name)))
            .arg("content").arg("x")
            .query_async(&mut conn).await.unwrap();
        assert!(store.search(legacy_name, q4.clone(), 5, None).await.is_err());
        store.clear_collection(legacy_name).await.unwrap();
        let left: i64 = redis::cmd("EXISTS").arg(format!("{}orphan", key_prefix(legacy_name))).query_async(&mut conn).await.unwrap();
        assert_eq!(left, 0);
        store.clear_collection(sep).await.unwrap();

        // --- ':' içeren koleksiyon adı başka koleksiyonun önekiyle çakışamaz ---
        assert!(store.add_chunks("ragtest_main:sub", vec![chunk("x", vec![1.0; 4], json!({}))]).await.is_err());

        store.clear_collection(col).await.unwrap();
        store.clear_collection(legacy).await.unwrap();
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 0);
    }

    /// A Redis WITHOUT the RediSearch module (plain `redis-server`), e.g.
    ///   REDIS_PLAIN_TEST_URL=redis://127.0.0.1:6394 cargo test -p rust_agent_engine_core plain_redis -- --ignored
    /// Every entry point has to say that Redis Stack is required. The query vector must not
    /// start with a zero byte: the server echoes the arguments, and only a non-UTF-8 echo
    /// used to turn the answer into "parse error ... invalid utf-8".
    #[tokio::test]
    #[ignore]
    async fn plain_redis_without_redisearch_is_reported_clearly() {
        let Ok(url) = std::env::var("REDIS_PLAIN_TEST_URL") else {
            eprintln!("REDIS_PLAIN_TEST_URL is not set; skipping");
            return;
        };
        let store = RedisVectorStore::new(&url).unwrap();
        let vector = vec![0.1f32, 0.2, 0.3, 0.35];
        assert_ne!(f32_vec_to_bytes(&vector)[0], 0);

        let chunk = Chunk {
            id: "c".to_string(),
            document_id: "d".to_string(),
            content: "x".to_string(),
            embedding: Some(vector.clone()),
            metadata: json!({"source": "a.txt"}),
        };
        let errors = vec![
            ("search", store.search("ragtest_plain", vector.clone(), 3, None).await.err()),
            ("filtered search", store.search("ragtest_plain", vector.clone(), 3, Some(json!({"source": "a.txt"}))).await.err()),
            ("add_chunks", store.add_chunks("ragtest_plain", vec![chunk]).await.err()),
            ("count", store.get_chunk_count("ragtest_plain").await.err()),
            ("delete_by_source", store.delete_by_source("ragtest_plain", "a.txt").await.err()),
            ("clear", store.clear_collection("ragtest_plain").await.err()),
        ];
        for (what, error) in errors {
            let message = error.unwrap_or_else(|| panic!("{} must fail without RediSearch", what)).to_string();
            assert!(message.contains("requires Redis Stack"), "{}: {}", what, message);
            assert!(!message.contains("utf-8"), "{}: {}", what, message);
        }
    }

    /// Redis gerektirmez: kapalı porta bağlantı süresiz asılı kalmamalı, hata önbelleğe alınmamalı.
    #[tokio::test]
    async fn unreachable_redis_is_a_finite_error_and_is_not_cached() {
        let store = RedisVectorStore::new("redis://127.0.0.1:1/").unwrap();
        let started = std::time::Instant::now();
        assert!(store.get_chunk_count("col").await.is_err());
        assert!(store.search("col", vec![1.0, 0.0], 3, None).await.is_err());
        assert!(started.elapsed() < Duration::from_secs(20));
        assert!(store.conn.get().is_none(), "a failed connection attempt must not be cached");
    }

    /// `REDIS_TEST_URL` gerekir. Yalnızca store'un KENDİ bağlantısı öldürülür (CLIENT KILL ID);
    /// eski OnceCell<MultiplexedConnection> bu noktadan sonra kalıcı olarak "broken pipe" dönüyordu.
    #[tokio::test]
    #[ignore]
    async fn redis_connection_is_re_established_after_it_was_dropped() {
        let Ok(url) = std::env::var("REDIS_TEST_URL") else {
            eprintln!("REDIS_TEST_URL is not set; skipping");
            return;
        };
        let store = RedisVectorStore::new(&url).unwrap();
        let col = "ragtest_reconnect";
        assert_eq!(store.get_chunk_count(col).await.unwrap(), 0);

        let mut conn = store.get_conn().await.unwrap();
        let client_id: i64 = redis::cmd("CLIENT").arg("ID").query_async(&mut conn).await.unwrap();
        let admin = redis::Client::open(url.as_str()).unwrap();
        let mut admin_con = admin.get_multiplexed_async_connection().await.unwrap();
        let killed: i64 = redis::cmd("CLIENT").arg("KILL").arg("ID").arg(client_id)
            .query_async(&mut admin_con).await.unwrap();
        assert_eq!(killed, 1);

        // İlk komut hâlâ ölü sokete denk gelebilir; sonrasında yeniden bağlanılmış olmalı.
        let mut recovered = false;
        for _ in 0..10 {
            if store.get_chunk_count(col).await.is_ok() {
                recovered = true;
                break;
            }
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        assert!(recovered, "the connection was never re-established");
    }
}
