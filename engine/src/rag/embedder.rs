// use async_trait::async_trait;
// use reqwest::Client;
// use serde::Deserialize;
// use serde_json::json;

// use super::{Chunk, Embedder};

// pub struct UniversalEmbedder {
//     client: Client,
//     base_url: String,
//     api_key: Option<String>,
//     model: String,
// }

// impl UniversalEmbedder {
//     pub fn new(
//         api_key: Option<String>,
//         model: Option<String>,
//         base_url: Option<String>,
//     ) -> anyhow::Result<Self> {
//         Ok(Self {
//             client: Client::new(),
//             base_url: base_url.unwrap_or_else(|| "https://api.openai.com/v1/embeddings".to_string()),
//             api_key,
//             model: model.unwrap_or_else(|| "text-embedding-3-small".to_string()),
//         })
//     }
// }  

// #[derive(Deserialize)]
// struct StandardEmbeddingResponse {
//     data: Vec<StandardEmbeddingData>,
// }

// #[derive(Deserialize)]
// struct StandardEmbeddingData {
//     embedding: Vec<f32>,
//     index: usize,
// }

// #[async_trait]
// impl Embedder for UniversalEmbedder {
//     async fn embed_chunks(&self, chunks: &mut [Chunk]) -> anyhow::Result<()> {
//         if chunks.is_empty() { return Ok(()); }
//         let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();

//         let mut req = self.client.post(&self.base_url);
        
//         if let Some(key) = &self.api_key {
//             req = req.bearer_auth(key);
//         }

//         let res = req
//             .json(&json!({ "model": self.model, "input": texts }))
//             .send()
//             .await?;

//         if !res.status().is_success() {
//             let status = res.status();
//             let err_text = res.text().await.unwrap_or_default();
//             return Err(anyhow::anyhow!("Embedding API error [{}]: {}", status, err_text));
//         }

//         let mut parsed: StandardEmbeddingResponse = res.json().await?;
//         parsed.data.sort_by_key(|d| d.index);

//         if parsed.data.len() != chunks.len() {
//             return Err(anyhow::anyhow!(
//                 "CRITICAL: Data Loss Prevention! The API returned {} embeddings, but we sent {} chunks.", 
//                 parsed.data.len(), 
//                 chunks.len()
//             ));
//         }

//         for (chunk, data) in chunks.iter_mut().zip(parsed.data) {
//             chunk.embedding = Some(data.embedding);
//         }
//         Ok(())
//     }

//     async fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
//         let mut req = self.client.post(&self.base_url);
        
//         if let Some(key) = &self.api_key {
//             req = req.bearer_auth(key);
//         }

//         let res = req
//             .json(&json!({ "model": self.model, "input": query }))
//             .send()
//             .await?;

//         if !res.status().is_success() {
//             let status = res.status();
//             let err_text = res.text().await.unwrap_or_default();
//             return Err(anyhow::anyhow!("Embedding API error [{}]: {}", status, err_text));
//         }

//         let parsed: StandardEmbeddingResponse = res.json().await?;
//         parsed.data.into_iter().next().map(|d| d.embedding)
//             .ok_or_else(|| anyhow::anyhow!("Could not generate a vector; the API returned an empty response."))
//     }
// }

use async_trait::async_trait;
use reqwest::Client;
use serde::Deserialize;
use serde_json::json;
use futures::stream::{self, StreamExt, TryStreamExt}; // ASENKRON BATCHING İÇİN EKLENDİ
use std::time::Duration;

use super::{Chunk, Embedder};

const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
/// TOTAL time of one embedding request (queueing on the server + computing + body). Up to 4
/// batches of 50 chunks are in flight at once, and a local server (Ollama on a CPU) works
/// through them one after the other, so the 4th request also waits for the first three.
/// Generous on purpose; `with_request_timeout` changes it.
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);
/// Geçici hatalarda (429, 5xx, bağlantı) toplam deneme sayısı.
const MAX_ATTEMPTS: usize = 3;
const INITIAL_BACKOFF: Duration = Duration::from_millis(1000);
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

pub struct UniversalEmbedder {
    client: Client,
    base_url: String,
    api_key: Option<String>,
    model: String,
    request_timeout: Duration,
}

// reqwest'in varsayılan zaman aşımı yoktur; takılan bir embedding sunucusu
// çağıranı (Python tarafında `block_on`) süresiz kilitlerdi.
fn build_client(request_timeout: Duration) -> anyhow::Result<Client> {
    Client::builder()
        .connect_timeout(CONNECT_TIMEOUT)
        .timeout(request_timeout)
        .build()
        .map_err(|e| anyhow::anyhow!("Failed to build the embedding HTTP client: {}", e))
}

impl UniversalEmbedder {
    pub fn new(
        api_key: Option<String>,
        model: Option<String>,
        base_url: Option<String>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            client: build_client(DEFAULT_REQUEST_TIMEOUT)?,
            base_url: base_url.unwrap_or_else(|| "https://api.openai.com/v1/embeddings".to_string()),
            api_key,
            model: model.unwrap_or_else(|| "text-embedding-3-small".to_string()),
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        })
    }

    /// Total time allowed for ONE embedding request (default 300 s). Raise it for slow local
    /// servers / big chunks. Zero is ignored.
    pub fn with_request_timeout(mut self, request_timeout: Duration) -> anyhow::Result<Self> {
        if !request_timeout.is_zero() {
            self.client = build_client(request_timeout)?;
            self.request_timeout = request_timeout;
        }
        Ok(self)
    }

    pub fn request_timeout(&self) -> Duration {
        self.request_timeout
    }
}

#[derive(Deserialize)]
struct StandardEmbeddingResponse {
    data: Vec<StandardEmbeddingData>,
}

#[derive(Deserialize)]
struct StandardEmbeddingData {
    embedding: Vec<f32>,
    // Bazı OpenAI-uyumlu sunucular `index` döndürmez; o durumda geliş sırası esas alınır.
    #[serde(default)]
    index: Option<usize>,
}

/// Yanıt gövdesini ayrıştırır ve vektörleri girdi sırasına dizer. Şema uymuyorsa hata mesajı
/// gövdenin başını içerir ("error decoding response body" yerine nedeni gösterir).
fn parse_embedding_response(body: &str, expected: usize) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut parsed: StandardEmbeddingResponse = serde_json::from_str(body).map_err(|e| {
        let preview: String = body.chars().take(200).collect();
        anyhow::anyhow!(
            "Unexpected embedding response format ({}). Expected an OpenAI-compatible body like {{\"data\": [{{\"embedding\": [...]}}]}}; got: {}",
            e, preview
        )
    })?;

    if parsed.data.len() != expected {
        return Err(anyhow::anyhow!(
            "CRITICAL: Data Loss Prevention! The API returned {} embeddings, but we sent {} inputs.",
            parsed.data.len(),
            expected
        ));
    }

    // Sunucudan dönen veriyi kendi içindeki sırasına göre diz (yalnızca HER öğede index varsa)
    if parsed.data.iter().all(|d| d.index.is_some()) {
        parsed.data.sort_by_key(|d| d.index);
    }

    let embeddings: Vec<Vec<f32>> = parsed.data.into_iter().map(|d| d.embedding).collect();
    if let Some(position) = embeddings.iter().position(|e| e.is_empty()) {
        return Err(anyhow::anyhow!("The embedding API returned an empty vector for input #{}.", position));
    }
    Ok(embeddings)
}

fn is_retryable_status(status: reqwest::StatusCode) -> bool {
    status.as_u16() == 429 || status.is_server_error()
}

fn retry_after(response: &reqwest::Response) -> Option<Duration> {
    let seconds: u64 = response
        .headers()
        .get(reqwest::header::RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse()
        .ok()?;
    Some(Duration::from_secs(seconds).min(MAX_RETRY_AFTER))
}

/// Tek bir embedding isteği gönderir (`input`: string ya da string listesi). Geçici hatalar
/// sınırlı sayıda, artan beklemeyle yeniden denenir; kalıcı hatalar (401, 400...) hemen döner.
async fn request_embeddings(
    client: &Client,
    base_url: &str,
    api_key: Option<&str>,
    model: &str,
    input: serde_json::Value,
    expected: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let mut backoff = INITIAL_BACKOFF;
    let mut attempt = 0;

    loop {
        attempt += 1;

        let mut req = client.post(base_url);
        if let Some(key) = api_key {
            req = req.bearer_auth(key);
        }

        let (error, wait) = match req.json(&json!({ "model": model, "input": input })).send().await {
            Ok(res) if res.status().is_success() => {
                let body = res.text().await?;
                return parse_embedding_response(&body, expected);
            }
            Ok(res) => {
                let status = res.status();
                let wait = retry_after(&res);
                let err_text = res.text().await.unwrap_or_default();
                let error = anyhow::anyhow!("Embedding API error [{}]: {}", status, err_text);
                if !is_retryable_status(status) {
                    return Err(error);
                }
                (error, wait)
            }
            Err(e) if e.is_connect() => (anyhow::anyhow!("Embedding API request failed: {}", e), None),
            // NOT retried: the server is still busy with the request that timed out, and sending
            // the same batch again only adds to its queue.
            Err(e) if e.is_timeout() => {
                return Err(anyhow::anyhow!(
                    "Embedding API request timed out ({}). The embedding server did not answer one batch within the request timeout; up to 4 batches are sent at once, so a server that processes them one by one needs several times its per-batch time. Raise the embedding timeout (RagEngine(embedding_timeout=...) / `embedding_timeout` in the YAML rag tool) or use smaller chunks.",
                    e
                ));
            }
            Err(e) => return Err(e.into()),
        };

        if attempt >= MAX_ATTEMPTS {
            return Err(error);
        }
        let wait = wait.unwrap_or(backoff);
        tracing::warn!("[Embedder] {} - retrying in {} ms ({} / {})", error, wait.as_millis(), attempt, MAX_ATTEMPTS);
        tokio::time::sleep(wait).await;
        backoff *= 2;
    }
}

#[async_trait]
impl Embedder for UniversalEmbedder {
    async fn embed_chunks(&self, chunks: &mut [Chunk]) -> anyhow::Result<()> {
        if chunks.is_empty() { return Ok(()); }

        let batch_size = 50; // Ollama'ya her istekte gidecek metin sayısı
        let max_concurrent_requests = 4; // Aynı anda açılacak HTTP bağlantısı (1660 Ti için ideal)

        // 1. Tüm metinleri çek ve batch_size kadar gruplara ayır
        let texts: Vec<String> = chunks.iter().map(|c| c.content.clone()).collect();
        let batched_texts: Vec<Vec<String>> = texts
            .chunks(batch_size)
            .map(|chunk| chunk.to_vec())
            .collect();

        // 2. Her bir batch için asenkron bir istek (Future) oluştur
        let futures = batched_texts.into_iter().map(|batch| {
            let client = self.client.clone();
            let base_url = self.base_url.clone();
            let api_key = self.api_key.clone();
            let model = self.model.clone();

            async move {
                let expected = batch.len();
                request_embeddings(&client, &base_url, api_key.as_deref(), &model, json!(batch), expected).await
            }
        });

        // 3. İSTEKLERİ PARALEL ÇALIŞTIR VE SIRAYI KORU (buffered)
        // try_collect ilk kalıcı hatada durur: kalan batch'ler hiç gönderilmez (eskiden geçersiz
        // API anahtarında bile tüm istekler sonuna kadar atılıyordu).
        let results: Vec<Vec<Vec<f32>>> = stream::iter(futures)
            .buffered(max_concurrent_requests)
            .try_collect()
            .await?;

        // 4. Parçalı sonuçları tek bir liste halinde birleştir
        let all_embeddings: Vec<Vec<f32>> = results.into_iter().flatten().collect();

        // 5. Veri kaybı kontrolü
        if all_embeddings.len() != chunks.len() {
            return Err(anyhow::anyhow!(
                "CRITICAL: Data Loss Prevention! The API returned {} embeddings, but we sent {} chunks.", 
                all_embeddings.len(), 
                chunks.len()
            ));
        }

        // 6. Vektörleri orijinal chunk'lara eşle
        for (chunk, embedding) in chunks.iter_mut().zip(all_embeddings) {
            chunk.embedding = Some(embedding);
        }

        Ok(())
    }

    async fn embed_query(&self, query: &str) -> anyhow::Result<Vec<f32>> {
        let embeddings = request_embeddings(
            &self.client,
            &self.base_url,
            self.api_key.as_deref(),
            &self.model,
            json!(query),
            1,
        )
        .await?;

        embeddings.into_iter().next()
            .ok_or_else(|| anyhow::anyhow!("Could not generate a vector; the API returned an empty response."))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn response_without_index_uses_arrival_order() {
        let body = r#"{"data":[{"embedding":[1.0,0.0]},{"embedding":[0.0,1.0]}]}"#;
        assert_eq!(parse_embedding_response(body, 2).unwrap(), vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
    }

    #[test]
    fn response_with_index_is_reordered() {
        let body = r#"{"object":"list","data":[{"index":1,"embedding":[0.0,1.0]},{"index":0,"embedding":[1.0,0.0]}],"model":"m"}"#;
        assert_eq!(parse_embedding_response(body, 2).unwrap(), vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
    }

    #[test]
    fn malformed_or_short_responses_explain_the_problem() {
        let err = parse_embedding_response(r#"{"embeddings":[[0.1,0.2]]}"#, 1).unwrap_err().to_string();
        assert!(err.contains("Unexpected embedding response format") && err.contains("embeddings"), "{}", err);

        assert!(parse_embedding_response(r#"{"data":[{"embedding":[1.0]}]}"#, 2).is_err());
        assert!(parse_embedding_response(r#"{"data":[{"embedding":[]}]}"#, 1).is_err());
    }

    /// Her isteğe aynı yanıtı veren sahte embedding sunucusu; istek sayısını sayar.
    async fn mock_server(status_line: &'static str, body: &'static str) -> (String, Arc<AtomicUsize>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = listener.accept().await else { return; };
                counter.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    // İstek gövdesi birkaç pakette gelebilir; başlık + gövde bitene kadar oku
                    let mut request = Vec::new();
                    let mut buf = [0u8; 8192];
                    loop {
                        let Ok(n) = socket.read(&mut buf).await else { return; };
                        if n == 0 { break; }
                        request.extend_from_slice(&buf[..n]);
                        let text = String::from_utf8_lossy(&request);
                        if let Some(header_end) = text.find("\r\n\r\n") {
                            let length = text
                                .lines()
                                .find_map(|l| l.to_ascii_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0)))
                                .unwrap_or(0);
                            if request.len() >= header_end + 4 + length { break; }
                        }
                    }
                    let response = format!(
                        "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                        status_line, body.len(), body
                    );
                    let _ = socket.write_all(response.as_bytes()).await;
                    let _ = socket.shutdown().await;
                });
            }
        });
        (format!("http://{}/v1/embeddings", addr), hits)
    }

    fn chunks(n: usize) -> Vec<Chunk> {
        (0..n)
            .map(|i| Chunk {
                id: i.to_string(),
                document_id: "d".to_string(),
                content: format!("metin {}", i),
                embedding: None,
                metadata: serde_json::Value::Null,
            })
            .collect()
    }

    #[tokio::test]
    async fn permanent_error_fails_fast_without_sending_every_batch() {
        let (url, hits) = mock_server("401 Unauthorized", r#"{"error":"invalid api key"}"#).await;
        let embedder = UniversalEmbedder::new(Some("bad".into()), None, Some(url)).unwrap();

        let mut chunks = chunks(1000); // 20 batch
        let err = embedder.embed_chunks(&mut chunks).await.unwrap_err().to_string();
        assert!(err.contains("401"), "{}", err);
        assert!(hits.load(Ordering::SeqCst) <= 4, "sent {} requests after a permanent error", hits.load(Ordering::SeqCst));
        assert!(chunks.iter().all(|c| c.embedding.is_none()));
    }

    #[tokio::test]
    async fn request_timeout_is_configurable_and_a_timeout_is_not_resent() {
        let embedder = UniversalEmbedder::new(None, None, None).unwrap();
        assert_eq!(embedder.request_timeout(), DEFAULT_REQUEST_TIMEOUT);
        assert_eq!(embedder.with_request_timeout(Duration::ZERO).unwrap().request_timeout(), DEFAULT_REQUEST_TIMEOUT);

        // A server that accepts the request and never answers.
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/v1/embeddings", listener.local_addr().unwrap());
        let hits = Arc::new(AtomicUsize::new(0));
        let counter = hits.clone();
        tokio::spawn(async move {
            let mut open = Vec::new();
            loop {
                let Ok((socket, _)) = listener.accept().await else { return; };
                counter.fetch_add(1, Ordering::SeqCst);
                open.push(socket);
            }
        });

        let embedder = UniversalEmbedder::new(None, Some("m".into()), Some(url))
            .unwrap()
            .with_request_timeout(Duration::from_millis(300))
            .unwrap();
        let started = std::time::Instant::now();
        let err = embedder.embed_query("soru").await.unwrap_err().to_string();
        assert!(err.contains("timed out") && err.contains("embedding_timeout"), "{}", err);
        assert!(started.elapsed() < Duration::from_secs(3), "{:?}", started.elapsed());
        assert_eq!(hits.load(Ordering::SeqCst), 1, "a timed out batch must not be sent again");
    }

    #[tokio::test]
    async fn embeds_query_from_server_without_index_field() {
        let (url, _) = mock_server("200 OK", r#"{"data":[{"embedding":[0.25,0.5,0.75]}]}"#).await;
        let embedder = UniversalEmbedder::new(None, Some("m".into()), Some(url)).unwrap();
        assert_eq!(embedder.embed_query("soru").await.unwrap(), vec![0.25, 0.5, 0.75]);

        let mut one = chunks(1);
        embedder.embed_chunks(&mut one).await.unwrap();
        assert_eq!(one[0].embedding.as_deref(), Some(&[0.25, 0.5, 0.75][..]));
    }
}
