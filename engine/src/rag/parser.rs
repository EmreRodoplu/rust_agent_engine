use async_trait::async_trait;
use reqwest::Client;
use scraper::{ElementRef, Html, Node};
use serde_json::Value;
use std::path::Path;
use uuid::Uuid;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;
use tokio::time::sleep;

use crate::rag::{Document, Parser};

// ==========================================
// 1. PDF PARSER (PDF Dosyalarını Okuyucu)
// ==========================================
pub struct PdfParser;

#[async_trait]
impl Parser for PdfParser {
    async fn parse(&self, file_path: &str, metadata: Value) -> anyhow::Result<Document> {
        let path_str = file_path.to_string();

        // pdf-extract senkron (CPU-bound) çalıştığı için, tokio'nun asenkron döngüsünü
        // kilitlememesi adına tokio::task::spawn_blocking içinde çalıştırıyoruz.
        let content = tokio::task::spawn_blocking(move || {
            let path = Path::new(&path_str);
            if !path.exists() {
                return Err(anyhow::anyhow!("PDF dosyası bulunamadı: {}", path_str));
            }
            pdf_extract::extract_text(path)
                .map_err(|e| anyhow::anyhow!("PDF ayrıştırma hatası: {}", e))
        })
        .await
        .map_err(|e| anyhow::anyhow!("PDF ayrıştırıcı beklenmedik şekilde sonlandı (bozuk PDF olabilir): {}", e))??;

        // Boş içerikle "başarılı" dönmek, hiçbir şey kaydetmeden sessizce bitmek demektir.
        ensure_extracted_text(&content, "PDF'ten metin çıkarılamadı (taranmış/görüntü tabanlı bir PDF olabilir; OCR gerekir)", file_path)?;

        Ok(Document {
            id: Uuid::new_v4().to_string(),
            content,
            metadata,
        })
    }
}

// ==========================================
// 2. WEB PARSER (URL'den Metin Çekici)
// ==========================================
const USER_AGENTS: &[&str] = &[
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/118.0.0.0 Safari/537.36",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:121.0) Gecko/20100101 Firefox/121.0",
];

const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// Belleğe alınacak yanıt gövdesi için üst sınır.
const MAX_BODY_BYTES: usize = 10 * 1024 * 1024;
const MAX_REDIRECTS: usize = 5;
/// `Retry-After` başlığına en fazla bu kadar uyulur.
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);

pub struct WebParser {
    client: Client,
    req_counter: AtomicUsize,
    request_timeout: Duration,
    max_retries: usize,
    initial_backoff: Duration,
}

impl WebParser {
    pub fn new() -> Self {
        Self::with_timeouts(DEFAULT_CONNECT_TIMEOUT, DEFAULT_REQUEST_TIMEOUT)
    }

    /// reqwest'in varsayılan istek zaman aşımı YOKTUR; yanıt vermeyen bir sunucu çağıranı
    /// (Python tarafında `block_on`) süresiz kilitler. Bu yüzden süreler her zaman sonludur.
    pub fn with_timeouts(connect_timeout: Duration, request_timeout: Duration) -> Self {
        // Otomatik çerez yönetimi ve yönlendirme takibi olan güçlü bir istemci
        let client = Client::builder()
            .cookie_store(true)
            .pool_idle_timeout(Duration::from_secs(15))
            .connect_timeout(connect_timeout)
            .timeout(request_timeout)
            .redirect(reqwest::redirect::Policy::limited(MAX_REDIRECTS))
            .build()
            .unwrap_or_else(|_| Client::new());

        Self {
            client,
            req_counter: AtomicUsize::new(0),
            request_timeout,
            max_retries: 3,
            initial_backoff: Duration::from_millis(2000), // İlk bekleme: 2 saniye
        }
    }
}

impl Default for WebParser {
    fn default() -> Self {
        Self::new()
    }
}

/// Yalnızca http/https şemalarına izin verilir (file://, ftp://, data: vb. reddedilir).
fn validate_url(url: &str) -> anyhow::Result<reqwest::Url> {
    let parsed = reqwest::Url::parse(url.trim())
        .map_err(|e| anyhow::anyhow!("Geçersiz URL '{}': {}", url, e))?;
    match parsed.scheme() {
        "http" | "https" => {}
        other => return Err(anyhow::anyhow!("Desteklenmeyen URL şeması '{}': yalnızca http ve https kabul edilir.", other)),
    }
    if parsed.host_str().unwrap_or_default().is_empty() {
        return Err(anyhow::anyhow!("Geçersiz URL '{}': sunucu adı yok.", url));
    }
    Ok(parsed)
}

fn ensure_extracted_text(content: &str, problem: &str, origin: &str) -> anyhow::Result<()> {
    if content.trim().is_empty() {
        return Err(anyhow::anyhow!("{}: {}", problem, origin));
    }
    Ok(())
}

enum BodyKind {
    Html,
    PlainText,
}

/// Content-Type'a göre gövdenin nasıl işleneceğine karar verir; metin olmayan türleri reddeder.
fn classify_content_type(content_type: Option<&str>) -> anyhow::Result<BodyKind> {
    let Some(content_type) = content_type else { return Ok(BodyKind::Html); };
    let essence = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    match essence.as_str() {
        "" | "text/html" | "application/xhtml+xml" | "application/xml" | "text/xml" => Ok(BodyKind::Html),
        "text/plain" | "text/markdown" => Ok(BodyKind::PlainText),
        "application/pdf" => Err(anyhow::anyhow!(
            "URL bir PDF dosyası döndürdü (Content-Type: application/pdf). PDF'i indirip load_from_pdf ile yükleyin."
        )),
        other => Err(anyhow::anyhow!("Desteklenmeyen içerik türü '{}': yalnızca HTML ve düz metin sayfaları işlenebilir.", other)),
    }
}

/// Karakter kodlamasını belirler: önce Content-Type başlığındaki `charset`; yoksa gövde
/// geçerli UTF-8 ise UTF-8; değilse HTML içindeki `<meta ... charset=...>` bildirimi; o da
/// yoksa UTF-8. (BOM varsa `decode` zaten onu esas alır.)
///
/// Gövdedeki bildirim YALNIZCA `<meta>` etiketlerinin içinde aranır ve YALNIZCA gövde UTF-8
/// değilse kullanılır: görünür metinde, bir yorumda ya da script içinde geçen
/// `charset=windows-1252` ifadesi, UTF-8 bir sayfanın tek baytlı kodlamayla çözülmesine
/// (hata vermeyen, sessiz mojibake) yol açıyordu.
fn detect_encoding(content_type: Option<&str>, body: &[u8]) -> &'static encoding_rs::Encoding {
    let from_header = content_type
        .and_then(|ct| charset_label(ct.as_bytes()))
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()));
    if let Some(encoding) = from_header {
        return encoding;
    }
    if is_utf8(body) {
        return encoding_rs::UTF_8;
    }
    let head = &body[..body.len().min(4096)];
    meta_charset_label(head)
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8)
}

/// Geçerli UTF-8 mi? Boyut sınırında karakterin ortasından kesilmiş bir gövde de geçerli sayılır.
fn is_utf8(body: &[u8]) -> bool {
    match std::str::from_utf8(body) {
        Ok(_) => true,
        Err(e) => e.error_len().is_none(),
    }
}

/// İlk `<meta ...>` etiketlerinin İÇİNDEKİ `charset` bildirimini bulur (HTML prescan'in sadeleştirilmişi).
fn meta_charset_label(head: &[u8]) -> Option<String> {
    let lower: Vec<u8> = head.iter().map(|b| b.to_ascii_lowercase()).collect();
    let needle = b"<meta";
    let mut from = 0;
    while let Some(found) = lower[from..].windows(needle.len()).position(|w| w == needle) {
        let tag_start = from + found + needle.len();
        let tag_end = lower[tag_start..]
            .iter()
            .position(|b| *b == b'>')
            .map_or(lower.len(), |end| tag_start + end);
        if let Some(label) = charset_label(&lower[tag_start..tag_end]) {
            return Some(label);
        }
        from = tag_end;
    }
    None
}

/// `charset=xyz` / `charset="xyz"` ifadesindeki etiketi bulur (büyük/küçük harf duyarsız).
fn charset_label(bytes: &[u8]) -> Option<String> {
    let lower: Vec<u8> = bytes.iter().map(|b| b.to_ascii_lowercase()).collect();
    let needle = b"charset";
    let pos = lower.windows(needle.len()).position(|w| w == needle)?;
    let mut rest = lower[pos + needle.len()..].iter().copied().skip_while(|b| b.is_ascii_whitespace()).peekable();
    if rest.next()? != b'=' {
        return None;
    }
    let label: Vec<u8> = rest
        .skip_while(|b| b.is_ascii_whitespace() || *b == b'"' || *b == b'\'')
        .take_while(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b':'))
        .collect();
    if label.is_empty() {
        None
    } else {
        String::from_utf8(label).ok()
    }
}

fn decode_body(content_type: Option<&str>, body: &[u8]) -> String {
    let (text, _, _) = detect_encoding(content_type, body).decode(body);
    text.into_owned()
}

// ------------------------------------------
// HTML -> METİN
// ------------------------------------------

/// İçeriği hiç alınmayan öğeler (kod, stil, gezinme, form kontrolleri).
const SKIPPED_TAGS: &[&str] = &[
    "script", "style", "noscript", "template", "head", "svg", "canvas", "iframe", "object",
    "nav", "footer", "select", "textarea", "button",
];

/// Kendinden sonra boş satır (paragraf arası) bırakan blok öğeleri.
const PARAGRAPH_TAGS: &[&str] = &[
    "address", "article", "aside", "blockquote", "body", "caption", "center", "details", "dialog",
    "div", "dl", "fieldset", "figcaption", "figure", "form", "h1", "h2", "h3", "h4", "h5", "h6",
    "header", "hgroup", "hr", "html", "main", "ol", "p", "section", "summary", "table", "tbody",
    "tfoot", "thead", "ul",
];

/// Kendinden sonra yalnızca satır sonu bırakan öğeler.
const LINE_TAGS: &[&str] = &["br", "dd", "dt", "li", "option", "td", "th", "tr"];

/// Çok derin (kötü niyetli/bozuk) DOM'larda yığın taşmasını önlemek için özyineleme sınırı.
const MAX_DOM_DEPTH: usize = 256;

#[derive(Default)]
struct TextExtractor {
    out: String,
    line: String,
    pending_space: bool,
    pending_breaks: usize,
}

impl TextExtractor {
    /// Satır içi metin ekler; boşluk dizilerini tek boşluğa indirir. Etiket sınırlarına yapay
    /// boşluk KONMAZ (`H<sub>2</sub>O` -> `H2O`).
    fn push_inline(&mut self, text: &str) {
        for c in text.chars() {
            if c.is_whitespace() {
                self.pending_space = true;
            } else {
                if self.pending_space && !self.line.is_empty() {
                    self.line.push(' ');
                }
                self.pending_space = false;
                self.line.push(c);
            }
        }
    }

    fn write_breaks(&mut self) {
        if !self.out.is_empty() {
            for _ in 0..self.pending_breaks {
                self.out.push('\n');
            }
        }
        self.pending_breaks = 0;
    }

    fn end_line(&mut self, breaks: usize) {
        let line = std::mem::take(&mut self.line);
        self.pending_space = false;
        if !line.is_empty() {
            self.write_breaks();
            self.out.push_str(&line);
        }
        self.pending_breaks = self.pending_breaks.max(breaks);
    }

    /// Çok satırlı, biçimi korunacak blok (tablo, kod) ekler.
    fn push_block(&mut self, block: &str) {
        self.end_line(2);
        if !block.trim().is_empty() {
            self.write_breaks();
            self.out.push_str(block);
            self.pending_breaks = 2;
        }
    }

    fn finish(mut self) -> String {
        self.end_line(0);
        self.out
    }
}

/// HTML'den okunabilir metni çıkarır. DOM tek geçişte dolaşılır; her metin düğümü TAM BİR KEZ
/// alınır (iç içe `li > p > span` yapıları tekrar üretmez). Tablolar Markdown benzeri satırlara,
/// `<pre>` blokları kod çitlerine çevrilir.
fn extract_text_from_html(html: &str) -> String {
    let document = Html::parse_document(html);
    let mut extractor = TextExtractor::default();
    walk_element(document.root_element(), &mut extractor, 0);
    extractor.finish()
}

fn walk_element(element: ElementRef, out: &mut TextExtractor, depth: usize) {
    let tag = element.value().name();
    if SKIPPED_TAGS.contains(&tag) {
        return;
    }
    if depth >= MAX_DOM_DEPTH {
        for text in element.text() {
            out.push_inline(text);
        }
        return;
    }

    match tag {
        "pre" => {
            let code: String = element.text().collect();
            let code = code.trim_matches(|c| c == '\n' || c == '\r');
            if !code.trim().is_empty() {
                out.push_block(&format!("```\n{}\n```", code));
            }
            return;
        }
        "table" => {
            if let Some(markdown) = table_to_markdown(element, depth) {
                out.push_block(&markdown);
                return;
            }
            // Yerleşim (layout) tablosu: hücreler sıradan blok gibi dolaşılır
        }
        _ => {}
    }

    let breaks = if PARAGRAPH_TAGS.contains(&tag) {
        2
    } else if LINE_TAGS.contains(&tag) {
        1
    } else {
        0
    };
    if breaks > 0 {
        out.end_line(breaks);
    }

    for child in element.children() {
        match child.value() {
            Node::Text(text) => out.push_inline(text),
            Node::Element(_) => {
                if let Some(child_element) = ElementRef::wrap(child) {
                    walk_element(child_element, out, depth + 1);
                }
            }
            _ => {}
        }
    }

    if breaks > 0 {
        out.end_line(breaks);
    }
}

fn child_elements<'a>(element: ElementRef<'a>, names: &'a [&'a str]) -> impl Iterator<Item = ElementRef<'a>> {
    element
        .children()
        .filter_map(ElementRef::wrap)
        .filter(move |el| names.contains(&el.value().name()))
}

/// Veri tablosunu `| a | b |` satırlarına çevirir. İç içe tablo içeren ya da hiçbir satırında
/// birden fazla hücre olmayan (yerleşim amaçlı) tablolar için `None` döner.
fn table_to_markdown(table: ElementRef, depth: usize) -> Option<String> {
    let has_nested_table = table
        .descendants()
        .skip(1)
        .filter_map(ElementRef::wrap)
        .any(|el| el.value().name() == "table");
    if has_nested_table {
        return None;
    }

    // Satırlar doğrudan <table> altında ya da thead/tbody/tfoot içinde olabilir
    let mut rows: Vec<(ElementRef, bool)> = Vec::new();
    // <caption> is usually the only text that says what the table IS.
    let mut captions: Vec<String> = Vec::new();
    for child in table.children().filter_map(ElementRef::wrap) {
        match child.value().name() {
            "caption" => {
                let mut caption_text = TextExtractor::default();
                walk_cell_children(child, &mut caption_text, depth + 1);
                let text = caption_text.finish().split_whitespace().collect::<Vec<_>>().join(" ");
                if !text.is_empty() {
                    captions.push(text);
                }
            }
            "tr" => rows.push((child, false)),
            section @ ("thead" | "tbody" | "tfoot") => {
                for row in child_elements(child, &["tr"]) {
                    rows.push((row, section == "thead"));
                }
            }
            _ => {}
        }
    }

    let mut lines: Vec<String> = Vec::new();
    let mut max_cells = 0;
    for (row, in_thead) in rows {
        let mut cells: Vec<String> = Vec::new();
        let mut header_row = in_thead;
        for cell in child_elements(row, &["th", "td"]) {
            if cell.value().name() == "th" {
                header_row = true;
            }
            let mut cell_text = TextExtractor::default();
            walk_cell_children(cell, &mut cell_text, depth + 1);
            let text = cell_text.finish().split_whitespace().collect::<Vec<_>>().join(" ");
            cells.push(text.replace('|', "\\|"));
        }
        if cells.iter().all(|c| c.is_empty()) {
            continue;
        }
        max_cells = max_cells.max(cells.len());
        let is_first = lines.is_empty();
        lines.push(format!("| {} |", cells.join(" | ")));
        if is_first && header_row {
            lines.push(format!("|{}", " --- |".repeat(cells.len())));
        }
    }

    if lines.is_empty() || max_cells < 2 {
        return None;
    }
    let table_markdown = lines.join("\n");
    if captions.is_empty() {
        Some(table_markdown)
    } else {
        // A paragraph of its own above the table (a line directly above would become a table row).
        Some(format!("{}\n\n{}", captions.join(" "), table_markdown))
    }
}

fn walk_cell_children(cell: ElementRef, out: &mut TextExtractor, depth: usize) {
    for child in cell.children() {
        match child.value() {
            Node::Text(text) => out.push_inline(text),
            Node::Element(_) => {
                if let Some(child_element) = ElementRef::wrap(child) {
                    walk_element(child_element, out, depth + 1);
                }
            }
            _ => {}
        }
    }
}

/// Yanlış kodlama ya da ikili gövde belirtisi: metindeki U+FFFD oranı.
fn looks_garbled(text: &str) -> bool {
    let total = text.chars().filter(|c| !c.is_whitespace()).count();
    if total == 0 {
        return false;
    }
    let broken = text.chars().filter(|c| *c == '\u{FFFD}' || (c.is_control() && !c.is_whitespace())).count();
    broken * 100 / total >= 3
}

/// İndirilen gövdeyi (başlıklarıyla birlikte) dokümana dönüşecek metne çevirir.
fn body_to_text(content_type: Option<&str>, body: &[u8], url: &str) -> anyhow::Result<String> {
    let kind = classify_content_type(content_type)?;
    let decoded = decode_body(content_type, body);
    let content = match kind {
        BodyKind::Html => extract_text_from_html(&decoded),
        BodyKind::PlainText => decoded.trim().to_string(),
    };

    ensure_extracted_text(
        &content,
        "Sayfadan metin çıkarılamadı (içerik JavaScript ile oluşturuluyor olabilir ya da sayfa boş)",
        url,
    )?;
    if looks_garbled(&content) {
        return Err(anyhow::anyhow!(
            "Sayfa içeriği çözümlenemedi (ikili veri ya da bilinmeyen karakter kodlaması): {}",
            url
        ));
    }
    Ok(content)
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

/// Gövdeyi parça parça okur; `MAX_BODY_BYTES` aşılırsa belleği doldurmadan hata verir.
async fn read_body_capped(mut response: reqwest::Response, limit: usize) -> anyhow::Result<Vec<u8>> {
    if let Some(length) = response.content_length() {
        if length > limit as u64 {
            return Err(anyhow::anyhow!("Yanıt çok büyük ({} bayt); üst sınır {} bayt.", length, limit));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await? {
        if body.len() + chunk.len() > limit {
            return Err(anyhow::anyhow!("Yanıt çok büyük; üst sınır {} bayt.", limit));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[async_trait]
impl Parser for WebParser {
    async fn parse(&self, url: &str, metadata: Value) -> anyhow::Result<Document> {
        let target = validate_url(url)?;
        let max_retries = self.max_retries.max(1);
        let mut attempt = 0;
        let mut backoff = self.initial_backoff;

        loop {
            attempt += 1;

            // Havuzdan sırayla farklı bir User-Agent seç
            let count = self.req_counter.fetch_add(1, Ordering::SeqCst);
            let user_agent = USER_AGENTS[count % USER_AGENTS.len()];

            let response = self.client.get(target.clone())
                .header("User-Agent", user_agent)
                .header("Accept", "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8")
                .header("Accept-Language", "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7")
                .timeout(self.request_timeout)
                .send()
                .await;

            // Geçici hatalar (zaman aşımı, bağlantı, 403/429, 5xx) sınırlı sayıda yeniden denenir
            let (reason, wait) = match response {
                Ok(response) => {
                    let status = response.status();
                    if status.is_success() {
                        let content_type = response
                            .headers()
                            .get(reqwest::header::CONTENT_TYPE)
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string());
                        // Türü baştan reddet: dev bir PDF/video gövdesini indirmeye gerek yok
                        classify_content_type(content_type.as_deref())?;

                        let body = read_body_capped(response, MAX_BODY_BYTES).await?;
                        let content = body_to_text(content_type.as_deref(), &body, url)?;

                        return Ok(Document {
                            id: Uuid::new_v4().to_string(),
                            content,
                            metadata,
                        });
                    } else if status.as_u16() == 429 || status.as_u16() == 403 || status.is_server_error() {
                        (format!("HTTP Status: {}", status), retry_after(&response))
                    } else {
                        return Err(anyhow::anyhow!("Web sayfasına ulaşılamadı. HTTP Status: {}", status));
                    }
                }
                Err(e) if e.is_timeout() || e.is_connect() => (format!("bağlantı hatası: {}", e), None),
                Err(e) => return Err(anyhow::anyhow!("Web sayfasına ulaşılamadı: {}", e)),
            };

            if attempt >= max_retries {
                return Err(anyhow::anyhow!("Maksimum deneme aşıldı ({} deneme). Son hata: {}", attempt, reason));
            }
            let wait = wait.unwrap_or(backoff);
            tracing::warn!("[WebParser] {} - {} ms beklenip tekrar deneniyor... ({} / {})", reason, wait.as_millis(), attempt, max_retries);
            sleep(wait).await;
            backoff *= 2; // Bekleme süresini katlayarak artır
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn nested_elements_are_extracted_once() {
        let html = "<h1>Baslik</h1><ul><li><p>Madde <span>bir</span></p></li></ul><p>H<sub>2</sub>O ve Rust<em>acean</em></p>";
        assert_eq!(extract_text_from_html(html), "Baslik\n\nMadde bir\n\nH2O ve Rustacean");

        let html = "<p>Hello <span>world</span> again.</p><ul><li><p>Item one.</p></li><li>Item two.</li></ul>";
        let text = extract_text_from_html(html);
        assert_eq!(text.matches("world").count(), 1);
        assert_eq!(text.matches("Item one.").count(), 1);
        assert!(text.starts_with("Hello world again."));
    }

    #[test]
    fn tables_pre_and_div_only_content_are_kept() {
        let html = r#"<html><head><title>T</title><style>p{color:red}</style></head><body>
            <nav><a href="/">Ana Sayfa</a></nav>
            <h1>Şirket <span>Kuralları</span></h1>
            <ul><li><p><span>Uzaktan çalışma</span> haftada iki gündür.</p></li></ul>
            <div>Sadece div içinde duran önemli metin.</div>
            <table><tr><th>Kademe</th><th>Maaş</th></tr><tr><td>Junior</td><td>50000</td></tr><tr><td>A|B</td><td><p>80000</p></td></tr></table>
            <table><caption>Tablo 1: <b>2024</b> izin günleri</caption><thead><tr><th>Kıdem</th><th>Gün</th></tr></thead><tbody><tr><td>1 yıl</td><td>14</td></tr></tbody></table>
            <pre>fn kod_blogu() {
    return 1;
}</pre>
            <h5>Küçük başlık</h5>
            <script>var gizli = "SCRIPT";</script>
            <footer>Telif</footer>
        </body></html>"#;
        let text = extract_text_from_html(html);

        assert_eq!(text.matches("Uzaktan çalışma haftada iki gündür.").count(), 1);
        assert_eq!(text.matches("Kuralları").count(), 1);
        assert!(text.contains("Şirket Kuralları"));
        assert!(text.contains("Sadece div içinde duran önemli metin."));
        assert!(text.contains("| Kademe | Maaş |\n| --- | --- |\n| Junior | 50000 |\n| A\\|B | 80000 |"), "{}", text);
        assert!(text.contains("Tablo 1: 2024 izin günleri\n\n| Kıdem | Gün |\n| --- | --- |\n| 1 yıl | 14 |"), "{}", text);
        assert_eq!(text.matches("izin günleri").count(), 1);
        assert!(text.contains("```\nfn kod_blogu() {\n    return 1;\n}\n```"), "{}", text);
        assert!(text.contains("Küçük başlık"));
        for unwanted in ["SCRIPT", "color:red", "Ana Sayfa", "Telif"] {
            assert!(!text.contains(unwanted), "{} leaked into: {}", unwanted, text);
        }
    }

    #[test]
    fn layout_tables_fall_back_to_plain_blocks() {
        let html = "<table><tr><td><table><tr><td>İç A</td><td>İç B</td></tr></table></td></tr><tr><td><p>Alt metin</p></td></tr></table>";
        let text = extract_text_from_html(html);
        assert!(text.contains("| İç A | İç B |"), "{}", text);
        assert_eq!(text.matches("İç A").count(), 1);
        assert!(text.contains("Alt metin"));
    }

    #[test]
    fn empty_extraction_is_detected() {
        assert_eq!(extract_text_from_html("<html><body><div id='root'></div><script>app()</script></body></html>"), "");
        assert!(body_to_text(Some("text/html"), b"<div id='root'></div>", "http://x/spa").is_err());
        assert!(body_to_text(None, &[0u8, 159, 146, 150, 0, 1, 2, 3, 255, 254, 253], "http://x/bin").is_err());
        assert!(body_to_text(Some("application/pdf"), b"%PDF-1.7", "http://x/a.pdf").is_err());
        assert!(body_to_text(Some("image/png"), b"\x89PNG", "http://x/a.png").is_err());
        assert_eq!(body_to_text(Some("text/plain; charset=utf-8"), "  düz metin \n".as_bytes(), "http://x/t").unwrap(), "düz metin");
        assert!(ensure_extracted_text(" \n\t", "boş", "x").is_err());
    }

    #[test]
    fn deeply_nested_dom_does_not_overflow() {
        let html = format!("{}derin metin{}", "<div>".repeat(5000), "</div>".repeat(5000));
        assert!(extract_text_from_html(&html).contains("derin metin"));
    }

    #[test]
    fn charset_is_taken_from_header_or_meta() {
        let (bytes, _, _) = encoding_rs::WINDOWS_1254.encode("<p>Çalışanların ücretleri şöyle: İĞÜŞ</p>");
        let expected = "Çalışanların ücretleri şöyle: İĞÜŞ";

        let text = body_to_text(Some("text/html; charset=windows-1254"), &bytes, "u").unwrap();
        assert_eq!(text, expected);
        let text = body_to_text(Some("text/html; Charset=\"ISO-8859-9\""), &bytes, "u").unwrap();
        assert_eq!(text, expected);

        let mut with_meta = b"<html><head><meta http-equiv=\"Content-Type\" content=\"text/html; charset=windows-1254\"></head>".to_vec();
        with_meta.extend_from_slice(&bytes);
        assert_eq!(body_to_text(Some("text/html"), &with_meta, "u").unwrap(), expected);
        let mut with_meta = b"<meta charset='iso-8859-9'>".to_vec();
        with_meta.extend_from_slice(&bytes);
        assert_eq!(body_to_text(None, &with_meta, "u").unwrap(), expected);

        // Bildirim yoksa UTF-8 varsayılır; yanlış kodlanmış metin sessizce kabul edilmez
        assert!(body_to_text(Some("text/html"), &bytes, "u").is_err());
        assert_eq!(body_to_text(Some("text/html"), "<p>Türkçe UTF-8</p>".as_bytes(), "u").unwrap(), "Türkçe UTF-8");
        assert_eq!(charset_label(b"text/html"), None);
    }

    #[test]
    fn charset_mentioned_in_the_text_does_not_re_encode_a_utf8_body() {
        // UTF-8 pages that merely TALK about charsets (visible text, comment, script).
        let page = "<html><head><script>var ct = 'text/html; charset=windows-1252';</script></head><body><!-- charset=iso-8859-9 --><p>Doküman HTTP başlığını anlatır: charset=windows-1252 değeri yaygındır. Türkçe: çalışanların ücretleri şöyle İĞÜŞ.</p></body></html>";
        let text = body_to_text(Some("text/html"), page.as_bytes(), "u").unwrap();
        assert!(text.contains("Türkçe: çalışanların ücretleri şöyle İĞÜŞ."), "{}", text);
        assert!(text.contains("Doküman HTTP başlığını anlatır"), "{}", text);

        let note = "Content-Type: text/html; charset=iso-8859-9\nTürkçe karakterler: çalışanların ücretleri şöyle İĞÜŞ.\n";
        let text = body_to_text(Some("text/plain"), note.as_bytes(), "u").unwrap();
        assert!(text.contains("Türkçe karakterler: çalışanların ücretleri şöyle İĞÜŞ."), "{}", text);

        // A non-UTF-8 body is only re-decoded by a declaration INSIDE a <meta> tag...
        let (legacy, _, _) = encoding_rs::WINDOWS_1254.encode("<p>charset=utf-8 yazsa da: Çalışanların ücretleri İĞÜŞ</p>");
        let mut with_meta = b"<meta charset=\"windows-1254\">".to_vec();
        with_meta.extend_from_slice(&legacy);
        assert!(body_to_text(Some("text/html"), &with_meta, "u").unwrap().contains("Çalışanların ücretleri İĞÜŞ"));
        // ...never by one in the text: that stays an error instead of silent mojibake.
        let (legacy, _, _) = encoding_rs::WINDOWS_1254.encode("<p>charset=windows-1252 Çalışanların ücretleri şöyle: İĞÜŞ ığüşöç</p>");
        assert!(body_to_text(Some("text/html"), &legacy, "u").is_err());

        assert_eq!(meta_charset_label(b"<p>charset=x</p><META http-equiv=x content='a; charset=Shift_JIS'>"), Some("shift_jis".to_string()));
        assert_eq!(meta_charset_label(b"<meta name=viewport content=x> charset=latin1"), None);
        // cut in the middle of a multi-byte character by the size limit: still UTF-8
        assert!(is_utf8(&"çalış".as_bytes()[..3]));
        assert!(!is_utf8(&[b'a', 0xE7, b'b']));
    }

    #[test]
    fn only_http_and_https_urls_are_allowed() {
        assert!(validate_url("https://example.com/a?b=c").is_ok());
        assert!(validate_url(" http://127.0.0.1:8080/x ").is_ok());
        for bad in ["file:///etc/passwd", "ftp://example.com/x", "data:text/html,<p>x</p>", "javascript:alert(1)", "example.com", ""] {
            assert!(validate_url(bad).is_err(), "{}", bad);
        }
    }

    /// Tek bağlantıya hazır yanıtı yazan (ya da hiç yanıt vermeyen) minik HTTP sunucusu.
    async fn serve(responses: Vec<Option<Vec<u8>>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            for response in responses {
                let Ok((mut socket, _)) = listener.accept().await else { return; };
                tokio::spawn(async move {
                    let mut buf = [0u8; 2048];
                    let _ = socket.read(&mut buf).await;
                    match response {
                        Some(bytes) => {
                            let _ = socket.write_all(&bytes).await;
                            let _ = socket.shutdown().await;
                        }
                        None => sleep(Duration::from_secs(30)).await, // yanıt vermeyen sunucu
                    }
                });
            }
        });
        format!("http://{}/", addr)
    }

    fn http_response(status: &str, content_type: &str, body: &[u8]) -> Option<Vec<u8>> {
        let mut out = format!(
            "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            status, content_type, body.len()
        )
        .into_bytes();
        out.extend_from_slice(body);
        Some(out)
    }

    fn fast_parser() -> WebParser {
        let mut parser = WebParser::with_timeouts(Duration::from_millis(300), Duration::from_millis(300));
        parser.initial_backoff = Duration::from_millis(10);
        parser
    }

    #[tokio::test]
    async fn hanging_server_times_out_instead_of_blocking_forever() {
        let url = serve(vec![None, None, None]).await;
        let started = std::time::Instant::now();
        let result = fast_parser().parse(&url, Value::Null).await;
        assert!(result.is_err());
        assert!(started.elapsed() < Duration::from_secs(10), "took {:?}", started.elapsed());
    }

    #[tokio::test]
    async fn retries_transient_errors_then_parses_page() {
        let url = serve(vec![
            http_response("503 Service Unavailable", "text/html", b"busy"),
            http_response("200 OK", "text/html; charset=utf-8", "<p>Merhaba dünya</p>".as_bytes()),
        ])
        .await;
        let doc = fast_parser().parse(&url, serde_json::json!({"source": "x"})).await.unwrap();
        assert_eq!(doc.content, "Merhaba dünya");
        assert_eq!(doc.metadata["source"], "x");
    }

    #[tokio::test]
    async fn spa_page_and_oversized_body_are_errors() {
        let url = serve(vec![http_response("200 OK", "text/html", b"<html><body><div id='root'></div></body></html>")]).await;
        let err = fast_parser().parse(&url, Value::Null).await.unwrap_err();
        assert!(err.to_string().contains("metin çıkarılamadı"), "{}", err);

        // Content-Length sınırın üstünde: gövde okunmadan reddedilir
        let header = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: {}\r\nConnection: close\r\n\r\n<p>x</p>",
            MAX_BODY_BYTES + 1
        );
        let url = serve(vec![Some(header.into_bytes())]).await;
        let err = fast_parser().parse(&url, Value::Null).await.unwrap_err();
        assert!(err.to_string().contains("çok büyük"), "{}", err);

        let body = vec![b'a'; 64];
        assert!(read_body_capped_for_test(&body, 16).await.is_err());
        assert_eq!(read_body_capped_for_test(&body, 64).await.unwrap().len(), 64);
    }

    /// Content-Length'siz (bağlantı kapanana kadar okunan) gövdede de sınır uygulanmalı.
    async fn read_body_capped_for_test(body: &[u8], limit: usize) -> anyhow::Result<Vec<u8>> {
        let mut raw = b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nConnection: close\r\n\r\n".to_vec();
        raw.extend_from_slice(body);
        let url = serve(vec![Some(raw)]).await;
        let response = Client::new().get(&url).send().await?;
        read_body_capped(response, limit).await
    }
}
