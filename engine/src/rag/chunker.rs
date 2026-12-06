// use uuid::Uuid;
// use super::{Chunk, Chunker, Document};

// pub struct RecursiveChunker {
//     pub chunk_size: usize,   
//     pub chunk_overlap: usize, 
// }

// impl RecursiveChunker {
//     pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
//         Self {
//             chunk_size,
//             chunk_overlap,
//         }
//     }

    
//     fn split_text(&self, text: &str) -> Vec<String> {
//         let mut chunks = Vec::new();
//         let separators = ["\n\n", "\n", ". ", " ", ""];

//         self.split_recursive(text, &separators, &mut chunks);
        
//         chunks
//     }

//     fn split_recursive(&self, text: &str, separators: &[&str], chunks: &mut Vec<String>) {
//         if text.len() <= self.chunk_size {
//             chunks.push(text.to_string());
//             return;
//         }

        
//         let separator = separators.iter()
//             .find(|&&sep| sep.is_empty() || text.contains(sep))
//             .unwrap_or(&"");

//         let mut splits = if separator.is_empty() {
//             text.chars().map(|c| c.to_string()).collect::<Vec<String>>()
//         } else {
//             text.split(separator).map(|s| s.to_string()).collect::<Vec<String>>()
//         };

//         let mut current_chunk = String::new();
//         let mut i = 0;

//         while i < splits.len() {
//             let split = &splits[i];
            
//             let potential_len = if current_chunk.is_empty() {
//                 split.len()
//             } else {
//                 current_chunk.len() + separator.len() + split.len()
//             };

//             if potential_len <= self.chunk_size {
//                 if !current_chunk.is_empty() {
//                     current_chunk.push_str(separator);
//                 }
//                 current_chunk.push_str(split);
//                 i += 1;
//             } else {
//                 if !current_chunk.is_empty() {
//                     chunks.push(current_chunk.clone());
//                     if self.chunk_overlap > 0 {
//                         let overlap_start = current_chunk.len().saturating_sub(self.chunk_overlap);
//                         current_chunk = current_chunk[overlap_start..].to_string();
//                     } else {
//                         current_chunk.clear();
//                     }
//                 } else {
//                     if separators.len() > 1 {
//                         let next_separators = &separators[1..];
//                         self.split_recursive(split, next_separators, chunks);
//                     } else {
//                         let (head, tail) = split.split_at(self.chunk_size);
//                         chunks.push(head.to_string());
//                         splits.insert(i + 1, tail.to_string());
//                     }
//                     i += 1;
//                     current_chunk.clear();
//                 }
//             }
//         }

//         if !current_chunk.is_empty() {
//             chunks.push(current_chunk);
//         }
//     }
// }

// impl Chunker for RecursiveChunker {
//     fn chunk(&self, document: &Document) -> anyhow::Result<Vec<Chunk>> {
//         let texts = self.split_text(&document.content);
        
//         let chunks: Vec<Chunk> = texts.into_iter().map(|text| {
//             Chunk {
//                 id: Uuid::new_v4().to_string(), 
//                 document_id: document.id.clone(),
//                 content: text,
//                 embedding: None, 
//             }
//         }).collect();

//         Ok(chunks)
//     }
// }


// use uuid::Uuid;
// use super::{Chunk, Chunker, Document};

// pub struct RecursiveChunker {
//     pub chunk_size: usize,   
//     pub chunk_overlap: usize, 
// }

// impl RecursiveChunker {
//     pub fn new(chunk_size: usize, chunk_overlap: usize) -> Self {
//         Self {
//             chunk_size,
//             chunk_overlap,
//         }
//     }

//     fn split_text(&self, text: &str) -> Vec<String> {
//         let mut chunks = Vec::new();
//         let separators = ["\n\n", "\n", ". ", " ", ""];
//         self.split_recursive(text, &separators, &mut chunks);
//         chunks
//     }

//     fn split_recursive(&self, text: &str, separators: &[&str], chunks: &mut Vec<String>) {
//         if text.len() <= self.chunk_size {
//             chunks.push(text.to_string());
//             return;
//         }

//         let separator = separators.iter()
//             .find(|&&sep| sep.is_empty() || text.contains(sep))
//             .unwrap_or(&"");

//         let mut splits = if separator.is_empty() {
//             text.chars().map(|c| c.to_string()).collect::<Vec<String>>()
//         } else {
//             text.split(separator).map(|s| s.to_string()).collect::<Vec<String>>()
//         };

//         let mut current_chunk = String::new();
//         let mut i = 0;

//         while i < splits.len() {
//             let split = &splits[i];
            
//             let potential_len = if current_chunk.is_empty() {
//                 split.len()
//             } else {
//                 current_chunk.len() + separator.len() + split.len()
//             };

//             if potential_len <= self.chunk_size {
//                 if !current_chunk.is_empty() {
//                     current_chunk.push_str(separator);
//                 }
//                 current_chunk.push_str(split);
//                 i += 1;
//             } else {
//                 if !current_chunk.is_empty() {
//                     // Parçayı kaydet
//                     chunks.push(current_chunk.clone());
                    
//                     // UTF-8 GÜVENLİ ÖRTÜŞME (OVERLAP) MANTIĞI
//                     if self.chunk_overlap > 0 {
//                         let char_count = current_chunk.chars().count();
//                         let overlap_chars = char_count.saturating_sub(self.chunk_overlap);
                        
//                         // Sadece güvenli karakter sınırlarından (char boundary) kesiyoruz
//                         let byte_idx = current_chunk
//                             .char_indices()
//                             .nth(overlap_chars)
//                             .map(|(idx, _)| idx)
//                             .unwrap_or(0);
                            
//                         current_chunk = current_chunk[byte_idx..].to_string();
//                     } else {
//                         current_chunk.clear();
//                     }

//                     // SONSUZ DÖNGÜ (OOM) KORUMASI:
//                     // Eğer current_chunk (şu an sadece overlap) + split hala limiti aşıyorsa
//                     // overlap'i temizleyip döngüyü kilitlenmekten kurtarıyoruz.
//                     let next_potential = current_chunk.len() + separator.len() + split.len();
//                     if next_potential > self.chunk_size && !current_chunk.is_empty() {
//                         current_chunk.clear();
//                     }
//                 } else {
//                     if separators.len() > 1 {
//                         let next_separators = &separators[1..];
//                         self.split_recursive(split, next_separators, chunks);
//                     } else {
//                         // UTF-8 GÜVENLİ ZORLA BÖLME (FORCE SPLIT)
//                         // split.split_at() yerine karakter sınırlarına saygı duyarak bölüyoruz
//                         let mut head = String::new();
//                         let mut tail = String::new();
//                         let mut head_bytes = 0;

//                         for c in split.chars() {
//                             if head_bytes + c.len_utf8() <= self.chunk_size {
//                                 head.push(c);
//                                 head_bytes += c.len_utf8();
//                             } else {
//                                 tail.push(c);
//                             }
//                         }
                        
//                         chunks.push(head);
//                         if !tail.is_empty() {
//                             splits.insert(i + 1, tail);
//                         }
//                     }
//                     i += 1;
//                     current_chunk.clear();
//                 }
//             }
//         }

//         if !current_chunk.is_empty() {
//             chunks.push(current_chunk);
//         }
//     }
// }

// impl Chunker for RecursiveChunker {
//     fn chunk(&self, document: &Document) -> anyhow::Result<Vec<Chunk>> {
//         let texts = self.split_text(&document.content);
        
//         let chunks: Vec<Chunk> = texts.into_iter().map(|text| {
//             Chunk {
//                 id: Uuid::new_v4().to_string(), 
//                 document_id: document.id.clone(),
//                 content: text,
//                 embedding: None, 
//                 metadata: document.metadata.clone(), // YENİ EKLENDİ: Ana dokümandan kopyala
//             }
//         }).collect();
        
//         Ok(chunks)
//     }
// }

use uuid::Uuid;
use unicode_segmentation::UnicodeSegmentation;
use super::{deterministic_chunk_id, Chunk, Chunker, Document};

/// Metni yapısını (satır sonları, Markdown tabloları, kod blokları) koruyarak böler.
///
/// * `max_size`: bir chunk'ın BAYT cinsinden üst sınırı. Tek istisna, tek başına `max_size`'dan
///   büyük olan bir grapheme'dir (ör. ZWJ emoji); UTF-8/grapheme bütünlüğü için bölünmez.
/// * `overlap`: bir sonraki chunk'ın başına taşınan bağlamın bayt cinsinden üst sınırı
///   (`max_size / 2` ile sınırlandırılır, böylece ilerleme her zaman garanti olur).
///   Overlap, orijinal metinden dilimlenir: satır sonları ve girinti aynen korunur.
pub struct SemanticChunker {
    pub max_size: usize,
    pub overlap: usize,
}

impl SemanticChunker {
    pub fn new(max_size: usize, overlap: usize) -> Self {
        Self { max_size, overlap }
    }

    fn split_text(&self, text: &str) -> Vec<String> {
        let max_size = self.max_size.max(1);
        let overlap = self.overlap.min(max_size / 2);

        // 1. Metni, her biri max_size'a sığan ve HİÇBİR karakteri atmayan parçalara ayır.
        //    Öncelik sırası: paragraf/blok > satır > cümle > kelime > grapheme.
        //    Parçalar `text`in ARDIŞIK dilimleridir: art arda eklenince metnin kendisini verir.
        let mut pieces: Vec<&str> = Vec::new();
        for paragraph in split_paragraphs(text) {
            split_to_fit(paragraph, max_size, SplitLevel::Line, &mut pieces);
        }

        // 2. Parçaları sırayla, sınırı aşmayacak şekilde chunk'lara doldur. Her chunk,
        //    ORİJİNAL metnin tek bir dilimidir (`text[chunk_start..chunk_end]`). Overlap da bir
        //    önceki chunk'ın sonundan dilimlenir, yeniden birleştirilmez: aradaki satır sonu,
        //    girinti ya da "hiç boşluk olmaması" (kelime sınırından bölünen URL) aynen kalır.
        let mut chunks: Vec<String> = Vec::new();
        let mut chunk_start = 0usize;
        let mut chunk_end = 0usize;
        // Does the current chunk hold anything besides the overlap carried over (and blanks)?
        let mut has_content = false;

        for piece in pieces {
            let piece_start = chunk_end;
            let piece_end = piece_start + piece.len();
            let blank = piece.trim().is_empty();

            if chunk_end > chunk_start && piece_end - chunk_start > max_size {
                if has_content {
                    let finished = trim_chunk(text, chunk_start, chunk_end);
                    if !finished.is_empty() {
                        chunks.push(finished.to_string());
                    }
                    // Overlap (Örtüşme): bağlam kopmasın diye biten chunk'ın sonunu devret
                    let tail_start = overlap_start(text, chunk_start, chunk_end, overlap);
                    chunk_start = if (chunk_end - tail_start) + piece.len() <= max_size {
                        tail_start
                    } else {
                        chunk_end
                    };
                    has_content = false;
                } else {
                    // Overlap + yeni parça sığmıyor: overlap'ten vazgeç (sonsuz döngü/taşma koruması)
                    chunk_start = chunk_end;
                }
            }

            if chunk_start == chunk_end && blank {
                // chunk'ı boşlukla başlatma
                chunk_start = piece_end;
                chunk_end = piece_end;
                continue;
            }

            chunk_end = piece_end;
            if !blank {
                has_content = true;
            }
        }

        // Döngü sonundaki artanı ekle (yalnızca overlap'ten ibaretse ekleme)
        if has_content {
            let finished = trim_chunk(text, chunk_start, chunk_end);
            if !finished.is_empty() {
                chunks.push(finished.to_string());
            }
        }

        chunks
    }
}

/// `text[start..end]` without surrounding whitespace, except that the INDENTATION of the
/// first line is kept when the chunk starts at the beginning of that line (code blocks).
fn trim_chunk(text: &str, start: usize, end: usize) -> &str {
    let body = text[start..end].trim_end();
    let Some(first) = body.find(|c: char| !c.is_whitespace()) else {
        return "";
    };
    let first = start + first;
    let line_start = text[..first].rfind('\n').map_or(0, |newline| newline + 1);
    let from = if line_start >= start { line_start } else { first };
    &text[from..start + body.len()]
}

#[derive(Clone, Copy)]
enum SplitLevel {
    Line,
    Sentence,
    Word,
    Grapheme,
}

/// Metni boş satırlarla ayrılmış bloklara böler; ayırıcı boş satırlar önceki bloğa dahil edilir.
/// Kod çitlerinin (üç ters tırnak ya da `~~~`) içindeki boş satırlar bloğu bölmez.
fn split_paragraphs(text: &str) -> Vec<&str> {
    let mut paragraphs = Vec::new();
    let mut start = 0;
    let mut pos = 0;
    let mut in_fence = false;
    let mut seen_blank = false;

    for line in text.split_inclusive('\n') {
        let trimmed = line.trim();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
        }
        if trimmed.is_empty() {
            if !in_fence {
                seen_blank = true;
            }
        } else if seen_blank {
            if pos > start {
                paragraphs.push(&text[start..pos]);
            }
            start = pos;
            seen_blank = false;
        }
        pos += line.len();
    }
    if start < text.len() {
        paragraphs.push(&text[start..]);
    }
    paragraphs
}

/// `text` max_size'a sığıyorsa olduğu gibi, sığmıyorsa bir alt seviyeden bölerek `out`'a ekler.
/// Tüm seviyeler karakter sınırlarına saygı duyar; hiçbir bayt atılmaz.
fn split_to_fit<'a>(text: &'a str, max_size: usize, level: SplitLevel, out: &mut Vec<&'a str>) {
    if text.is_empty() {
        return;
    }
    if text.len() <= max_size {
        out.push(text);
        return;
    }
    match level {
        SplitLevel::Line => {
            for line in text.split_inclusive('\n') {
                split_to_fit(line, max_size, SplitLevel::Sentence, out);
            }
        }
        SplitLevel::Sentence => {
            for sentence in text.split_sentence_bounds() {
                split_to_fit(sentence, max_size, SplitLevel::Word, out);
            }
        }
        SplitLevel::Word => {
            for word in text.split_word_bounds() {
                split_to_fit(word, max_size, SplitLevel::Grapheme, out);
            }
        }
        SplitLevel::Grapheme => {
            // ZORLA BÖLME (FORCE SPLIT): tek bir dev "kelime" (base64, minify içerik...)
            let mut start = 0;
            let mut len = 0;
            for (idx, grapheme) in text.grapheme_indices(true) {
                if len > 0 && len + grapheme.len() > max_size {
                    out.push(&text[start..idx]);
                    start = idx;
                    len = 0;
                }
                len += grapheme.len();
            }
            if start < text.len() {
                out.push(&text[start..]);
            }
        }
    }
}

/// Where the context carried over from the finished chunk `text[chunk_start..chunk_end]`
/// starts: at most `overlap` bytes before `chunk_end`, at the first boundary inside that
/// window. Preference: a sentence / line start, then the start of a whitespace-delimited
/// token (so a URL or path is carried over whole), then any word boundary. Never inside a
/// character or grapheme. `chunk_end` means "no overlap".
fn overlap_start(text: &str, chunk_start: usize, chunk_end: usize, overlap: usize) -> usize {
    let chunk = &text[chunk_start..chunk_end];
    if overlap == 0 || chunk.trim().is_empty() {
        return chunk_end;
    }
    if chunk.len() <= overlap {
        return chunk_start;
    }
    let min_start = chunk.len() - overlap;
    let usable = |idx: &usize| *idx >= min_start && !chunk[*idx..].trim().is_empty();

    let sentence_start = chunk
        .split_sentence_bound_indices()
        .map(|(idx, _)| idx)
        .find(usable);
    let token_start = || {
        chunk
            .split_word_bound_indices()
            .filter(|(idx, word)| {
                !word.trim().is_empty()
                    && chunk[..*idx].chars().next_back().is_none_or(char::is_whitespace)
            })
            .map(|(idx, _)| idx)
            .find(usable)
    };
    let word_start = || {
        chunk
            .split_word_bound_indices()
            .map(|(idx, _)| idx)
            .find(usable)
    };

    match sentence_start.or_else(token_start).or_else(word_start) {
        Some(idx) => chunk_start + idx,
        None => chunk_end,
    }
}

impl Chunker for SemanticChunker {
    fn chunk(&self, document: &Document) -> anyhow::Result<Vec<Chunk>> {
        let texts = self.split_text(&document.content);

        // Kaynağı bilinen dokümanlarda id deterministik: aynı dosyayı tekrar yüklemek
        // kopya üretmek yerine aynı kayıtların üzerine yazar.
        let source = document.metadata.get("source").and_then(|v| v.as_str());

        // Boş/yalnızca boşluk içeren doküman 0 chunk üretir; bunu başarı saymak, hiçbir şey
        // kaydetmeden "Success" demek olur (boş dosya, metni çıkarılamayan kaynak).
        if texts.is_empty() {
            return Err(anyhow::anyhow!(
                "Document '{}' has no text content to index.",
                source.unwrap_or(&document.id)
            ));
        }

        let chunks: Vec<Chunk> = texts.into_iter().enumerate().map(|(index, text)| {
            let id = match source {
                Some(src) => deterministic_chunk_id(src, index, &text),
                None => Uuid::new_v4().to_string(),
            };
            Chunk {
                id,
                document_id: document.id.clone(),
                content: text,
                embedding: None, 
                metadata: document.metadata.clone(), // Metadata bütünlüğü korunuyor
            }
        }).collect();
        
        Ok(chunks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn strip_ws(s: &str) -> String {
        s.chars().filter(|c| !c.is_whitespace()).collect()
    }

    fn split(max_size: usize, overlap: usize, text: &str) -> Vec<String> {
        SemanticChunker::new(max_size, overlap).split_text(text)
    }

    /// overlap = 0 iken: hiçbir karakter kaybolmamalı ve her chunk sınırın altında kalmalı.
    fn assert_lossless(max_size: usize, text: &str) -> Vec<String> {
        let chunks = split(max_size, 0, text);
        assert_eq!(strip_ws(&chunks.concat()), strip_ws(text), "content was lost or duplicated");
        for c in &chunks {
            assert!(c.len() <= max_size, "chunk too big ({} > {}): {:?}", c.len(), max_size, c);
            assert!(!c.trim().is_empty());
        }
        chunks
    }

    #[test]
    fn empty_and_whitespace_input_yield_no_chunks() {
        assert!(split(500, 50, "").is_empty());
        assert!(split(500, 50, "  \n\n \t ").is_empty());
    }

    #[test]
    fn small_text_is_single_chunk_with_structure_preserved() {
        let text = "Başlık\n\n- madde 1\n- madde 2\n";
        assert_eq!(split(500, 50, text), vec!["Başlık\n\n- madde 1\n- madde 2".to_string()]);
    }

    #[test]
    fn markdown_table_keeps_separator_row_and_line_breaks() {
        let text = "# Maaş Tablosu\n\n| Kademe | Maaş | Prim |\n| :--- | ---: | ---: |\n| Junior | 50000 | 5000 |\n| Mid | 80000 | 8000 |\n| Senior | 120000 | 12000 |\n";
        // Tek chunk'a sığdığında tablo birebir korunur
        let whole = split(500, 0, text);
        assert_eq!(whole.len(), 1);
        assert!(whole[0].contains("| Kademe | Maaş | Prim |\n| :--- | ---: | ---: |\n| Junior |"));

        // Sığmadığında satır sınırlarından bölünür; ayırıcı satır kaybolmaz
        let chunks = assert_lossless(60, text);
        assert!(chunks.iter().any(|c| c.contains("| :--- | ---: | ---: |")));
        for c in &chunks {
            for line in c.lines().filter(|l| l.starts_with('|')) {
                assert!(line.ends_with('|'), "table row was cut mid-line: {:?}", line);
            }
        }
    }

    #[test]
    fn table_block_is_not_split_when_it_fits_in_a_fresh_chunk() {
        let intro = "Giriş cümlesi burada duruyor. ".repeat(4);
        let table = "| Ad | Maaş |\n|----|------|\n| Ali | 10 |\n| Veli | 20 |\n";
        let text = format!("{}\n\n{}", intro.trim(), table);
        let chunks = assert_lossless(140, &text);
        assert!(chunks.iter().any(|c| c.contains(table.trim())), "table split across chunks: {:?}", chunks);
    }

    #[test]
    fn code_block_keeps_closing_brace_and_symbol_only_lines() {
        let text = "```\nfn main() {\n    let x = 1;\n\n    println!(\"{}\", x);\n}\n```\n---\n";
        let chunks = assert_lossless(500, text);
        assert_eq!(chunks.len(), 1);
        assert!(chunks[0].contains("\n}\n```\n---"));

        // Yalnızca sembollerden oluşan girdi de kaybolmamalı
        assert_eq!(split(500, 0, "---\n}\n"), vec!["---\n}".to_string()]);
    }

    #[test]
    fn long_single_sentence_is_split_at_word_boundaries() {
        let text = "kelime ".repeat(3000);
        let chunks = assert_lossless(500, &text);
        assert!(chunks.len() >= 40);
        for c in &chunks {
            assert!(c.split(' ').all(|w| w == "kelime"), "word was cut: {:?}", c);
        }
    }

    #[test]
    fn huge_token_is_force_split() {
        let text = "a".repeat(20_000);
        let chunks = assert_lossless(500, &text);
        assert_eq!(chunks.len(), 40);
    }

    #[test]
    fn turkish_text_is_split_on_char_boundaries() {
        let text = "Çalışanların ücretleri şöyle: İĞÜŞÖÇ ığüşöç. ".repeat(40);
        let chunks = assert_lossless(64, &text);
        assert!(chunks.len() > 10);
        // Noktalamasız, boşluksuz Türkçe dev token (2 baytlık karakterler, tek sayı sınır)
        let token = "ğüşiöçı".repeat(500);
        assert_lossless(33, &token);
    }

    #[test]
    fn emoji_graphemes_are_never_cut() {
        let family = "👨‍👩‍👧‍👦"; // 25 baytlık tek grapheme (ZWJ dizisi)
        let text = family.repeat(30);
        let chunks = split(60, 10, &text);
        for c in &chunks {
            assert!(c.len() <= 60);
            assert_eq!(c.len() % family.len(), 0, "grapheme was cut: {:?}", c);
        }

        // Grapheme max_size'dan büyükse bölünmez (tek istisna), ama kaybolmaz da
        let chunks = split(20, 0, &format!("{} selam {}", family, family));
        assert_eq!(strip_ws(&chunks.concat()), strip_ws(&format!("{} selam {}", family, family)));
        assert!(chunks.iter().filter(|c| c.contains(family)).all(|c| c.trim() == family));
    }

    #[test]
    fn overlap_carries_context_into_next_chunk() {
        let text: String = (1..=30).map(|i| format!("Cümle numara {} burada biter. ", i)).collect();
        let without = split(100, 0, &text);
        let with = split(100, 50, &text);
        assert!(with.len() >= without.len());
        assert_ne!(without, with, "overlap parameter is ignored");

        for pair in with.windows(2) {
            let first_sentence_of_next = pair[1].split_inclusive(". ").next().unwrap().trim();
            assert!(
                pair[0].contains(first_sentence_of_next),
                "no overlap between {:?} and {:?}", pair[0], pair[1]
            );
            assert!(pair[1].len() <= 100);
        }
        // Overlap içerik kaybına yol açmamalı: her cümle en az bir chunk'ta tam olarak bulunmalı
        for i in 1..=30 {
            let sentence = format!("Cümle numara {} burada biter.", i);
            assert!(with.iter().any(|c| c.contains(&sentence)), "lost: {}", sentence);
        }
    }

    #[test]
    fn overlap_keeps_the_original_separator_between_table_rows() {
        let mut text = String::from("# Maaş Tablosu\n\n| Seviye | Maaş | Prim |\n| :--- | ---: | ---: |\n");
        for i in 1..=32 {
            text.push_str(&format!("| Seviye{} | {} | {} |\n", i, 50_000 + i * 1000, 5_000 + i * 100));
        }
        let chunks = split(500, 50, &text);
        assert!(chunks.len() > 1);

        let mut rows_seen = std::collections::HashSet::new();
        for c in &chunks {
            assert!(c.len() <= 500);
            for line in c.lines().filter(|l| l.trim_start().starts_with('|')) {
                // exactly one table row per line: 3 cells = 4 pipes, never two rows glued together
                assert_eq!(line.matches('|').count(), 4, "rows merged into one line: {:?}", line);
                assert!(line.ends_with('|'), "table row was cut mid-line: {:?}", line);
                rows_seen.insert(line.to_string());
            }
        }
        for i in 1..=32 {
            assert!(rows_seen.iter().any(|r| r.starts_with(&format!("| Seviye{} |", i))), "row {} lost", i);
        }
        // the carried-over row really is there (overlap is not silently dropped)
        assert!(chunks.windows(2).any(|pair| {
            let first_row = pair[1].lines().next().unwrap();
            pair[0].contains(first_row)
        }));
    }

    #[test]
    fn overlap_keeps_code_lines_and_indentation_apart() {
        let text = "def f(x):\n    y = x + 1\n    return x * 2\n\ndef g():\n    for i in range(10):\n        print(i)\n    return None\n";
        let chunks = split(60, 25, text);
        assert!(chunks.len() > 1);
        let original_lines: Vec<&str> = text.lines().filter(|l| !l.trim().is_empty()).collect();
        for c in &chunks {
            assert!(c.len() <= 60);
            for line in c.lines().filter(|l| !l.trim().is_empty()) {
                assert!(
                    original_lines.contains(&line),
                    "line {:?} of chunk {:?} is not a line of the source (merged lines / lost indentation)",
                    line, c
                );
            }
        }
    }

    #[test]
    fn overlap_never_injects_whitespace_into_a_token() {
        let url = "https://example.com/docs/policies/remote-work?lang=tr&version=2024";
        let text = format!("{}{} {}", "kelime ".repeat(66), url, "sonraki ".repeat(30));
        let chunks = split(500, 80, &text);
        assert!(chunks.len() > 1);

        for c in &chunks {
            assert!(c.len() <= 500);
            // every chunk is a slice of the ORIGINAL text: nothing invented, nothing reordered
            assert!(text.contains(c.as_str()), "chunk is not a slice of the source: {:?}", c);
        }
        assert!(chunks.iter().any(|c| c.contains(url)), "the URL is whole in no chunk: {:?}", chunks);
    }

    #[test]
    fn overlap_greater_or_equal_to_max_size_terminates() {
        let text = "Bir iki üç dört beş altı yedi sekiz dokuz on. ".repeat(50);
        for (max_size, overlap) in [(50, 50), (50, 500), (1, 10), (0, 0), (7, usize::MAX)] {
            let chunks = split(max_size, overlap, &text);
            assert!(!chunks.is_empty());
            assert!(chunks.len() < text.len(), "suspicious chunk count for ({}, {})", max_size, overlap);
            let all = chunks.concat();
            for word in ["Bir", "beş", "dokuz"] {
                if max_size >= 8 {
                    assert!(all.contains(word));
                }
            }
        }
    }

    #[test]
    fn chunk_ids_are_deterministic_when_source_is_known() {
        let chunker = SemanticChunker::new(40, 0);
        let doc = |id: &str, metadata| Document {
            id: id.to_string(),
            content: "Birinci cümle burada. İkinci cümle de burada. Üçüncü cümle sonda.".to_string(),
            metadata,
        };
        let doc_with = |id: &str, content: &str| Document { id: id.to_string(), content: content.to_string(), metadata: json!({}) };
        let a = chunker.chunk(&doc("doc-1", json!({"source": "a.txt"}))).unwrap();
        let b = chunker.chunk(&doc("doc-2", json!({"source": "a.txt"}))).unwrap();
        assert!(a.len() > 1);
        assert_eq!(a.iter().map(|c| &c.id).collect::<Vec<_>>(), b.iter().map(|c| &c.id).collect::<Vec<_>>());
        assert_eq!(a[0].metadata, json!({"source": "a.txt"}));

        let other = chunker.chunk(&doc("doc-3", json!({"source": "b.txt"}))).unwrap();
        assert_ne!(a[0].id, other[0].id);

        // Boş doküman sessizce 0 chunk ile "başarılı" sayılmaz
        assert!(chunker.chunk(&doc_with("bos", " \n\t ")).is_err());

        // Kaynak yoksa eski davranış: rastgele UUID
        let x = chunker.chunk(&doc("doc-4", json!({}))).unwrap();
        let y = chunker.chunk(&doc("doc-4", json!({}))).unwrap();
        assert_ne!(x[0].id, y[0].id);
    }
}
