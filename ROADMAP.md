| Kategori | Hedeflenen Geliştirme | Durum | Teknik Açıklama |
| :--- | :--- | :--- | :--- |
| **1. RAG & Veri Yutma** | **Metadata Filtreleme** | ✅ Tamamlandı | Veritabanında arama yaparken ön filtreleme (pre-filtering) için `source` ve `source_type` etiketlerini zorunlu/seçimli parametre olarak kullanmak. |
| | **Semantic Chunking & Yapısal Koruma** | ✅ Tamamlandı | Metinleri anlamsal bağlama göre bölmek (`unicode-segmentation`); HTML/PDF içindeki tablo ve formülleri Markdown olarak bozmadan korumak. |
| | **Gelişmiş Anti-Bot Mekanizmaları** | 📋 Planlanıyor | WebParser için dinamik/dönen (rotating) User-Agent havuzu, Proxy desteği, TLS parmak izi gizleme ve akıllı bekleme (rate limiting) eklenmesi. |
| | **Hybrid Search (Hibrit Arama)** | 📋 Planlanıyor | Geleneksel kelime araması (BM25) ile vektör aramasını birleştirip, sonuçları Cross-Encoder ile yeniden sıralamak (Reranking). |
| | **Vektör Veritabanı Genişlemesi** | 📋 Planlanıyor | Mevcut Redis ve In-Memory yapısını soyutlayarak Qdrant, Chroma veya Milvus gibi çözümleri URL/config tabanlı entegre etmek. |
| **2. Ajan Zekası & Hafıza** | **Explainable AI (XAI) Entegrasyonu** | 🔄 Devam Ediyor | Karar mekanizmaları ve RAG arama adımları için açılıp kapatılabilir açıklanabilirlik (toggleable explanation) çıktıları sunmak. |
| | **Multi-Agent Orkestrasyonu** | 📋 Planlanıyor | Python'a bırakmadan, Rust'ın belleğinde (MPSC kanalları) çok hızlı haberleşen "Yönetici" ve "İşçi" ajan mimarisi kurmak. |
| | **Akıllı Hafıza Budama (Summarization)** | 📋 Planlanıyor | Maksimum token aşıldığında eski diyalogları silmek yerine küçük bir LLM modeli ile özetleyip çekirdek hafızada (core memory) tutmak. |
| **3. Ekosistem & Araçlar** | **PyO3 Bound API Entegrasyonu** | ✅ Tamamlandı | Python-Rust köprüsünü en güncel PyO3 Bound API standartlarına taşıyıp tür güvenliğini sağlamak. |
| | **Dinamik Araç Şema Ekosistemi** | 📋 Planlanıyor | Python fonksiyonlarından otomatik JSON şeması çıkaran mekanizmayı karmaşık ve iç içe tipleri destekleyecek şekilde genişletmek. |
| | **Model Context Protocol (MCP)** | 📋 Planlanıyor | Ajanın yerel bilgisayar ortamına (dosyalar, IDE'ler) standart bir protokolle doğrudan bağlanmasını sağlamak. |
| | **Gözlemlenebilirlik (Tracing)** | 📋 Planlanıyor | OpenTelemetry entegrasyonu ile LLM token harcamalarını, fonksiyon yürütme sürelerini ve döngüleri detaylı loglamak. |
| **4. Çekirdek Performans** | **Zero-Copy & Donanım Hızlandırma** | 📋 Planlanıyor | PyO3 ile veri aktarırken kopyalamayı sıfırlamak (Zero-Copy). Embedding işlemlerini ağa çıkmadan ONNX/Candle ile doğrudan yerel GPU'da çalıştırmak. |
| | **Asenkron Görev Yönetimi** | 📋 Planlanıyor | `TaskManager` daemon süreçleri ve `AgentMemory` yapılarını Tokio tabanlı asenkron kuyruklarla optimize etmek. |