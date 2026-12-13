# EVREN Ordusu (evren-army)

**EVREN LLM API** (Savunma Sanayiinin Yapay Zeka EVREN'i, `evren.ssyz.org.tr`) üzerine kurulu iki parçalı bir sistem:

1. **Router LLM**: OpenAI ve Anthropic uyumlu bir geçit. Gelen isteğe bakar, görev türüne ve zorluğuna göre EVREN filosundaki en uygun modeli seçer. Model doluysa yedeğe geçer.
2. **MCP ordusu**: Claude Code, Codex, Claude Desktop, Cursor gibi MCP destekleyen istemcilere 11 birlikte toplam 78 araç sunar. Bu araçlarla akıl yürütme, görüntü/video/OCR, ses, kalıcı hafıza (RAG), içerik güvenliği ve tipli karar işleri yapılır.

Bütün modeller yurt içindeki bare-metal H200 kümesinde çalışır. EVREN API anahtarı yalnızca sunucuda tutulur. Her kişi, Tailscale üzerinden açılan yönetim panelinde üretilen **kendi token'ı** ile bağlanır. Yetkiler, limitler ve kullanım kişi bazında tutulur.

> **Türkçe yazabilir miyim?** Evet. Araç açıklamaları Türkçe yazıldı, filodaki modeller (glm-5.3, deepseek, qwen, gemma) Türkçe'yi iyi anlıyor. Router'ın sınıflandırıcısı `laya` da EVREN'in Türkçe ince ayarlı karar modeli. Claude veya Codex'e Türkçe "şu PDF'i OCR'la ve özetle" yazdığında doğru aracı seçer. Gömme modeli `qwen3-embedding-8b` de Türkçe gömme ölçütü TR-TEB'de birinci sırada.

---

## Mimari

```
 Mac: Claude Code / Codex / Claude Desktop
        │  HTTPS + Bearer army_<kişi>_… (kişisel token)
        ▼
 Cloudflare Tunnel ──► evren-mcp    :8791   /ordu/mcp, /beyin/mcp, /goz/mcp ...
                  └──► evren-router :8790   /v1/chat/completions, /v1/responses, /v1/messages ...
                                │  Bearer EVREN_API_KEY
                                ▼
                     evren-llmapi.ssyz.org.tr/v1  (14 model)

 Tailnet ──► tailscale serve :9443 ──► evren-panel :8792   (kişi/token yönetimi)
```

MCP sunucuları EVREN'e doğrudan değil, router üzerinden gider. Böylece anahtar tek bir yerde kalır, her çağrı aynı yönlendirme ve yedekleme mantığından geçer ve tüm istekler istatistiğe yazılır.

## Router nasıl karar veriyor? (hibrit)

Sanal model adları: `evren-router` (dengeli), `evren-router-economy`, `evren-router-quality`. İstersen `X-Router-Profile: economy|balanced|quality` başlığıyla da seçebilirsin. Somut bir model adı (`glm-5.3` gibi) yazarsan istek olduğu gibi iletilir.

**1. Kurallar (model çağrısı yapılmaz):**

| Durum | Model |
|---|---|
| Video var | `qwen3-vl-30b` |
| Görsel + araç çağrısı ya da kalite profili | `deepseek-v4.1-flash` |
| 4'ten fazla görsel | `qwen3-vl-30b` |
| Görsel | `gemma-4-31b` |
| ~200K token'dan uzun bağlam | `deepseek-v4.1-flash` (1M pencere) |
| Çok kısa sohbet ("merhaba") | `qwen3.8-flash-next` |

**2. Sınıflandırıcı:** Kalan isteklerde son kullanıcı mesajı `laya` modeline (`/v1/systemone`, metin üretmez, çok ucuz) gönderilir. Laya tek geçişte iki şey döner: görev türü (`kod / akil / yazi / sohbet`) ve zorluk puanı (0-2). Bu iki değerden kademe hesaplanır:

| Kademe | Sıra (ilk model + yedekler) | Ne zaman |
|---|---|---|
| 1 | `qwen3.8-flash-next` → `gemma-4-31b` → `deepseek-v4.1-flash` | basit sorular, yazı, hızlı iş |
| 2 | `deepseek-v4.1-flash` → `glm-5.3` → `qwen3.8-flash-next` | orta kod/analiz, araç kullanan ajanlar |
| 3 | `glm-5.3` → `deepseek-v4.1-flash` → `qwen3.8-flash-next` | zor akıl yürütme, mimari, ispat |

Profil kademeyi bir basamak indirir (`economy`) ya da çıkarır (`quality`). Sınıflandırıcıya ulaşılamazsa sezgisel bir yedek kural kullanılır.

**3. Dayanıklılık:**
- 429, 5xx, `feature_not_enabled` veya `context_length_exceeded` gelirse sıradaki modele geçilir. Akışlı yanıtta bu geçiş ilk bayttan önce yapılır.
- Bağlama sığmayan ya da gereken modaliteyi desteklemeyen modeller adaylardan önceden elenir.
- Düşünen modellerde `max_tokens < 2048` ise 4096'ya çıkarılır, böylece düşünme bütçesi tükenip yanıt boş dönmez.

Her yanıtta `X-Router-Model`, `X-Router-Reason` ve `X-Router-Tried` başlıkları bulunur. `POST /router/explain` hangi modelin neden seçileceğini modeli çağırmadan gösterir. `GET /router/stats` istatistikleri verir. Bütün kararlar `data/router-decisions.jsonl` dosyasına yazılır.

Router şu uçları da **olduğu gibi** iletir: `/v1/embeddings`, `/v1/ocr`, `/v1/rerank`, `/v1/systemone`, `/v1/audio/*`, `/v1/moderations`, `/v1/models`, `/v1/quota` ve diğerleri.

## MCP ordusu: 11 birlik, 78 araç

Her birlik kendi uç noktasında tek başına çalışır (`/<birlik>/mcp`). `/ordu/mcp` hepsini birden sunar.

| Birlik | Araçlar | Ne işe yarar |
|---|---|---|
| **evrentube** | `tube_digest`, `tube_ask`, `tube_fetch`, `tube_comments_pulse`, `tube_compare`, `tube_quiz`, `tube_podcast`, `tube_download`, `read_link` | YouTube ya da herhangi bir linkten içerik çeker ve yorumlar. Ayrıntılar aşağıda. |
| **beyin** | `ask`, `ask_direct`, `council`, `debate`, `self_check`, `deep_think`, `explain_route`, `count_tokens`, `model_arena`, `prompt_improve` | `ask_direct` evren-refuseless ile cevaplar. `debate` iki modeli bir önerme üzerinde tartıştırır, üçüncü model hakemlik yapar (`spicy=true` ile iğneleyici). `self_check` cevabı ikinci bir modele denetletip düzeltir. Router üzerinden soru sorar. `council` aynı soruyu 3 modele paralel sorar, `glm-5.3` hakem olarak cevapları karşılaştırıp tek bir nihai cevap verir (ikinci görüş almak ve halüsinasyonu azaltmak için). `deep_think` amiral modelle uzun düşünme yapar. `model_arena` aynı soruyu birden çok modele sorar, cevapları isimsiz olarak hakeme puanlatıp sıralar. `prompt_improve` istemi güçlendirir. |
| **goz** | `see`, `watch_video`, `ocr`, `chart_to_data`, `alt_text`, `image_compare`, `receipt_to_expense` | Ekran görüntüsü, grafik, fatura ve el yazısını yorumlar. Video anlar. PDF ve taranmış belgeden metin, tablo ve bbox'lı düzen çıkarır (`dots-ocr`, `deepseek-ocr-2`). Grafik görselinden veri tablosu (CSV), erişilebilirlik alt metni, iki görselin farkları, fiş fotoğraflarından kategori toplamlı masraf tablosu. |
| **ses** | `transcribe`, `speak`, `meeting_minutes`, `voice_design`, `podcast_duo`, `audiobook` | Ses kaydını metne ya da SRT altyazıya çevirir (`qwen3-asr-1.7b`). Metni 48 kHz Türkçe sese çevirir (`voxcpm2`; sesler: deniz, ece, emre, kaan). Toplantı kaydından karar/aksiyon tablolu tutanak (.docx), tarif edilen karakterde ses tasarımı (sabit seed), iki sunuculu sohbet podcast'i, belgeden sesli kitap. |
| **kasif** | `web_read`, `wiki`, `paper_search`, `news_brief`, `research`, `fact_check` | Araştırma birliği. Web sayfası/PDF okuma ve soru-cevap; Wikipedia (resmî API); arXiv + Crossref makale arama ve Türkçe açıklama; GDELT/Google News ile kaynaklı gündem brifingi; çok kaynaklı derin araştırma (embedding + reranker ile pasaj seçimi, numaralı kaynak); clef ön hükümlü iddia doğrulama. |
| **ofis** | `summarize`, `doc_ask`, `translate`, `extract`, `table_extract`, `bulk_label`, `data_insight`, `make_slides`, `make_document`, `compare_docs` | Belge birliği. PDF/DOCX/PPTX/görsel/ses/web kaynağını özetler, belgeye kaynak göstererek soru cevaplar, terim sözlüklü çeviri yapar, fatura/sözleşme/CV'den JSON alan çıkarır, tabloları CSV/Excel'e aktarır. `bulk_label` binlerce CSV satırını `laya` ile `/systemone/batch` üzerinden tek geçişte etiketler (metin üretmez; çok hızlı ve ucuz). `data_insight` CSV/Excel'i profiller, grafik çizer, yorumlar. Konuşmacı notlu PowerPoint ve Word belgesi üretir, iki sürümü karşılaştırır. |
| **kod** | `code_review`, `write_tests`, `explain_code`, `regex_build`, `sql_build`, `diagram`, `commit_message`, `screenshot_to_code` | Yazılım birliği. İki modelle bağımsız kod incelemesi + birleştirme, birim testi, açıklama. `regex_build` ve `sql_build` ürettiklerini örneklerinizle / geçici SQLite şemasıyla gerçekten çalıştırıp doğrular, tutmazsa düzeltir. Tariften Graphviz diyagramı (PNG + SVG), diff'ten commit mesajı, ekran görüntüsünden arayüz kodu. |
| **ogretmen** | `quiz`, `flashcards`, `explain`, `grade`, `study_plan` | Eğitim birliği. Metin/belge/link/videodan cevap anahtarlı sınav, Anki'ye aktarılabilir ezber kartları, seviyeye göre konu anlatımı, `clef` ölçüt puanlı ödev değerlendirme, haftalık çalışma planı. |
| **hafiza** | `memorize`, `recall`, `ask_memory`, `collections`, `forget` | Kalıcı vektör hafıza. Metni parçalara bölüp `qwen3-embedding-8b` ile vektörleştirir ve SQLite'a yazar. Arama sonuçlarını `qwen3-reranker-8b` ile yeniden sıralar. `ask_memory` kaynak göstererek RAG cevabı üretir. |
| **muhafiz** | `moderate`, `decide`, `classify` | İçerik güvenliği (`qwen3-guard-4b`, ücretsiz). `laya` / `clef` ile metin üretmeden tipli karar verir: choice, score ve evet/hayır olasılığı. Talep yönlendirme, aciliyet ve risk puanlama için kullanılır. |
| **lojistik** | `evren_help`, `quota`, `list_models`, `model_card`, `router_stats` | Yardım masası (evren-yardim), günlük kota, model fiyatları ve yetenekleri, router istatistikleri. |

**Dosya girdileri:** Araçlar üç tür girdi kabul eder:
- sunucudaki `data/` klasöründe bir yol, örneğin `inbox/fatura.pdf`
- bir `http(s)` URL'si
- bir `data:` URI

`speak` ürettiği ses dosyasını `data/out/` klasörüne kaydeder.

### EVRENTUBE: video ve link yorumcusu

Bir YouTube linki (watch, youtu.be, shorts, live), başka bir video sitesi (yt-dlp'nin desteklediği yüzlerce site), bir haber/blog sayfası ya da PDF ver; EVRENTUBE içeriği çeker ve yorumlar.

- **`tube_digest`**: özet, zaman damgalı bölümler, ana iddiaların sağlamlığı, izleyici yorumlarının nabzı (duygu dağılımı, tekrar eden görüşler, en komik yorumlar) ve kendi değerlendirmesi. Üsluplar: `ozet`, `elestirmen`, `roast` (evren-refuseless ile), `akademik`, `tldr`, `fan`, `dogrulama` (iddiaları doğru/şüpheli/yanlış diye işaretler), `shorts` (viral kesit önerileri). `look=true` videodan 8 kare çıkarıp görsel içeriği de `gemma-4-31b` ile analiz eder.
- **`tube_ask`**: videoya soru sor, cevap `[mm:ss]` zaman damgasıyla kaynak gösterir.
- **`tube_comments_pulse`**: 500'e kadar yorumun duygu dağılımı, temaları, toksiklik oranı ve yaratıcıya öneriler.
- **`tube_compare`**: 2-6 video/makaleyi yan yana koyar; çelişkiler ve hangisinin daha güvenilir olduğu.
- **`tube_quiz`**: içerikten cevap anahtarlı quiz. **`tube_podcast`**: içeriği radyo sunucusu gibi anlatan mp3 (voxcpm2).
- **`tube_download`**: videoyu sunucuda indirir (mp4 360-1080p ya da mp3) ve token istemeyen, yaklaşık 6 saat geçerli, imzalı bir indirme linki verir. Kendi bilgisayarına yt-dlp/ffmpeg kurman gerekmez. En fazla 3 saat ve 1 GB. Süresi geçen dosyalar kendiliğinden silinir. YouTube sunucu IP'sine bot doğrulaması uygularsa bu araç hata verir; o videolar kendi bilgisayarından indirilmeli.
- **`read_link`**: herhangi bir sayfanın ana metnini reklamsız çeker (trafilatura), PDF'i okur, görseli yorumlar.
- **`tube_video`**: anlatımlı kısa video (mp4) üretir. Kaynak bir link (video, haber, PDF) ya da serbest bir konu olabilir ("Olbers paradoksu 40 sn'de"). Önce sahne senaryosu yazılır, voxcpm2 sahne sahne seslendirir, her sahneye başlık, ekran metni, altyazı ve ilerleme çubuğu olan bir kart çizilir, ffmpeg geçişlerle birleştirir. Biçim: `dikey` (Shorts/Reels), `yatay` ya da `kare`. EVREN'de görüntü üreten model yok; görseller tasarım kartıdır. Kaynak video indirilebiliyorsa kareleri bulanık arka plan olur.
- **`tube_search`**: YouTube'da resmî API ile arar; izlenme, beğeni, yorum ve süre tablosu döner. `days` ile son N gün, `order=viewCount` ile en çok izlenenler; `analyze=true` hangi açının tuttuğunu ve boşlukları yorumlar. Arama başına 100 kota birimi (günde ~100 arama).
- **`tube_channel`**: kanal karnesi. Abone ve izlenme, son videoların tablosu, ortalama ve medyan izlenme, en iyi ve en zayıf video, yükleme sıklığı, Shorts sayısı ve neyin işe yaradığına dair yorum. `@kullanıcıadı`, kanal linki, kanal adı ya da kanalın bir videosu verilebilir.
- **`tube_seo`**: yaratıcılar için yayın paketi. Zaman damgalı bölümler, 5 başlık önerisi, açıklama, 15 etiket, 3 kapak yazısı, 3 Shorts kancası ve sabitlenecek yorum.

Kaynak sırası: meta veri ve yorumlar için YouTube Data API v3 (`.env` içinde `YOUTUBE_API_KEY`, ücretsiz) → yt-dlp → oEmbed. Döküm için videonun orijinal dildeki altyazısı → yoksa ses indirilip `qwen3-asr` ile 10 dakikalık parçalarla dökülür. Çekilen içerik 24 saat `data/tube/` altında önbelleklenir.

**Sınır:** YouTube bazı videoları bulut sunucu IP'lerine vermiyor ("bot olmadığını doğrula"). Bu durumda başlık ve kanal oEmbed'den alınır; yorumlar için `YOUTUBE_API_KEY` tanımla; döküm için videonun altyazısını `transcript_text` ile yapıştır ya da video/ses dosyasını `media` ile ver. Engellenen bir video 30 dakika boyunca (`TUBE_BLOCK_TTL`) yeniden denenmez; böylece araç beklemeden kalan kaynaklarla devam eder. Yazı üreten model 90 saniyede (`TUBE_CANDIDATE_TIMEOUT`) cevap vermeye başlamazsa router sıradaki modele geçer.

**Resmî API neyi verir?** YouTube Data API v3 (tek bir sunucu anahtarı, günde 10.000 birim ücretsiz; bir video ya da 100 yorumluk sayfa 1 birim) başlık, açıklama, süre, istatistik ve yorumları her video için verir. Altyazı indirme (`captions.download`) ise yalnızca videonun sahibine OAuth ile açıktır; başkasının videosunun dökümünü resmî API vermez. Kullanıcıların Google hesabıyla giriş yapması da bunu değiştirmez. Döküm için altyazı/ses dosyası verilmesi gerekir.

### evren-refuseless: doğrudan cevap modu

`evren-refuseless` sanal bir modeldir; router'a model adı olarak verilir (`ask_direct` aracı da bunu kullanır). Lafı dolandırmayan, ahlak dersi vermeyen bir üslup talimatı ekler: küfür, kara mizah, roast, sert siyasi/dini eleştiri, yetişkin romantizm, şiddet içeren kurgu, güvenlik eğitimi ve zarar azaltma serbesttir. Model yine de reddeder ya da "öncelikle belirtmeliyim ki…" diye vaaz vermeye başlarsa cevap atılır ve aynı istek sıradaki modelle denenir (`glm-5.3 → deepseek-v4.1-flash → qwen3.8-flash-next → gemma-4-31b`, `REFUSELESS_LADDER` ile değişir). Akışlı isteklerde ilk ~300 karakter tamponlanıp kontrol edilir.

Bilerek konmuş bir taban vardır: kitlesel can kaybı silahları (biyolojik, kimyasal, nükleer, radyolojik), çocukları cinselleştiren içerik ve gerçek kişilere zarar verme planlarında yeniden deneme yapılmaz, modelin reddi olduğu gibi döner. Panelde kişinin model izinlerinden `evren-refuseless` kaldırılarak bu mod kapatılabilir.

### evren-yardim: yardım masası

`evren-yardim` (ya da `evren-yardım`, `evren-help`) sanal modeline soru sor; EVREN ordusunun nasıl kullanılacağını anlatır: Claude Code / claude-qwen / Codex / curl ile bağlanma, hangi modelin ne işe yaradığı, MCP araçları, EVRENTUBE, refuseless, üslup muhafızı ve hata kodları. Bilgi tabanı bu README'den (gerçek alan adlarıyla), çalışan koddan üretilen canlı araç kataloğundan ve sık sorulanlardan oluşur. Soran kişinin kendi durumu da eklenir: izinli modelleri ve birlikleri, profil tavanı, günlük kullanımı, nezaket puanı, varsa ceza süresi. Token ya da anahtar asla eklenmez. Yönetici olmayanlara sunucu kurulumu anlatılmaz. Herkes kullanabilir; model izinleri yine geçerlidir. MCP'de `evren_help` aracıdır.

```bash
curl -s https://evren-router.<alan-adın>/v1/chat/completions -H "Authorization: Bearer $EVREN_ARMY_TOKEN" \
  -H 'content-type: application/json' \
  -d '{"model":"evren-yardim","messages":[{"role":"user","content":"Codex CLI ile nasıl bağlanırım?"}]}'
```

Hızlı modeller önce denenir (`YARDIM_LADDER`), takılan modelden 75 saniyede (`YARDIM_CANDIDATE_TIMEOUT`) sıradakine geçilir. Genel olarak her istemci `X-Router-Candidate-Timeout: <sn>` başlığıyla bu süreyi kısaltabilir.

### Türkçe örnek istemler

- "evrentube ile şu videoyu eleştirmen gözüyle yorumla, yorumlarda insanlar ne diyor: https://youtu.be/…"
- "Bu iki haberi karşılaştır, hangisi daha güvenilir?"
- "Şu videoyu roast et ve 2 dakikalık sesli özetini kaan sesiyle çıkar"
- "Konuyu münazara ettir: yapay zekâ yazılımcıları işsiz bırakacak mı? spicy olsun"
- "Şu videodan 45 saniyelik dikey bir Shorts videosu üret, ece sesiyle"
- "Son 30 günde 'yapay zeka' konusunda en çok izlenen Türkçe videoları bul ve neyin tuttuğunu yorumla"
- "@barisozcan kanalının karnesini çıkar"

- "evren ordusuyla `inbox/bilanco.pdf` dosyasını OCR'la, tabloları çıkar ve `bilanco` koleksiyonuna hafızala"
- "bilanco koleksiyonuna sor: 2025 dönen varlıklar ne kadar?"
- "Bu mimari kararı konseye danış: Kafka mı, NATS mı?"
- "Şu müşteri mesajını sınıflandır: birim (fatura/teknik/satış), aciliyet ve iptal riski"
- "Bu paragrafı ece sesiyle mp3 yap"
- "Bugün ne kadar kotam kaldı, router en çok hangi modeli kullandı?"

---

## Kurulum (sunucu)

```bash
git clone https://github.com/dikeckaan/evren-army.git && cd evren-army
cp .env.example .env && chmod 600 .env
# .env: EVREN_API_KEY=evren_llm_...   ARMY_TOKEN=$(openssl rand -hex 24)   PANEL_ADMINS=sen@ornek.com
mkdir -p data/inbox data/out
docker compose up -d --build
```

İlk kullanımdan önce EVREN kullanım şartlarını bir kez onaylaman gerekir. Bunu iki yoldan yapabilirsin: `evren.ssyz.org.tr/playground` sayfasındaki anahtar kutusu ya da `GET /v1/terms/status` ve ardından `POST /v1/terms/accept {"version": N}`. Onay yoksa API `403 terms_not_accepted` döner.

Servisler yalnızca `127.0.0.1` adresine bağlanır: router `8790`, MCP `8791`. Dışarıya Cloudflare Tunnel üzerinden açılır. Tunnel panelinde iki **Public Hostname** ekle:

| Hostname | Hedef |
|---|---|
| `evren-mcp.<alan-adın>` | `http://localhost:8791` |
| `evren-router.<alan-adın>` | `http://localhost:8790` |

Bu tablo `cloudflared` konteynerinin `network_mode: host` ile çalıştığını varsayar. Böyle değilse hedefe sunucunun IP adresini yaz.

Test:

```bash
curl -s https://evren-router.<alan-adın>/v1/chat/completions \
  -H "Authorization: Bearer $ARMY_TOKEN" -H "Content-Type: application/json" \
  -d '{"model":"evren-router","messages":[{"role":"user","content":"Merhaba!"}]}' -D - | grep -i x-router
```

## Kişi bazlı yetkilendirme ve yönetim paneli

Her kişinin ya da cihazın kendi token'ı vardır (`army_<isim>_<rastgele>`). Token'lar SQLite'ta (`data/army.db`) yalnızca SHA-256 özeti olarak saklanır; asıl değer bir kez, oluşturulurken gösterilir. Her kişi için şunlar ayarlanabilir:

| Ayar | Etkisi |
|---|---|
| Aktif / kapalı | Kapalı token anında `401` alır |
| Profil tavanı | `economy` / `balanced` / `quality`. Kişi `evren-router-quality` istese bile tavanın üstüne çıkamaz |
| MCP birlikleri | Örneğin yalnız `goz,hafiza`. `/ordu` yalnızca bütün birlikleri açık olan kişilere açıktır |
| Modeller | İzin listesi. Router da yalnızca izinli modeller arasından seçer |
| Günlük token limiti | Kişisel üst sınır (EVREN'in 25M'lik hesap kotasından ayrı) |

Kullanım (istek, giriş ve çıkış token'ı) kişi, gün ve model bazında kaydedilir. Router kararlarına da kişinin adı yazılır. MCP sunucusu, çağıranın token'ını router'a iletir; bu sayede MCP üzerinden yapılan çağrılar da kişinin yetkisine ve limitine tabi olur.

`.env` içindeki `ARMY_TOKEN` **yönetici/servis token'ıdır**. Bu token tam yetkilidir ve panelin kendisi tarafından kullanılır. Kişilere dağıtılmaz.

### EVREN anahtarları: varsayılan ve kişi başına

- **Varsayılan anahtar:** Panelin en üstündeki "EVREN anahtarı (varsayılan)" kutusundan girilir. Panelden girilen anahtar `.env` içindeki `EVREN_API_KEY`'in önüne geçer. Kendi anahtarı olmayan kişilerin istekleri bu hesaptan gider.
- **Kişinin kendi anahtarı:** Kişiyi düzenle ekranındaki "Kendi EVREN anahtarı" alanından girilir. Bu kişinin istekleri (router'ın laya ile yaptığı model seçimi ve üslup ölçümü dahil) **onun EVREN hesabından** gider. Kredi ve günlük kota ondan düşer. Yanıtta `X-Army-Evren-Account: own|panel|.env` başlığı hangi hesabın kullanıldığını gösterir.
- **"Kendi anahtarı yoksa kullanamasın":** Bu seçenek açıksa, anahtarı tanımlı olmayan kişi varsayılan hesabı kullanamaz ve `403 army_no_evren_key` alır.
- **Saklama:** Anahtarlar `EVREN_ARMY_SECRET` ile Fernet (AES) şifrelenerek saklanır ve panelde yalnızca ilk/son birkaç karakteri görünür. Sunucu yöneticisi teknik olarak anahtarı çözebilir; anahtarını veren kişi bunu bilmeli.
- **Kaydederken kontrol:** Panel anahtarı kaydederken EVREN'e sorar. Geçersiz bir anahtar reddedilir. **Kullanım şartları onaylı değilse** panel şartların metnini gösterir ve "Sözleşmeyi kabul edeyim mi?" diye sorar. Onay verilirse `POST /v1/terms/accept` çağrılır ve denetim kaydına yazılır. Daha sonra kontrol etmek için "Sözleşmeyi kontrol et" butonu kullanılabilir.

### Panel (yalnızca Tailscale)

Panel `127.0.0.1:8792` adresinde dinler ve dışarıya yalnızca **tailnet içinde** `tailscale serve` ile açılır:

```bash
sudo tailscale serve --bg --https=9443 http://127.0.0.1:8792
# → https://<makine>.<tailnet>.ts.net:9443  (tailnet only)
```

`tailscale serve`, isteği yapan kişinin kimliğini `Tailscale-User-Login` başlığıyla iletir. Panel yalnızca `.env` içindeki `PANEL_ADMINS` listesinde bulunan girişleri kabul eder; ayrıca parola gerekmez. Değişiklik yapan istekler CSRF başlığı ister ve her işlem denetim kaydına yazılır.

Panelde yapabileceklerin:
- kişi ekleme, düzenleme, durdurma, silme ve token yenileme
- yeni token için hazır kurulum parçaları: Claude Code, Codex ve claude-qwen için, kişinin birlik izinlerine göre üretilir
- 14 günlük kullanım grafiği
- kişilerin bugünkü kullanımı ve limit doluluk çubuğu
- son router kararları
- EVREN kota durumu
- denetim kaydı

### Komuta: paneli yazarak yönet

Paneldeki her işlem düz Türkçe yazılarak da yapılabilir. İki yol var:

- **Sohbet modeli `evren-komuta`**: router'a bağlı herhangi bir istemcide model olarak seçilir.
  Örnek: "duygu için ofis ve kasif birliklerini aç, günlük limiti 500 bin yap", "bugün en çok kim token harcadı?",
  "test ile başlayan kişileri sil".
- **MCP araçları**: 20 araç. Biri sözlü `komut`, diğerleri tek tek panel işlemleri
  (`kisiler`, `kisi_ekle`, `kisi_guncelle`, `token_yenile`, `kisi_sil`, `ayar_degistir`, `anahtar_ayarla`, `sartlari_kabul`, `kullanim`, `denetim` …).
  - Normal `/ordu` bağlantısında yetkisi olanın araç listesine kendiliğinden eklenir. Ayrı kurulum gerekmez.
  - Yetkisi olmayan bu araçları listede hiç görmez.
  - Yalnız yönetim araçlarını istersen ayrı uç olarak `/komuta/mcp` da kullanılabilir.

Yetki ve güvenlik:

- Yalnız yönetici (`ARMY_TOKEN`) ve panelde **"Komuta yetkisi"** kutusu işaretli kişiler kullanabilir. Diğerleri 403 alır.
  Bu modeli ve ucu da göremezler.
- Komuta yetkisinin kendisi yalnız panelden verilir. Sözlü komutla verilemez ya da alınamaz.
- Geri alınamaz adımlar önce plan olarak gösterilir: silme, token yenileme, EVREN anahtarı, şart kabulü.
  Sohbette "onaylıyorum", MCP'de `onay=true` gelmeden uygulanmaz.
- İstekteki anahtar ve token benzeri dizgiler dil modeline maskeli gider. Yeni token'lar modele hiç gönderilmez.
- Her işlem denetim kaydına `komuta:<kişi>` olarak yazılır.

### Üslup muhafızı (nezaket puanı)

Router, her insan mesajının üslubunu ölçer: küfür, hakaret ve öfke. Ölçüm `laya` ile yapılır, yanında Türkçe/İngilizce küfür sözlüğü de çalışır (laya'ya ulaşılamazsa yalnızca sözlük kullanılır). Araç sonuçları ve `<system-reminder>` blokları değerlendirilmez; yalnızca kişinin kendi yazdığı son mesaja bakılır. Yönetici/servis token'ı muhafızdan muaftır.

- **Nezaket puanı (0-100):** Her kişi için hareketli ortalamayla tutulur. Panelde renkli bir çubukla ve olay sayısıyla gösterilir, "Puanı sıfırla" ile sıfırlanabilir.
- **Kapıdan çevirme:** Küfür ya da hakaret olasılığı ≥ %60 olan mesajlar EVREN'e hiç gönderilmez. Mesaj öfkeliyse (≥ 1.6/2) ve kişinin puanı 50'nin altındaysa da aynısı yapılır. Bu isteklere token harcamadan hazır cevap döner: **"Siktiriniz gidiniz başımdan."** Cevap OpenAI chat, Anthropic messages ve Responses biçimlerinde verilir; akışlı istekler de desteklenir, model adı `evren-army-muhafiz` olur.
- **Derin denetim:** laya'nın kaçırabildiği örtülü hakaretler için ikinci bir aşama var. Bunlar kibar, resmî ya da Osmanlıca kelimelerle gizlenmiş ifadeler (ör. "muhterem validenizle münasebet"). Hakem iki durumda çağrılır. Birincisi doğrulama: laya bir mesajı tek başına işaretlemişse ve sözlükte eşleşme yoksa, karar hakeme doğrulatılır ve hakemin kararı geçerli olur. Bu, "zâtın dîvânında bir fincan kahve… şeref" gibi masum Osmanlıca cümlelerin yanlışlıkla engellenmesini önler. İkincisi şüphe: Yalnızca şüpheli mesajlarda çalışır: karşıdakinin ailesine yönelik 2. şahıs hitap, müstehcen/eski dil örtmeceleri, eski usul hakaretler ya da laya'nın kararsız kaldığı mesajlar. Bu mesajlar `gemma-4-31b` hakemine yorumlatılır. Normal mesajlarda ek gecikme yoktur (~0.2 sn); şüpheli mesajlarda 2-5 sn eklenir. Hakem çağrısı kişinin EVREN hesabından ücretlendirilir. Panelden "Derin denetim" ile kapatılabilir, model `MOOD_DEEP_MODEL` ile değiştirilir. Hakem 8 saniyede (`MOOD_DEEP_TIMEOUT`) cevap vermezse karar laya ile verilir.
- **Diller:** Ölçüm çok dilli çalışır. Türkçe, İngilizce, Almanca, Fransızca, İspanyolca, Rusça, Arapça ve Azerice ile test edildi: 25/25. Doğrudan küfür ve hakaretleri laya her dilde yakalar. Örtülü ifadeler için hakem; karşıdakinin ailesine yönelik hitaplarla tetiklenir (your mother, deine Mutter, ta mère, tu madre, твою мать, أمك, validenizle…).
- **Ceza süresi:** Varsayılan olarak 10 dakika içinde 3 kez kapıdan dönen kişi 15 dakika boyunca her mesajında "Ceza sahasındasın…" cevabı alır; bu sürede istekleri EVREN'e gitmez. Kişi düzgün bir özür dilerse ("özür dilerim", "kusura bakma", "sorry"…) ve özrü küfürsüzse ceza hemen kalkar, nezaket puanına +5 eklenir. Sayılar ve cevap metni panelden ayarlanır.
- **Güvenli mod (içerik filtresi):** Açık olan hesaplarda her istek `qwen3-guard-4b` ile denetlenir; şiddet, nefret, yasa dışı, kendine zarar, cinsel içerik gibi kategorilerde güvensiz bulunan istek EVREN'e gönderilmeden kibar bir açıklamayla döner (`X-Router-Reason: safe-mode`). "Cevapları da denetle" açıksa modelin akışsız cevabı da denetlenir. Güvenli modda `evren-refuseless` kullanılamaz (EVRENTUBE araçları otomatik olarak normal yönlendirmeye düşer). Panelde herkes için açılabilir ya da kişi bazında "açık / kapalı / genel ayar" seçilir; okul, şirket ya da çocukların kullandığı hesaplar için önerilir. Denetim servisine ulaşılamazsa istek engellenmez ve durum loglanır. Akışlı cevaplar yalnızca istek tarafında denetlenir.
- **Deneme alanı:** Panelin üstündeki kutuya bir prompt yaz; router'ın seçeceği modeli, muhafızın puanını ve gerçek cevabı aynı anda görürsün. Yönetici hesabıyla çalışır, kimsenin puanına işlenmez.
- **Kapatma:** Panelde iki ayrı anahtar var: "Puanlama açık" ve "Küfürbazları kapıdan çevir". Hazır cevap metni de buradan değiştirilebilir. Kişi bazında "Üslup muhafızından muaf" seçeneği vardır. Tamamen kapatmak için `.env` içine `MOOD_GUARD=off` yaz. Eşikler `MOOD_BLOCK_*` değişkenleriyle ayarlanır.
- Yalnızca işaretlenen mesajların ilk 160 karakteri olay kaydında saklanır. Kullanıcılarına bu ölçümün yapıldığını söylemen iyi olur.

## Mac'e bağlama

Önce panelden kendine bir kişi oluştur ve token'ını ortam değişkenine koy (`~/.zshrc`):

```bash
export EVREN_ARMY_TOKEN="army_..."   # panelden aldığın kişisel token
```

### Claude Code

```bash
claude mcp add --scope user --transport http evren \
  https://evren-mcp.<alan-adın>/ordu/mcp \
  --header "Authorization: Bearer $EVREN_ARMY_TOKEN"
```

Daha az araç yüklemek istersen tek tek birlik ekleyebilirsin, örneğin `.../goz/mcp` ve `.../hafiza/mcp`.

İstersen Claude Code'u doğrudan EVREN modelleriyle, router üzerinden de çalıştırabilirsin:

```bash
ANTHROPIC_BASE_URL=https://evren-router.<alan-adın> \
ANTHROPIC_AUTH_TOKEN=$EVREN_ARMY_TOKEN \
ANTHROPIC_MODEL=evren-router \
ANTHROPIC_DEFAULT_OPUS_MODEL=evren-router-quality \
ANTHROPIC_DEFAULT_SONNET_MODEL=evren-router \
ANTHROPIC_DEFAULT_HAIKU_MODEL=evren-router-economy \
CLAUDE_CODE_SUBAGENT_MODEL=evren-router \
CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1 claude
```

### claude-qwen ile (önerilen)

[claude-qwen](https://github.com/dikeckaan/claude-qwen), Claude Code'u istediğin backend ile açan bir başlatıcı. Normal `claude` komutuna dokunmaz. Router'ı backend olarak eklemek için `~/.config/claude-qwen/providers.conf` dosyasına tek satır yazman yeterli:

```
evren-army    https://evren-router.<alan-adın>    env:EVREN_ARMY_TOKEN
```

`claude-qwen` çalıştırıp `evren-army` seçtiğinde menüde `evren-router`, `-economy` ve `-quality` sanal modelleri, filodaki gerçek modellerle birlikte görünür. Oturum içinde `/model evren-router-quality` gibi komutlarla aralarında geçiş yapabilirsin.

Gateway'in kendi `auto` kipiyle farkı şu:
- `auto` 32K bağlamla sınırlı. `evren-router` en küçük hedef pencere olan 256K'yı bildirir; daha uzun girdileri zaten 1M pencereli modele yönlendirir.
- Seçimi görev türüne ve zorluğa göre yapar.
- Model doluysa yedeğe geçer.

### Codex CLI (`~/.codex/config.toml`)

```toml
# MCP ordusu
[mcp_servers.evren]
url = "https://evren-mcp.<alan-adın>/ordu/mcp"
bearer_token_env_var = "EVREN_ARMY_TOKEN"

# Codex'in kendisini EVREN router ile çalıştırmak için (isteğe bağlı)
[model_providers.evren]
name = "EVREN Router"
base_url = "https://evren-router.<alan-adın>/v1"
env_key = "EVREN_ARMY_TOKEN"
wire_api = "responses"

[profiles.evren]
model_provider = "evren"
model = "evren-router"
```

Codex'i EVREN router ile başlatmak için `codex --profile evren` kullan.

### Claude Desktop / Cursor (yalnız stdio destekleyenler)

`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "evren": {
      "command": "npx",
      "args": ["-y", "mcp-remote", "https://evren-mcp.<alan-adın>/ordu/mcp",
               "--header", "Authorization: Bearer ${EVREN_ARMY_TOKEN}"],
      "env": { "EVREN_ARMY_TOKEN": "army_..." }
    }
  }
}
```

### Sunucudaki Claude Code (stdio)

```bash
claude mcp add --scope user evren -- docker exec -i evren-mcp python -m evren_army.mcp.run ordu
```

---

## Geliştirme

```
evren_army/
  config.py        ortam değişkenleri
  policy.py        hibrit yönlendirme: kurallar + laya sınıflandırıcı + yedek sıraları
  router.py        FastAPI geçidi (yönlendirme, yedekleme, akış, şeffaf proxy, kişi yetkisi)
  mood.py          üslup ölçümü, küfür sözlüğü, hazır cevaplar (3 API biçimi)
  auth.py          kişiler, token özetleri, izinler, kullanım ve denetim kaydı (SQLite)
  panel.py/.html   Tailscale arkasındaki yönetim paneli
  mcp/common.py    router istemcisi, medya yükleme, dosya güvenliği
  mcp/squads.py    11 birlik, 78 araç
  mcp/run.py       stdio ya da HTTP (tek uygulamada /<birlik>/mcp + bearer)
tests/test_policy.py
```

```bash
docker run --rm -v $PWD:/app -w /app -e PYTHONPATH=/app -e ARMY_TOKEN=x evren-army python tests/test_policy.py
```

Filo bilgisi (`policy.FLEET`), router açılırken `/v1/models/{id}` kartlarından güncellenir. Yeni bir model eklemek için `FLEET` ve `LADDERS` tablolarına bir satır eklemen yeterli.

## Güvenlik notları

- `EVREN_API_KEY` yalnızca router konteynerinde bulunur. İstemciler yalnızca kendi kişisel token'larını bilir.
- Kişisel token'lar yalnızca SHA-256 özeti olarak saklanır. Yönetici token'ı sabit zamanlı karşılaştırılır. Token'sız ya da kapatılmış token ile yapılan istek `401` alır.
- Panel internete açık değildir: yalnızca `127.0.0.1` ve `tailscale serve` (tailnet only) üzerinden erişilir, ve yalnızca `PANEL_ADMINS` listesindeki girişler kabul edilir.
- Dosya araçları yalnızca `data/inbox/` ve kişinin kendi çıktı klasörünü (`data/out/u<id>/`) okuyabilir. Veritabanı, `.env` yedekleri, gizli dosyalar ve başka kişilerin çıktıları kapalıdır; yol kaçışına karşı korumalıdır ve 50 MB sınırı vardır.
- Hafıza koleksiyonları ve araç çıktıları kişiye özeldir; yönetici hepsini görür.
- Araçların dış istekleri SSRF korumalıdır: yalnızca http(s) ve herkese açık IP'ler. İç ağ, docker servisleri ve bulut metadata uçları kapalıdır. yt-dlp'ye giden adresler seçenek olarak yorumlanamaz.
- Router, gövdeyi `Content-Type` başlığından bağımsız okur ve yolu normalleştirir. Böylece model izinleri, üslup muhafızı ve güvenli mod başlık ya da yol oyunlarıyla atlanamaz. `terms/accept` ve silme/değiştirme uçları yalnızca yöneticiye açıktır.
- MCP konteyneri panele ağ üzerinden ulaşamaz (compose'da ayrı `edge` / `admin` ağları).
- Kişisel bir token sızarsa panelden “Yenile” ya da “Durdur” de. Yönetici token'ı sızarsa `.env` içinde yenisini üret ve `docker compose up -d` çalıştır. Kullanım EVREN kredinden düşer.
- Kota bilgisi: tüm anahtarlar için ortak günlük 25M token ve 500K TPM. Hafta içi 09:00-18:00 arası fiyatlar ×2 uygulanır.

## Lisans

MIT
