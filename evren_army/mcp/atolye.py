"""Atölye: kaşif (araştırma), ofis (belge), kod, öğretmen birlikleri ve ses/göz/beyin ekleri.

Hepsi EVREN filosunu kullanır: yazı için router, karar/etiket için laya-clef (/systemone, /systemone/batch),
benzerlik için qwen3-embedding + reranker, belge için dots-ocr, ses için qwen3-asr + voxcpm2, görsel için
gemma-4-31b / qwen3-vl-30b. Dış kaynaklar yalnız resmî/açık API'lerden (Wikipedia, arXiv, GDELT, Crossref,
GitHub) ve SSRF korumalı safe_get ile okunur.
"""
from __future__ import annotations

import asyncio
import csv
import io
import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

import numpy as np
from pydantic import Field

from mcp.server.fastmcp import FastMCP

from .common import (EvrenError, api, host_hint, load_media, message_text, out_path, parse_json, post_json,
                     read_any, safe_get, to_data_uri, write)

SRC = Annotated[str, Field(description="Kaynak: düz metin, /data altı dosya yolu (PDF, DOCX, PPTX, görsel, ses, txt), "
                                       "http(s) bağlantısı veya data: URI")]
LANG = Annotated[str, Field(description="Çıktı dili")]


def _saved(p: Path, **extra) -> dict:
    return {"path": str(p), "host_path": host_hint(p), "bytes": p.stat().st_size, **extra}


def _chunks(text: str, size: int = 24000) -> list[str]:
    paras, out, cur = text.split("\n"), [], ""
    for para in paras:
        while len(para) > size:
            out.append(cur + para[:size]) if cur else out.append(para[:size])
            cur, para = "", para[size:]
        if len(cur) + len(para) + 1 > size:
            out.append(cur)
            cur = ""
        cur += para + "\n"
    if cur.strip():
        out.append(cur)
    return out


async def _long_summary(text: str, goal: str, lang: str, max_tokens: int = 3500) -> tuple[str, str]:
    """Uzun metni parça parça not alıp tek özete indirir (map-reduce)."""
    parts = _chunks(text)
    if len(parts) == 1:
        return await write(f"{goal} Dil: {lang}. Uydurma; yalnız metne dayan.", parts[0], max_tokens)
    sem = asyncio.Semaphore(4)

    async def note(i: int, p: str) -> str:
        async with sem:
            t, _ = await write("Bu parçadan önemli bilgi, sayı, isim ve iddiaları madde madde not al. Kısa ve eksiksiz.",
                               f"[parça {i + 1}/{len(parts)}]\n{p}", 1500)
            return f"## Parça {i + 1}\n{t}"

    notes = await asyncio.gather(*(note(i, p) for i, p in enumerate(parts[:40])))
    return await write(f"{goal} Aşağıdakiler uzun bir belgenin parça notları. Dil: {lang}. Uydurma.",
                       "\n\n".join(notes), max_tokens)


async def _embed(texts: list[str], query: bool = False) -> np.ndarray:
    pre = "Instruct: Verilen soruyla ilgili pasajları bul\nQuery: " if query else ""
    data, _ = await post_json("/embeddings", {"model": "qwen3-embedding-8b", "input": [pre + t for t in texts],
                                               "dimensions": 1024})
    v = np.array([d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])], dtype=np.float32)
    return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-9)


async def _top_passages(question: str, passages: list[str], k: int = 8) -> list[tuple[int, str]]:
    if len(passages) <= k:
        return list(enumerate(passages))
    vecs = []
    for i in range(0, len(passages), 64):
        vecs.append(await _embed(passages[i:i + 64]))
    q = (await _embed([question], query=True))[0]
    sims = np.vstack(vecs) @ q
    cand = [int(i) for i in np.argsort(-sims)[: k * 3]]
    try:
        data, _ = await post_json("/rerank", {"model": "qwen3-reranker-8b", "query": question,
                                               "documents": [passages[i] for i in cand], "top_n": k})
        return [(cand[r["index"]], passages[cand[r["index"]]]) for r in data["results"]]
    except EvrenError:
        return [(i, passages[i]) for i in cand[:k]]


def _split_passages(text: str, size: int = 1200) -> list[str]:
    words, out = text.split(), []
    step = size // 6
    for i in range(0, len(words), step * 5):
        out.append(" ".join(words[i:i + step * 6]))
    return [p for p in out if p.strip()]


# =================================================================== KAŞİF (araştırma)

async def _wiki_search(q: str, lang: str = "tr", n: int = 3) -> list[dict]:
    r = await safe_get(f"https://{lang}.wikipedia.org/w/api.php", params={
        "action": "query", "list": "search", "srsearch": q, "srlimit": n, "format": "json"})
    hits = r.json().get("query", {}).get("search", [])
    out = []
    for h in hits:
        t = h["title"]
        rr = await safe_get(f"https://{lang}.wikipedia.org/w/api.php", params={
            "action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
            "titles": t, "format": "json", "redirects": 1})
        page = next(iter(rr.json()["query"]["pages"].values()))
        out.append({"source": "Wikipedia", "title": t, "url": f"https://{lang}.wikipedia.org/wiki/{quote(t.replace(' ', '_'))}",
                    "text": (page.get("extract") or "")[:60000]})
    return out


async def _arxiv(q: str, n: int = 6) -> list[dict]:
    from defusedxml import ElementTree as ET
    r = await safe_get("https://export.arxiv.org/api/query", params={
        "search_query": f"all:{q}", "start": 0, "max_results": n, "sortBy": "relevance"})
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in ET.fromstring(r.content).findall("a:entry", ns):
        out.append({"source": "arXiv", "title": " ".join(e.findtext("a:title", "", ns).split()),
                    "url": e.findtext("a:id", "", ns), "published": e.findtext("a:published", "", ns)[:10],
                    "authors": [a.findtext("a:name", "", ns) for a in e.findall("a:author", ns)][:6],
                    "text": " ".join(e.findtext("a:summary", "", ns).split())})
    return out


_GDELT_LOCK = asyncio.Lock()
_GDELT_LAST = [0.0]


async def _gdelt(q: str, n: int = 12, timespan: str = "7d", lang: str | None = None) -> list[dict]:
    """GDELT 5 sn'de bir istek kabul ediyor: süreç içinde sıraya alınır, sınıra takılırsa bir kez bekleyip yeniden denenir."""
    import time
    query = q + (f" sourcelang:{lang}" if lang else "")
    for attempt in range(3):
        async with _GDELT_LOCK:
            wait = 12 - (time.monotonic() - _GDELT_LAST[0])
            if wait > 0:
                await asyncio.sleep(wait)
            try:
                arts = await _gdelt_once(query, n, timespan)
            finally:
                _GDELT_LAST[0] = time.monotonic()
        if arts is not None:
            return arts
        await asyncio.sleep(15)
    raise EvrenError("GDELT haber servisi şu an yoğun, biraz sonra tekrar deneyin")


async def _gdelt_once(query: str, n: int, timespan: str) -> list[dict] | None:
    r = await safe_get("https://api.gdeltproject.org/api/v2/doc/doc", params={
        "query": query, "mode": "ArtList", "maxrecords": n, "format": "json", "timespan": timespan, "sort": "HybridRel"})
    if "limit requests" in r.text[:300]:
        return None
    try:
        arts = r.json().get("articles", [])
    except ValueError:
        raise EvrenError(f"GDELT cevabı okunamadı: {r.text[:200]}") from None
    return [{"source": a.get("domain"), "title": a.get("title"), "url": a.get("url"),
             "published": a.get("seendate", "")[:8], "lang": a.get("language")} for a in arts]


async def _gnews(q: str, n: int = 12, days: int = 7, lang: str | None = None) -> list[dict]:
    """Google News RSS akışı (herkese açık besleme): GDELT yoğunken yedek haber kaynağı."""
    from email.utils import parsedate_to_datetime
    from defusedxml import ElementTree as ET
    hl, gl = ("en-US", "US") if (lang or "").startswith("en") else ("tr", "TR")
    r = await safe_get("https://news.google.com/rss/search", params={
        "q": f"{q} when:{max(1, days)}d", "hl": hl, "gl": gl, "ceid": f"{gl}:{hl.split('-')[0]}"})
    out = []
    for it in ET.fromstring(r.content).iter("item"):
        src = it.find("source")
        try:
            pub = parsedate_to_datetime(it.findtext("pubDate", "")).strftime("%Y%m%d")
        except Exception:
            pub = ""
        out.append({"source": src.text if src is not None else "", "title": it.findtext("title", ""),
                    "url": it.findtext("link", ""), "published": pub, "lang": hl})
        if len(out) >= n:
            break
    return out


async def _news(q: str, n: int = 12, days: int = 7, lang: str | None = None) -> list[dict]:
    try:
        arts = await _gdelt(q, n, f"{max(1, min(days, 30))}d", lang)
        if arts:
            return arts
    except EvrenError:
        pass
    return await _gnews(q, n, days, lang)


async def _crossref(q: str, n: int = 5) -> list[dict]:
    r = await safe_get("https://api.crossref.org/works", params={"query": q, "rows": n,
                                                                 "select": "title,author,DOI,issued,container-title,abstract"})
    out = []
    for it in r.json().get("message", {}).get("items", []):
        out.append({"source": "Crossref", "title": (it.get("title") or [""])[0], "url": f"https://doi.org/{it.get('DOI')}",
                    "published": "-".join(str(x) for x in (it.get("issued", {}).get("date-parts") or [[None]])[0] if x),
                    "venue": (it.get("container-title") or [""])[0],
                    "text": re.sub(r"<[^>]+>", " ", it.get("abstract") or "")})
    return out


def register_kasif(m: FastMCP) -> None:
    @m.tool()
    async def web_read(url: Annotated[str, Field(description="Herkese açık http(s) sayfa, PDF, DOCX veya görsel bağlantısı")],
                       question: Annotated[str | None, Field(description="Opsiyonel: sayfaya sorulacak soru")] = None,
                       raw: Annotated[bool, Field(description="true: işlenmemiş temiz metni döndür")] = False) -> str:
        """Bir web sayfasını/belgeyi okur: temiz metin, özet ya da sayfaya soru-cevap."""
        doc = await read_any(url)
        if raw:
            return doc["text"][:60000]
        goal = (f"Soruyu yalnız bu sayfaya dayanarak cevapla, ilgili yeri alıntıla: {question}" if question
                else "Sayfanın ne anlattığını başlık, 5-8 maddelik özet ve önemli sayılar şeklinde ver.")
        text, used = await _long_summary(doc["text"], goal, "Türkçe")
        return f"[{doc['kind']} · {used}] {url}\n\n{text}"

    @m.tool()
    async def wiki(query: str, lang: Annotated[str, Field(description="tr, en, de…")] = "tr",
                   question: str | None = None) -> str:
        """Wikipedia (resmî API): konuyu bulur, özetler veya sorulan soruyu kaynak göstererek cevaplar."""
        pages = await _wiki_search(query, lang, 2)
        if not pages and lang != "en":
            pages = await _wiki_search(query, "en", 2)
        if not pages:
            return "Wikipedia'da sonuç yok."
        ctx = "\n\n".join(f"### {p['title']} ({p['url']})\n{p['text'][:25000]}" for p in pages)
        goal = f"Soruyu cevapla: {question}" if question else f"'{query}' konusunu anlaşılır şekilde özetle."
        text, used = await write(f"{goal} Yalnız verilen Wikipedia metinlerine dayan, sonunda kaynak linklerini yaz. Türkçe.",
                                 ctx, 2500)
        return f"[{used}]\n{text}"

    @m.tool()
    async def paper_search(query: Annotated[str, Field(description="Konu (İngilizce terimler daha iyi sonuç verir)")],
                           n: int = 6, explain: bool = True) -> str:
        """Akademik arama: arXiv + Crossref'ten makaleleri bulur, her birini Türkçe 2-3 cümleyle açıklar."""
        arx, cr = await asyncio.gather(_arxiv(query, n), _crossref(query, max(2, n // 2)), return_exceptions=True)
        items = [x for grp in (arx, cr) if isinstance(grp, list) for x in grp]
        if not items:
            return "Makale bulunamadı."
        lst = "\n\n".join(f"[{i + 1}] {it['title']} — {it.get('published', '')} — {it['url']}\n{it['text'][:1500]}"
                          for i, it in enumerate(items))
        if not explain:
            return lst
        text, used = await write("Her makaleyi numarasıyla Türkçe 2-3 cümlede açıkla (ne yapıyor, neden önemli), linkini koru. "
                                 "Sonunda hangisiyle başlamak gerektiğini söyle. Uydurma.", lst, 3500)
        return f"[{used}]\n{text}"

    @m.tool()
    async def news_brief(topic: str, days: Annotated[int, Field(description="Son kaç gün (1-30)")] = 3,
                         lang: Annotated[str | None, Field(description="Kaynak dili filtresi: turkish, english… (boş: hepsi)")] = None) -> str:
        """Gündem özeti (GDELT haber veritabanı): konuyla ilgili son haberleri bulur, okur ve kaynaklı brifing yazar."""
        arts = await _news(topic, 12, days, lang)
        if not arts:
            return "Bu konuda son günlerde haber bulunamadı."
        sem = asyncio.Semaphore(5)

        async def body(a: dict) -> str:
            if "news.google.com" in a["url"]:
                return ""  # Google News bağlantıları çerez sayfasına gider; yalnız başlık kullanılır
            async with sem:
                try:
                    d = await read_any(a["url"], limit=6000)
                    return d["text"]
                except Exception:
                    return ""

        texts = await asyncio.gather(*(body(a) for a in arts[:8]))
        ctx = "\n\n".join(f"[{i + 1}] {a['title']} — {a['source']} {a['published']} — {a['url']}\n{t[:4000]}"
                          for i, (a, t) in enumerate(zip(arts, texts)))
        text, used = await write("Bu haberlerden tarafsız bir gündem brifingi yaz: ne oldu, kim ne dedi, tartışmalı noktalar, "
                                 "kaynaklar arası farklar. Her iddiaya [n] kaynak numarası koy, sonda kaynak listesi. Türkçe.",
                                 ctx, 3500)
        return f"[{used} · {len(arts)} haber]\n{text}"

    @m.tool()
    async def research(question: str,
                       urls: Annotated[list[str] | None, Field(description="Opsiyonel: mutlaka okunacak bağlantılar/dosyalar")] = None,
                       depth: Annotated[str, Field(description="hizli | derin")] = "hizli") -> str:
        """Derin araştırma: Wikipedia + arXiv + Crossref + haberler + verdiğiniz kaynakları toplar, embedding ve reranker ile
        en ilgili pasajları seçer, kaynak numaralı rapor yazar."""
        plan_txt, _ = await write('Soruyu araştırmak için 3 kısa arama sorgusu üret. JSON: {"tr": "...", "en": ["...", "..."]}',
                                  question, 300, json_mode=True)
        try:
            plan = parse_json(plan_txt)
        except Exception:
            plan = {"tr": question, "en": [question]}
        en = plan.get("en") or [question]
        jobs = [_wiki_search(plan.get("tr") or question, "tr", 2), _wiki_search(en[0], "en", 2), _news(en[0], 6, 30, "en")]
        if depth == "derin":
            jobs += [_arxiv(en[-1], 5), _crossref(en[-1], 4)]
        res = await asyncio.gather(*jobs, return_exceptions=True)
        sources = [s for grp in res if isinstance(grp, list) for s in grp]
        for u in urls or []:
            try:
                d = await read_any(u)
                sources.append({"source": "verilen", "title": d["title"], "url": u, "text": d["text"]})
            except Exception as e:
                sources.append({"source": "verilen", "title": u, "url": u, "text": f"(okunamadı: {e})"})
        news = [s for s in sources if "text" not in s][:4]
        for s, d in zip(news, await asyncio.gather(*(read_any(s["url"], 8000) for s in news), return_exceptions=True)):
            s["text"] = d["text"] if isinstance(d, dict) else ""
        passages, owner = [], []
        for si, s in enumerate(sources):
            for p in _split_passages(s.get("text", "")):
                passages.append(p)
                owner.append(si)
        if not passages:
            return "Kaynak bulunamadı."
        top = await _top_passages(question, passages, 14 if depth == "derin" else 9)
        used_src: dict[int, int] = {}
        ctx = []
        for pi, p in top:
            si = owner[pi]
            n = used_src.setdefault(si, len(used_src) + 1)
            ctx.append(f"[{n}] {p}")
        refs = "\n".join(f"[{n}] {sources[si]['title']} — {sources[si]['url']}" for si, n in used_src.items())
        text, used = await write("Araştırma raporu yaz: kısa cevap, ayrıntılı açıklama, belirsizlikler/çelişkiler. Her iddiaya "
                                 "[n] kaynak numarası koy; pasajlarda olmayan bilgiyi uydurma, eksikse söyle. Türkçe.",
                                 f"SORU: {question}\n\nPASAJLAR:\n" + "\n\n".join(ctx), 4000, timeout="150")
        return f"[{used} · {len(sources)} kaynak, {len(passages)} pasaj]\n{text}\n\nKaynaklar:\n{refs}"

    @m.tool()
    async def fact_check(claim: str) -> str:
        """İddia doğrulama: Wikipedia ve haberlerde arar, laya ile kanıt-iddia ilişkisini puanlar, gerekçeli hüküm verir."""
        en, _ = await write("Bu iddiayı aramak için tek satır İngilizce arama sorgusu yaz, başka hiçbir şey yazma.", claim, 60)
        res = await asyncio.gather(_wiki_search(claim, "tr", 2), _wiki_search(en.strip(), "en", 2), _news(en.strip(), 5, 90, "en"),
                                   return_exceptions=True)
        sources = [s for grp in res if isinstance(grp, list) for s in grp if s.get("text")]
        passages, owner = [], []
        for si, s in enumerate(sources):
            for p in _split_passages(s["text"]):
                passages.append(p)
                owner.append(si)
        top = await _top_passages(claim, passages, 6) if passages else []
        ev = "\n\n".join(f"[{i + 1}] ({sources[owner[pi]]['url']}) {p}" for i, (pi, p) in enumerate(top))
        verdict: dict = {}
        if ev:
            try:
                d, _ = await post_json("/systemone", {"model": "clef", "state": {"iddia": claim, "kanitlar": ev[:12000]},
                                                      "questions": {"hukum": {"type": "choice", "instructions": "Kanıtlar iddiayı ne yapıyor?",
                                                                              "criteria": {"destekliyor": "kanıtlar iddiayı doğruluyor",
                                                                                           "curutuyor": "kanıtlar iddiayla çelişiyor",
                                                                                           "yetersiz": "kanıtlar karar vermeye yetmiyor"}}}})
                verdict = d.get("answers", {}).get("hukum", {})
            except EvrenError:
                pass
        text, used = await write("Bir doğrulama editörüsün. İddiayı kanıtlara göre değerlendir: hüküm (doğru / yanlış / yanıltıcı / "
                                 "doğrulanamadı), gerekçe, kaynak numaraları. Kanıt yoksa açıkça söyle. Türkçe.",
                                 f"İDDİA: {claim}\n\nCLEF ÖN HÜKMÜ: {json.dumps(verdict, ensure_ascii=False)}\n\nKANITLAR:\n{ev or '(yok)'}",
                                 1800)
        return f"[{used}]\n{text}"


# =================================================================== OFİS (belge)

def register_ofis(m: FastMCP) -> None:
    @m.tool()
    async def summarize(source: SRC,
                        style: Annotated[str, Field(description="yonetici (1 sayfa) | madde | detayli | tweet | cocuk")] = "yonetici",
                        lang: LANG = "Türkçe") -> str:
        """Her türlü belgeyi özetler: PDF/DOCX/PPTX/görsel (OCR)/ses kaydı (ASR)/web sayfası. Uzun belgeler parça parça işlenir."""
        doc = await read_any(source)
        goals = {"yonetici": "Yönetici özeti: 1 paragraf ana fikir, 5 kritik madde, kararlar/riskler/sonraki adımlar.",
                 "madde": "10-15 maddelik eksiksiz özet.", "detayli": "Bölüm bölüm ayrıntılı özet, başlıklarla.",
                 "tweet": "280 karakteri geçmeyen 3 alternatif paylaşım metni.", "cocuk": "10 yaşındaki bir çocuğa anlatır gibi."}
        text, used = await _long_summary(doc["text"], goals.get(style, goals["yonetici"]), lang)
        return f"[{doc['kind']} · {len(doc['text']):,} karakter · {used}]\n{text}"

    @m.tool()
    async def doc_ask(source: SRC, question: str) -> str:
        """Belgeye soru sor: belgeyi pasajlara böler, embedding+reranker ile ilgili yerleri bulur, sayfa/pasaj alıntılı cevaplar."""
        doc = await read_any(source)
        passages = _split_passages(doc["text"], 900)
        top = await _top_passages(question, passages, 8)
        ctx = "\n\n".join(f"[p{i}] {p}" for i, p in top)
        text, used = await write("Soruyu yalnız bu pasajlara dayanarak cevapla; [pN] ile kaynak göster, belgede yoksa 'belgede yok' de. "
                                 "Türkçe.", f"SORU: {question}\n\n{ctx}", 2000)
        return f"[{used}]\n{text}"

    @m.tool()
    async def translate(source: SRC, to: str = "English",
                        tone: Annotated[str, Field(description="dogal | resmi | teknik | edebi | altyazi")] = "dogal",
                        glossary: Annotated[dict[str, str] | None, Field(description="Sabit çeviriler: {'router': 'yönlendirici'}")] = None,
                        save: Annotated[bool, Field(description="true: çeviriyi .md dosyası olarak kaydet")] = False) -> str | dict:
        """Çeviri: metin, belge veya sayfa; ton, terim sözlüğü ve biçim korunur. Uzun belgeler parça parça çevrilir."""
        doc = await read_any(source)
        g = ("\nTerim sözlüğü (aynen uygula): " + json.dumps(glossary, ensure_ascii=False)) if glossary else ""
        sysm = f"Profesyonel çevirmensin. Hedef dil: {to}. Ton: {tone}. Biçimi (başlık, liste, kod, zaman damgası) koru; " \
               f"yalnız çeviriyi yaz.{g}"
        parts = _chunks(doc["text"], 9000)
        sem = asyncio.Semaphore(4)

        async def one(p: str) -> str:
            async with sem:
                return (await write(sysm, p, 6000))[0]

        out = "\n".join(await asyncio.gather(*(one(p) for p in parts[:60])))
        if save or len(out) > 30000:
            p = out_path("ceviri", "md")
            p.write_text(out, encoding="utf-8")
            return _saved(p, preview=out[:1500])
        return out

    @m.tool()
    async def extract(source: SRC,
                      fields: Annotated[dict[str, str], Field(description="Alan -> açıklama. Örn: {'fatura_no': 'fatura numarası', "
                                                                         "'toplam': 'KDV dahil toplam, sayı', 'kalemler': 'ürün listesi'}")],
                      ) -> dict:
        """Yapılandırılmış bilgi çıkarma: fatura, sözleşme, CV, form, e-posta → JSON. Görsel/PDF'ler OCR'dan geçer."""
        doc = await read_any(source, limit=120000)
        text, used = await write("Belgeden istenen alanları çıkar. Yalnız geçerli JSON döndür; belgede olmayan alan null. "
                                 "Sayıları sayı, tarihleri YYYY-AA-GG yaz.",
                                 f"ALANLAR: {json.dumps(fields, ensure_ascii=False)}\n\nBELGE:\n{doc['text']}", 3000, json_mode=True)
        try:
            return {"model": used, "data": parse_json(text)}
        except Exception:
            return {"model": used, "raw": text}

    @m.tool()
    async def table_extract(source: SRC, save_as: Annotated[str, Field(description="csv | xlsx")] = "csv") -> dict:
        """Belgedeki/görseldeki tabloları çıkarır ve CSV ya da Excel dosyası olarak kaydeder (dots-ocr + LLM)."""
        doc = await read_any(source, limit=150000)
        text, used = await write('Belgedeki tüm tabloları çıkar. JSON: {"tables": [{"name": "...", "columns": [...], "rows": [[...]]}]}',
                                 doc["text"], 8000, json_mode=True)
        tables = parse_json(text).get("tables", [])
        if not tables:
            return {"model": used, "tables": 0, "note": "tablo bulunamadı"}
        if save_as == "xlsx":
            import openpyxl
            wb = openpyxl.Workbook()
            wb.remove(wb.active)
            for i, t in enumerate(tables):
                ws = wb.create_sheet((t.get("name") or f"Tablo{i + 1}")[:28])
                ws.append(t.get("columns", []))
                for r in t.get("rows", []):
                    ws.append(r)
            p = out_path("tablo", "xlsx")
            wb.save(p)
        else:
            p = out_path("tablo", "csv")
            with p.open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                for t in tables:
                    w.writerow([f"# {t.get('name', '')}"])
                    w.writerow(t.get("columns", []))
                    w.writerows(t.get("rows", []))
                    w.writerow([])
        return _saved(p, model=used, tables=len(tables))

    @m.tool()
    async def bulk_label(
        file: Annotated[str, Field(description="CSV/XLSX dosyası (/data altı yol veya URL)")],
        column: Annotated[str, Field(description="Etiketlenecek metin sütunu")],
        labels: Annotated[dict[str, str], Field(description="Etiket -> açıklama. Örn: {'olumlu': 'memnun', 'olumsuz': 'şikayet'}")],
        instruction: str = "Bu metin hangi kategoriye giriyor?",
        extra_scores: Annotated[dict[str, list[str]] | None, Field(description="Ek ölçekli sorular: {'aciliyet': ['düşük','orta','yüksek']}")] = None,
        limit: int = 5000,
    ) -> dict:
        """Toplu etiketleme: binlerce satırı laya ile /systemone/batch üzerinden tek geçişte sınıflandırır (metin üretmez, çok
        ucuz ve hızlı). Sonucu etiket + olasılık sütunlarıyla yeni CSV'ye yazar ve dağılımı döner."""
        data, mime = await load_media(file)
        if file.lower().endswith(".xlsx") or "spreadsheet" in mime:
            import openpyxl
            ws = openpyxl.load_workbook(io.BytesIO(data), read_only=True).active
            rows_iter = ws.iter_rows(values_only=True)
            header = [str(h) for h in next(rows_iter)]
            rows = [dict(zip(header, ["" if v is None else str(v) for v in r])) for r in rows_iter]
        else:
            rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig", errors="replace"))))
        if not rows or column not in rows[0]:
            raise EvrenError(f"'{column}' sütunu yok. Sütunlar: {list(rows[0].keys()) if rows else []}")
        rows = rows[:limit]
        q: dict[str, Any] = {"etiket": {"type": "choice", "instructions": instruction, "criteria": labels}}
        for k, scale in (extra_scores or {}).items():
            q[k] = {"type": "score", "instructions": k, "criteria": scale}
        results: list[dict] = []
        for i in range(0, len(rows), 200):
            batch = [{"body": (r.get(column) or "")[:4000]} for r in rows[i:i + 200]]
            d, _ = await post_json("/systemone/batch", {"model": "laya", "questions": q, "states": batch, "sort_by_length": True})
            results += d.get("results") or d.get("answers") or []
        counts: dict[str, int] = {}
        for r, res in zip(rows, results):
            ans = res.get("answers", res)
            e = ans.get("etiket", {})
            r["etiket"] = e.get("choice")
            r["etiket_guven"] = round(float(e.get("answer_confidence") or 0), 3)
            counts[r["etiket"]] = counts.get(r["etiket"], 0) + 1
            for k, scale in (extra_scores or {}).items():
                a = ans.get(k, {})
                v = a.get("score", a.get("choice"))
                if isinstance(v, (int, float)) and scale:
                    r[k] = scale[max(0, min(len(scale) - 1, round(v)))]
                    r[k + "_puan"] = round(float(v), 3)
                else:
                    r[k] = v
        p = out_path("etiketli", "csv")
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return _saved(p, rows=len(rows), distribution=counts)

    @m.tool()
    async def data_insight(file: Annotated[str, Field(description="CSV/XLSX dosyası")],
                           question: str = "Bu veride öne çıkanlar neler?") -> dict:
        """Veri analisti: CSV/Excel'i pandas ile profiller, sorunuza göre grafik (PNG) çizer ve yorumlar."""
        import pandas as pd
        data, mime = await load_media(file)
        df = pd.read_excel(io.BytesIO(data)) if file.lower().endswith((".xlsx", ".xls")) else pd.read_csv(io.BytesIO(data))
        buf = io.StringIO()
        df.info(buf=buf)
        profile = f"{buf.getvalue()}\n\nİLK SATIRLAR:\n{df.head(8).to_string()}\n\nÖZET:\n{df.describe(include='all').T.head(40).to_string()}"
        spec_txt, used = await write(
            'Veri profiline ve soruya göre tek bir grafik öner. Yalnız JSON: {"kind": "bar|line|hist|scatter|pie", "x": "sütun", '
            '"y": "sütun veya null", "agg": "sum|mean|count|null", "top": 15, "title": "..."}. Sütun adlarını aynen kullan.',
            f"SORU: {question}\n\n{profile[:12000]}", 400, json_mode=True)
        chart = None
        try:
            spec = parse_json(spec_txt)
            chart = _plot(df, spec)
        except Exception as e:
            spec = {"error": str(e)}
        stats = df.describe(include="all").T.head(40).to_string()
        text, used = await write("Veri analistisin. Profil ve istatistiklere bakarak soruyu cevapla: bulgular, dikkat çeken "
                                 "aykırılıklar, veri kalitesi sorunları, önerilen sonraki analizler. Sayı uydurma. Türkçe.",
                                 f"SORU: {question}\n\n{profile[:16000]}\n\n{stats[:6000]}", 2500)
        out: dict[str, Any] = {"model": used, "rows": len(df), "columns": list(map(str, df.columns))[:60], "analysis": text,
                               "chart_spec": spec}
        if chart:
            out["chart"] = _saved(chart)
        return out

    @m.tool()
    async def make_slides(source: SRC, slides: int = 8,
                          audience: str = "genel izleyici") -> dict:
        """Sunum hazırlar: konu, metin ya da belgeden konuşmacı notlu PowerPoint (.pptx) üretir."""
        doc = await read_any(source)
        text, used = await write(
            f'{slides} slaytlık sunum planı çıkar ({audience} için). Yalnız JSON: {{"title": "...", "subtitle": "...", '
            '"slides": [{"title": "...", "bullets": ["...", "..."], "notes": "konuşmacı notu"}]}. Madde başına en fazla 14 kelime. Türkçe.',
            doc["text"][:60000], 5000, json_mode=True)
        plan = parse_json(text)
        p = _pptx(plan)
        return _saved(p, model=used, slides=len(plan.get("slides", [])), title=plan.get("title"))

    @m.tool()
    async def make_document(source: SRC,
                            kind: Annotated[str, Field(description="rapor | dilekce | e-posta | toplanti-tutanagi | is-ilani | blog | ozgecmis")] = "rapor",
                            instructions: str = "") -> dict:
        """Belge yazar ve Word (.docx) olarak kaydeder: rapor, dilekçe, tutanak, iş ilanı, blog yazısı, özgeçmiş…"""
        doc = await read_any(source)
        text, used = await write(f"'{kind}' türünde, Türkçe, düzgün biçimlenmiş bir belge yaz. Markdown başlıkları (#, ##), "
                                 f"listeler ve kalın kullanabilirsin. {instructions}", doc["text"][:60000], 6000)
        p = _docx(text)
        return _saved(p, model=used, preview=text[:800])

    @m.tool()
    async def compare_docs(a: SRC, b: SRC, focus: str = "önemli farklar") -> str:
        """İki belgeyi/sürümü karşılaştırır: eklenen, çıkarılan, değişen maddeler ve etkileri (sözleşme, şartname, CV…)."""
        da, db = await asyncio.gather(read_any(a, 80000), read_any(b, 80000))
        text, used = await write(f"İki belgeyi karşılaştır ({focus}). Tablo: madde | A | B | etkisi. Sonra riskli değişiklikleri "
                                 "vurgula. Türkçe.", f"=== A ===\n{da['text']}\n\n=== B ===\n{db['text']}", 4000, timeout="150")
        return f"[{used}]\n{text}"


def _plot(df, spec: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    kind, x, y, agg, top = spec.get("kind", "bar"), spec.get("x"), spec.get("y"), spec.get("agg"), int(spec.get("top") or 15)
    fig, ax = plt.subplots(figsize=(10, 5.6), dpi=130)
    if kind == "hist":
        df[x].dropna().plot.hist(ax=ax, bins=30, color="#6366f1")
    elif kind == "scatter":
        df.plot.scatter(x=x, y=y, ax=ax, alpha=.6, color="#10b981")
    else:
        s = df.groupby(x)[y].agg(agg or "sum") if y and agg != "count" else df[x].value_counts()
        if kind != "line":
            s = s.sort_values(ascending=False).head(top)
        if kind == "pie":
            s.plot.pie(ax=ax, autopct="%1.0f%%")
            ax.set_ylabel("")
        else:
            getattr(s.plot, "line" if kind == "line" else "bar")(ax=ax, color="#6366f1")
    ax.set_title(spec.get("title") or "")
    ax.grid(alpha=.25)
    fig.tight_layout()
    p = out_path("grafik", "png")
    fig.savefig(p)
    plt.close(fig)
    return p


def _pptx(plan: dict) -> Path:
    from pptx import Presentation
    from pptx.dml.color import RGBColor
    from pptx.util import Pt
    prs = Presentation()
    s = prs.slides.add_slide(prs.slide_layouts[0])
    s.shapes.title.text = plan.get("title", "Sunum")
    if len(s.placeholders) > 1:
        s.placeholders[1].text = plan.get("subtitle", "")
    for sl in plan.get("slides", []):
        s = prs.slides.add_slide(prs.slide_layouts[1])
        s.shapes.title.text = sl.get("title", "")
        tf = s.placeholders[1].text_frame
        tf.clear()
        for i, b in enumerate(sl.get("bullets", [])):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.text = str(b)
            para.font.size = Pt(22)
            para.font.color.rgb = RGBColor(0x22, 0x22, 0x33)
        if sl.get("notes"):
            s.notes_slide.notes_text_frame.text = sl["notes"]
    p = out_path("sunum", "pptx")
    prs.save(p)
    return p


def _docx(md: str) -> Path:
    import docx
    d = docx.Document()

    def runs(par, text: str) -> None:
        for i, seg in enumerate(re.split(r"\*\*", text)):
            par.add_run(seg).bold = i % 2 == 1

    for line in md.splitlines():
        h = re.match(r"^(#{1,4})\s+(.*)", line)
        if h:
            d.add_heading(h.group(2).strip(), level=len(h.group(1)))
        elif re.match(r"^\s*[-*•]\s+", line):
            runs(d.add_paragraph(style="List Bullet"), re.sub(r"^\s*[-*•]\s+", "", line))
        elif re.match(r"^\s*\d+[.)]\s+", line):
            runs(d.add_paragraph(style="List Number"), re.sub(r"^\s*\d+[.)]\s+", "", line))
        elif line.strip():
            runs(d.add_paragraph(), line)
    p = out_path("belge", "docx")
    d.save(p)
    return p


# =================================================================== KOD

CODE = Annotated[str, Field(description="Kod, diff ya da /data altı dosya yolu")]


def _looks_like_path(s: str) -> bool:
    return bool(re.fullmatch(r"[\w./~-]+\.[A-Za-z0-9]{1,6}", s.strip()))


async def _code_text(src: str) -> str:
    if _looks_like_path(src):
        return (await read_any(src))["text"]
    return src


def _run_isolated(code: str, timeout: float = 4.0) -> tuple[int, str, str]:
    """Yalnız kendi ürettiğimiz doğrulama betiklerini çalıştırır: izole yorumlayıcı, ağ yok sayılır, süre ve bellek sınırlı."""
    def limits() -> None:
        import resource
        resource.setrlimit(resource.RLIMIT_AS, (512 * 1024 * 1024, 512 * 1024 * 1024))
        resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 1))
        resource.setrlimit(resource.RLIMIT_NPROC, (64, 64))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1024 * 1024, 1024 * 1024))
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-c", code], capture_output=True, text=True, timeout=timeout,
                           preexec_fn=limits, cwd="/tmp", env={"PATH": "/usr/bin:/bin"})
        return r.returncode, r.stdout[-6000:], r.stderr[-3000:]
    except subprocess.TimeoutExpired:
        return 124, "", "zaman aşımı"


def register_kod(m: FastMCP) -> None:
    @m.tool()
    async def code_review(code: CODE, focus: Annotated[str, Field(description="genel | guvenlik | performans | okunabilirlik")] = "genel",
                          second_opinion: Annotated[bool, Field(description="true: iki farklı model inceler, üçüncüsü birleştirir")] = True) -> str:
        """Kod inceleme: hata, güvenlik açığı, performans ve okunabilirlik bulgularını önem sırasıyla, düzeltme önerisiyle verir."""
        src = await _code_text(code)
        sysm = (f"Kıdemli yazılım mühendisi olarak kodu incele (odak: {focus}). Her bulgu: önem (kritik/yüksek/orta/düşük), "
                "satır/yer, sorun, somut düzeltme (kod). Uydurma sorun yazma; emin değilsen belirt. Türkçe.")
        if not second_opinion:
            text, used = await write(sysm, src, 4000, model="glm-5.3", timeout="150")
            return f"[{used}]\n{text}"
        (a, ma), (b, mb) = await asyncio.gather(write(sysm, src, 3500, model="glm-5.3", timeout="150"),
                                                write(sysm, src, 3500, model="deepseek-v4.1-flash"))
        text, used = await write("İki inceleme raporunu birleştir: tekrarları ayıkla, çelişkileri koda bakarak çöz, önem sırasına koy.",
                                 f"KOD:\n{src[:40000]}\n\n=== {ma} ===\n{a}\n\n=== {mb} ===\n{b}", 4000)
        return f"[{ma} + {mb} → {used}]\n{text}"

    @m.tool()
    async def write_tests(code: CODE, framework: Annotated[str, Field(description="pytest | jest | go | junit | vitest")] = "pytest") -> str:
        """Verilen kod için uç durumları kapsayan birim testleri yazar."""
        text, used = await write(f"Bu kod için {framework} birim testleri yaz: normal durum, uç durumlar, hata durumları. "
                                 "Yalnız çalıştırılabilir test dosyasını kod bloğunda ver, kısa açıklama ekle.",
                                 await _code_text(code), 5000, model="glm-5.3", timeout="150")
        return f"[{used}]\n{text}"

    @m.tool()
    async def explain_code(code: CODE, level: Annotated[str, Field(description="yeni-baslayan | orta | uzman")] = "orta") -> str:
        """Kodu açıklar: ne yapıyor, akış, önemli fonksiyonlar, dikkat edilmesi gerekenler."""
        text, used = await write(f"Kodu {level} seviyede Türkçe açıkla: amaç, akış, önemli parçalar, olası tuzaklar.",
                                 await _code_text(code), 3000)
        return f"[{used}]\n{text}"

    @m.tool()
    async def regex_build(description: str,
                          should_match: list[str], should_not_match: list[str] | None = None) -> dict:
        """Regex yazar ve örneklerinizle gerçekten test eder; tutmazsa düzeltip yeniden dener (Python re)."""
        should_not_match = should_not_match or []
        feedback, last = "", {}
        for attempt in range(3):
            text, used = await write('Python re için regex yaz. Yalnız JSON: {"pattern": "...", "flags": "i|m|s|"(boş olabilir), '
                                     '"explanation": "Türkçe açıklama"}',
                                     f"İSTEK: {description}\nEŞLEŞMELİ: {should_match}\nEŞLEŞMEMELİ: {should_not_match}{feedback}",
                                     800, json_mode=True)
            spec = parse_json(text)
            test = textwrap.dedent(f"""
                import re, json
                fl = 0
                for c in {spec.get('flags', '')!r}:
                    fl |= {{'i': re.I, 'm': re.M, 's': re.S, 'x': re.X}}.get(c, 0)
                rx = re.compile({spec['pattern']!r}, fl)
                pos = {should_match!r}; neg = {should_not_match!r}
                print(json.dumps({{"miss": [s for s in pos if not rx.search(s)], "false_hit": [s for s in neg if rx.search(s)]}}))
            """)
            code, out, err = _run_isolated(test)
            res = json.loads(out) if code == 0 and out.strip() else {"error": err or "zaman aşımı (felaket geri izleme?)"}
            last = {"pattern": spec["pattern"], "flags": spec.get("flags", ""), "explanation": spec.get("explanation"),
                    "test": res, "attempts": attempt + 1, "model": used}
            if code == 0 and not res.get("miss") and not res.get("false_hit"):
                last["ok"] = True
                return last
            feedback = f"\nÖNCEKİ DENEME {spec['pattern']!r} TUTMADI: {res}"
        last["ok"] = False
        return last

    @m.tool()
    async def sql_build(question: str,
                        schema: Annotated[str, Field(description="CREATE TABLE ifadeleri (veya tablo/sütun listesi)")],
                        dialect: Annotated[str, Field(description="sqlite | postgres | mysql")] = "postgres") -> dict:
        """Doğal dilden SQL yazar; şemayı geçici SQLite'ta kurup sorguyu sözdizimi açısından doğrular, gerekirse düzeltir."""
        feedback = ""
        for attempt in range(3):
            text, used = await write(f'{dialect} SQL sorgusu yaz. Yalnız JSON: {{"sql": "...", "explanation": "Türkçe"}}',
                                     f"ŞEMA:\n{schema}\n\nSORU: {question}{feedback}", 1200, json_mode=True)
            spec = parse_json(text)
            check = textwrap.dedent(f"""
                import sqlite3
                c = sqlite3.connect(':memory:')
                try:
                    c.executescript({schema!r})
                except Exception as e:
                    print('SCHEMA_SKIP', e); raise SystemExit(0)
                c.execute('EXPLAIN ' + {spec['sql'].rstrip(';')!r})
                print('OK')
            """)
            code, out, err = _run_isolated(check)
            if "OK" in out or "SCHEMA_SKIP" in out or dialect != "sqlite" and code == 0:
                return {"sql": spec["sql"], "explanation": spec.get("explanation"), "validated": "OK" in out,
                        "attempts": attempt + 1, "model": used}
            feedback = f"\nÖNCEKİ SORGU HATA VERDİ: {err.strip().splitlines()[-1] if err.strip() else out}"
        return {"sql": spec["sql"], "explanation": spec.get("explanation"), "validated": False, "error": feedback.strip()}

    @m.tool()
    async def diagram(description: Annotated[str, Field(description="Ne çizilsin: mimari, akış, ER, süreç… (veya kod)")],
                      kind: Annotated[str, Field(description="akis | mimari | er | sira | zihin-haritasi")] = "akis") -> dict:
        """Diyagram çizer: tarifinizden Graphviz DOT üretir, PNG ve SVG olarak kaydeder (mimari, akış, ER, zihin haritası)."""
        if not shutil.which("dot"):
            raise EvrenError("graphviz kurulu değil")
        feedback = ""
        for _ in range(3):
            text, used = await write(f"'{kind}' türünde Graphviz DOT diyagramı yaz. Türkçe etiketler, okunaklı renkler "
                                     "(fillcolor, style=filled,rounded), rankdir uygun. Emoji ve özel simge KULLANMA. Yalnız DOT kodunu ```dot bloğunda ver.",
                                     description + feedback, 2500)
            mt = re.search(r"```(?:dot|graphviz)?\s*(.+?)```", text, re.S)
            dot = (mt.group(1) if mt else text).strip()
            if re.search(r"\b(image|shapefile|fontpath|imagepath|stylesheet|href|url)\s*=|<\s*img\b", dot, re.I):
                feedback = "\nDış dosya özniteliği (image/shapefile/fontpath) KULLANMA."
                continue
            dot = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F]", "", dot)
            png, svg = out_path("diyagram", "png"), None
            font = ["-Gfontname=DejaVu Sans", "-Nfontname=DejaVu Sans", "-Efontname=DejaVu Sans"]
            r = subprocess.run(["dot", "-Tpng", "-Gdpi=150", *font, "-o", str(png)], input=dot, text=True, capture_output=True, timeout=30)
            if r.returncode == 0:
                svg = png.with_suffix(".svg")
                subprocess.run(["dot", "-Tsvg", *font, "-o", str(svg)], input=dot, text=True, capture_output=True, timeout=30)
                return _saved(png, svg=host_hint(svg), model=used, dot=dot)
            feedback = f"\nÖNCEKİ DOT HATALI: {r.stderr[:400]}"
        raise EvrenError("diyagram üretilemedi")

    @m.tool()
    async def commit_message(diff: CODE, style: Annotated[str, Field(description="conventional | sade")] = "conventional",
                             lang: str = "English") -> str:
        """Diff'ten anlamlı commit mesajı (ve PR açıklaması) yazar."""
        text, _ = await write(f"Bu diff için {style} biçimde commit mesajı yaz ({lang}): özet satırı ≤72 karakter, boş satır, "
                              "neden/ne değişti maddeleri. Ardından '---' ve kısa PR açıklaması.", await _code_text(diff), 1200)
        return text

    @m.tool()
    async def screenshot_to_code(image: Annotated[str, Field(description="Arayüz ekran görüntüsü / tasarım (yol, URL, data URI)")],
                                 stack: Annotated[str, Field(description="html-tailwind | react-tailwind | flutter | swiftui")] = "html-tailwind") -> dict:
        """Ekran görüntüsünden arayüz kodu: görü modeli tasarımı çözümler, kod modeli birebir yakın kodu yazar ve dosyaya kaydeder."""
        uri = await to_data_uri(image)
        parts = [{"type": "image_url", "image_url": {"url": uri}},
                 {"type": "text", "text": "Bu arayüzü bir geliştiriciye tarif et: düzen (grid/flex), bileşenler, tüm metinler aynen, "
                                          "renkler (hex tahmini), yazı boyutları, boşluklar, ikonlar."}]
        d, _ = await post_json("/chat/completions", {"model": "gemma-4-31b", "max_tokens": 3000,
                                                     "messages": [{"role": "user", "content": parts}]})
        spec = message_text(d)
        code, used = await write(f"Tarife birebir uyan {stack} kodu yaz. Tek dosya, çalışır halde; yalnız kod bloğu.", spec, 7000,
                                 model="glm-5.3", timeout="180")
        mt = re.search(r"```[a-zA-Z]*\s*(.+?)```", code, re.S)
        body = mt.group(1) if mt else code
        ext = {"html-tailwind": "html", "react-tailwind": "jsx", "flutter": "dart", "swiftui": "swift"}.get(stack, "txt")
        p = out_path("arayuz", ext)
        p.write_text(body, encoding="utf-8")
        return _saved(p, model=used, design_notes=spec[:1500])


# =================================================================== ÖĞRETMEN (eğitim)

def register_ogretmen(m: FastMCP) -> None:
    @m.tool()
    async def quiz(source: SRC, n: int = 10,
                   kind: Annotated[str, Field(description="coktan-secmeli | dogru-yanlis | bosluk | acik-uclu | karisik")] = "coktan-secmeli",
                   level: Annotated[str, Field(description="ilkokul | ortaokul | lise | universite | profesyonel")] = "lise") -> dict:
        """Metin, belge, link veya videodan sınav üretir (cevap anahtarı ve açıklamalarla); Markdown ve JSON kaydeder."""
        doc = await read_any(source)
        text, used = await write(f'{n} soruluk {kind} sınav hazırla, seviye: {level}. Yalnız JSON: {{"title": "...", "questions": '
                                 '[{"q": "...", "options": ["A) ..."], "answer": "...", "why": "kısa açıklama"}]}. Sorular metne dayansın. Türkçe.',
                                 doc["text"][:50000], 6000, json_mode=True)
        data = parse_json(text)
        md = [f"# {data.get('title', 'Sınav')}\n"]
        for i, q in enumerate(data.get("questions", []), 1):
            md.append(f"**{i}. {q['q']}**")
            md += [f"- {o}" for o in q.get("options", [])]
            md.append("")
        md.append("\n---\n## Cevap anahtarı\n")
        md += [f"{i}. **{q['answer']}** — {q.get('why', '')}" for i, q in enumerate(data.get("questions", []), 1)]
        p = out_path("sinav", "md")
        p.write_text("\n".join(md), encoding="utf-8")
        p.with_suffix(".json").write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
        return _saved(p, model=used, questions=len(data.get("questions", [])), preview="\n".join(md[:12]))

    @m.tool()
    async def flashcards(source: SRC, n: int = 25) -> dict:
        """Ezber kartları: kaynaktan soru-cevap kartları çıkarır, Anki'ye aktarılabilir CSV kaydeder."""
        doc = await read_any(source)
        text, used = await write(f'{n} ezber kartı çıkar. Yalnız JSON: {{"cards": [{{"front": "...", "back": "..."}}]}}. Kısa, net, Türkçe.',
                                 doc["text"][:50000], 4000, json_mode=True)
        cards = parse_json(text).get("cards", [])
        p = out_path("kartlar", "csv")
        with p.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f, delimiter=";").writerows([[c["front"], c["back"]] for c in cards])
        return _saved(p, model=used, cards=len(cards), sample=cards[:3])

    @m.tool()
    async def explain(topic: str, level: Annotated[str, Field(description="5-yas | ilkokul | lise | universite | uzman")] = "lise",
                      with_examples: bool = True) -> str:
        """Konu anlatımı: seçilen seviyeye göre benzetmeler, örnekler, sık yapılan hatalar ve mini alıştırma."""
        text, used = await write(f"'{level}' seviyesine göre öğretmen gibi anlat: sezgi, benzetme, "
                                 f"{'gerçek hayattan örnekler, ' if with_examples else ''}sık hatalar, 3 mini alıştırma (cevaplı). Türkçe.",
                                 topic, 3000)
        return f"[{used}]\n{text}"

    @m.tool()
    async def grade(answer: str, question: str,
                    rubric: Annotated[list[str] | None, Field(description="Değerlendirme ölçütleri")] = None,
                    reference: str | None = None) -> dict:
        """Ödev/açık uçlu cevap değerlendirme: clef ile ölçüt başına puan (olasılıklı), ardından yapıcı geri bildirim."""
        rubric = rubric or ["doğruluk", "kapsam", "açıklık", "gerekçelendirme"]
        q = {f"k{i}": {"type": "score", "instructions": f"Cevap '{r}' ölçütünde ne kadar başarılı?",
                       "criteria": ["zayıf", "geliştirilmeli", "yeterli", "iyi", "mükemmel"]} for i, r in enumerate(rubric)}
        scores: dict = {}
        try:
            d, _ = await post_json("/systemone", {"model": "clef", "questions": q,
                                                  "state": {"soru": question, "referans": reference or "", "cevap": answer}})
            for i, r in enumerate(rubric):
                a = d.get("answers", {}).get(f"k{i}", {})
                scores[r] = a.get("score", a.get("choice"))
        except EvrenError as e:
            scores = {"hata": str(e)[:200]}
        text, used = await write("Öğretmensin. Cevabı ölçütlere göre değerlendir; güçlü yönler, eksikler, nasıl geliştirilir, "
                                 "100 üzerinden not. Nazik ve somut ol. Türkçe.",
                                 f"SORU: {question}\nREFERANS: {reference or '-'}\nÖLÇÜTLER: {rubric}\nCLEF PUANLARI: {scores}\n\nCEVAP:\n{answer}",
                                 1500)
        return {"scores": scores, "feedback": text, "model": used}

    @m.tool()
    async def study_plan(goal: str, weeks: int = 4, hours_per_week: int = 6, current_level: str = "başlangıç") -> str:
        """Kişisel çalışma planı: haftalık konu, kaynak türü, alıştırma ve ölçme adımlarıyla."""
        text, used = await write("Gerçekçi bir çalışma planı yaz: hafta hafta konular, saat dağılımı, alıştırmalar, haftalık "
                                 "kendini sınama, tekrar günleri. Tablo kullan. Türkçe.",
                                 f"Hedef: {goal}\nSüre: {weeks} hafta, haftada {hours_per_week} saat\nSeviye: {current_level}", 3500)
        return f"[{used}]\n{text}"


# =================================================================== SES / GÖZ / BEYİN ekleri

async def _tts(text: str, voice: str = "ece", instructions: str | None = None, seed: int | None = None,
               fmt: str = "mp3") -> bytes:
    payload: dict[str, Any] = {"model": "voxcpm2", "input": text, "voice": voice, "response_format": fmt}
    if instructions:
        payload["instructions"] = instructions
    if seed is not None:
        payload["seed"] = seed
    r = await api().post("/audio/speech", json=payload)
    if r.status_code >= 400:
        raise EvrenError(f"tts HTTP {r.status_code}: {r.text[:300]}")
    return r.content


def _concat_audio(clips: list[bytes], gap: float = 0.35) -> Path:
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        lst = []
        sil = Path(td) / "sil.mp3"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=mono", "-t", str(gap),
                        "-c:a", "libmp3lame", "-b:a", "128k", str(sil)], check=True)
        for i, c in enumerate(clips):
            f = Path(td) / f"{i:04d}.mp3"
            f.write_bytes(c)
            lst += [f"file '{f}'", f"file '{sil}'"]
        (Path(td) / "l.txt").write_text("\n".join(lst))
        p = out_path("ses", "mp3")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(Path(td) / "l.txt"),
                        "-c:a", "libmp3lame", "-b:a", "128k", "-ar", "48000", str(p)], check=True)
        return p


def register_ses_ek(m: FastMCP) -> None:
    @m.tool()
    async def meeting_minutes(audio: Annotated[str, Field(description="Toplantı kaydı (ses/video): /data altı yol veya URL")],
                              participants: Annotated[list[str] | None, Field(description="Katılımcı isimleri (opsiyonel)")] = None) -> dict:
        """Toplantı tutanağı: kaydı döker (qwen3-asr), kararlar, aksiyon maddeleri (kim/ne/ne zaman), açık konular; .docx kaydeder."""
        doc = await read_any(audio)
        text, used = await _long_summary(doc["text"], "Toplantı tutanağı yaz: # Özet, ## Gündem, ## Kararlar, ## Aksiyonlar (tablo: "
                                         "kim | ne | son tarih), ## Açık konular, ## Önemli alıntılar. Katılımcılar: "
                                         f"{participants or 'bilinmiyor'}.", "Türkçe", 4000)
        p = _docx(text)
        return _saved(p, model=used, transcript_chars=len(doc["text"]), minutes=text)

    @m.tool()
    async def voice_design(text: str,
                           description: Annotated[str, Field(description="İngilizce ses tarifi: 'A warm elderly female storyteller, slow pace'")],
                           seed: Annotated[int | None, Field(description="Aynı sesi tekrar üretmek için sabit tohum")] = 7) -> dict:
        """Ses tasarımı (voxcpm2): tarif ettiğiniz karakterde ses üretir; aynı seed ile karakter sabit kalır."""
        p = out_path("tasarim-ses", "mp3")
        p.write_bytes(await _tts(text, "default", description, seed))
        return _saved(p, seed=seed)

    @m.tool()
    async def podcast_duo(source: SRC, minutes: int = 4,
                          hosts: Annotated[list[str], Field(description="İki sunucu adı")] = ["Ece", "Kaan"]) -> dict:
        """İki sunuculu sohbet podcast'i: kaynaktan diyalog yazar, iki farklı sesle seslendirir, tek mp3 yapar."""
        doc = await read_any(source)
        words = minutes * 140
        text, used = await write(f'{hosts[0]} ve {hosts[1]} adlı iki sunucunun doğal, esprili ama bilgili sohbeti olarak ~{words} '
                                 'kelimelik podcast metni yaz. Yalnız JSON: {"title": "...", "lines": [{"who": 0, "text": "..."}]} '
                                 '(who: 0 veya 1). Türkçe, konuşma dili.', doc["text"][:40000], 6000, json_mode=True)
        plan = parse_json(text)
        voices = [("ece", None), ("kaan", None)]
        sem = asyncio.Semaphore(3)

        async def one(ln: dict) -> bytes:
            async with sem:
                v, ins = voices[int(ln.get("who", 0)) % 2]
                return await _tts(ln["text"], v, ins)

        clips = await asyncio.gather(*(one(ln) for ln in plan.get("lines", [])[:120]))
        p = await asyncio.to_thread(_concat_audio, list(clips))
        return _saved(p, model=used, title=plan.get("title"), lines=len(clips))

    @m.tool()
    async def audiobook(source: SRC, voice: str = "ece", max_chars: int = 60000) -> dict:
        """Sesli kitap: belge/sayfa/metni bölümlere ayırıp seslendirir, tek mp3'te birleştirir."""
        doc = await read_any(source, limit=max_chars)
        sents = re.split(r"(?<=[.!?…])\s+", doc["text"])
        chunks, cur = [], ""
        for s in sents:
            if len(cur) + len(s) > 900:
                chunks.append(cur)
                cur = ""
            cur += s + " "
        if cur.strip():
            chunks.append(cur)
        sem = asyncio.Semaphore(3)

        async def one(c: str) -> bytes:
            async with sem:
                return await _tts(c, voice)

        clips = await asyncio.gather(*(one(c) for c in chunks[:200]))
        p = await asyncio.to_thread(_concat_audio, list(clips), 0.25)
        return _saved(p, parts=len(clips), chars=sum(map(len, chunks)))


def register_goz_ek(m: FastMCP) -> None:
    async def _vision(images: list[str], prompt: str, model: str = "gemma-4-31b", max_tokens: int = 3000) -> str:
        parts: list[dict] = [{"type": "image_url", "image_url": {"url": await to_data_uri(i)}} for i in images]
        parts.append({"type": "text", "text": prompt})
        d, _ = await post_json("/chat/completions", {"model": model, "max_tokens": max_tokens,
                                                     "messages": [{"role": "user", "content": parts}]})
        return message_text(d)

    @m.tool()
    async def chart_to_data(image: str) -> dict:
        """Grafik okuma: çubuk/çizgi/pasta grafik görselinden veri tablosunu çıkarır, CSV kaydeder ve yorumlar."""
        text = await _vision([image], 'Bu grafikteki veriyi oku. Yalnız JSON: {"title": "...", "columns": ["..."], "rows": [[...]], '
                                      '"insight": "Türkçe 2-3 cümle yorum"}. Okunamayan değerleri yaklaşık yaz.')
        d = parse_json(text)
        p = out_path("grafik-veri", "csv")
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(d.get("columns", []))
            w.writerows(d.get("rows", []))
        return _saved(p, title=d.get("title"), insight=d.get("insight"), rows=len(d.get("rows", [])))

    @m.tool()
    async def alt_text(images: list[str], context: str = "") -> list[dict]:
        """Erişilebilirlik: görseller için kısa alt metin + uzun açıklama (ekran okuyucular ve SEO için)."""
        out = []
        for im in images[:10]:
            t = await _vision([im], f'Bağlam: {context or "-"}. Yalnız JSON: {{"alt": "≤125 karakter Türkçe alt metin", '
                                    '"long": "2-4 cümle ayrıntılı açıklama"}}', max_tokens=600)
            try:
                out.append({"image": im[:80], **parse_json(t)})
            except Exception:
                out.append({"image": im[:80], "alt": t[:125]})
        return out

    @m.tool()
    async def image_compare(a: str, b: str, focus: str = "tüm farklar") -> str:
        """İki görseli karşılaştırır: tasarım revizyonu, önce/sonra, hasar tespiti, ürün farkları."""
        return await _vision([a, b], f"İki görseli karşılaştır ({focus}). Birinci=A, ikinci=B. Farkları madde madde, konumlarıyla yaz. Türkçe.",
                             "qwen3-vl-30b")

    @m.tool()
    async def receipt_to_expense(images: list[str]) -> dict:
        """Fiş/fatura fotoğraflarından masraf tablosu: tarih, işletme, kalemler, KDV, toplam → CSV + toplamlar."""
        rows = []
        for im in images[:30]:
            t = await _vision([im], 'Fiş/faturayı oku. Yalnız JSON: {"tarih": "YYYY-AA-GG", "isletme": "...", "kategori": '
                                    '"yemek|ulasim|konaklama|ofis|diger", "kdv": 0, "toplam": 0, "para_birimi": "TRY"}', max_tokens=500)
            try:
                rows.append({"dosya": im[-60:], **parse_json(t)})
            except Exception:
                rows.append({"dosya": im[-60:], "hata": t[:120]})
        p = out_path("masraf", "csv")
        keys = ["dosya", "tarih", "isletme", "kategori", "kdv", "toplam", "para_birimi", "hata"]
        with p.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)
        totals: dict[str, float] = {}
        for r in rows:
            try:
                totals[r.get("kategori", "diger")] = totals.get(r.get("kategori", "diger"), 0) + float(r.get("toplam") or 0)
            except (TypeError, ValueError):
                pass
        return _saved(p, receipts=len(rows), totals_by_category=totals)


def register_beyin_ek(m: FastMCP) -> None:
    @m.tool()
    async def model_arena(prompt: str,
                          models: Annotated[list[str], Field(description="Yarışacak modeller")] = ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b"],
                          judge: str = "glm-5.3") -> dict:
        """Model arenası: aynı soruyu birden çok modele sorar, cevapları kör (isimsiz) şekilde hakeme puanlatır, sıralama verir."""
        async def ask(mod: str) -> tuple[str, str]:
            try:
                return mod, (await write("Soruyu en iyi şekilde cevapla.", prompt, 2500, model=mod, timeout="120"))[0]
            except Exception as e:
                return mod, f"(hata: {e})"

        res = await asyncio.gather(*(ask(x) for x in models[:6]))
        labels = "ABCDEF"
        blind = "\n\n".join(f"=== Cevap {labels[i]} ===\n{t[:6000]}" for i, (_, t) in enumerate(res))
        jt, _ = await write('Tarafsız hakemsin. Cevapları doğruluk, faydalılık, açıklık açısından 1-10 puanla. Yalnız JSON: '
                            '{"scores": {"A": 0}, "best": "A", "reason": "Türkçe kısa gerekçe"}', f"SORU: {prompt}\n\n{blind}",
                            800, model=judge, json_mode=True)
        try:
            j = parse_json(jt)
        except Exception:
            j = {"raw": jt}
        board = sorted(({"model": mod, "label": labels[i], "score": (j.get("scores") or {}).get(labels[i])}
                        for i, (mod, _) in enumerate(res)), key=lambda x: -(x["score"] or 0))
        return {"leaderboard": board, "winner": next((b["model"] for b in board if b["label"] == j.get("best")), None),
                "reason": j.get("reason"), "answers": {mod: t[:3000] for mod, t in res}}

    @m.tool()
    async def prompt_improve(prompt: str, goal: str = "") -> str:
        """Prompt mühendisi: verdiğiniz istemi rol, bağlam, kısıt, çıktı biçimi ve örneklerle güçlendirir; neden daha iyi olduğunu açıklar."""
        text, used = await write("Prompt mühendisisin. Verilen istemi daha net ve etkili hale getir (rol, bağlam, kısıtlar, adımlar, "
                                 "çıktı biçimi, gerekirse örnek). Önce iyileştirilmiş istemi kod bloğunda ver, sonra kısa gerekçe. Türkçe.",
                                 f"AMAÇ: {goal or '-'}\n\nİSTEM:\n{prompt}", 2000)
        return f"[{used}]\n{text}"
