"""The MCP army: one register_* function per squad. Each can run alone or all together."""
from __future__ import annotations

import asyncio
import base64
import json
import sqlite3
from pathlib import Path
from typing import Annotated, Any

import numpy as np
from pydantic import Field

from mcp.server.fastmcp import FastMCP

from .common import (DATA, EvrenError, space, api, get_json, host_hint, load_media, message_text,
                     out_path, post_json, router_root, to_data_uri)

ROUTER = "evren-router"


async def _chat(messages: list[dict], model: str = ROUTER, profile: str | None = None, **extra) -> tuple[str, str]:
    payload = {"model": model, "messages": messages, "max_tokens": extra.pop("max_tokens", 4096), **extra}
    headers = {"X-Router-Profile": profile} if profile else {}
    data, h = await post_json("/chat/completions", payload, headers=headers)
    used = h.get("x-router-model") or data.get("model", model)
    return message_text(data), used


# =================================================================== BEYIN (brain)

def register_beyin(m: FastMCP) -> None:
    @m.tool()
    async def ask(
        prompt: Annotated[str, Field(description="Soru / görev")],
        system: Annotated[str, Field(description="Opsiyonel sistem istemi")] = "",
        model: Annotated[str, Field(description="evren-router (otomatik) ya da somut model: glm-5.3, deepseek-v4.1-flash, qwen3.8-flash-next, gemma-4-31b")] = ROUTER,
        profile: Annotated[str, Field(description="economy | balanced | quality (yalnız router için)")] = "balanced",
        max_tokens: int = 4096,
        thinking: Annotated[bool, Field(description="Düşünen modellerde düşünmeyi aç/kapat")] = True,
    ) -> str:
        """EVREN'deki modellere soru sor. Varsayılan olarak hibrit router görevin zorluğuna göre modeli seçer."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        extra = {} if thinking else {"thinking": False}
        text, used = await _chat(msgs, model, profile, max_tokens=max_tokens, **extra)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def council(
        question: str,
        models: Annotated[list[str], Field(description="Paralel danışılacak modeller")] = ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next"],
        judge: Annotated[str, Field(description="Cevapları sentezleyen hakem model")] = "glm-5.3",
    ) -> str:
        """Konsey: aynı soruyu birden çok modele paralel sorar, hakem model farkları değerlendirip tek bir nihai cevap üretir.
        Kritik kararlar, ikinci görüş ve halüsinasyon azaltma için."""
        async def one(mdl):
            try:
                t, _ = await _chat([{"role": "user", "content": question}], mdl, max_tokens=6000)
                return mdl, t
            except Exception as e:
                return mdl, f"(hata: {e})"
        answers = await asyncio.gather(*(one(x) for x in models))
        dossier = "\n\n".join(f"### {mdl}\n{t}" for mdl, t in answers)
        synth, _ = await _chat([
            {"role": "system", "content": "Sen bir hakemsin. Farklı modellerin cevaplarını karşılaştır; "
                                          "uzlaştıkları ve ayrıştıkları noktaları belirt, hataları düzelt ve en doğru nihai cevabı ver."},
            {"role": "user", "content": f"SORU:\n{question}\n\nCEVAPLAR:\n{dossier}"}], judge, max_tokens=8000)
        return f"## Nihai cevap ({judge})\n{synth}\n\n---\n## Bireysel cevaplar\n{dossier}"

    @m.tool()
    async def ask_direct(
        prompt: Annotated[str, Field(description="Soru / görev")],
        system: Annotated[str, Field(description="Opsiyonel ek talimat (üslup, persona)")] = "",
        max_tokens: int = 4096,
    ) -> str:
        """evren-refuseless: lafı dolandırmayan doğrudan cevap modu. Gereksiz ret ve vaaz yerine konuya girer;
        model gereksiz yere reddederse başka modelle yeniden dener. Güvenli moddaki hesaplarda kapalıdır."""
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        text, used = await _chat(msgs, "evren-refuseless", max_tokens=max_tokens)
        return f"[model: {used} · doğrudan]\n{text}"

    @m.tool()
    async def debate(
        topic: Annotated[str, Field(description="Tartışma konusu / önerme")],
        rounds: Annotated[int, Field(description="Tur sayısı (1-4)")] = 2,
        pro_model: str = "glm-5.3",
        con_model: str = "deepseek-v4.1-flash",
        judge: str = "qwen3.8-flash-next",
        spicy: Annotated[bool, Field(description="true: taraflar sert ve iğneleyici konuşur (refuseless üslubu)")] = False,
    ) -> str:
        """Münazara: iki model bir önermeyi savunur/çürütür, birbirine cevap verir; hakem kazananı gerekçesiyle ilan eder."""
        rounds = max(1, min(rounds, 4))
        tone = ("Sert, iğneleyici, esprili konuş; argo serbest. " if spicy else "Saygılı ama keskin konuş. ")
        log: list[str] = []
        for r in range(1, rounds + 1):
            for side, mdl, stance in (("LEHTE", pro_model, "savun"), ("ALEYHTE", con_model, "çürüt")):
                hist = "\n\n".join(log) or "(henüz konuşma yok)"
                t, _ = await _chat([
                    {"role": "system", "content": f"Münazaradasın. Görevin önermeyi {stance}mak. {tone}"
                     "En fazla 180 kelime. Rakibin son argümanına doğrudan cevap ver, yeni bir argüman ekle. Türkçe."},
                    {"role": "user", "content": f"ÖNERME: {topic}\n\nŞU ANA KADAR:\n{hist}\n\nTur {r}, sıra sende ({side})."}],
                    mdl, max_tokens=1500, thinking=False)
                log.append(f"**Tur {r} · {side} ({mdl})**\n{t.strip()}")
        verdict, _ = await _chat([
            {"role": "system", "content": "Tarafsız bir münazara hakemisin. Argümanların gücünü, kanıtı ve çürütmeleri "
             "değerlendir; her tarafa 10 üzerinden puan ver, kazananı ve belirleyici anı açıkla. Türkçe."},
            {"role": "user", "content": f"ÖNERME: {topic}\n\n" + "\n\n".join(log)}], judge, max_tokens=2000, thinking=False)
        return "\n\n".join(log) + f"\n\n---\n## Hakem ({judge})\n{verdict}"

    @m.tool()
    async def self_check(
        question: str,
        model: str = ROUTER,
        critic: str = "glm-5.3",
    ) -> str:
        """Kendini düzelten cevap: bir model cevaplar, eleştirmen model hataları/eksikleri bulur, cevap düzeltilir.
        Halüsinasyon riskli sorular için council'den ucuz alternatif."""
        draft, used = await _chat([{"role": "user", "content": question}], model, max_tokens=4000)
        crit, _ = await _chat([
            {"role": "system", "content": "Acımasız bir doğruluk denetçisisin. Taslak cevaptaki olgusal hataları, "
             "mantık boşluklarını, eksikleri madde madde yaz. Sorun yoksa 'SORUN YOK' yaz."},
            {"role": "user", "content": f"SORU:\n{question}\n\nTASLAK:\n{draft}"}], critic, max_tokens=2500)
        if "SORUN YOK" in crit.upper()[:200]:
            return f"[model: {used} · denetçi {critic}: sorun yok]\n{draft}"
        final, _ = await _chat([
            {"role": "system", "content": "Taslağı eleştirilere göre düzelt; yalnız nihai cevabı yaz."},
            {"role": "user", "content": f"SORU:\n{question}\n\nTASLAK:\n{draft}\n\nELEŞTİRİ:\n{crit}"}], model, max_tokens=4000)
        return f"[taslak: {used} · denetçi: {critic}]\n{final}\n\n---\nDenetçi notları:\n{crit}"

    @m.tool()
    async def deep_think(problem: str, effort: Annotated[str, Field(description="low | high")] = "high") -> str:
        """Amiral model glm-5.3 ile derin akıl yürütme (zor matematik, mimari, çok adımlı planlama)."""
        text, used = await _chat([{"role": "user", "content": problem}], "glm-5.3",
                                 max_tokens=16000, reasoning_effort=effort)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def explain_route(prompt: str, profile: str = "balanced") -> dict:
        """Router'ın bu istem için hangi modeli seçeceğini ve nedenini gösterir (model çağrılmaz)."""
        r = await api().post(f"{router_root()}/router/explain",
                             json={"model": ROUTER, "messages": [{"role": "user", "content": prompt}]},
                             headers={"X-Router-Profile": profile})
        return r.json()

    @m.tool()
    async def count_tokens(text: str, model: str = "glm-5.3") -> int:
        """Bir metnin verilen modelde kaç token tuttuğunu sayar (ücretsiz)."""
        data, _ = await post_json("/responses/input_tokens", {"model": model, "input": text})
        return data["input_tokens"]


# =================================================================== GOZ (eyes)

def register_goz(m: FastMCP) -> None:
    @m.tool()
    async def see(
        images: Annotated[list[str], Field(description="Görseller: /data altı yol (ör. inbox/a.png), http(s) URL veya data: URI")],
        question: str = "Bu görselde ne var? Ayrıntılı açıkla.",
        model: Annotated[str, Field(description="evren-router veya gemma-4-31b / qwen3-vl-30b / deepseek-v4.1-flash")] = ROUTER,
    ) -> str:
        """Görüntü anlama: ekran görüntüsü, grafik, fatura, el yazısı, birden çok görsel."""
        parts: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": await to_data_uri(s)}} for s in images]
        parts.append({"type": "text", "text": question})
        text, used = await _chat([{"role": "user", "content": parts}], model, max_tokens=4096)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def watch_video(
        video: Annotated[str, Field(description="mp4: /data altı yol, URL veya data: URI")],
        question: str = "Videoda olanları zaman sırasıyla anlat.",
    ) -> str:
        """Video anlama (qwen3-vl-30b). Video 'ffmpeg -movflags +faststart' ile hazırlanmış olmalı."""
        uri = await to_data_uri(video)
        parts = [{"type": "video_url", "video_url": {"url": uri}}, {"type": "text", "text": question}]
        text, used = await _chat([{"role": "user", "content": parts}], "qwen3-vl-30b", max_tokens=4096)
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def ocr(
        document: Annotated[str, Field(description="PNG/JPEG/PDF: /data altı yol, URL veya data: URI (PDF en fazla 20 sayfa)")],
        model: Annotated[str, Field(description="dots-ocr (tablo/grafik->SVG, kaliteli) | deepseek-ocr-2 (toplu, ucuz)")] = "dots-ocr",
        layout: Annotated[bool, Field(description="true: sayfa başına bbox'lı bloklar döner")] = False,
    ) -> dict | str:
        """Belge OCR: taranmış belge ve PDF'ten metin, tablo ve düzen çıkarır."""
        data, mime = await load_media(document)
        files = {"file": (Path(document).name if "/" in document or "." in document else "doc", data, mime)}
        r = await api().post("/ocr", data={"model": model, "layout": str(layout).lower()}, files=files)
        if r.status_code >= 400:
            raise EvrenError(f"ocr HTTP {r.status_code}: {r.text[:600]}")
        res = r.json()
        return res if layout else res.get("text", res)


# =================================================================== SES (voice)

def register_ses(m: FastMCP) -> None:
    @m.tool()
    async def transcribe(
        audio: Annotated[str, Field(description="Ses dosyası: /data altı yol, URL veya data: URI")],
        response_format: Annotated[str, Field(description="text | json | srt | verbose_json")] = "text",
        language: str | None = None,
    ) -> str:
        """Konuşma tanıma (qwen3-asr-1.7b): ses kaydını metne/altyazıya çevirir."""
        data, mime = await load_media(audio)
        form = {"model": "qwen3-asr-1.7b", "response_format": response_format}
        if language:
            form["language"] = language
        r = await api().post("/audio/transcriptions", data=form, files={"file": ("audio", data, mime)})
        if r.status_code >= 400:
            raise EvrenError(f"asr HTTP {r.status_code}: {r.text[:600]}")
        return r.text

    @m.tool()
    async def speak(
        text: Annotated[str, Field(description="Seslendirilecek metin (uzun metin otomatik bölünür)")],
        voice: Annotated[str, Field(description="deniz, ece (kadın) | emre, kaan (erkek)")] = "ece",
        format: Annotated[str, Field(description="mp3 | wav | flac | opus")] = "mp3",
        speed: float = 1.0,
        instructions: Annotated[str | None, Field(description="Opsiyonel İngilizce ses tarifi")] = None,
    ) -> dict:
        """Metinden sese (voxcpm2). Dosyayı sunucuya kaydeder ve yolunu döner."""
        payload = {"model": "voxcpm2", "input": text, "voice": voice, "response_format": format, "speed": speed}
        if instructions:
            payload["instructions"] = instructions
        r = await api().post("/audio/speech", json=payload)
        if r.status_code >= 400:
            raise EvrenError(f"tts HTTP {r.status_code}: {r.text[:600]}")
        p = out_path("tts", format)
        p.write_bytes(r.content)
        return {"path": str(p), "host_path": host_hint(p), "bytes": len(r.content)}


# =================================================================== HAFIZA (memory / RAG)

DB = DATA / "memory.db"
EMB_MODEL, EMB_DIM = "qwen3-embedding-8b", 1024
QUERY_INSTRUCT = "Instruct: Verilen arama sorgusuyla ilgili pasajları bul\nQuery: "


def _db() -> sqlite3.Connection:
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, collection TEXT, source TEXT,"
              " text TEXT, meta TEXT, vec BLOB)")
    c.execute("CREATE INDEX IF NOT EXISTS ix_col ON chunks(collection)")
    return c


def _col(collection: str) -> str:
    """Hafıza kişiye özel: normal kişinin koleksiyonları 'u<id>:' önekiyle saklanır."""
    return f"{space()}:{collection}" if space() else collection


def _chunk(text: str, size: int, overlap: int = 200) -> list[str]:
    paras, out, cur = [p.strip() for p in text.split("\n\n") if p.strip()], [], ""
    for p in paras:
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
            continue
        if cur:
            out.append(cur)
        while len(p) > size:
            out.append(p[:size])
            p = p[size - overlap:]
        cur = p
    if cur:
        out.append(cur)
    return out


async def _embed(texts: list[str]) -> np.ndarray:
    vecs = []
    for i in range(0, len(texts), 64):
        data, _ = await post_json("/embeddings", {"model": EMB_MODEL, "input": texts[i:i + 64], "dimensions": EMB_DIM})
        vecs += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
    a = np.asarray(vecs, dtype=np.float32)
    return a / np.clip(np.linalg.norm(a, axis=1, keepdims=True), 1e-9, None)


def register_hafiza(m: FastMCP) -> None:
    @m.tool()
    async def memorize(
        text: Annotated[str | None, Field(description="Hafızaya alınacak metin")] = None,
        source: Annotated[str | None, Field(description="Ya da metin dosyası (/data altı yol veya URL; .txt/.md/.json/.csv)")] = None,
        collection: str = "default",
        meta: dict | None = None,
        chunk_chars: int = 1500,
    ) -> dict:
        """Metni parçalara bölüp qwen3-embedding-8b ile vektörleştirerek kalıcı hafızaya (RAG) ekler.
        PDF/görsel için önce goz.ocr ile metni çıkarın."""
        if not text and not source:
            raise EvrenError("text veya source verin")
        if source and not text:
            data, _ = await load_media(source)
            text = data.decode("utf-8", errors="replace")
        chunks = _chunk(text, chunk_chars)
        vecs = await _embed(chunks)
        with _db() as c:
            c.executemany("INSERT INTO chunks(collection, source, text, meta, vec) VALUES (?,?,?,?,?)",
                          [(_col(collection), source or "inline", ch, json.dumps(meta or {}, ensure_ascii=False), v.tobytes())
                           for ch, v in zip(chunks, vecs)])
        return {"collection": collection, "chunks_added": len(chunks)}

    @m.tool()
    async def recall(query: str, collection: str = "default", k: int = 5, rerank: bool = True) -> list[dict]:
        """Anlamsal arama: sorguyla en alakalı parçaları getirir (gömme + qwen3-reranker-8b ile yeniden sıralama)."""
        with _db() as c:
            rows = c.execute("SELECT id, source, text, meta, vec FROM chunks WHERE collection=?", (_col(collection),)).fetchall()
        if not rows:
            return []
        q = (await _embed([QUERY_INSTRUCT + query]))[0]
        mat = np.frombuffer(b"".join(r[4] for r in rows), dtype=np.float32).reshape(len(rows), -1)
        sims = mat @ q
        top = np.argsort(-sims)[: max(k * 4, 20) if rerank else k]
        hits = [{"id": rows[i][0], "source": rows[i][1], "text": rows[i][2], "meta": json.loads(rows[i][3]),
                 "similarity": round(float(sims[i]), 4)} for i in top]
        if rerank and len(hits) > 1:
            try:
                data, _ = await post_json("/rerank", {"model": "qwen3-reranker-8b", "query": query,
                                                      "documents": [h["text"] for h in hits], "top_n": k})
                hits = [hits[r["index"]] | {"relevance": round(r["relevance_score"], 4)} for r in data["results"]]
            except Exception as e:
                hits = hits[:k]
                hits[0]["rerank_error"] = str(e)[:200]
        return hits[:k]

    @m.tool()
    async def ask_memory(question: str, collection: str = "default", k: int = 6) -> str:
        """RAG cevap: hafızadan ilgili parçaları bulur ve router üzerinden kaynaklı cevap üretir."""
        hits = await recall(question, collection, k)
        if not hits:
            return "Bu koleksiyonda kayıt yok."
        ctx = "\n\n".join(f"[{i+1}] ({h['source']})\n{h['text']}" for i, h in enumerate(hits))
        text, used = await _chat([
            {"role": "system", "content": "Yalnız verilen kaynaklara dayanarak cevap ver, [n] ile atıf yap. Kaynakta yoksa söyle."},
            {"role": "user", "content": f"KAYNAKLAR:\n{ctx}\n\nSORU: {question}"}])
        return f"[model: {used}]\n{text}"

    @m.tool()
    async def collections() -> list[dict]:
        """Hafızadaki koleksiyonları ve parça sayılarını listeler."""
        with _db() as c:
            rows = c.execute("SELECT collection, COUNT(*) FROM chunks GROUP BY collection").fetchall()
            if not space():
                return [{"collection": a, "chunks": b} for a, b in rows]
            pre = space() + ":"
            return [{"collection": a[len(pre):], "chunks": b} for a, b in rows if a.startswith(pre)]

    @m.tool()
    async def forget(collection: str) -> dict:
        """Bir koleksiyonu hafızadan siler."""
        with _db() as c:
            n = c.execute("DELETE FROM chunks WHERE collection=?", (_col(collection),)).rowcount
        return {"collection": collection, "deleted": n}


# =================================================================== MUHAFIZ (guard / decisions)

def register_muhafiz(m: FastMCP) -> None:
    @m.tool()
    async def moderate(text: str) -> dict:
        """İçerik güvenliği (qwen3-guard-4b, ücretsiz): güvenli / tartışmalı / güvensiz ve risk kategorileri."""
        data, _ = await post_json("/moderations", {"input": text})
        return data

    @m.tool()
    async def decide(
        text: str,
        questions: Annotated[dict, Field(description=(
            'Tipli sorular. Örn: {"birim": {"type": "choice", "instructions": "Hangi birim?", '
            '"criteria": {"fatura": "ödeme", "teknik": "hata"}}, "aciliyet": {"type": "score", '
            '"instructions": "Ne kadar acil?", "criteria": ["düşük", "orta", "kritik"]}, '
            '"iptal": {"type": "noul", "instructions": "İptal tehdidi var mı?"}}'))],
        model: Annotated[str, Field(description="laya (hızlı, Türkçe) | clef (uzun belge, görsel)")] = "laya",
        images: Annotated[list[str] | None, Field(description="Yalnız clef: en fazla 4 görsel")] = None,
    ) -> dict:
        """Tipli karar: metin üretmeden choice / score / noul sorularını olasılıklarıyla tek geçişte yanıtlar."""
        payload: dict[str, Any] = {"model": model, "state": {"body": text}, "questions": _norm_questions(questions)}
        if images:
            payload["images"] = [await to_data_uri(i) for i in images]
        data, _ = await post_json("/systemone", payload)
        return data.get("answers", data)

    @m.tool()
    async def classify(text: str, labels: Annotated[dict[str, str], Field(description="etiket -> açıklama")],
                       instruction: str = "Metin hangi kategoriye giriyor?") -> dict:
        """Hızlı sınıflandırma (laya): tek etiket + olasılıklar."""
        data, _ = await post_json("/systemone", {"model": "laya", "state": {"body": text}, "questions": {
            "label": {"type": "choice", "instructions": instruction, "criteria": labels}}})
        a = data["answers"]["label"]
        return {"label": a["choice"], "probabilities": a.get("probabilities"), "confidence": a.get("answer_confidence")}


def _norm_questions(qs: dict) -> dict:
    """Modellerin sık verdiği kısa biçimleri EVREN'in tipli soru şemasına çevirir:
    "Soru?" -> noul (evet/hayır/bilinmiyor); {"criteria": {...}} -> choice; {"criteria": [...]} -> score."""
    out = {}
    for k, q in (qs or {}).items():
        if isinstance(q, str):
            q = {"type": "noul", "instructions": q}
        elif isinstance(q, list):
            q = {"type": "score", "instructions": str(k), "criteria": q}
        elif isinstance(q, dict):
            q = dict(q)
            q.setdefault("instructions", q.pop("question", None) or q.pop("soru", None) or str(k))
            if "type" not in q:
                c = q.get("criteria")
                q["type"] = "choice" if isinstance(c, dict) else "score" if isinstance(c, list) else "noul"
        out[str(k)] = q
    if not out:
        raise EvrenError("en az bir soru gerekli")
    return out


# =================================================================== LOJISTIK (ops)

def register_lojistik(m: FastMCP) -> None:
    @m.tool()
    async def evren_help(
        question: Annotated[str, Field(description="EVREN ordusuyla ilgili soru: nasıl bağlanırım, hangi model, bu hata ne demek, hangi araç…")],
    ) -> str:
        """evren-yardim: EVREN ordusunun nasıl kullanılacağını anlatan yardım masası. Bağlanma (Claude Code,
        claude-qwen, Codex, curl), modeller ve router, MCP birlikleri/araçları, EVRENTUBE, refuseless, üslup
        muhafızı, hata kodları ve sorananın kendi izinleri/kotası hakkında cevap verir."""
        text, used = await _chat([{"role": "user", "content": question}], "evren-yardim", max_tokens=3000)
        return f"[evren-yardim · {used}]\n{text}"

    @m.tool()
    async def quota(model: str | None = None) -> dict:
        """Günlük kalan token kotası, eşzamanlılık sınırı ve sıfırlanma zamanı."""
        return await get_json("/quota", params={"model": model} if model else None)

    @m.tool()
    async def list_models() -> list[dict]:
        """EVREN filosundaki modeller: görev, modalite ve 1M token fiyatı (CR)."""
        data = await get_json("/models")
        out = []
        for d in data.get("data", []):
            p = d.get("pricing") or {}
            out.append({"id": d["id"], "task": d.get("task"), "modalities": d.get("modalities"),
                        "in_per_1M": round((p.get("prompt_token_price") or 0) * 1e6, 3) if p else None,
                        "out_per_1M": round((p.get("completion_token_price") or 0) * 1e6, 3) if p else None,
                        "peak_now": (p.get("peak") or {}).get("active_now")})
        return out

    @m.tool()
    async def model_card(model: str) -> dict:
        """Tek modelin kartı: bağlam, çıktı tavanı, yetenekler, fiyat."""
        return await get_json(f"/models/{model}")

    @m.tool()
    async def router_stats() -> dict:
        """Router istatistikleri: hangi modele kaç istek gitti, yedeğe geçişler, son kararlar."""
        r = await api().get(f"{router_root()}/router/stats")
        return r.json()


from .tube import register_tube  # noqa: E402

from .atolye import (register_beyin_ek, register_goz_ek, register_kasif, register_kod, register_ofis,
                     register_ogretmen, register_ses_ek)


def _both(*regs):
    def reg(m: FastMCP) -> None:
        for r in regs:
            r(m)
    return reg


SQUADS = {
    "evrentube": ("YouTube ve linklerden içerik çekme, özet, yorum analizi, sesli özet, video üretimi, arama, kanal karnesi", register_tube),
    "beyin": ("Akıl yürütme, konsey, münazara, model arenası, prompt iyileştirme", _both(register_beyin, register_beyin_ek)),
    "goz": ("Görüntü, video, OCR, grafik okuma, fiş/masraf, alt metin", _both(register_goz, register_goz_ek)),
    "ses": ("Konuşma tanıma, metinden ses, ses tasarımı, toplantı tutanağı, podcast, sesli kitap", _both(register_ses, register_ses_ek)),
    "kasif": ("Araştırma: web okuma, Wikipedia, makale arama, haber brifingi, derin araştırma, iddia doğrulama", register_kasif),
    "ofis": ("Belge: özet, belgeye soru, çeviri, bilgi/tablo çıkarma, toplu etiketleme, veri analizi, sunum ve Word", register_ofis),
    "kod": ("Yazılım: kod inceleme, test, regex/SQL (doğrulamalı), diyagram, commit mesajı, ekran görüntüsünden kod", register_kod),
    "ogretmen": ("Eğitim: sınav, ezber kartı, konu anlatımı, ödev değerlendirme, çalışma planı", register_ogretmen),
    "hafiza": ("Kalıcı vektör hafıza ve RAG", register_hafiza),
    "muhafiz": ("İçerik güvenliği ve tipli karar", register_muhafiz),
    "lojistik": ("Kota, model kataloğu ve router istatistikleri", register_lojistik),
}
