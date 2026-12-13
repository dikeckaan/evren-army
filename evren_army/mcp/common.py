"""Helpers shared by all MCP squads: router client and media loading."""
from __future__ import annotations

import base64
import re
import contextvars
import mimetypes
import json
import random
import logging
import os
from pathlib import Path
from typing import Any

import httpx

from .. import config

# httpx/httpcore INFO logları tam URL yazar; sorgu dizgisindeki API anahtarları (ör. YouTube key=) loga düşmesin.
for _lg in ("httpx", "httpcore"):
    logging.getLogger(_lg).setLevel(logging.WARNING)

DATA = Path(config.DATA_DIR)
OUT = DATA / "out"
INBOX = DATA / "inbox"
HOST_DATA_HINT = os.environ.get("HOST_DATA_DIR", "~/evren-army/data")
MAX_MEDIA = 50 * 1024 * 1024

_client: httpx.AsyncClient | None = None

# Token of the person calling this MCP request (HTTP mode). Forwarded to the router so that
# permissions, limits and usage are applied per person. stdio mode falls back to
# EVREN_ARMY_TOKEN (personal) or ARMY_TOKEN (admin/service).
CALLER_TOKEN: contextvars.ContextVar[str | None] = contextvars.ContextVar("caller_token", default=None)
# Kişinin alanı: "" = yönetici / stdio (her şeyi görür), "u<id>" = normal kişi (yalnız kendi çıktı ve hafızası).
CALLER_SPACE: contextvars.ContextVar[str] = contextvars.ContextVar("caller_space", default="")
CALLER_NAME: contextvars.ContextVar[str] = contextvars.ContextVar("caller_name", default="")
# Komuta (yönetim) yetkisi: HTTP'de kişiye göre ayarlanır; stdio (sunucudaki yerel kullanım) yöneticidir.
CALLER_COMMAND: contextvars.ContextVar[bool] = contextvars.ContextVar("caller_command", default=True)


def space() -> str:
    return CALLER_SPACE.get()
STDIO_TOKEN = os.environ.get("EVREN_ARMY_TOKEN") or config.ARMY_TOKEN


async def _auth_hook(request: httpx.Request) -> None:
    request.headers["Authorization"] = f"Bearer {CALLER_TOKEN.get() or STDIO_TOKEN}"


# ------------------------------------------------------------------ dayanıklı EVREN istemcisi
# EVREN yoğunlukta hesap başına en fazla 4 eşzamanlı istek kabul eder (429) ve dolu modelde 503 döner.
# Tüm araçlar bu katmandan geçer: eşzamanlılık sınırı + bekleyip yeniden deneme + aynı yetenekte modele geçiş.
UPSTREAM_CONCURRENCY = int(os.environ.get("EVREN_MCP_CONCURRENCY", "3"))
RETRY_PATHS = ("/chat/completions", "/responses", "/messages", "/audio/", "/ocr", "/embeddings", "/rerank",
               "/systemone", "/moderations")
TEXT_FALLBACK = ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b"]
VISION_FALLBACK = ["gemma-4-31b", "qwen3-vl-30b", "deepseek-v4.1-flash", "qwen3.8-flash-next"]
PER_MODEL_CONCURRENCY = int(os.environ.get("EVREN_MCP_MODEL_CONCURRENCY", "2"))  # EVREN: yoğunlukta model başına 2
_sem: asyncio.Semaphore | None = None
_model_sems: dict[str, asyncio.Semaphore] = {}
log = logging.getLogger("evren.mcp")


def _alt_model(body: dict, tried: set[str]) -> str | None:
    """Dolu modelin yerine aynı yetenekte (metin / görsel) sıradaki model; video ve sanal modeller değişmez."""
    model = body.get("model", "")
    if not model or model.startswith("evren-"):
        return None
    blob = json.dumps(body.get("messages") or body.get("input") or "", ensure_ascii=False)
    if '"video_url"' in blob:
        return None
    pool = VISION_FALLBACK if '"image_url"' in blob or '"input_image"' in blob else TEXT_FALLBACK
    if model not in pool:
        return None
    return next((m for m in pool if m not in tried), None)


class ResilientTransport(httpx.AsyncBaseTransport):
    def __init__(self, inner: httpx.AsyncBaseTransport, attempts: int = 6):
        self.inner, self.attempts = inner, attempts

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        global _sem
        if request.method != "POST" or not any(p in request.url.path for p in RETRY_PATHS):
            return await self.inner.handle_async_request(request)
        if _sem is None:
            _sem = asyncio.Semaphore(UPSTREAM_CONCURRENCY)
        content = await request.aread()
        body = None
        if request.headers.get("content-type", "").startswith("application/json"):
            try:
                body = json.loads(content)
            except ValueError:
                body = None
        tried: set[str] = {body.get("model")} if isinstance(body, dict) and body.get("model") else set()
        resp = None
        for i in range(self.attempts):
            headers = httpx.Headers(request.headers)
            if body is not None:
                content = json.dumps(body, ensure_ascii=False).encode()
                headers["content-length"] = str(len(content))
            req = httpx.Request(request.method, request.url, headers=headers, content=content,
                                extensions=request.extensions)
            model = body.get("model", "") if isinstance(body, dict) else ""
            msem = _model_sems.setdefault(model, asyncio.Semaphore(PER_MODEL_CONCURRENCY)) if model else None
            try:
                async with _sem:
                    if msem:
                        await msem.acquire()
                    try:
                        resp = await self.inner.handle_async_request(req)
                        if resp.status_code not in (429, 502, 503, 504) or i == self.attempts - 1:
                            return resp
                        await resp.aread()
                        await resp.aclose()
                    finally:
                        if msem:
                            msem.release()
            except (httpx.TimeoutException, httpx.NetworkError) as e:
                # httpx zaman aşımı hatalarının metni boştur; kişiye anlamlı mesaj gitsin
                if i >= 1:
                    raise EvrenError(f"EVREN {request.url.path} isteği yanıt vermedi ({type(e).__name__}); filo "
                                     "çok yoğun olabilir, biraz sonra tekrar deneyin") from None
                log.warning("upstream %s %s, tekrar deneniyor", type(e).__name__, request.url.path)
                await asyncio.sleep(3)
                continue
            text = resp.content[:300].decode("utf-8", "ignore")
            # aynı model iki kez dolu dönerse aynı yetenekteki başka modele geç
            if resp.status_code == 503 and i >= 1 and isinstance(body, dict) and (alt := _alt_model(body, tried)):
                log.warning("%s dolu, %s modeline geçiliyor", body.get("model"), alt)
                body["model"] = alt
                tried.add(alt)
            try:
                wait = float(resp.headers.get("retry-after", "0"))
            except ValueError:
                wait = 0
            wait = min(max(wait, 2 * 2 ** i), 30) + random.random()
            log.warning("upstream %s %s (deneme %d): %s; %.0f sn sonra tekrar", resp.status_code,
                        request.url.path, i + 1, text[:120], wait)
            await asyncio.sleep(wait)
        return resp


def api() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=config.ROUTER_URL,
            timeout=httpx.Timeout(600, connect=15),
            event_hooks={"request": [_auth_hook]},
            transport=ResilientTransport(httpx.AsyncHTTPTransport()),
        )
    return _client


def router_root() -> str:
    return config.ROUTER_URL.removesuffix("/v1")


class EvrenError(RuntimeError):
    pass


async def post_json(path: str, payload: dict, **kw) -> tuple[dict, httpx.Headers]:
    r = await api().post(path, json=payload, **kw)
    if r.status_code >= 400:
        raise EvrenError(f"{path} -> HTTP {r.status_code}: {r.text[:800]}")
    return r.json(), r.headers


async def get_json(path: str, **kw) -> dict:
    r = await api().get(path, **kw)
    if r.status_code >= 400:
        raise EvrenError(f"{path} -> HTTP {r.status_code}: {r.text[:800]}")
    return r.json()


def _allowed_roots() -> list[Path]:
    sp = space()
    return [INBOX.resolve(), (OUT / sp).resolve() if sp else OUT.resolve()]


def _safe_path(p: str) -> Path:
    """Yalnız inbox/ ve kişinin kendi çıktı klasörü okunabilir; veritabanı, .env yedekleri, başka kişilerin
    çıktıları ve gizli (nokta ile başlayan) dosyalar kapalı."""
    path = Path(p)
    if not path.is_absolute():
        path = DATA / path
    path = path.resolve()
    if not any(path.is_relative_to(r) for r in _allowed_roots()) or any(part.startswith(".") for part in path.parts[1:]):
        raise EvrenError(f"dosya inbox/ ya da kendi çıktı klasörünüzde olmalı (sunucuda {HOST_DATA_HINT}/inbox): {p}")
    if not path.is_file():
        raise EvrenError(f"dosya bulunamadı: {p}")
    if path.stat().st_size > MAX_MEDIA:
        raise EvrenError("dosya 50MB sınırını aşıyor")
    return path


async def load_media(src: str) -> tuple[bytes, str]:
    """src: data: URI, http(s) URL, or a path under DATA_DIR (relative paths resolve there)."""
    if src.startswith("data:"):
        head, b64 = src.split(",", 1)
        return base64.b64decode(b64), head[5:].split(";")[0]
    if src.startswith(("http://", "https://")):
        r = await safe_get(src, timeout=60)
        if r.status_code >= 400:
            raise EvrenError(f"indirilemedi (HTTP {r.status_code}): {src[:120]}")
        if True:
            mime = r.headers.get("content-type", "").split(";")[0] or mimetypes.guess_type(src)[0] or "application/octet-stream"
            return r.content, mime
    path = _safe_path(src)
    return path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"


async def to_data_uri(src: str) -> str:
    if src.startswith("data:"):
        return src
    data, mime = await load_media(src)
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


# ------------------------------------------------------------------ süreli indirme linkleri
PUBLIC_MCP = os.environ.get("PUBLIC_MCP_URL", "https://evren-mcp.example.com").rstrip("/")
DL_TTL = int(os.environ.get("DOWNLOAD_TTL", str(6 * 3600)))


def _dl_key() -> bytes:
    import hashlib
    secret = os.environ.get("EVREN_ARMY_SECRET") or config.ARMY_TOKEN or ""
    return hashlib.sha256(b"evren-army-dl-v1:" + secret.encode()).digest()


def _dl_sig(rel: str, exp: int) -> str:
    import hashlib
    import hmac
    return hmac.new(_dl_key(), f"{rel}|{exp}".encode(), hashlib.sha256).hexdigest()[:40]


def download_link(path: Path, ttl: int | None = None) -> dict:
    """OUT altındaki dosya için imzalı, süreli indirme linki (token gerektirmez, süre dolunca geçersiz)."""
    import time
    rel = Path(path).resolve().relative_to(OUT.resolve()).as_posix()
    exp = int(time.time()) + (ttl or DL_TTL)
    return {"link": f"{PUBLIC_MCP}/dl/{exp}/{_dl_sig(rel, exp)}/{rel}",
            "gecerlilik": time.strftime("%Y-%m-%d %H:%M", time.localtime(exp))}


def resolve_download(exp: str, sig: str, rel: str) -> Path | None:
    """İmza + süre + yol denetimi; geçerliyse dosya yolunu döner."""
    import hmac
    import time
    if not exp.isdigit() or int(exp) < time.time():
        return None
    if not hmac.compare_digest(sig, _dl_sig(rel, int(exp))):
        return None
    if "\\" in rel or "\x00" in rel or any(p in ("", ".", "..") or p.startswith(".") for p in rel.split("/")):
        return None
    p = (OUT / rel).resolve()
    if not p.is_file() or OUT.resolve() not in p.parents:
        return None
    return p


def out_path(prefix: str, ext: str) -> Path:
    import time
    d = OUT / space() if space() else OUT
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(6).hex()}.{ext}"


def host_hint(p: Path) -> str:
    return str(p).replace(str(DATA), HOST_DATA_HINT, 1)


def message_text(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    return msg.get("content") or ""


# ------------------------------------------------------------------ güvenli dış istek (SSRF koruması)

import asyncio
import ipaddress
import socket
from urllib.parse import urljoin, urlsplit

PUBLIC_UA = "EvrenArmy/1.0 (+https://github.com/dikeckaan/evren-army)"


def _ip_ok(ip: str) -> bool:
    a = ipaddress.ip_address(ip)
    if a.version == 6 and a.ipv4_mapped:
        a = a.ipv4_mapped
    return a.is_global and not (a.is_multicast or a.is_reserved or a.is_link_local or a.is_loopback or a.is_private)


async def check_url(url: str) -> None:
    """Yalnız http(s) ve herkese açık IP'lere izin verir: iç ağ, docker servisleri, bulut metadata uçları kapalı."""
    u = urlsplit(url)
    if u.scheme not in ("http", "https") or not u.hostname:
        raise EvrenError(f"yalnız http(s) bağlantıları desteklenir: {url[:120]}")
    if u.username or u.password:
        raise EvrenError("kullanıcı adı/şifre içeren bağlantılar desteklenmez")
    try:
        infos = await asyncio.get_running_loop().getaddrinfo(u.hostname, u.port or (443 if u.scheme == "https" else 80),
                                                             type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise EvrenError(f"alan adı çözülemedi: {u.hostname}") from None
    if not infos or not all(_ip_ok(i[4][0]) for i in infos):
        raise EvrenError(f"bu adrese erişim engellendi (iç ağ / özel IP): {u.hostname}")


async def safe_get(url: str, max_bytes: int = MAX_MEDIA, timeout: float = 30, headers: dict | None = None,
                   params: dict | None = None) -> httpx.Response:
    """Yönlendirmeleri tek tek denetleyerek GET; gövde max_bytes'ı aşarsa keser."""
    hdr = {"User-Agent": PUBLIC_UA, **(headers or {})}
    async with httpx.AsyncClient(timeout=timeout, follow_redirects=False, headers=hdr) as c:
        for _ in range(6):
            await check_url(url)
            async with c.stream("GET", url, params=params) as r:
                params = None
                if r.is_redirect and r.headers.get("location"):
                    url = urljoin(str(r.url), r.headers["location"])
                    continue
                buf = bytearray()
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    if len(buf) > max_bytes:
                        raise EvrenError(f"indirilen içerik {max_bytes // (1024 * 1024)}MB sınırını aşıyor")
                r._content = bytes(buf)
                return r
    raise EvrenError("çok fazla yönlendirme")


# ------------------------------------------------------------------ her kaynaktan metin

TEXT_EXT = {".txt", ".md", ".csv", ".tsv", ".json", ".py", ".js", ".ts", ".html", ".xml", ".yaml", ".yml",
            ".srt", ".vtt", ".log", ".sql", ".go", ".rs", ".java", ".c", ".cpp", ".h", ".sh", ".toml", ".ini"}


def _pdf_text(data: bytes, max_pages: int = 300) -> str:
    import io
    from pypdf import PdfReader
    rd = PdfReader(io.BytesIO(data))
    return "\n\n".join(f"[sayfa {i + 1}] " + (p.extract_text() or "") for i, p in enumerate(rd.pages[:max_pages]))


def _docx_text(data: bytes) -> str:
    import io
    import docx
    d = docx.Document(io.BytesIO(data))
    parts = [p.text for p in d.paragraphs]
    for t in d.tables:
        for row in t.rows:
            parts.append(" | ".join(c.text for c in row.cells))
    return "\n".join(parts)


def _pptx_text(data: bytes) -> str:
    import io
    from pptx import Presentation
    out = []
    for i, s in enumerate(Presentation(io.BytesIO(data)).slides, 1):
        out.append(f"[slayt {i}] " + " / ".join(sh.text_frame.text for sh in s.shapes if sh.has_text_frame))
    return "\n".join(out)


async def ocr_bytes(data: bytes, mime: str) -> str:
    ext = mimetypes.guess_extension(mime) or ".bin"
    r = await api().post("/ocr", data={"model": "dots-ocr", "layout": "false"}, files={"file": (f"doc{ext}", data, mime)})
    if r.status_code >= 400:
        raise EvrenError(f"ocr HTTP {r.status_code}: {r.text[:300]}")
    d = r.json()
    return d.get("text", "") if isinstance(d, dict) else str(d)


async def read_any(src: str, limit: int = 400_000) -> dict:
    """Yol / URL / data: URI / düz metin -> {"title", "text", "kind"}. PDF, DOCX, PPTX, HTML, görsel (OCR), ses (ASR)."""
    s = src.strip()
    if not s.startswith(("http://", "https://", "data:")) and not re.fullmatch(r"[\w./~-]+\.[A-Za-z0-9]{1,6}", s):
        return {"kind": "text", "title": s[:60], "text": s[:limit]}
    if s.startswith(("http://", "https://")):
        r = await safe_get(s)
        data, mime, name = r.content, r.headers.get("content-type", "").split(";")[0], s
    else:
        data, mime = await load_media(s)
        name = s if not s.startswith("data:") else "veri"
    ext = Path(urlsplit(name).path).suffix.lower()
    if mime == "application/pdf" or ext == ".pdf":
        text = _pdf_text(data)
        if len(text.strip()) < 50 * max(1, text.count("[sayfa")):  # taranmış PDF -> OCR
            text = await ocr_bytes(data, "application/pdf")
        kind = "pdf"
    elif ext == ".docx" or "wordprocessingml" in mime:
        text, kind = _docx_text(data), "docx"
    elif ext == ".pptx" or "presentationml" in mime:
        text, kind = _pptx_text(data), "pptx"
    elif mime.startswith("image/"):
        text, kind = await ocr_bytes(data, mime), "image"
    elif mime.startswith(("audio/", "video/")):
        r = await api().post("/audio/transcriptions", data={"model": "qwen3-asr-1.7b", "response_format": "text"},
                             files={"file": ("audio", data, mime)})
        if r.status_code >= 400:
            raise EvrenError(f"asr HTTP {r.status_code}: {r.text[:300]}")
        text, kind = r.text, "audio"
    elif mime == "text/html" or ext in (".html", ".htm") or (s.startswith("http") and ext not in TEXT_EXT):
        import trafilatura
        html = data.decode("utf-8", errors="replace")
        text = trafilatura.extract(html, url=s, include_tables=True, favor_recall=True) or ""
        kind = "page"
    else:
        text, kind = data.decode("utf-8", errors="replace"), "text"
    return {"kind": kind, "title": Path(urlsplit(name).path).name or name[:60], "text": text[:limit]}


# ------------------------------------------------------------------ yazı üretimi (ortak)

async def write(system: str, user: Any, max_tokens: int = 4000, model: str = "evren-router",
                profile: str | None = None, json_mode: bool = False, timeout: str = "90") -> tuple[str, str]:
    """Düşünme kapalı yazı üretimi; boş cevapta başka modelle bir kez daha dener."""
    headers = {"X-Router-Candidate-Timeout": timeout}
    if profile:
        headers["X-Router-Profile"] = profile
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    payload: dict[str, Any] = {"model": model, "max_tokens": max_tokens, "thinking": False, "messages": msgs}
    if json_mode:
        payload["response_format"] = {"type": "json_object"}
    try:
        data, h = await post_json("/chat/completions", payload, headers=headers)
    except EvrenError as e:
        if "HTTP 503" not in str(e) and "HTTP 429" not in str(e):
            raise
        await asyncio.sleep(8)  # filo dolu: kısa bekleyip bir kez daha
        data, h = await post_json("/chat/completions", payload, headers=headers)
    text, used = message_text(data).strip(), h.get("x-router-model") or data.get("model", model)
    if not text:
        alt = "deepseek-v4.1-flash" if used != "deepseek-v4.1-flash" else "qwen3.8-flash-next"
        payload.update(model=alt, max_tokens=max_tokens + 3000)
        data, _ = await post_json("/chat/completions", payload)
        text, used = message_text(data).strip(), alt
    if not text:
        raise EvrenError("model boş cevap döndü, tekrar deneyin")
    return text, used


def parse_json(text: str) -> Any:
    import json
    import re
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.+?)```", t, re.S)
    if m:
        t = m.group(1)
    start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=0)
    return json.loads(t[start:t.rfind("}" if t[start] == "{" else "]") + 1])
