"""Helpers shared by all MCP squads: router client and media loading."""
from __future__ import annotations

import base64
import contextvars
import mimetypes
import os
from pathlib import Path

import httpx

from .. import config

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
STDIO_TOKEN = os.environ.get("EVREN_ARMY_TOKEN") or config.ARMY_TOKEN


async def _auth_hook(request: httpx.Request) -> None:
    request.headers["Authorization"] = f"Bearer {CALLER_TOKEN.get() or STDIO_TOKEN}"


def api() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(
            base_url=config.ROUTER_URL,
            timeout=httpx.Timeout(600, connect=15),
            event_hooks={"request": [_auth_hook]},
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


def _safe_path(p: str) -> Path:
    path = Path(p)
    if not path.is_absolute():
        path = DATA / path
    path = path.resolve()
    if not path.is_relative_to(DATA.resolve()):
        raise EvrenError(f"dosya {DATA} altında olmalı (sunucuda {HOST_DATA_HINT}/inbox içine koyun): {p}")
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
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as c:
            r = await c.get(src)
            r.raise_for_status()
            if len(r.content) > MAX_MEDIA:
                raise EvrenError("indirilen dosya 50MB sınırını aşıyor")
            mime = r.headers.get("content-type", "").split(";")[0] or mimetypes.guess_type(src)[0] or "application/octet-stream"
            return r.content, mime
    path = _safe_path(src)
    return path.read_bytes(), mimetypes.guess_type(path.name)[0] or "application/octet-stream"


async def to_data_uri(src: str) -> str:
    if src.startswith("data:"):
        return src
    data, mime = await load_media(src)
    return f"data:{mime};base64,{base64.b64encode(data).decode()}"


def out_path(prefix: str, ext: str) -> Path:
    import time
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT / f"{prefix}-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(2).hex()}.{ext}"


def host_hint(p: Path) -> str:
    return str(p).replace(str(DATA), HOST_DATA_HINT, 1)


def message_text(resp: dict) -> str:
    msg = resp["choices"][0]["message"]
    return msg.get("content") or ""
