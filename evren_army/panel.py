"""Admin panel: manage per-person tokens. Served only on the tailnet via `tailscale serve`,
which injects Tailscale-User-Login; only logins in PANEL_ADMINS are allowed."""
from __future__ import annotations

import asyncio
import os
import sqlite3
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse

from . import auth, config
from .mcp.squads import SQUADS

ADMINS = {x.strip().lower() for x in os.environ.get("PANEL_ADMINS", "").split(",") if x.strip()}
PUBLIC_MCP = os.environ.get("PUBLIC_MCP_URL", "https://evren-mcp.example.com")
PUBLIC_ROUTER = os.environ.get("PUBLIC_ROUTER_URL", "https://evren-router.example.com")
ROUTER_ROOT = config.ROUTER_URL.removesuffix("/v1")

# Used until the EVREN key is set and /v1/models answers.
KNOWN_MODELS = ["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next", "gemma-4-31b", "qwen3-vl-30b",
                "qwen3-embedding-8b", "qwen3-reranker-8b", "qwen3-guard-4b", "laya", "clef", "dots-ocr",
                "deepseek-ocr-2", "qwen3-asr-1.7b", "voxcpm2"]

app = FastAPI(title="EVREN Ordusu Paneli", docs_url=None, redoc_url=None, openapi_url=None)


@app.middleware("http")
async def tailnet_admin_only(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    login = request.headers.get("tailscale-user-login", "").lower()
    if not login or login not in ADMINS:
        return JSONResponse({"error": "Bu panel yalnız tailnet'teki yöneticilere açık", "login": login or None}, 403)
    if request.method not in ("GET", "HEAD") and request.headers.get("x-panel") != "1":
        return JSONResponse({"error": "csrf"}, 403)
    request.state.actor = login
    return await call_next(request)


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/", response_class=HTMLResponse)
async def index():
    return (Path(__file__).parent / "panel.html").read_text(encoding="utf-8")


async def _router(path: str, **kw):
    async with httpx.AsyncClient(timeout=15) as c:
        r = await c.get(path, headers={"Authorization": f"Bearer {config.ARMY_TOKEN}"}, **kw)
        return r.json() if r.headers.get("content-type", "").startswith("application/json") else {"status": r.status_code}


@app.get("/api/meta")
async def meta(request: Request):
    models, quota, stats = await asyncio.gather(
        _router(f"{config.ROUTER_URL}/models"), _router(f"{config.ROUTER_URL}/quota"),
        _router(f"{ROUTER_ROOT}/router/stats"), return_exceptions=True)
    model_ids = [m["id"] for m in (models.get("data", []) if isinstance(models, dict) else [])
                 if m["id"] not in config.VIRTUAL_MODELS] or KNOWN_MODELS
    return {"actor": request.state.actor, "models": model_ids, "squads": list(SQUADS),
            "profiles": auth.PROFILES, "public_mcp": PUBLIC_MCP, "public_router": PUBLIC_ROUTER,
            "evren_key_set": bool(config.EVREN_API_KEY),
            "quota": quota if isinstance(quota, dict) else {"error": str(quota)},
            "stats": stats if isinstance(stats, dict) else {"error": str(stats)}}


@app.get("/api/users")
async def users():
    return auth.list_users()


@app.post("/api/users")
async def create(request: Request):
    b = await request.json()
    name = (b.get("name") or "").strip()
    if not name or len(name) > 40:
        raise HTTPException(400, "isim gerekli (en fazla 40 karakter)")
    try:
        user, token = auth.create_user(request.state.actor, name, **{k: b[k] for k in auth.EDITABLE if k in b})
    except sqlite3.IntegrityError:
        raise HTTPException(409, "bu isimde kullanıcı var")
    return {"user": user, "token": token}


@app.patch("/api/users/{uid}")
async def update(uid: int, request: Request):
    try:
        return auth.update_user(request.state.actor, uid, await request.json())
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.post("/api/users/{uid}/rotate")
async def rotate(uid: int, request: Request):
    return {"token": auth.rotate_token(request.state.actor, uid)}


@app.delete("/api/users/{uid}")
async def delete(uid: int, request: Request):
    auth.delete_user(request.state.actor, uid)
    return {"ok": True}


@app.get("/api/usage")
async def usage(days: int = 14):
    return auth.usage_series(min(max(days, 1), 90))


@app.get("/api/audit")
async def audit():
    return auth.audit_log()


@app.get("/api/settings")
async def settings():
    from . import mood
    return auth.get_settings() | {"default_reply": mood.REPLY, "env_enabled": mood.ENABLED}


@app.put("/api/settings")
async def put_settings(request: Request):
    return auth.set_settings(request.state.actor, await request.json())


@app.get("/api/mood")
async def mood_events():
    return auth.mood_events()


@app.post("/api/users/{uid}/reset-kindness")
async def reset_kindness(uid: int, request: Request):
    auth.reset_kindness(request.state.actor, uid)
    return {"ok": True}
