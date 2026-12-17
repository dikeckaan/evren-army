"""Admin panel: manage per-person tokens. Served on the tailnet via `tailscale serve`, which
injects Tailscale-User-Login, and optionally behind Cloudflare Access (tunnel), whose signed
Cf-Access-Jwt-Assertion is verified. Tailscale logins must be in PANEL_ADMINS; on the Access
path the Access policy (owner + Pocket ID group app-evren) decides who gets in."""
from __future__ import annotations

import asyncio
import time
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
                "deepseek-ocr-2", "qwen3-asr-1.7b", "voxcpm2", "evren-refuseless"]

app = FastAPI(title="EVREN Ordusu Paneli", docs_url=None, redoc_url=None, openapi_url=None)


def _load_cf_access() -> dict:
    """Cloudflare Access settings: env CF_ACCESS_TEAM_DOMAIN/CF_ACCESS_AUD, else /data/cf_access.json."""
    team, aud = os.environ.get("CF_ACCESS_TEAM_DOMAIN", ""), os.environ.get("CF_ACCESS_AUD", "")
    if not (team and aud):
        try:
            import json
            d = json.loads(Path("/data/cf_access.json").read_text())
            team, aud = d.get("team_domain", ""), d.get("aud", "")
        except (OSError, ValueError):
            pass
    return {"team": team, "aud": aud}


CF_ACCESS = _load_cf_access()
_jwks = None


def _cf_access_email(token: str) -> str:
    """Verify a Cloudflare Access JWT (signature, audience, issuer, expiry); return its email or ''."""
    global _jwks
    if not (token and CF_ACCESS["team"] and CF_ACCESS["aud"]):
        return ""
    import jwt
    if _jwks is None:
        _jwks = jwt.PyJWKClient(f"https://{CF_ACCESS['team']}/cdn-cgi/access/certs", cache_keys=True, lifespan=3600)
    try:
        key = _jwks.get_signing_key_from_jwt(token).key
        claims = jwt.decode(token, key, algorithms=["RS256"], audience=CF_ACCESS["aud"],
                            issuer=f"https://{CF_ACCESS['team']}", options={"require": ["exp", "iat", "aud", "iss"]})
    except Exception:
        return ""
    return str(claims.get("email", "")).lower()


@app.middleware("http")
async def tailnet_admin_only(request: Request, call_next):
    if request.url.path == "/health":
        return await call_next(request)
    if request.headers.get("cf-connecting-ip") or request.headers.get("cf-access-jwt-assertion"):
        # Came through the Cloudflare tunnel: trust only a verified Access JWT, never Tailscale headers.
        # Access policies decide who may open this app (owner + the Pocket ID group app-evren), so a
        # valid token for this app's audience is the authorization; PANEL_ADMINS is not consulted here.
        login = await asyncio.to_thread(_cf_access_email, request.headers.get("cf-access-jwt-assertion", ""))
        allowed = bool(login)
    else:
        login = request.headers.get("tailscale-user-login", "").lower()
        allowed = bool(login) and login in ADMINS
    if not allowed:
        return JSONResponse({"error": "Bu panel yalnız yöneticilere açık (Tailscale veya Cloudflare Access)", "login": login or None}, 403)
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


@app.post("/api/playground")
async def playground(request: Request):
    """Deneme alanı: router kararı + üslup ölçümü + gerçek cevap (yönetici token'ıyla)."""
    b = await request.json()
    prompt, model = str(b.get("prompt", "")).strip(), b.get("model") or "evren-router"
    if not prompt:
        raise HTTPException(400, "prompt boş")
    msgs = [{"role": "user", "content": prompt}]
    H = {"Authorization": f"Bearer {config.ARMY_TOKEN}"}
    out: dict = {"model_requested": model}
    async with httpx.AsyncClient(timeout=300) as c:
        async def explain():
            if model in config.VIRTUAL_MODELS:
                r = await c.post(f"{ROUTER_ROOT}/router/explain", json={"model": model, "messages": msgs}, headers=H)
                return r.json()
        async def moodchk():
            r = await c.post(f"{ROUTER_ROOT}/router/mood-check", json={"text": prompt}, headers=H)
            return r.json()
        async def run():
            if not b.get("run", True):
                return None
            t0 = time.time()
            r = await c.post(f"{config.ROUTER_URL}/chat/completions", headers=H, json={
                "model": model, "messages": msgs, "max_tokens": int(b.get("max_tokens", 1500))})
            d = r.json()
            return {"status": r.status_code, "ms": int((time.time() - t0) * 1000),
                    "model": r.headers.get("x-router-model"), "reason": r.headers.get("x-router-reason"),
                    "tried": r.headers.get("x-router-tried"),
                    "text": (d.get("choices") or [{}])[0].get("message", {}).get("content") if r.status_code == 200 else d,
                    "usage": d.get("usage")}
        ex, md, rn = await asyncio.gather(explain(), moodchk(), run(), return_exceptions=True)
    for k, v in (("route", ex), ("mood", md), ("answer", rn)):
        out[k] = {"error": str(v)} if isinstance(v, Exception) else v
    return out


@app.get("/api/meta")
async def meta(request: Request):
    models, quota, stats = await asyncio.gather(
        _router(f"{config.ROUTER_URL}/models"), _router(f"{config.ROUTER_URL}/quota"),
        _router(f"{ROUTER_ROOT}/router/stats"), return_exceptions=True)
    model_ids = [m["id"] for m in (models.get("data", []) if isinstance(models, dict) else [])
                 if m["id"] not in config.VIRTUAL_MODELS] or KNOWN_MODELS
    return {"actor": request.state.actor, "models": model_ids, "squads": list(SQUADS),
            "profiles": auth.PROFILES, "public_mcp": PUBLIC_MCP, "public_router": PUBLIC_ROUTER,
            "evren_key_set": auth.default_key_info()["set"], "default_key": auth.default_key_info(),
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
    return auth.get_settings() | {"default_reply": mood.REPLY, "default_cooldown_reply": mood.COOLDOWN_REPLY,
                                 "env_enabled": mood.ENABLED}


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


# ------------------------------------------------------------------ EVREN keys + terms

async def _evren(method: str, path: str, key: str, **kw):
    async with httpx.AsyncClient(base_url=config.EVREN_BASE_URL, timeout=20) as c:
        r = await c.request(method, path, headers={"Authorization": f"Bearer {key}"}, **kw)
        try:
            body = r.json()
        except ValueError:
            body = {"raw": r.text[:300]}
        return r.status_code, body


async def _check_key(key: str) -> dict:
    """Validate a key and report its terms status."""
    st, body = await _evren("GET", "/terms/status", key)
    if st == 401:
        raise HTTPException(400, "EVREN anahtarı geçersiz (401). evren_llm_ ile başladığından emin ol.")
    if st >= 400:
        raise HTTPException(502, f"EVREN yanıtı {st}: {body}")
    return body


def _key_for(target: str) -> str:
    if target == "default":
        key, _ = auth.default_evren_key()
    else:
        key = auth.user_evren_key(int(target))
    if not key:
        raise HTTPException(404, "bu hedef için anahtar yok")
    return key


def _clean_key(b: dict) -> str:
    key = (b.get("key") or "").strip()
    if not key.startswith("evren_llm_"):
        raise HTTPException(400, "anahtar evren_llm_ ile başlamalı (evren_plt_ bu geçitte geçmez)")
    return key


@app.put("/api/evren-key")
async def set_default_key(request: Request):
    key = _clean_key(await request.json())
    terms = await _check_key(key)
    auth.set_default_evren_key(request.state.actor, key)
    return {"key": auth.default_key_info(), "terms": terms}


@app.delete("/api/evren-key")
async def clear_default_key(request: Request):
    auth.set_default_evren_key(request.state.actor, None)
    return {"key": auth.default_key_info()}


@app.put("/api/users/{uid}/evren-key")
async def set_user_key(uid: int, request: Request):
    key = _clean_key(await request.json())
    terms = await _check_key(key)
    return {"user": auth.set_user_evren_key(request.state.actor, uid, key), "terms": terms}


@app.delete("/api/users/{uid}/evren-key")
async def clear_user_key(uid: int, request: Request):
    return {"user": auth.set_user_evren_key(request.state.actor, uid, None)}


@app.get("/api/terms/{target}")
async def terms(target: str, text: bool = False):
    key = _key_for(target)
    st, status = await _evren("GET", "/terms/status", key)
    out = {"status": status}
    if text and st < 400 and not status.get("accepted"):
        _, t = await _evren("GET", "/terms/text", key)
        out["text"] = t.get("content", "")
        out["version"] = t.get("version", status.get("current_version"))
    return out


@app.post("/api/terms/{target}/accept")
async def accept_terms(target: str, request: Request):
    b = await request.json()
    key = _key_for(target)
    st, body = await _evren("POST", "/terms/accept", key, json={"version": int(b["version"])})
    if st >= 400:
        raise HTTPException(st, str(body))
    who = "varsayılan" if target == "default" else auth.get_user(int(target))["name"]
    auth.audit(request.state.actor, "terms_accept", who, f"v{b['version']}")
    return body
