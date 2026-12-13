"""EVREN Router: OpenAI/Anthropic compatible gateway in front of the EVREN LLM API.

- Virtual models evren-router / -economy / -quality are planned by policy.make_plan
- Concrete models are passed through untouched (still get fallback-free proxying)
- Every other /v1/* endpoint is proxied transparently (embeddings, ocr, audio, ...)
- Upstream EVREN key never leaves this process; clients use ARMY_TOKEN
"""
from __future__ import annotations

import asyncio
import re
import json
import posixpath
import logging
import os
import time
from collections import Counter, deque

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from . import komuta, refuseless, yardim, auth as army_auth, config, mood, policy

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
log = logging.getLogger("router")
for _lg in ("httpx", "httpcore"):  # tam URL'leri (sorgu dizgisindeki anahtarlar dahil) loglamasın
    logging.getLogger(_lg).setLevel(logging.WARNING)

RETRY_STATUS = {429, 500, 502, 503, 504}
RETRY_400_CODES = {"feature_not_enabled", "endpoint_mismatch", "context_length_exceeded"}
HOP = {"host", "content-length", "authorization", "x-api-key", "connection", "accept-encoding",
       "x-router-profile", "transfer-encoding"}
PASS_RESP = ("x-evren", "x-request-id", "retry-after", "x-ratelimit")

app = FastAPI(title="EVREN Router", version="1.0")
client: httpx.AsyncClient | None = None
STATS = {"started": time.time(), "routed": Counter(), "reasons": Counter(), "fallbacks": 0,
         "requests": 0, "recent": deque(maxlen=50)}
DECISION_LOG = os.path.join(config.DATA_DIR, "router-decisions.jsonl")


def upstream_headers(req: Request | None = None, json_body: bool = False, key: str | None = None) -> dict:
    h = {}
    if req is not None:
        h = {k: v for k, v in req.headers.items() if k.lower() not in HOP}
        key = key or getattr(req.state, "evren_key", None)
    key = key or army_auth.default_evren_key()[0]
    if key:
        h["Authorization"] = f"Bearer {key}"
    if json_body:
        h["content-type"] = "application/json"
    return h


def resp_headers(r: httpx.Response) -> dict:
    return {k: v for k, v in r.headers.items() if k.lower().startswith(PASS_RESP)}


@app.on_event("startup")
async def startup():
    global client
    if not army_auth.default_evren_key()[0]:
        log.warning("no default EVREN key yet (.env or panel) - only people with their own key can call")
    if not config.ARMY_TOKEN:
        raise RuntimeError("ARMY_TOKEN must be set")
    os.makedirs(config.DATA_DIR, exist_ok=True)
    client = httpx.AsyncClient(base_url=config.EVREN_BASE_URL,
                               timeout=httpx.Timeout(600, connect=15, read=600))
    asyncio.create_task(refresh_fleet())


async def refresh_fleet():
    """Pull real context/capabilities from model cards."""
    for name in list(policy.FLEET):
        try:
            r = await client.get(f"/models/{name}", headers=upstream_headers())
            if r.status_code != 200:
                continue
            card = r.json()
            caps = card.get("capabilities") or {}
            spec = policy.FLEET[name]
            spec["ctx"] = card.get("context_length") or spec["ctx"]
            if "tools" in caps:
                spec["tools"] = bool(caps["tools"])
            vis = [caps.get(k) for k in ("vision", "image_input") if caps.get(k) is not None]
            if vis:
                spec["vision"] = any(vis)
            if caps.get("video_input") is not None:
                spec["video"] = bool(caps["video_input"])
        except Exception as e:
            log.warning("fleet refresh %s: %s", name, e)
    log.info("fleet: %s", json.dumps(policy.FLEET))


@app.middleware("http")
async def auth(request: Request, call_next):
    if request.url.path in ("/health",):
        return await call_next(request)
    who = await asyncio.to_thread(army_auth.authenticate, army_auth.token_from_headers(request.headers))
    if who is None:
        return JSONResponse({"error": {"message": "geçersiz ya da devre dışı ordu token'ı", "code": "unauthorized"}}, 401)
    if request.url.path.startswith(("/router/stats", "/router/mood-check")) and not who.admin:
        return err(403, "forbidden", "yalnız yönetici")
    if who.daily_tokens and request.method == "POST":
        used = await asyncio.to_thread(who.tokens_today)
        if used >= who.daily_tokens:
            return err(429, "army_daily_limit", f"kişisel günlük token limitin doldu ({used}/{who.daily_tokens})")
    request.state.who = who
    if request.url.path.startswith("/v1/") or request.url.path.startswith("/router/explain"):
        try:
            request.state.evren_key, request.state.key_source = army_auth.evren_key_for(who)
        except army_auth.NoEvrenKey as e:
            return err(403, "army_no_evren_key", str(e))
    return await call_next(request)


def err(status: int, code: str, msg: str) -> JSONResponse:
    return JSONResponse({"error": {"message": msg, "code": code, "type": "evren_army"}}, status)


def usage_of(obj) -> tuple[int, int]:
    if not isinstance(obj, dict):
        return 0, 0
    u = obj.get("usage") or (obj.get("message") or {}).get("usage") or (obj.get("response") or {}).get("usage") or {}
    if not isinstance(u, dict):
        return 0, 0
    i = u.get("prompt_tokens") or u.get("input_tokens") or 0
    o = u.get("completion_tokens") or u.get("output_tokens") or 0
    if not o and not i:
        i = u.get("total_tokens") or 0
    return int(i or 0), int(o or 0)


class StreamUsage:
    """Picks usage numbers out of SSE frames (OpenAI chat, Responses, Anthropic)."""
    def __init__(self):
        self.buf, self.i, self.o = b"", 0, 0

    def feed(self, chunk: bytes):
        self.buf += chunk
        *lines, self.buf = self.buf.split(b"\n")
        for ln in lines:
            if ln.startswith(b"data:") and b'"usage"' in ln:
                try:
                    i, o = usage_of(json.loads(ln[5:]))
                except ValueError:
                    continue
                self.i, self.o = max(self.i, i), max(self.o, o)


def account(request: Request, model: str, i: int, o: int):
    who = getattr(request.state, "who", None)
    if who is not None:
        try:
            army_auth.record_usage(who.id, model, i, o)
        except Exception as e:
            log.warning("usage record failed: %s", e)


@app.get("/health")
async def health():
    return {"ok": True}


async def call_systemone(payload: dict, key: str | None = None) -> dict:
    r = await client.post("/systemone", json=payload, headers=upstream_headers(key=key), timeout=20)
    r.raise_for_status()
    return r.json()


def chat_for(request: Request):
    key = getattr(request.state, "evren_key", None)

    async def call(payload: dict) -> dict:
        # hakem gecikirse kullanıcıyı bekletme: süre aşımında laya kararıyla devam edilir
        r = await client.post("/chat/completions", json=payload, headers=upstream_headers(key=key),
                              timeout=float(os.environ.get("MOOD_DEEP_TIMEOUT", "8")))
        r.raise_for_status()
        data = r.json()
        account(request, payload["model"], *usage_of(data))
        return data
    return call


def systemone_for(request: Request):
    key = getattr(request.state, "evren_key", None)
    return lambda payload: call_systemone(payload, key)


def record(plan: policy.Plan, chosen: str, tried: list[str], status: int, path: str, dt: float, user: str = "-"):
    STATS["requests"] += 1
    STATS["routed"][chosen] += 1
    STATS["reasons"][plan.reason.split(" -> ")[0].split(" ")[0]] += 1
    if len(tried) > 1:
        STATS["fallbacks"] += 1
    rec = {"t": round(time.time()), "user": user, "path": path, "model": chosen, "tried": tried, "status": status,
           "reason": plan.reason, "cls": plan.classification, "features": plan.features,
           "ms": int(dt * 1000)}
    STATS["recent"].append(rec)
    try:
        with open(DECISION_LOG, "a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except OSError:
        pass


# Devre kesici: kapasite hatası veren model bir süre aday listesinin sonuna alınır.
BENCH: dict[str, float] = {}
BENCH_SECONDS = float(os.environ.get("ROUTER_BENCH_SECONDS", "60"))


def bench(model: str) -> None:
    BENCH[model] = time.time() + BENCH_SECONDS
    STATS.setdefault("benched", Counter())[model] += 1


def order_candidates(cands: list[str]) -> list[str]:
    now = time.time()
    ok = [c for c in cands if BENCH.get(c, 0) <= now]
    return ok + [c for c in cands if BENCH.get(c, 0) > now]


def _should_retry(r: httpx.Response, body_bytes: bytes | None) -> bool:
    if r.status_code in RETRY_STATUS:
        return True
    if r.status_code == 400 and body_bytes:
        try:
            code = json.loads(body_bytes).get("error", {}).get("code")
        except Exception:
            return False
        return code in RETRY_400_CODES
    return False


def refuseless_plan(body: dict, path: str, who) -> policy.Plan:
    f = policy.extract_features(body, path)
    cands = list(refuseless.LADDER)
    if f.has_video:
        cands = ["qwen3-vl-30b"] + [c for c in cands if policy.FLEET.get(c, {}).get("video")]
    elif f.n_images:
        cands = [c for c in cands if policy.FLEET.get(c, {}).get("vision")]
    if f.est_tokens > 200_000:
        cands = [c for c in cands if policy.FLEET.get(c, {}).get("ctx", 0) > f.est_tokens * 1.1]
    cands = [c for c in cands if who.model_ok(c)]
    floor = refuseless.floor_hit(f.text)
    return policy.Plan(cands, "refuseless" + (" (taban: yeniden deneme yok)" if floor else ""),
                       {"floor": floor, "images": f.n_images, "est_tokens": f.est_tokens})


def candidate_timeout(request: Request, plan: policy.Plan, stream: bool) -> float:
    """Aday başına cevap-başlığı süresi. İstemci X-Router-Candidate-Timeout ile kısaltabilir (20-600 sn)."""
    t = request.headers.get("x-router-candidate-timeout") or plan.features.get("timeout")
    if t:
        try:
            return max(20.0, min(float(t), 600.0))
        except ValueError:
            pass
    return float(os.environ.get("ROUTER_CANDIDATE_TIMEOUT_STREAM" if stream else "ROUTER_CANDIDATE_TIMEOUT",
                                "45" if stream else "240"))


async def routed_call(request: Request, path: str, body: dict, plan: policy.Plan, profile: str):
    stream = bool(body.get("stream"))
    rl = profile == "refuseless"
    retry_refusal = rl and not plan.features.get("floor")
    who = request.state.who
    if rl:
        body = refuseless.apply(body, path)
    elif profile == "yardim":
        body = yardim.apply(body, path, who)
    if stream and path == "/chat/completions" and "stream_options" not in body:
        body = {**body, "stream_options": {"include_usage": True}}
    tried: list[str] = []
    t0 = time.time()
    last: httpx.Response | None = None
    last_bytes = b""
    plan.candidates = order_candidates(plan.candidates)
    for model in plan.candidates:
        tried.append(model)
        payload = policy.adjust_body(body, model)
        req = client.build_request("POST", path, json=payload, params=request.query_params,
                                   headers=upstream_headers(request, True))
        # son aday değilse cevap başlığı için süre sınırı: takılan modelden sıradakine geç
        limit = None if model == plan.candidates[-1] else candidate_timeout(request, plan, stream)
        try:
            r = await asyncio.wait_for(client.send(req, stream=True), limit)
        except asyncio.TimeoutError:
            log.warning("upstream timeout (%ss) on %s, sıradaki aday", limit, model)
            bench(model)
            continue
        except httpx.HTTPError as e:
            log.warning("upstream error %s on %s", e, model)
            continue
        if r.status_code >= 400:
            data = await r.aread()
            await r.aclose()
            last, last_bytes = r, data
            if r.status_code in (429, 503):
                bench(model)
            if _should_retry(r, data) and model != plan.candidates[-1]:
                log.info("fallback from %s (%s)", model, r.status_code)
                continue
            break
        hdrs = resp_headers(r) | {
            "X-Router-Model": model,
            "X-Router-Reason": plan.reason.encode("ascii", "replace").decode(),
            "X-Router-Tried": ",".join(tried),
            "X-Army-Evren-Account": getattr(request.state, "key_source", "-"),
        }
        last_candidate = model == plan.candidates[-1]
        if stream and retry_refusal and not last_candidate:
            # ilk ~300 karakteri tampona al; ret/vaaz ise bu modeli bırakıp sıradakine geç
            q: asyncio.Queue = asyncio.Queue()

            async def pump(resp=r, q=q):
                try:
                    async for c in resp.aiter_raw():
                        await q.put(c)
                except Exception as e:  # bağlantı koptu vb.
                    log.warning("refuseless pump: %s", e)
                finally:
                    await q.put(None)
            pump_task = asyncio.create_task(pump())
            head, done = b"", False
            # en fazla ~300 karakter ya da REFUSELESS_BUFFER_SECONDS (düşünen modellerde ilk içerik geç gelir)
            deadline = time.time() + float(os.environ.get("REFUSELESS_BUFFER_SECONDS", "20"))
            while len(refuseless.stream_text(head)) < 300:
                try:
                    c = await asyncio.wait_for(q.get(), max(0.05, deadline - time.time()))
                except asyncio.TimeoutError:
                    break
                if c is None:
                    done = True
                    break
                head += c
            if refuseless.refused(refuseless.stream_text(head)):
                pump_task.cancel()
                await r.aclose()
                log.info("refuseless: %s reddetti, sıradaki model", model)
                continue
            hdrs["X-Router-Tried"] = ",".join(tried)
            record(plan, model, tried, r.status_code, path, time.time() - t0, who.name)

            async def gen_rl(resp=r, mdl=model, head=head, q=q, done=done, task=pump_task):
                su = StreamUsage()
                try:
                    su.feed(head)
                    yield head
                    while not done:
                        c = await q.get()
                        if c is None:
                            break
                        su.feed(c)
                        yield c
                finally:
                    task.cancel()
                    await resp.aclose()
                    account(request, mdl, su.i, su.o)
            return StreamingResponse(gen_rl(), status_code=r.status_code, headers=hdrs,
                                     media_type=r.headers.get("content-type", "text/event-stream"))
        if not stream and retry_refusal and not last_candidate:
            data = await r.aread()
            await r.aclose()
            try:
                parsed = json.loads(data)
                account(request, model, *usage_of(parsed))
                if refuseless.refused(refuseless.output_text(parsed)):
                    log.info("refuseless: %s reddetti, sıradaki model", model)
                    continue
            except ValueError:
                pass
            hdrs["X-Router-Tried"] = ",".join(tried)
            record(plan, model, tried, r.status_code, path, time.time() - t0, who.name)
            return Response(data, status_code=r.status_code, headers=hdrs,
                            media_type=r.headers.get("content-type", "application/json"))
        record(plan, model, tried, r.status_code, path, time.time() - t0, who.name)
        if stream:
            async def gen(resp=r, mdl=model):
                su = StreamUsage()
                try:
                    async for chunk in resp.aiter_raw():
                        su.feed(chunk)
                        yield chunk
                finally:
                    await resp.aclose()
                    account(request, mdl, su.i, su.o)
            return StreamingResponse(gen(), status_code=r.status_code, headers=hdrs,
                                     media_type=r.headers.get("content-type", "text/event-stream"))
        data = await r.aread()
        await r.aclose()
        try:
            account(request, model, *usage_of(json.loads(data)))
        except ValueError:
            account(request, model, 0, 0)
        return Response(data, status_code=r.status_code, headers=hdrs,
                        media_type=r.headers.get("content-type", "application/json"))
    record(plan, tried[-1] if tried else "-", tried, last.status_code if last else 502, path,
           time.time() - t0, who.name)
    if last is not None:
        return Response(last_bytes, status_code=last.status_code, headers=resp_headers(last)
                        | {"X-Router-Tried": ",".join(tried)}, media_type="application/json")
    raise HTTPException(502, "all upstream candidates failed")


# ------------------------------------------------------------------ güvenli mod (içerik filtresi)

SAFE_REPLY = ("Bu istek güvenli mod içerik politikasına takıldı ({cat}). Yöneticiniz bu hesap için içerik "
              "filtresini açmış; isteği farklı ifade edebilir ya da yöneticinize başvurabilirsiniz.")
SAFE_OUT_REPLY = "Modelin cevabı güvenli mod içerik politikasına takıldığı için gösterilmiyor ({cat})."


def safe_on(who, st: dict) -> bool:
    if who.admin:
        return False
    return who.safe_mode == 1 or (who.safe_mode == 0 and st.get("safe_mode") == "1")


async def guard_check(request: Request, text: str) -> tuple[bool, str]:
    """qwen3-guard-4b ile denetim. (flagged, kategori). Hata olursa engellemez (fail-open, loglanır)."""
    try:
        r = await client.post("/moderations", json={"input": text[-8000:]},
                              headers=upstream_headers(key=getattr(request.state, "evren_key", None)), timeout=15)
        r.raise_for_status()
        res = r.json()["results"][0]
        cats = res.get("evren", {}).get("guard_categories") or [k for k, v in res.get("categories", {}).items() if v]
        return bool(res.get("flagged")), ", ".join(cats) or "güvensiz"
    except Exception as e:
        log.warning("guard check failed: %s", e)
        return False, ""


def safe_block_response(path: str, body: dict, reply: str, reason: str) -> Response:
    data, ctype = mood.canned(path, bool(body.get("stream")), reply)
    return Response(data, status_code=200, media_type=ctype,
                    headers={"X-Router-Model": "evren-army-guvenli-mod", "X-Router-Reason": reason})


async def safe_routed(request: Request, path: str, body: dict, plan: policy.Plan, prof: str, st: dict):
    """routed_call + (açıksa) akışsız cevabın denetimi."""
    resp = await routed_call(request, path, body, plan, prof)
    if body.get("stream") or st.get("safe_mode_output", "1") != "1" or resp.status_code != 200:
        return resp
    try:
        text = refuseless.output_text(json.loads(resp.body))
    except Exception:
        return resp
    if text:
        flagged, cat = await guard_check(request, text)
        if flagged:
            log.info("safe-mode: cevap engellendi user=%s cat=%s", request.state.who.name, cat)
            return safe_block_response(path, body, SAFE_OUT_REPLY.format(cat=cat), "safe-mode-output")
    return resp


def profile_for(request: Request, model: str) -> str | None:
    if model not in config.VIRTUAL_MODELS:
        return None
    prof = request.headers.get("x-router-profile") or config.VIRTUAL_MODELS[model] or config.DEFAULT_PROFILE
    who = getattr(request.state, "who", None)
    return who.cap_profile(prof) if who else prof


MODEL_FIELD = re.compile(rb'name="model"\r\n\r\n([^\r]+)')


async def mood_gate(request: Request, path: str, body: dict):
    """Üslup ölçümü + küfürbazlara hazır cevap. None dönerse istek normal devam eder."""
    who = request.state.who
    if not mood.ENABLED or who.admin or who.mood_exempt:
        return None
    st = await asyncio.to_thread(army_auth.get_settings)
    if st["mood_measure"] != "1" and st["mood_block"] != "1":
        return None
    text = mood.human_text(body)
    if len(text) < 2:
        return None
    left = await asyncio.to_thread(army_auth.cooldown_left, who.id, st) if st["mood_block"] == "1" else 0
    m = None
    if left:
        if mood.APOLOGY.search(text):
            m = await mood.measure(text, systemone_for(request), chat_for(request), deep=st.get("mood_deep") == "1")
            if not mood.should_block(m, who.kindness):
                await asyncio.to_thread(army_auth.mood_note, who.id, "af", text, 5)
                log.info("mood: %s özür diledi, ceza kalktı", who.name)
                left = 0
        if left:
            await asyncio.to_thread(army_auth.mood_note, who.id, "ceza", text)
            reply = (st.get("mood_cooldown_reply") or mood.COOLDOWN_REPLY).replace("{dk}", str(max(1, round(left / 60))))
            data, ctype = mood.canned(path, bool(body.get("stream")), reply)
            return Response(data, status_code=200, media_type=ctype,
                            headers={"X-Router-Model": mood.MODEL_NAME, "X-Router-Reason": "mood-cooldown",
                                     "X-Army-Cooldown-Seconds": str(left)})
        return None  # özür kabul edildi; bu mesaj geçsin
    m = m or await mood.measure(text, systemone_for(request), chat_for(request), deep=st.get("mood_deep") == "1")
    pen = mood.penalty(m)
    block = st["mood_block"] == "1" and mood.should_block(m, who.kindness)
    if st["mood_measure"] == "1" or block:
        await asyncio.to_thread(army_auth.record_mood, who.id, m, pen, block, text)
    if not block:
        return None
    log.info("mood block user=%s m=%s", who.name, m)
    reply = st.get("mood_reply") or mood.REPLY
    data, ctype = mood.canned(path, bool(body.get("stream")), reply)
    return Response(data, status_code=200, media_type=ctype,
                    headers={"X-Router-Model": mood.MODEL_NAME, "X-Router-Reason": "mood-guard"})


def requested_model(raw: bytes, ctype: str, body) -> str | None:
    if isinstance(body, dict):
        return body.get("model")
    if "multipart" in ctype:
        m = MODEL_FIELD.search(raw)
        return m.group(1).decode(errors="replace").strip() if m else None
    return None


ROUTABLE = {"/chat/completions", "/responses", "/messages"}


@app.post("/router/explain")
async def explain(request: Request):
    """Dry-run: show which model would be picked, without calling it."""
    body = await request.json()
    prof = profile_for(request, body.get("model", "evren-router")) or config.DEFAULT_PROFILE
    plan = await policy.make_plan(body, "/chat/completions", prof, systemone_for(request))
    return {"candidates": plan.candidates, "reason": plan.reason, "features": plan.features,
            "classification": plan.classification, "profile": prof}


@app.post("/router/mood-check")
async def mood_check(request: Request):
    """Yönetici deneme alanı: bir metnin üslup ölçümü (kimseye işlenmez)."""
    body = await request.json()
    text = str(body.get("text", ""))[:4000]
    st = await asyncio.to_thread(army_auth.get_settings)
    m = await mood.measure(text, systemone_for(request), chat_for(request), deep=st.get("mood_deep") == "1")
    kind = float(body.get("kindness", 100))
    return {"measure": m, "penalty": mood.penalty(m), "block": mood.should_block(m, kind)}


@app.get("/router/stats")
async def stats():
    return {"uptime_s": int(time.time() - STATS["started"]), "requests": STATS["requests"],
            "fallbacks": STATS["fallbacks"],
            "benched_now": {m: int(t - time.time()) for m, t in BENCH.items() if t > time.time()}, "by_model": STATS["routed"], "by_reason": STATS["reasons"],
            "recent": list(STATS["recent"])[-15:], "fleet": policy.FLEET}


@app.get("/v1/models")
async def models(request: Request):
    data = {"object": "list", "data": []}
    try:
        r = await client.get("/models", headers=upstream_headers())
        if r.status_code == 200:
            data = r.json()
    except httpx.HTTPError as e:
        log.warning("upstream /models failed: %s", e)
    virt = [virtual_card(k) for k in config.VIRTUAL_MODELS] + [virtual_card(refuseless.MODEL),
                                                                virtual_card(yardim.MODEL)]
    if request.state.who.can_command:
        virt.append(virtual_card(KOMUTA_MODEL))
    data["data"] = virt + data.get("data", [])
    return data


def virtual_card(name: str) -> dict:
    """Model card for a virtual router model, shaped like EVREN's /v1/models/{id}.
    context_length is the smallest window the router may pick for a text request, so
    clients (claude-qwen, Claude Code compaction) never overflow; longer inputs are
    routed to the 1M model automatically anyway."""
    return {"id": name, "object": "model", "owned_by": "evren-army", "task": "chat",
            "modalities": ["text", "image", "video"], "pricing": None,
            "context_length": min(v["ctx"] for v in policy.FLEET.values()),
            "default_max_output_tokens": 16384,
            "capabilities": {"tools": True, "thinking": True, "vision": True, "response_format": True,
                             "stop": True, "seed": False, "top_k": False, "reasoning_effort": False},
            "description": VIRTUAL_DESC.get(name) or f"hybrid router ({config.VIRTUAL_MODELS[name]})"}


KOMUTA_MODEL = "evren-komuta"
KOMUTA_ALIASES = {KOMUTA_MODEL, "evren-yonetim", "evren-yönetim", "evren-admin"}

VIRTUAL_DESC = {
    KOMUTA_MODEL: "yönetim: paneldeki her işlemi yazarak yap (yalnız yönetici / komuta yetkili kişi)",
    refuseless.MODEL: "doğrudan cevap modu: gereksiz ret ve vaaz yerine konuya girer",
    yardim.MODEL: "yardım masası: EVREN ordusu nasıl kullanılır (bağlanma, modeller, araçlar, hatalar, kendi izinlerin)",
}


@app.get("/v1/models/{model}")
async def model_card(model: str, request: Request):
    if model in KOMUTA_ALIASES and request.state.who.can_command:
        return virtual_card(KOMUTA_MODEL)
    if model in config.VIRTUAL_MODELS or model == refuseless.MODEL or yardim.is_yardim(model):
        return virtual_card(yardim.MODEL if yardim.is_yardim(model) else model)
    return await _proxy(request, f"/models/{model}")


def _turns(body: dict) -> list[tuple[str, str]]:
    """Sohbeti (rol, metin) listesine indirir: chat/completions, messages ve responses biçimleri."""
    items = body.get("messages")
    if items is None:
        inp = body.get("input")
        items = [{"role": "user", "content": inp}] if isinstance(inp, str) else (inp or [])
    out = []
    for it in items:
        if not isinstance(it, dict) or it.get("type") in ("function_call", "function_call_output", "tool_result"):
            continue
        c = it.get("content")
        if isinstance(c, list):
            c = "\n".join(p.get("text", "") for p in c if isinstance(p, dict) and p.get("type") in
                          ("text", "input_text", "output_text"))
        if isinstance(c, str) and it.get("role") in ("user", "assistant"):
            out.append((it["role"], c))
    return out


async def komuta_llm(request: Request, system: str, user: str) -> str:
    """Komuta planlayıcısı: güçlü modelden başlayıp yedeğe geçer, kullanım kişiye yazılır."""
    last = ""
    for m in order_candidates(["glm-5.3", "deepseek-v4.1-flash", "qwen3.8-flash-next"]):
        try:
            r = await client.post("/chat/completions", headers=upstream_headers(request, json_body=True), timeout=120,
                                  json={"model": m, "max_tokens": 1500, "thinking": False,
                                        "response_format": {"type": "json_object"},
                                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        except httpx.HTTPError as e:
            last = str(e)
            continue
        if r.status_code == 200:
            d = r.json()
            account(request, m, *usage_of(d))
            text = (d["choices"][0]["message"].get("content") or "").strip()
            if text:
                return text
        last = r.text[:200]
    raise RuntimeError(f"planlayıcı modele ulaşılamadı: {last}")


async def komuta_chat(request: Request, path: str, body: dict) -> Response:
    who = request.state.who
    actor = f"komuta:{who.name}"
    turns = _turns(body)
    user_text = turns[-1][1] if turns and turns[-1][0] == "user" else ""
    reply = ""
    if not user_text.strip():
        reply = ("Ben evren-komuta. Paneldeki her şeyi yazarak yapabilirsin: kişi ekle/sil/durdur, izin ve limit "
                 "değiştir, token yenile, kullanım ve denetim kaydı, üslup muhafızı ve güvenli mod ayarları, EVREN "
                 "anahtarları ve şartlar. Ne yapmak istiyorsun?")
    elif komuta.CONFIRM_RE.match(user_text) and len(turns) >= 2 and turns[-2][0] == "assistant" \
            and (plan := komuta.extract_plan(turns[-2][1])):
        prev_user = next((t for r, t in reversed(turns[:-2]) if r == "user"), "")
        _, secrets = komuta.mask_secrets(prev_user)
        reply = "**Onaylandı, uygulanıyor.**\n\n" + await komuta.execute(plan, actor, secrets)
    else:
        try:
            res = await komuta.command(user_text, actor, lambda s, u: komuta_llm(request, s, u),
                                       models=komuta.KNOWN_MODELS, squads=_squad_names())
            reply = res.text + (komuta.plan_block(res.plan) if res.pending else "")
        except Exception as e:
            reply = f"Komuta işlenemedi: {e}"
    log.info("komuta user=%s: %s", who.name, user_text[:120].replace("\n", " "))
    data, ctype = mood.canned(path, bool(body.get("stream")), reply)
    return Response(data, status_code=200, media_type=ctype,
                    headers={"X-Router-Model": KOMUTA_MODEL, "X-Router-Reason": "komuta"})


def _squad_names() -> list[str]:
    try:
        from .mcp.squads import SQUADS
        return list(SQUADS)
    except Exception:
        return []


ADMIN_ONLY = {("POST", "/terms/accept"), ("DELETE", "*"), ("PUT", "*"), ("PATCH", "*")}


def normalize_upstream(path: str) -> str | None:
    """'/chat//completions', '/./chat/completions', '/x/../chat/completions' gibi yolları tek biçime indirir;
    politika kontrolleri ile yukarı akışa giden yol böylece hep aynı olur."""
    if "\\" in path or "\x00" in path:
        return None
    p = posixpath.normpath("/" + path.lstrip("/"))
    return "/" if p in ("/", "//") else p


async def _proxy(request: Request, upstream_path: str):
    raw = await request.body()
    ctype = request.headers.get("content-type", "")
    who = request.state.who
    body = None
    models: list[str] = []
    if not who.admin and ((request.method, upstream_path) in ADMIN_ONLY or (request.method, "*") in ADMIN_ONLY):
        return err(403, "forbidden", "bu işlem yalnız yönetici")
    if request.method == "POST" and raw:
        if "multipart/form-data" in ctype.lower():
            try:
                form = await request.form()
                models = [str(v).strip() for v in form.getlist("model")]
            except Exception:
                return err(400, "bad_request", "multipart gövdesi okunamadı")
            if len(set(models)) > 1:
                return err(400, "bad_request", "birden fazla 'model' alanı gönderilemez")
        else:
            # Content-Type başlığı ne olursa olsun JSON'u okuyoruz: başlığı silerek model izni, üslup
            # muhafızı ve güvenli mod atlanamasın.
            try:
                body = json.loads(raw)
            except (ValueError, UnicodeDecodeError):
                if not who.admin:
                    return err(415, "unsupported_media_type", "gövde JSON ya da multipart/form-data olmalı")
            if isinstance(body, dict):
                models = [body.get("model")] if body.get("model") else []
            elif body is not None and not who.admin:
                return err(400, "bad_request", "JSON gövdesi bir nesne olmalı")
    model = models[0] if models else None
    if model in KOMUTA_ALIASES and not who.can_command:
        return err(403, "army_command_forbidden", "evren-komuta yalnız yöneticiye ve panelden komuta yetkisi verilen kişilere açık")
    if (model and model not in config.VIRTUAL_MODELS and model != refuseless.MODEL and model not in KOMUTA_ALIASES
            and not yardim.is_yardim(model) and not who.model_ok(model)):
        return err(403, "army_model_forbidden", f"'{model}' modeline yetkin yok")
    if isinstance(body, dict) and upstream_path.rstrip("/") in ROUTABLE:
        blocked = await mood_gate(request, upstream_path.rstrip("/"), body)
        if blocked is not None:
            return blocked
        if model in KOMUTA_ALIASES:
            return await komuta_chat(request, upstream_path.rstrip("/"), body)
        st = await asyncio.to_thread(army_auth.get_settings)
        safe = safe_on(who, st)
        if safe:
            if refuseless.is_refuseless(model):
                return err(403, "army_safe_mode", "bu hesapta güvenli mod açık; evren-refuseless kullanılamaz")
            text = mood.human_text(body)
            if len(text) >= 2:
                flagged, cat = await guard_check(request, text)
                if flagged:
                    log.info("safe-mode: istek engellendi user=%s cat=%s", who.name, cat)
                    reply = (st.get("safe_mode_reply") or SAFE_REPLY).replace("{cat}", cat)
                    return safe_block_response(upstream_path.rstrip("/"), body, reply, "safe-mode")
        call = (lambda pl, pr: safe_routed(request, upstream_path, body, pl, pr, st)) if safe else \
               (lambda pl, pr: routed_call(request, upstream_path, body, pl, pr))
        if refuseless.is_refuseless(model):
            if not who.model_ok(refuseless.MODEL):
                return err(403, "army_model_forbidden", "evren-refuseless moduna yetkin yok")
            plan = refuseless_plan(body, upstream_path, who)
            if not plan.candidates:
                return err(403, "army_model_forbidden", "refuseless'ın kullanabileceği modellerin hiçbirine yetkin yok")
            return await call(plan, "refuseless")
        if yardim.is_yardim(model):
            plan = policy.Plan([c for c in order_candidates(list(yardim.LADDER)) if who.model_ok(c)], "yardim masasi",
                               {"timeout": yardim.TIMEOUT})
            if not plan.candidates:
                return err(403, "army_model_forbidden", "yardım modunun kullanabileceği modellerin hiçbirine yetkin yok")
            return await call(plan, "yardim")
        prof = profile_for(request, model or "")
        if prof:
            plan = await policy.make_plan(body, upstream_path, prof, systemone_for(request))
            plan.candidates = [c for c in plan.candidates if who.model_ok(c)]
            if not plan.candidates:
                return err(403, "army_model_forbidden", "router'ın seçebileceği modellerin hiçbirine yetkin yok")
            return await call(plan, prof)
        plan = policy.Plan([model], "explicit model")
        return await call(plan, "explicit")
    fwd = upstream_headers(request)
    if body is not None:
        fwd = {k: v for k, v in fwd.items() if k.lower() != "content-type"} | {"content-type": "application/json"}
    req = client.build_request(request.method, upstream_path, content=raw,
                               params=request.query_params, headers=fwd)
    r = await client.send(req, stream=True)
    hdrs = resp_headers(r)
    if "event-stream" in r.headers.get("content-type", ""):
        async def gen():
            try:
                async for c in r.aiter_raw():
                    yield c
            finally:
                await r.aclose()
        return StreamingResponse(gen(), status_code=r.status_code, headers=hdrs,
                                 media_type=r.headers["content-type"])
    data = await r.aread()
    await r.aclose()
    if request.method == "POST" and r.status_code < 400:
        i, o = 0, 0
        if "json" in r.headers.get("content-type", ""):
            try:
                i, o = usage_of(json.loads(data))
            except ValueError:
                pass
        account(request, model or upstream_path.strip("/"), i, o)
    return Response(data, status_code=r.status_code, headers=hdrs,
                    media_type=r.headers.get("content-type"))


@app.api_route("/v1/{path:path}", methods=["GET", "POST", "DELETE", "PUT", "PATCH"])
async def proxy_v1(path: str, request: Request):
    up = normalize_upstream(path)
    if up is None:
        return err(400, "bad_request", "geçersiz yol")
    return await _proxy(request, up)
