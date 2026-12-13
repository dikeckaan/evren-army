"""Entry point.

stdio (one squad):    python -m evren_army.mcp.run beyin
stdio (whole army):   python -m evren_army.mcp.run ordu
HTTP (all squads):    python -m evren_army.mcp.run --http   ->  /<squad>/mcp and /ordu/mcp
"""
from __future__ import annotations

import argparse
import contextlib
import hmac
import os

from mcp.server.fastmcp import FastMCP

from .. import config
from .squads import SQUADS

ARMY_INSTRUCTIONS = (
    "EVREN MCP ordusu: yurt içi EVREN LLM filosuna (glm-5.3, deepseek-v4.1-flash, qwen3.8-flash-next, "
    "gemma-4-31b, qwen3-vl-30b, OCR, ASR, TTS, gömme, rerank, laya/clef karar, guard) erişim. "
    "Dosya girdileri sunucudaki /data altında (ör. inbox/x.pdf), http(s) URL veya data: URI olabilir."
)


def build(name: str, http: bool = False) -> FastMCP:
    kw = {}
    if http:
        kw = dict(stateless_http=True, streamable_http_path="/mcp")
        try:
            from mcp.server.transport_security import TransportSecuritySettings
            # Auth is enforced by our bearer middleware; host header varies behind tunnels.
            kw["transport_security"] = TransportSecuritySettings(enable_dns_rebinding_protection=False)
        except ImportError:
            pass
    if name == "ordu":
        m = FastMCP("evren-ordu", instructions=ARMY_INSTRUCTIONS, **kw)
        for _, (_, reg) in SQUADS.items():
            reg(m)
        return m
    desc, reg = SQUADS[name]
    m = FastMCP(f"evren-{name}", instructions=f"{desc}. {ARMY_INSTRUCTIONS}", **kw)
    reg(m)
    return m


def http_app():
    from starlette.applications import Starlette
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.responses import JSONResponse, PlainTextResponse
    from starlette.routing import Mount, Route

    servers = {n: build(n, http=True) for n in [*SQUADS, "ordu"]}

    class Bearer(BaseHTTPMiddleware):
        async def dispatch(self, request, call_next):
            if request.url.path == "/health":
                return await call_next(request)
            tok = request.headers.get("authorization", "").removeprefix("Bearer ").strip()
            if not config.ARMY_TOKEN or not hmac.compare_digest(tok.encode(), config.ARMY_TOKEN.encode()):
                return JSONResponse({"error": "unauthorized"}, status_code=401)
            return await call_next(request)

    @contextlib.asynccontextmanager
    async def lifespan(app):
        async with contextlib.AsyncExitStack() as stack:
            for s in servers.values():
                await stack.enter_async_context(s.session_manager.run())
            yield

    routes = [Route("/health", lambda r: PlainTextResponse("ok"))]
    routes += [Mount(f"/{n}", app=s.streamable_http_app()) for n, s in servers.items()]
    app = Starlette(routes=routes, lifespan=lifespan)
    app.add_middleware(Bearer)
    return app


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("squad", nargs="?", default="ordu", choices=[*SQUADS, "ordu"])
    ap.add_argument("--http", action="store_true")
    ap.add_argument("--port", type=int, default=int(os.environ.get("MCP_PORT", 8791)))
    a = ap.parse_args()
    if a.http:
        import uvicorn
        uvicorn.run(http_app(), host="0.0.0.0", port=a.port, log_level="info")
    else:
        build(a.squad).run("stdio")


if __name__ == "__main__":
    main()
