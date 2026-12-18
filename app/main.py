"""FastAPI app: OpenAI-compatible endpoints + playground + metrics."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .config import Settings, get_settings
from .gateway import Gateway
from .guardrails import GuardrailError, authenticate
from .providers import UpstreamError
from .schemas import ChatMessage, ChatRequest, openai_error
from .telemetry import shutdown_tracing

STATIC = Path(__file__).parent / "static"


class PlaygroundIn(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    system: str | None = Field(default=None, max_length=2000)
    model: str = "auto"
    temperature: float = Field(default=0.0, ge=0, le=2)
    compare_direct: bool = False


def create_app(settings: Settings | None = None, gateway: Gateway | None = None) -> FastAPI:
    s = settings or get_settings()
    logging.basicConfig(level=s.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.gw = gateway or Gateway(s)
        yield
        await app.state.gw.aclose()
        shutdown_tracing()

    app = FastAPI(title="TokenWise", version="0.1.0", lifespan=lifespan,
                  description="OpenAI-compatible LLM gateway with semantic caching and cost-aware routing.")
    app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in s.cors_origins.split(",")],
                       allow_methods=["*"], allow_headers=["*"],
                       expose_headers=["x-tokenwise-cache", "x-tokenwise-route", "x-tokenwise-cost-usd",
                                       "x-tokenwise-saved-usd", "x-tokenwise-latency-ms",
                                       "x-tokenwise-similarity", "x-tokenwise-request-id"])

    def gw(request: Request) -> Gateway:
        return request.app.state.gw

    @app.exception_handler(GuardrailError)
    async def _guard(_: Request, e: GuardrailError):
        return JSONResponse(openai_error(str(e), "guardrail_error", e.code), status_code=e.status)

    @app.exception_handler(UpstreamError)
    async def _upstream(request: Request, e: UpstreamError):
        request.app.state.gw.metrics.inc("error_upstream")
        return JSONResponse(openai_error(str(e), "upstream_error", "upstream_unavailable"), status_code=502)

    # ------------------------------------------------------------ OpenAI API
    async def _serve(g: Gateway, req: ChatRequest, tenant: str, budget: float, bypass: bool):
        if req.stream:
            it, meta = await g.stream(req, tenant, budget, bypass)
            return StreamingResponse(it, media_type="text/event-stream", headers=meta.headers())
        body, meta = await g.complete(req, tenant, budget, bypass)
        return JSONResponse(body, headers=meta.headers())

    @app.post("/v1/chat/completions")
    async def chat_completions(req: ChatRequest, request: Request,
                               authorization: str | None = Header(default=None),
                               x_tokenwise_cache: str | None = Header(default=None)):
        g = gw(request)
        key = authenticate(g.keys, authorization)
        await g.rate.check(f"key:{key.key}", key.rpm)
        return await _serve(g, req, key.tenant, key.daily_budget_usd, (x_tokenwise_cache or "") == "bypass")

    @app.get("/v1/models")
    async def models(request: Request):
        g = gw(request)
        data = [{"id": "auto", "object": "model", "owned_by": "tokenwise"},
                {"id": "tokenwise-small", "object": "model", "owned_by": "tokenwise"},
                {"id": "tokenwise-large", "object": "model", "owned_by": "tokenwise"}]
        data += [{"id": u.model, "object": "model", "owned_by": n} for n, u in g.pool.upstreams.items()]
        return {"object": "list", "data": data}

    # ------------------------------------------------------------ playground
    @app.post("/api/playground")
    async def playground(body: PlaygroundIn, request: Request):
        g = gw(request)
        if not s.playground_enabled:
            return JSONResponse(openai_error("Playground disabled", "disabled"), status_code=404)
        ip = (request.headers.get("x-forwarded-for") or (request.client.host if request.client else "?")).split(",")[0]
        await g.rate.check(f"ip:{ip}", s.playground_rpm_per_ip)
        msgs = ([ChatMessage(role="system", content=body.system)] if body.system else [])
        msgs.append(ChatMessage(role="user", content=body.prompt))
        req = ChatRequest(model=body.model, messages=msgs, temperature=body.temperature, max_tokens=400)
        out, meta = await g.complete(req, "playground", s.playground_daily_budget_usd)
        result = {"gateway": {"content": out["choices"][0]["message"].get("content"), "meta": out["tokenwise"]}}
        if body.compare_direct:
            direct = ChatRequest(model="tokenwise-large", messages=msgs, temperature=body.temperature, max_tokens=400)
            dout, _ = await g.complete(direct, "playground", s.playground_daily_budget_usd, bypass_cache=True)
            result["direct"] = {"content": dout["choices"][0]["message"].get("content"), "meta": dout["tokenwise"]}
        return result

    # ------------------------------------------------------------ ops
    @app.get("/health")
    async def health(request: Request):
        return await gw(request).health()

    @app.get("/metrics")
    async def metrics(request: Request):
        return gw(request).metrics.snapshot()

    @app.get("/metrics/prometheus", response_class=PlainTextResponse)
    async def metrics_prom(request: Request):
        return gw(request).metrics.prometheus()

    @app.post("/admin/cache/flush")
    async def flush(request: Request, authorization: str | None = Header(default=None)):
        if not s.admin_key or authorization != f"Bearer {s.admin_key}":
            return JSONResponse(openai_error("admin key required", "auth_error"), status_code=401)
        return await gw(request).cache.flush()

    @app.get("/", include_in_schema=False)
    async def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
