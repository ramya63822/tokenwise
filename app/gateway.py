"""The request pipeline: guardrails -> exact cache -> semantic cache -> router -> upstream
(with failover) -> JSON cascade -> cost accounting -> cache write -> metrics/tracing."""
from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator

from opentelemetry import trace

from .cache import ResponseCache, build_store, exact_key, semantic_view
from .config import Settings
from .embeddings import build_embedder
from .guardrails import BudgetTracker, RateLimiter, cacheability, enforce_limits
from .kv import build_kv
from .providers import UpstreamError, UpstreamPool, billed_usage, build_pool, estimate_tokens, sse_chunks_from_text
from .router import Router
from .schemas import ChatRequest
from .telemetry import Metrics, setup_tracing

log = logging.getLogger("tokenwise")


@dataclass
class Meta:
    request_id: str
    cache: str = "miss"  # exact | semantic | miss | skipped
    cache_reason: str = ""
    similarity: float | None = None
    matched_prompt: str | None = None
    route: str | None = None  # small | large
    route_mode: str | None = None
    route_p_large: float | None = None
    route_reason: str | None = None
    served_by: str | None = None  # upstream name that produced the answer
    served_model: str | None = None
    escalated: bool = False
    escalation_reason: str | None = None
    failovers: int = 0
    downgraded: bool = False  # needed the large model, but failover answered with another one
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cost_usd: float = 0.0
    baseline_cost_usd: float = 0.0  # same tokens on the large model
    saved_usd: float = 0.0
    latency_ms: float = 0.0
    timings_ms: dict[str, float] = field(default_factory=dict)

    def headers(self) -> dict[str, str]:
        h = {
            "x-tokenwise-request-id": self.request_id,
            "x-tokenwise-cache": self.cache,
            "x-tokenwise-route": (self.route or "") + ("+escalated" if self.escalated else ""),
            "x-tokenwise-cost-usd": f"{self.cost_usd:.8f}",
            "x-tokenwise-saved-usd": f"{self.saved_usd:.8f}",
            "x-tokenwise-latency-ms": f"{self.latency_ms:.1f}",
        }
        if self.similarity is not None:
            h["x-tokenwise-similarity"] = f"{self.similarity:.4f}"
        return h


def _content(resp: dict) -> str:
    try:
        return resp["choices"][0]["message"].get("content") or ""
    except (KeyError, IndexError, AttributeError):
        return ""


def _json_ok(text: str, response_format: dict | None) -> tuple[bool, str]:
    try:
        obj = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return False, "output is not valid JSON"
    schema = ((response_format or {}).get("json_schema") or {}).get("schema") or {}
    required = schema.get("required") or []
    if required:
        if not isinstance(obj, dict):
            return False, "JSON output is not an object"
        missing = [k for k in required if k not in obj]
        if missing:
            return False, f"JSON missing required keys: {missing}"
    return True, ""


class Gateway:
    def __init__(self, settings: Settings, pool: UpstreamPool | None = None):
        self.s = settings
        self.kv = build_kv(settings.redis_url)
        self.embedder = build_embedder(settings)
        self.cache = ResponseCache(self.kv, build_store(settings), self.embedder, settings.semantic_threshold,
                                   settings.cache_ttl_s, settings.exact_cache_enabled, settings.semantic_cache_enabled,
                                   settings.semantic_guard_enabled)
        self.pool = pool or build_pool(settings)
        self.router = Router(settings.router_model_path, settings.router_threshold,
                             settings.small_model, settings.large_model)
        self.rate = RateLimiter(self.kv)
        self.budget = BudgetTracker(self.kv, settings.global_daily_budget_usd)
        self.metrics = Metrics()
        self.tracer = setup_tracing(settings)
        self.keys = settings.parsed_keys()
        self._bg: set[asyncio.Task] = set()

    # ------------------------------------------------------------------ helpers
    def _spawn(self, coro) -> None:
        """Fire-and-forget (cache writes must never add latency or fail a request)."""
        async def safe():
            try:
                await coro
            except Exception as e:  # pragma: no cover - logged only
                log.warning("background task failed: %s", e)
        t = asyncio.create_task(safe())
        self._bg.add(t)
        t.add_done_callback(self._bg.discard)

    async def drain(self) -> None:
        if self._bg:
            await asyncio.gather(*list(self._bg), return_exceptions=True)

    def _large_cost(self, pt: int, ct: int) -> float:
        return self.pool.upstreams["large"].cost(pt, ct)

    @staticmethod
    def _usage(resp: dict) -> tuple[int, int]:
        return billed_usage(resp.get("usage"))

    def _set_cost(self, meta: Meta, up, cost: float, pt: int, ct: int) -> None:
        """Savings must come from caching and routing. A weaker model answering because the large one
        was down is an outage, not a saving, so its baseline is simply what it cost."""
        meta.cost_usd = round(cost, 8)
        meta.downgraded = self._is_downgrade(meta, up)
        meta.baseline_cost_usd = meta.cost_usd if meta.downgraded else self._large_cost(pt, ct)

    @staticmethod
    def _is_downgrade(meta: Meta, up) -> bool:
        return (meta.route == "large" or meta.escalated) and up.name != "large"

    def _decorate(self, resp: dict, meta: Meta) -> dict:
        out = dict(resp)
        out["tokenwise"] = {k: v for k, v in asdict(meta).items() if v not in (None, {}, "")}
        return out

    @staticmethod
    def _fresh_copy(resp: dict) -> dict:
        r = json.loads(json.dumps(resp))
        r["id"] = f"chatcmpl-tw-{uuid.uuid4().hex[:16]}"
        r["created"] = int(time.time())
        r.pop("tokenwise", None)
        return r

    def _finish(self, meta: Meta, t0: float, span) -> None:
        meta.latency_ms = round((time.perf_counter() - t0) * 1000, 1)
        meta.saved_usd = round(meta.baseline_cost_usd - meta.cost_usd, 8)
        self.metrics.observe(cache=meta.cache, route=meta.route or "none", latency_ms=meta.latency_ms,
                             cost=meta.cost_usd, baseline=meta.baseline_cost_usd,
                             tokens_in=meta.prompt_tokens if meta.cache in ("miss", "skipped") else 0,
                             tokens_out=meta.completion_tokens if meta.cache in ("miss", "skipped") else 0,
                             failovers=meta.failovers, escalated=meta.escalated)
        span.set_attributes({
            "tokenwise.cache": meta.cache, "tokenwise.route": meta.route or "none",
            "tokenwise.escalated": meta.escalated, "tokenwise.failovers": meta.failovers,
            "tokenwise.cost_usd": meta.cost_usd, "tokenwise.saved_usd": meta.saved_usd,
            "tokenwise.latency_ms": meta.latency_ms,
        })

    # ------------------------------------------------------------- pre-flight
    async def _lookup(self, req: ChatRequest, tenant: str, bypass: bool, meta: Meta, span):
        """Returns (cached_response | None, exact_key | None, semantic (vec, prompt, scope) | None)."""
        ca = cacheability(req, self.s.cache_max_temperature, bypass)
        if not ca.cacheable:
            meta.cache, meta.cache_reason = "skipped", ca.reason
            return None, None, None

        t = time.perf_counter()
        ekey = exact_key(req, tenant)
        with self.tracer.start_as_current_span("cache.exact"):
            hit = await self.cache.get_exact(ekey)
        meta.timings_ms["exact_lookup"] = round((time.perf_counter() - t) * 1000, 2)
        if hit:
            meta.cache = "exact"
            return hit, ekey, None

        sem = None
        view = semantic_view(req, tenant) if self.cache.semantic_enabled else None
        if view:
            prompt, scope = view
            t = time.perf_counter()
            with self.tracer.start_as_current_span("cache.semantic") as s2:
                try:
                    vec = await self.cache.embed(prompt)
                    shit, rejected = await self.cache.get_semantic(vec, scope, prompt)
                    if rejected:
                        self.metrics.inc("semantic_guard_rejections", rejected)
                except Exception as e:  # embedding/vector DB outage must not fail the request
                    log.warning("semantic cache unavailable: %s", e)
                    self.metrics.inc("error_semantic_cache")
                    vec, shit = None, None
                s2.set_attribute("tokenwise.semantic.hit", bool(shit))
            meta.timings_ms["semantic_lookup"] = round((time.perf_counter() - t) * 1000, 2)
            if shit:
                meta.cache, meta.similarity, meta.matched_prompt = "semantic", round(shit.score, 4), shit.matched_prompt
                return shit.response, ekey, None
            if vec is not None:
                sem = (vec, prompt, scope)
        else:
            meta.cache_reason = "multi-turn: exact cache only"
        return None, ekey, sem

    def _cache_hit_meta(self, cached: dict, meta: Meta) -> None:
        pt, ct = self._usage(cached)
        meta.prompt_tokens, meta.completion_tokens = pt, ct
        meta.cost_usd = 0.0
        meta.baseline_cost_usd = self._large_cost(pt, ct)
        meta.served_model = cached.get("model")

    def _store(self, resp: dict, ekey: str | None, sem) -> None:
        clean = {k: v for k, v in resp.items() if k != "tokenwise"}
        if ekey:
            self._spawn(self.cache.put_exact(ekey, clean))
        if sem:
            vec, prompt, scope = sem
            self._spawn(self.cache.put_semantic(vec, prompt, scope, clean))

    # ------------------------------------------------------------ non-stream
    async def complete(self, req: ChatRequest, tenant: str, tenant_budget: float,
                       bypass_cache: bool = False) -> tuple[dict, Meta]:
        t0 = time.perf_counter()
        meta = Meta(request_id=uuid.uuid4().hex[:16])
        with self.tracer.start_as_current_span("tokenwise.request") as span:
            span.set_attributes({"tokenwise.tenant": tenant, "gen_ai.request.model": req.model})
            enforce_limits(req, self.s.max_prompt_chars, self.s.max_output_tokens)

            cached, ekey, sem = await self._lookup(req, tenant, bypass_cache, meta, span)
            if cached:
                self._cache_hit_meta(cached, meta)
                self._finish(meta, t0, span)
                return self._decorate(self._fresh_copy(cached), meta), meta

            await self.budget.check(tenant, tenant_budget)

            decision = self.router.decide(req)
            meta.route, meta.route_mode = decision.tier, decision.mode
            meta.route_p_large, meta.route_reason = decision.p_large, decision.reason
            span.set_attribute("tokenwise.router.p_large", decision.p_large)

            payload = req.upstream_payload(model="")
            resp, up, failovers = await self._call(decision.tier, payload)
            meta.failovers += failovers
            cost = up.cost(*self._usage(resp))

            # Cascade: small model produced unusable output -> retry once on the large model
            if self.s.cascade_enabled and up.name == "small":
                reason = None
                if not _content(resp).strip():
                    reason = "empty output"
                elif (req.response_format or {}).get("type") in ("json_object", "json_schema"):
                    ok, why = _json_ok(_content(resp), req.response_format)
                    reason = None if ok else why
                if reason:
                    meta.escalated, meta.escalation_reason = True, reason
                    resp2, up2, f2 = await self._call("large", payload)
                    meta.failovers += f2
                    cost += up2.cost(*self._usage(resp2))  # we paid for both calls
                    resp, up = resp2, up2

            pt, ct = self._usage(resp)
            meta.prompt_tokens, meta.completion_tokens = pt, ct
            meta.served_by, meta.served_model = up.name, up.model
            self._set_cost(meta, up, cost, pt, ct)
            await self.budget.record(tenant, cost)

            # A downgraded answer is not cached: a short outage would otherwise be served until the TTL ends
            if meta.cache == "miss" and not meta.downgraded:
                self._store(resp, ekey, sem)
            self._finish(meta, t0, span)
            return self._decorate(resp, meta), meta

    async def _call(self, tier: str, payload: dict):
        with self.tracer.start_as_current_span("llm.call") as span:
            span.set_attribute("tokenwise.tier", tier)
            res = await self.pool.chat(tier, payload)
            pt, ct = self._usage(res.response)
            span.set_attributes({
                "langfuse.observation.type": "generation",
                "gen_ai.system": "openai-compatible",
                "gen_ai.request.model": res.upstream.model,
                "gen_ai.usage.input_tokens": pt, "gen_ai.usage.output_tokens": ct,
                "tokenwise.upstream": res.upstream.name, "tokenwise.attempts": ",".join(res.attempts),
            })
            if res.failovers:
                self.metrics.inc("failover_events")
            return res.response, res.upstream, res.failovers

    # ---------------------------------------------------------------- stream
    async def stream(self, req: ChatRequest, tenant: str, tenant_budget: float,
                     bypass_cache: bool = False) -> tuple[AsyncIterator[bytes], Meta]:
        """Pre-flight (cache, budget, routing, first upstream chunk) runs before we return, so
        errors surface as proper HTTP status codes. The cascade does not apply to streams."""
        t0 = time.perf_counter()
        meta = Meta(request_id=uuid.uuid4().hex[:16])
        span = self.tracer.start_span("tokenwise.request")
        span.set_attributes({"tokenwise.tenant": tenant, "tokenwise.stream": True})
        try:
            enforce_limits(req, self.s.max_prompt_chars, self.s.max_output_tokens)
            cached, ekey, sem = await self._lookup(req, tenant, bypass_cache, meta, span)
            if cached:
                self._cache_hit_meta(cached, meta)
                fresh = self._fresh_copy(cached)
                chunks = sse_chunks_from_text(_content(fresh), fresh["id"], fresh.get("model", ""),
                                              usage=fresh.get("usage"))
                self._finish(meta, t0, span)
                span.end()

                async def replay():
                    for c in chunks:
                        yield c
                return replay(), meta

            await self.budget.check(tenant, tenant_budget)
            decision = self.router.decide(req)
            meta.route, meta.route_mode = decision.tier, decision.mode
            meta.route_p_large, meta.route_reason = decision.p_large, decision.reason
            up, it, first = await self.pool.open_stream(decision.tier, req.upstream_payload(model=""))
            meta.served_by, meta.served_model = up.name, up.model
            meta.timings_ms["ttft"] = round((time.perf_counter() - t0) * 1000, 1)
        except Exception:
            span.end()
            raise

        async def relay():
            parts: list[str] = []
            usage: dict | None = None
            completed = False
            try:
                usage = self._absorb(first, parts)  # a short answer may arrive in a single chunk
                yield first
                async for raw in it:
                    u = self._absorb(raw, parts)
                    if u:
                        usage = u
                    if raw.strip() == b"data: [DONE]":
                        completed = True
                    yield raw
                completed = True
            except UpstreamError as e:
                self.metrics.inc("error_stream_interrupted")
                yield f"data: {json.dumps({'error': {'message': str(e), 'type': 'upstream_error'}})}\n\n".encode()
            finally:
                text = "".join(parts)
                prompt_text = " ".join(str(m.content) for m in req.messages)
                pt, ct = billed_usage(usage)
                pt, ct = pt or estimate_tokens(prompt_text), ct or estimate_tokens(text)
                meta.prompt_tokens, meta.completion_tokens = pt, ct
                self._set_cost(meta, up, up.cost(pt, ct), pt, ct)
                await self.budget.record(tenant, meta.cost_usd)
                if completed and text and meta.cache == "miss" and not meta.downgraded:
                    self._store({"id": f"chatcmpl-tw-{meta.request_id}", "object": "chat.completion",
                                 "created": int(time.time()), "model": up.model,
                                 "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                                              "finish_reason": "stop"}],
                                 "usage": {"prompt_tokens": pt, "completion_tokens": ct,
                                           "total_tokens": pt + ct}}, ekey, sem)
                self._finish(meta, t0, span)
                span.end()

        return relay(), meta

    @staticmethod
    def _absorb(raw: bytes, parts: list[str]) -> dict | None:
        """Collect streamed text deltas; return usage if this chunk carries it."""
        usage = None
        for line in raw.decode(errors="replace").splitlines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            try:
                obj = json.loads(line[6:])
            except json.JSONDecodeError:
                continue
            for ch in obj.get("choices") or []:
                d = (ch.get("delta") or {}).get("content")
                if d:
                    parts.append(d)
            if obj.get("usage"):
                usage = obj["usage"]
        return usage

    # --------------------------------------------------------------- admin
    async def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "kv_backend": self.kv.backend, "kv_ok": await self.kv.ping(),
            "vector_backend": self.cache.store.backend, "embedder": self.embedder.name,
            # also keeps a free Qdrant Cloud cluster active when /health is pinged by the keep-warm job
            "semantic_entries": await self.cache.store.count(),
            "router_mode": self.router.mode, "router_threshold": self.router.threshold, "mock_provider": self.s.use_mock_provider,
            "breakers": self.pool.breaker_states(),
            "profile": self.s.tokenwise_profile or "default", "failover": self.pool.failover,
            "models": {n: u.model for n, u in self.pool.upstreams.items()},
        }

    async def aclose(self) -> None:
        await self.drain()
        await self.pool.aclose()
        await self.embedder.aclose()
        await self.cache.store.aclose()
        await self.kv.aclose()
