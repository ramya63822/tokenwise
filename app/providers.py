"""Upstream LLM providers: OpenAI-compatible HTTP client, a mock for offline dev/tests,
per-upstream circuit breakers, and a pool that fails over between them."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx

# Try the next upstream on these. 401/403/404 are included because the next one may be another provider:
# a revoked key or a retired model at one of them must not take the gateway down.
RETRIABLE_STATUS = {401, 403, 404, 408, 409, 425, 429, 500, 502, 503, 504}


class UpstreamError(Exception):
    def __init__(self, message: str, status: int | None = None, retriable: bool = True):
        super().__init__(message)
        self.status = status
        self.retriable = retriable


@dataclass
class CircuitBreaker:
    failure_threshold: int = 3
    cooldown_s: float = 30.0
    failures: int = 0
    opened_at: float | None = None

    def allow(self) -> bool:
        if self.opened_at is None:
            return True
        # half-open: let one trial request through after the cooldown
        return time.monotonic() - self.opened_at >= self.cooldown_s

    def record_success(self) -> None:
        self.failures = 0
        self.opened_at = None

    def record_failure(self) -> None:
        self.failures += 1
        if self.failures >= self.failure_threshold:
            self.opened_at = time.monotonic()

    @property
    def state(self) -> str:
        if self.opened_at is None:
            return "closed"
        return "half_open" if self.allow() else "open"


@dataclass
class Upstream:
    name: str  # small | large | fallback
    model: str
    price_in: float  # USD / 1M tokens
    price_out: float
    breaker: CircuitBreaker = field(default_factory=CircuitBreaker)
    extra_body: dict[str, Any] = field(default_factory=dict)  # default request params for this upstream
    stream_usage: bool = True  # endpoint accepts stream_options.include_usage

    def cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1_000_000

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:  # pragma: no cover - interface
        raise NotImplementedError

    def stream(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:  # pragma: no cover
        raise NotImplementedError

    async def aclose(self) -> None:
        return None


class OpenAICompatUpstream(Upstream):
    def __init__(self, name: str, model: str, base_url: str, api_key: str, price_in: float,
                 price_out: float, timeout_s: float, breaker: CircuitBreaker,
                 extra_body: dict[str, Any] | None = None, stream_usage: bool = True,
                 transport: httpx.AsyncBaseTransport | None = None):  # transport: injected by tests
        super().__init__(name=name, model=model, price_in=price_in, price_out=price_out, breaker=breaker,
                         extra_body=extra_body or {}, stream_usage=stream_usage)
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=httpx.Timeout(timeout_s, connect=10.0),
            transport=transport,
        )

    def _body(self, payload: dict[str, Any], stream: bool) -> dict[str, Any]:
        """extra_body only supplies defaults: anything the client sent explicitly wins. It is merged
        here, per upstream, so the small model's params don't follow a request that fails over."""
        body = {**self.extra_body, **payload, "model": self.model, "stream": stream}
        if stream and self.stream_usage:
            body["stream_options"] = {**(body.get("stream_options") or {}), "include_usage": True}
        else:
            body.pop("stream_options", None)
        return body

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        payload = self._body(payload, stream=False)
        try:
            r = await self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as e:
            raise UpstreamError(f"{self.name}: transport error: {type(e).__name__} {e}") from e
        if r.status_code >= 400:
            raise UpstreamError(f"{self.name}: HTTP {r.status_code}: {r.text[:300]}", r.status_code,
                                retriable=r.status_code in RETRIABLE_STATUS)
        return r.json()

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        payload = self._body(payload, stream=True)
        try:
            async with self._client.stream("POST", "/chat/completions", json=payload) as r:
                if r.status_code >= 400:
                    body = (await r.aread()).decode(errors="replace")
                    raise UpstreamError(f"{self.name}: HTTP {r.status_code}: {body[:300]}", r.status_code,
                                        retriable=r.status_code in RETRIABLE_STATUS)
                async for line in r.aiter_lines():
                    if line:
                        yield (line + "\n\n").encode()
        except httpx.HTTPError as e:
            raise UpstreamError(f"{self.name}: transport error: {type(e).__name__} {e}") from e

    async def aclose(self) -> None:
        await self._client.aclose()


def estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def billed_usage(usage: dict[str, Any] | None) -> tuple[int, int]:
    """(prompt, completion) tokens to charge for. Gemini's OpenAI-compatible endpoint bills thinking
    tokens as output but reports them only in total_tokens, so anything in the total that is not
    prompt counts as output. For OpenAI-style usage (total = prompt + completion) nothing changes."""
    u = usage or {}
    pt, ct = int(u.get("prompt_tokens") or 0), int(u.get("completion_tokens") or 0)
    return pt, max(ct, int(u.get("total_tokens") or 0) - pt)


class MockUpstream(Upstream):
    """Deterministic fake model for offline development, CI and fault-injection tests.

    Results produced with the mock are NOT real benchmark numbers."""

    def __init__(self, name: str, model: str, price_in: float, price_out: float,
                 latency_s: float, breaker: CircuitBreaker):
        super().__init__(name=name, model=model, price_in=price_in, price_out=price_out, breaker=breaker)
        self.latency_s = latency_s
        self.fail_next = 0  # inject N consecutive failures
        self.fail_status = 503
        self.json_valid = True
        self.calls = 0

    def _answer(self, payload: dict[str, Any]) -> str:
        msgs = payload.get("messages", [])
        last = next((m.get("content") for m in reversed(msgs) if m.get("role") == "user"), "") or ""
        if not isinstance(last, str):
            last = json.dumps(last)
        digest = hashlib.sha1(last.encode()).hexdigest()[:8]
        rf = (payload.get("response_format") or {}).get("type")
        if rf in ("json_object", "json_schema"):
            return '{"answer": "mock", "id": "%s"}' % digest if self.json_valid else "Sure! Here is the JSON: {answer: mock"
        return f"[{self.name}:{self.model}] mock answer {digest} for: {last[:120]}"

    def _maybe_fail(self) -> None:
        self.calls += 1
        if self.fail_next > 0:
            self.fail_next -= 1
            raise UpstreamError(f"{self.name}: injected HTTP {self.fail_status}", self.fail_status, True)

    async def chat(self, payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(self.latency_s)
        self._maybe_fail()
        content = self._answer(payload)
        prompt_text = " ".join(str(m.get("content", "")) for m in payload.get("messages", []))
        pt, ct = estimate_tokens(prompt_text), estimate_tokens(content)
        return {
            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:12]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": self.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
        }

    async def stream(self, payload: dict[str, Any]) -> AsyncIterator[bytes]:
        resp = await self.chat(payload)
        content = resp["choices"][0]["message"]["content"]
        for chunk in sse_chunks_from_text(content, resp["id"], self.model, usage=resp["usage"]):
            await asyncio.sleep(self.latency_s / 20)
            yield chunk


def sse_chunks_from_text(content: str, completion_id: str, model: str, usage: dict | None = None,
                         piece: int = 24) -> list[bytes]:
    created = int(time.time())

    def chunk(delta: dict, finish: str | None = None, extra: dict | None = None) -> bytes:
        obj = {"id": completion_id, "object": "chat.completion.chunk", "created": created, "model": model,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if extra:
            obj.update(extra)
        return f"data: {json.dumps(obj)}\n\n".encode()

    out = [chunk({"role": "assistant", "content": ""})]
    out += [chunk({"content": content[i:i + piece]}) for i in range(0, len(content), piece)]
    out.append(chunk({}, "stop"))
    if usage:
        out.append(f"data: {json.dumps({'id': completion_id, 'object': 'chat.completion.chunk', 'created': created, 'model': model, 'choices': [], 'usage': usage})}\n\n".encode())
    out.append(b"data: [DONE]\n\n")
    return out


@dataclass
class CallResult:
    response: dict[str, Any]
    upstream: Upstream
    attempts: list[str]  # names of upstreams tried, in order
    failovers: int


class UpstreamPool:
    """Holds the upstreams and fails over along a per-tier chain."""

    CHAINS = {
        "small": ["small", "large", "fallback"],
        "large": ["large", "fallback", "small"],
    }

    def __init__(self, upstreams: dict[str, Upstream], failover: bool = True):
        self.upstreams = upstreams
        self.failover = failover

    def chain(self, tier: str) -> list[Upstream]:
        names = self.CHAINS[tier] if self.failover else [tier]
        return [self.upstreams[n] for n in names if n in self.upstreams]

    async def chat(self, tier: str, payload: dict[str, Any]) -> CallResult:
        attempts: list[str] = []
        last_err: Exception | None = None
        for up in self.chain(tier):
            if not up.breaker.allow():
                continue
            attempts.append(up.name)
            try:
                resp = await up.chat(payload)
                up.breaker.record_success()
                return CallResult(resp, up, attempts, failovers=len(attempts) - 1)
            except UpstreamError as e:
                last_err = e
                if e.retriable:
                    up.breaker.record_failure()
                    continue
                raise
        raise UpstreamError(f"all upstreams failed for tier={tier}: {last_err}", 503, retriable=False)

    async def open_stream(self, tier: str, payload: dict[str, Any]) -> tuple[Upstream, AsyncIterator[bytes], bytes]:
        """Failover is only possible before the first byte is sent to the client, so we
        pull the first chunk here and hand back (upstream, iterator, first_chunk)."""
        last_err: Exception | None = None
        for up in self.chain(tier):
            if not up.breaker.allow():
                continue
            it = up.stream(payload).__aiter__()
            try:
                first = await it.__anext__()
                up.breaker.record_success()
                return up, it, first
            except UpstreamError as e:
                last_err = e
                if e.retriable:
                    up.breaker.record_failure()
                    continue
                raise
            except StopAsyncIteration:
                last_err = UpstreamError(f"{up.name}: empty stream")
                up.breaker.record_failure()
        raise UpstreamError(f"all upstreams failed for tier={tier}: {last_err}", 503, retriable=False)

    def breaker_states(self) -> dict[str, str]:
        return {n: u.breaker.state for n, u in self.upstreams.items()}

    async def aclose(self) -> None:
        for u in self.upstreams.values():
            await u.aclose()


def build_pool(s) -> UpstreamPool:
    def breaker() -> CircuitBreaker:
        return CircuitBreaker(s.breaker_failure_threshold, s.breaker_cooldown_s)

    ups: dict[str, Upstream] = {}
    if s.use_mock_provider:
        ups["small"] = MockUpstream("small", s.small_model, s.small_price_in, s.small_price_out,
                                    0.15 * s.mock_latency_scale, breaker())
        ups["large"] = MockUpstream("large", s.large_model, s.large_price_in, s.large_price_out,
                                    0.6 * s.mock_latency_scale, breaker())
        return UpstreamPool(ups, s.failover_enabled)

    ups["small"] = OpenAICompatUpstream("small", s.small_model, s.small_base_url, s.small_api_key,
                                        s.small_price_in, s.small_price_out,
                                        s.small_timeout_s or s.request_timeout_s, breaker(),
                                        s.small_extra_body, s.small_stream_usage)
    ups["large"] = OpenAICompatUpstream("large", s.large_model, s.large_base_url, s.large_api_key,
                                        s.large_price_in, s.large_price_out,
                                        s.large_timeout_s or s.request_timeout_s, breaker(),
                                        s.large_extra_body, s.large_stream_usage)
    if s.fallback_model and s.fallback_base_url:
        ups["fallback"] = OpenAICompatUpstream("fallback", s.fallback_model, s.fallback_base_url,
                                               s.fallback_api_key, s.fallback_price_in,
                                               s.fallback_price_out,
                                               s.fallback_timeout_s or s.request_timeout_s, breaker(),
                                               s.fallback_extra_body, s.fallback_stream_usage)
    return UpstreamPool(ups, s.failover_enabled)
