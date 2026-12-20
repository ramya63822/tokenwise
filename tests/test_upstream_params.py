"""Per-upstream extra params, stream_options handling and token accounting (Gemini compatibility)."""
import json

import httpx
import pytest

from app.providers import CircuitBreaker, OpenAICompatUpstream, UpstreamPool, billed_usage, build_pool
from tests.conftest import chat, make_settings

# prompt 10, visible answer 5, thinking 25: thinking only shows up in the total
GEMINI_USAGE = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 40}


def fake_upstream(name, sent, usage=GEMINI_USAGE, status=200, **kw):
    """A real OpenAICompatUpstream whose HTTP transport records request bodies."""
    def handler(request):
        body = json.loads(request.content)
        sent.append(body)
        if status != 200:
            return httpx.Response(status, text="nope")
        if body["stream"]:  # whole answer in one chunk, usage included
            chunk = {"choices": [{"index": 0, "delta": {"content": "Paris is it."}}], "usage": usage}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"id": "x", "object": "chat.completion", "model": name, "usage": usage,
                                         "choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": "Paris"}}]})
    return OpenAICompatUpstream(name, f"{name}-model", "http://up", "k", 1.0, 2.0, 5.0, CircuitBreaker(),
                                transport=httpx.MockTransport(handler), **kw)


def test_extra_body_settings_parse_from_env(monkeypatch):
    monkeypatch.setenv("SMALL_EXTRA_BODY", '{"reasoning_effort": "minimal"}')
    monkeypatch.setenv("LARGE_EXTRA_BODY", "")
    monkeypatch.setenv("LARGE_STREAM_USAGE", "false")
    s = make_settings(use_mock_provider=False)
    ups = build_pool(s).upstreams
    assert ups["small"].extra_body == {"reasoning_effort": "minimal"} and ups["small"].stream_usage
    assert ups["large"].extra_body == {} and not ups["large"].stream_usage


@pytest.mark.parametrize("bad", ["{nope", "[1]"])
def test_extra_body_must_be_a_json_object(bad):
    with pytest.raises(ValueError, match="JSON object"):
        make_settings(small_extra_body=bad)


@pytest.mark.asyncio
async def test_extra_body_is_per_upstream_and_client_wins(client_factory):
    c, gw = await client_factory()
    small, large = [], []
    gw.pool = UpstreamPool({
        "small": fake_upstream("small", small, status=503,
                               extra_body={"reasoning_effort": "minimal", "model": "evil", "stream": True}),
        "large": fake_upstream("large", large)})
    r = await c.post("/v1/chat/completions", json=chat("hi", model="tokenwise-small"))
    assert r.json()["tokenwise"]["served_by"] == "large"
    assert small[0]["reasoning_effort"] == "minimal"
    assert small[0]["model"] == "small-model" and small[0]["stream"] is False  # cannot be overridden
    assert "reasoning_effort" not in large[0]  # small's params must not follow the failover
    await c.post("/v1/chat/completions", json=chat("hey", model="tokenwise-small", reasoning_effort="high"))
    assert small[1]["reasoning_effort"] == "high"


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_include_usage_only_when_enabled(client_factory, enabled):
    c, gw = await client_factory()
    sent = []
    gw.pool = UpstreamPool({n: fake_upstream(n, sent, usage=GEMINI_USAGE if enabled else None, stream_usage=enabled)
                            for n in ("small", "large")})
    body = chat("What is the capital of France?", stream=True)
    assert "Paris" in (await c.post("/v1/chat/completions", json=body)).text
    assert sent[0].get("stream_options") == ({"include_usage": True} if enabled else None)
    await gw.drain()
    cached = (await c.post("/v1/chat/completions", json={**body, "stream": False})).json()
    assert cached["tokenwise"]["cache"] == "exact"
    # reported (10 in, 5 visible + 25 thinking out), or estimated at 4 characters per token
    assert (cached["usage"]["prompt_tokens"], cached["usage"]["completion_tokens"]) == ((10, 30) if enabled else (7, 3))


@pytest.mark.asyncio
async def test_thinking_tokens_are_charged(client_factory):
    c, gw = await client_factory()
    gw.pool = UpstreamPool({n: fake_upstream(n, []) for n in ("small", "large")})
    tw = (await c.post("/v1/chat/completions", json=chat("hi"))).json()["tokenwise"]
    assert tw["completion_tokens"] == 30
    assert tw["cost_usd"] == pytest.approx((10 * 1.0 + 30 * 2.0) / 1e6)


def test_billed_usage_leaves_openai_style_usage_alone():
    assert billed_usage({"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}) == (10, 5)
    assert billed_usage({"prompt_tokens": 10, "completion_tokens": 5}) == (10, 5)
    assert billed_usage(None) == (0, 0)


def test_timeouts_are_per_tier(monkeypatch):
    monkeypatch.setenv("LARGE_TIMEOUT_S", "45")
    monkeypatch.setenv("SMALL_TIMEOUT_S", "")  # blank -> REQUEST_TIMEOUT_S
    s = make_settings(use_mock_provider=False, request_timeout_s=20, fallback_timeout_s=7,
                      fallback_model="f", fallback_base_url="http://f")
    ups = build_pool(s).upstreams
    assert {n: u._client.timeout.read for n, u in ups.items()} == {"small": 20, "large": 45, "fallback": 7}


@pytest.mark.asyncio
async def test_timeout_fails_over_to_fallback(client_factory):
    c, gw = await client_factory()

    def too_slow(request):
        raise httpx.ReadTimeout("", request=request)
    large = OpenAICompatUpstream("large", "m", "http://up", "k", 1.0, 2.0, 5.0, CircuitBreaker(),
                                 transport=httpx.MockTransport(too_slow))
    gw.pool = UpstreamPool({"small": fake_upstream("small", []), "large": large, "fallback": fake_upstream("fallback", [])})
    tw = (await c.post("/v1/chat/completions", json=chat("hi", model="tokenwise-large"))).json()["tokenwise"]
    assert tw["served_by"] == "fallback" and tw["failovers"] == 1
