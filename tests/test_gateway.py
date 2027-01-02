import json

import pytest

from tests.conftest import chat

pytestmark = pytest.mark.asyncio


async def test_requires_key(client_factory):
    c, _ = await client_factory()
    r = await c.post("/v1/chat/completions", json=chat("hi"), headers={"Authorization": ""})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "missing_key"
    r = await c.post("/v1/chat/completions", json=chat("hi"), headers={"Authorization": "Bearer nope"})
    assert r.json()["error"]["code"] == "invalid_key"


async def test_openai_shape_and_headers(client_factory):
    c, _ = await client_factory()
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of France?"))
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["role"] == "assistant"
    assert body["usage"]["total_tokens"] > 0
    assert r.headers["x-tokenwise-cache"] == "miss"
    assert body["tokenwise"]["route"] == "small"


async def test_exact_cache_hit_is_free(client_factory):
    c, gw = await client_factory()
    first = (await c.post("/v1/chat/completions", json=chat("Define recursion in one sentence."))).json()
    await gw.drain()
    r = await c.post("/v1/chat/completions", json=chat("Define   recursion in one sentence."))  # whitespace differs
    assert r.headers["x-tokenwise-cache"] == "exact"
    body = r.json()
    assert body["choices"][0]["message"]["content"] == first["choices"][0]["message"]["content"]
    assert body["id"] != first["id"]
    assert body["tokenwise"]["cost_usd"] == 0
    assert body["tokenwise"]["saved_usd"] > 0


async def test_semantic_hit_and_entity_guard(client_factory):
    c, gw = await client_factory(semantic_threshold=0.6)
    await c.post("/v1/chat/completions", json=chat("What is the capital of France?"))
    await gw.drain()
    r = await c.post("/v1/chat/completions", json=chat("what is the capital of france"))
    assert r.headers["x-tokenwise-cache"] == "semantic"
    assert r.json()["tokenwise"]["matched_prompt"] == "What is the capital of France?"
    # very similar text, different entity -> must NOT be served from cache
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of Japan?"))
    assert r.headers["x-tokenwise-cache"] == "miss"
    assert gw.metrics.snapshot()["cache"]["semantic_guard_rejections"] >= 1


async def test_guard_can_be_disabled(client_factory):
    c, gw = await client_factory(semantic_threshold=0.6, semantic_guard_enabled=False)
    await c.post("/v1/chat/completions", json=chat("What is the capital of France?"))
    await gw.drain()
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of Japan?"))
    assert r.headers["x-tokenwise-cache"] == "semantic"  # the false hit the guard prevents


async def test_semantic_scope_isolation(client_factory):
    c, gw = await client_factory(semantic_threshold=0.6)
    await c.post("/v1/chat/completions", json=chat("Explain Docker briefly."))
    await gw.drain()
    sys_msgs = {"messages": [{"role": "system", "content": "Answer like a pirate."},
                             {"role": "user", "content": "Explain Docker briefly."}]}
    r = await c.post("/v1/chat/completions", json=chat("x", **sys_msgs))
    assert r.headers["x-tokenwise-cache"] == "miss"  # different system prompt -> different scope


@pytest.mark.parametrize("extra,reason", [
    ({"temperature": 0.9}, "temperature"),
    ({"tools": [{"type": "function", "function": {"name": "f", "parameters": {}}}]}, "tool"),
])
async def test_not_cacheable(client_factory, extra, reason):
    c, gw = await client_factory()
    for _ in range(2):
        r = await c.post("/v1/chat/completions", json=chat("Tell me a fact about owls.", **extra))
        await gw.drain()
    assert r.headers["x-tokenwise-cache"] == "skipped"
    assert reason in r.json()["tokenwise"]["cache_reason"]


async def test_pii_never_cached(client_factory):
    c, gw = await client_factory()
    p = "Summarise REST vs GraphQL and email it to ramya@example.com"
    for _ in range(2):
        r = await c.post("/v1/chat/completions", json=chat(p))
        await gw.drain()
    assert r.headers["x-tokenwise-cache"] == "skipped"
    assert "PII" in r.json()["tokenwise"]["cache_reason"]


async def test_multi_turn_uses_exact_only(client_factory):
    c, gw = await client_factory(semantic_threshold=0.1)
    msgs = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "What is Kafka?"}]
    r = await c.post("/v1/chat/completions", json={"model": "auto", "temperature": 0, "messages": msgs})
    assert "multi-turn" in r.json()["tokenwise"]["cache_reason"]
    await gw.drain()
    r = await c.post("/v1/chat/completions", json={"model": "auto", "temperature": 0, "messages": msgs})
    assert r.headers["x-tokenwise-cache"] == "exact"


async def test_bypass_header(client_factory):
    c, gw = await client_factory()
    await c.post("/v1/chat/completions", json=chat("What is GDP?"))
    await gw.drain()
    r = await c.post("/v1/chat/completions", json=chat("What is GDP?"), headers={"x-tokenwise-cache": "bypass"})
    assert r.headers["x-tokenwise-cache"] == "skipped"


async def test_routing_complex_to_large_and_forced_models(client_factory):
    c, _ = await client_factory()
    hard = ("Design a distributed rate limiter for a multi-region API. Discuss trade-offs, failure modes, "
            "edge cases and the data model; it must handle bursts and explain why.")
    r = await c.post("/v1/chat/completions", json=chat(hard))
    assert r.json()["tokenwise"]["route"] == "large"
    r = await c.post("/v1/chat/completions", json=chat("hello there", model="tokenwise-large", temperature=1))
    assert r.json()["tokenwise"]["route"] == "large" and r.json()["tokenwise"]["route_mode"] == "forced"


async def test_cascade_escalates_invalid_json(client_factory):
    c, gw = await client_factory()
    gw.pool.upstreams["small"].json_valid = False
    r = await c.post("/v1/chat/completions", json=chat("Give me a JSON with key answer",
                                                       response_format={"type": "json_object"}))
    tw = r.json()["tokenwise"]
    assert tw["escalated"] is True and tw["served_by"] == "large"
    json.loads(r.json()["choices"][0]["message"]["content"])
    small, large = gw.pool.upstreams["small"], gw.pool.upstreams["large"]
    assert tw["cost_usd"] > large.cost(tw["prompt_tokens"], tw["completion_tokens"]) * 0.99  # paid for both calls


async def test_cascade_checks_required_schema_keys(client_factory):
    c, gw = await client_factory()
    fmt = {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object", "required": ["city"]}}}
    r = await c.post("/v1/chat/completions", json=chat("Capital of Peru as JSON", response_format=fmt))
    assert r.json()["tokenwise"]["escalated"] is True  # mock returns {"answer","id"}: missing "city"


async def test_failover_and_circuit_breaker(client_factory):
    c, gw = await client_factory(breaker_failure_threshold=2, breaker_cooldown_s=60)
    small = gw.pool.upstreams["small"]
    small.fail_next = 5
    for i in range(3):
        r = await c.post("/v1/chat/completions", json=chat(f"Define entropy, attempt {i}.", temperature=1))
        assert r.status_code == 200
        assert r.json()["tokenwise"]["served_by"] == "large"
    assert gw.pool.breaker_states()["small"] == "open"
    assert small.calls == 2  # breaker stopped calling the failing upstream after 2 failures
    assert gw.metrics.snapshot()["failovers"] == 2


async def test_all_upstreams_down_returns_502(client_factory):
    c, gw = await client_factory()
    for u in gw.pool.upstreams.values():
        u.fail_next = 10
    r = await c.post("/v1/chat/completions", json=chat("hi", temperature=1))
    assert r.status_code == 502
    assert r.json()["error"]["type"] == "upstream_error"


async def test_rate_limit(client_factory):
    c, _ = await client_factory(gateway_keys="tw_test:test:1.0:2")
    codes = [(await c.post("/v1/chat/completions", json=chat(f"q{i}", temperature=1))).status_code for i in range(3)]
    assert codes == [200, 200, 429]


async def test_budget_exhausted_but_cache_still_serves(client_factory):
    c, gw = await client_factory(gateway_keys="tw_test:test:0.0000001:100")
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of Kenya?"))
    assert r.status_code == 200  # first call allowed (spend was 0), pushes spend over budget
    await gw.drain()
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of Kenya?"))
    assert r.headers["x-tokenwise-cache"] == "exact"  # cache hits cost nothing, still served
    r = await c.post("/v1/chat/completions", json=chat("What is the capital of Chile?"))
    assert r.status_code == 429 and r.json()["error"]["code"] == "budget_exhausted"


async def test_max_tokens_clamped_and_prompt_limit(client_factory):
    c, gw = await client_factory(max_prompt_chars=50)
    r = await c.post("/v1/chat/completions", json=chat("x" * 100))
    assert r.status_code == 413


async def test_streaming_miss_then_cached_replay(client_factory):
    c, gw = await client_factory()
    body = chat("Tell me about the Eiffel Tower", stream=True)
    r = await c.post("/v1/chat/completions", json=body)
    assert r.headers["content-type"].startswith("text/event-stream")
    text = r.text
    assert text.strip().endswith("data: [DONE]")
    streamed = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in text.splitlines() if l.startswith("data: {") and json.loads(l[6:])["choices"])
    await gw.drain()
    r2 = await c.post("/v1/chat/completions", json=body)
    assert r2.headers["x-tokenwise-cache"] == "exact"
    replayed = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                       for l in r2.text.splitlines() if l.startswith("data: {") and json.loads(l[6:])["choices"])
    assert replayed == streamed
    assert gw.metrics.snapshot()["requests_total"] == 2


async def test_streaming_failover_before_first_byte(client_factory):
    c, gw = await client_factory()
    gw.pool.upstreams["small"].fail_next = 1
    r = await c.post("/v1/chat/completions", json=chat("Name a colour", stream=True, temperature=1))
    assert r.status_code == 200 and "large" in r.text


async def test_metrics_and_prometheus(client_factory):
    c, gw = await client_factory()
    await c.post("/v1/chat/completions", json=chat("What is SQL?"))
    await gw.drain()
    await c.post("/v1/chat/completions", json=chat("What is SQL?"))
    m = (await c.get("/metrics")).json()
    assert m["requests_total"] == 2 and m["cache"]["exact"] == 1
    assert m["cost_usd"]["saved_pct"] > 0
    prom = (await c.get("/metrics/prometheus")).text
    assert "tokenwise_requests_total 2" in prom


async def test_playground_and_admin_flush(client_factory):
    c, gw = await client_factory()
    r = await c.post("/api/playground", json={"prompt": "What is HTTP?", "compare_direct": True})
    data = r.json()
    assert data["gateway"]["meta"]["route"] == "small" and data["direct"]["meta"]["route"] == "large"
    assert (await c.post("/admin/cache/flush")).status_code == 401
    r = await c.post("/admin/cache/flush", headers={"Authorization": "Bearer admin"})
    assert r.status_code == 200


async def test_health_and_index(client_factory):
    c, _ = await client_factory()
    h = (await c.get("/health")).json()
    assert h["status"] == "ok" and h["router_mode"] == "rules" and 0 < h["router_threshold"] < 1
    assert "TokenWise" in (await c.get("/")).text
    assert len((await c.get("/v1/models")).json()["data"]) >= 4


@pytest.mark.parametrize("stream", [False, True])
async def test_outage_downgrade_is_not_a_saving_and_not_cached(client_factory, stream):
    c, gw = await client_factory()
    gw.pool.upstreams["large"].fail_next = 1
    body = chat("Explain how a B-tree splits.", model="tokenwise-large", stream=stream)
    r = await c.post("/v1/chat/completions", json=body)
    assert r.status_code == 200 and "[small:" in r.text
    await gw.drain()
    cost = gw.metrics.snapshot()["cost_usd"]
    assert cost["actual"] > 0 and cost["saved"] == 0

    r = await c.post("/v1/chat/completions", json=body)  # large is back: ask it, don't replay the weaker answer
    assert r.headers["x-tokenwise-cache"] == "miss" and "[large:" in r.text
    await gw.drain()
    assert (await c.post("/v1/chat/completions", json=body)).headers["x-tokenwise-cache"] == "exact"


async def test_escalation_served_by_small_is_a_downgrade(client_factory):
    c, gw = await client_factory()
    gw.pool.upstreams["small"].json_valid = False
    gw.pool.upstreams["large"].fail_next = 1
    r = await c.post("/v1/chat/completions", json=chat("Give JSON", response_format={"type": "json_object"}))
    tw = r.json()["tokenwise"]
    assert tw["escalated"] and tw["served_by"] == "small" and tw["downgraded"] and tw["saved_usd"] == 0
