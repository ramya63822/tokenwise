"""Pacing, backoff and resume logic of the benchmark tooling (no network)."""
import csv
import json
import time

import httpx
import pytest

from app.embeddings import HashEmbedder
from bench.client import Pacer, RequestFailed, post_chat
from bench.sweep_threshold import embed_all
from bench.replay import parse_args, replay
from scripts.label_with_oracle import run as run_labels

pytestmark = pytest.mark.asyncio


def scripted(*responses):
    """Client answering with the given (status, json, headers) in order."""
    it, calls = iter(responses), []

    def handler(request):
        calls.append(time.monotonic())
        status, body, headers = next(it)
        return httpx.Response(status, json=body, headers=headers)
    return httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://t"), calls


def ok(served_by="large", **tw):
    return 200, {"choices": [{"message": {"content": "a"}}], "tokenwise": {"served_by": served_by, **tw}}, {}


def err(status, code=None, **headers):
    return status, {"error": {"message": "x", "code": code}}, headers


async def test_pacer_spaces_requests():
    p, t = Pacer(rpm=1200), time.monotonic()  # 50 ms apart
    for _ in range(4):
        await p.acquire()
    assert time.monotonic() - t >= 0.14


async def test_backs_off_on_429_and_honours_retry_after():
    c, calls = scripted(err(429), err(429, **{"retry-after": "0.2"}), ok())
    data, _ = await post_chat(c, {}, Pacer(), backoff_s=0.05)
    assert data["tokenwise"]["served_by"] == "large"
    assert calls[1] - calls[0] >= 0.045 and calls[2] - calls[1] >= 0.19


async def test_silent_failover_is_retried_but_escalation_is_kept():
    c, calls = scripted(ok("small"), ok("large"))
    data, _ = await post_chat(c, {}, Pacer(), want_tier="large", backoff_s=0.001)
    assert data["tokenwise"]["served_by"] == "large" and len(calls) == 2
    c, _ = scripted(ok("large", escalated=True))
    assert (await post_chat(c, {}, Pacer(), want_tier="small"))[0]["tokenwise"]["escalated"]


@pytest.mark.parametrize("resp,fatal", [(err(429, "budget_exhausted"), True), (err(401, "invalid_key"), True),
                                        (err(400), False)])
async def test_no_retry_when_pointless(resp, fatal):
    c, calls = scripted(resp)
    with pytest.raises(RequestFailed) as e:
        await post_chat(c, {}, Pacer())
    assert e.value.fatal is fatal and len(calls) == 1


def workload(tmp_path, n):
    p = tmp_path / "w.jsonl"
    p.write_text("".join(json.dumps({"id": i, "group": f"g{i}", "kind": "fact", "expected": [],
                                     "prompt": f"Tell me fact {i} – é"}) + "\n" for i in range(n)), encoding="utf-8")
    return str(p)


async def test_replay_resumes_and_retries_failures(client_factory, tmp_path):
    c, gw = await client_factory()
    out, large = tmp_path / "o.jsonl", gw.pool.upstreams["large"]

    def args(*extra):
        return parse_args(["--mode", "baseline", "--workload", workload(tmp_path, 5), "--out", str(out),
                           "--backoff", "0.001", *extra])

    def read():
        return [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]

    assert await replay(c, args("--limit", "2"))
    with out.open("a", encoding="utf-8") as f:
        f.write(json.dumps({**read()[0], "id": 2, "prompt": "Tell me fact 2 – é", "status": "error"}) + '\n{"id": 3, "pro')
    assert large.calls == 2
    assert await replay(c, args())
    assert large.calls == 5  # 2 skipped; the failed and the half-written row were redone
    assert sorted(r["id"] for r in read()) == [0, 1, 2, 3, 4] and all(r["status"] == 200 for r in read())
    assert await replay(c, args()) and large.calls == 5  # nothing left to do

    with pytest.raises(SystemExit, match="different run"):  # other settings must not be blended in
        await replay(c, args("--max-tokens", "999"))
    assert len(read()) == 5
    assert await replay(c, args("--max-tokens", "999", "--fresh")) and large.calls == 10


async def test_replay_stops_when_budget_is_gone(client_factory, tmp_path):
    c, _ = await client_factory(gateway_keys="tw_test:test:0.0000001:1000")
    out = tmp_path / "o.jsonl"
    done = await replay(c, parse_args(["--mode", "baseline", "--workload", workload(tmp_path, 6), "--out", str(out),
                                       "--concurrency", "1"]))
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert not done and [r["status"] for r in rows] == [200, "error"]


async def test_gateway_resume_does_not_flush_cache(client_factory, tmp_path):
    c, gw = await client_factory()
    base = ["--mode", "gateway", "--workload", workload(tmp_path, 3), "--out", str(tmp_path / "o.jsonl"),
            "--admin-key", "admin"]
    await replay(c, parse_args([*base, "--limit", "2"]))
    await gw.drain()
    before = await gw.cache.store.count()
    await replay(c, parse_args(base))
    await gw.drain()
    assert await gw.cache.store.count() >= before > 0


async def test_labels_resume_and_empty_small_answer_means_large(client_factory, tmp_path):
    c, gw = await client_factory()
    out = tmp_path / "labels.csv"
    assert await run_labels(c, ["What is a?"], str(out), 2, 0) == 0
    calls = gw.pool.upstreams["small"].calls
    gw.pool.upstreams["small"]._answer = lambda payload: ""
    assert await run_labels(c, ["What is a?", "What is b?"], str(out), 2, 0) == 0
    assert gw.pool.upstreams["small"].calls == calls + 1
    with out.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [r["prompt"] for r in rows] == ["What is a?", "What is b?"] and rows[1]["label"] == "large"


async def test_gateway_run_retries_downgraded_answers():
    c, calls = scripted(ok("small", downgraded=True), ok("large"))
    data, _ = await post_chat(c, {}, Pacer(), backoff_s=0.001)
    assert data["tokenwise"]["served_by"] == "large" and len(calls) == 2


class FlakyEmbedder(HashEmbedder):
    def __init__(self, statuses):
        super().__init__(8)
        self.statuses, self.seen = list(statuses), []

    async def embed(self, text):
        self.seen.append(text)
        status = self.statuses.pop(0) if self.statuses else 200
        if status != 200:
            req = httpx.Request("POST", "http://t")
            raise httpx.HTTPStatusError("x", request=req, response=httpx.Response(status, request=req))
        return self.embed_sync(text)


async def test_sweep_embeddings_back_off_and_resume(tmp_path):
    store = tmp_path / "emb.jsonl"
    e = FlakyEmbedder([200, 429, 200, 400])
    with pytest.raises(RequestFailed):
        await embed_all(e, ["a", "b", "c"], Pacer(), store, backoff_s=0.001)
    assert e.seen == ["a", "b", "b", "c"]
    with open(store, "a") as f:
        f.write('{"model": "hash')  # killed mid-write
    e = FlakyEmbedder([])
    vecs = await embed_all(e, ["a", "b", "c"], Pacer(), store)
    assert e.seen == ["c"] and set(vecs) == {"a", "b", "c"}
    e = FlakyEmbedder([])
    await embed_all(e, ["a", "b", "c"], Pacer(), store)
    assert e.seen == []


async def test_used_up_daily_quota_stops_at_once():
    c, calls = scripted((502, {"error": {"code": "upstream_unavailable", "message":
                         "small: HTTP 429: Rate limit reached for model `m` on requests per day (RPD): Limit 100"}}, {}))
    with pytest.raises(RequestFailed) as e:
        await post_chat(c, {}, Pacer())
    assert e.value.fatal and len(calls) == 1


async def test_gateway_replay_refuses_failover_on_real_models(tmp_path):
    health = {"mock_provider": False, "models": {}, "failover": True, "semantic_entries": 0}
    c, _ = scripted((200, health, {}))
    with pytest.raises(SystemExit, match="TOKENWISE_PROFILE=bench"):
        await replay(c, parse_args(["--mode", "gateway", "--workload", workload(tmp_path, 1), "--out", str(tmp_path / "o")]))
