"""Pacing, backoff and resume logic of the benchmark tooling (no network)."""
import csv
import json
import time
from pathlib import Path

import httpx
import pytest

from app.embeddings import HashEmbedder
from app.providers import UpstreamError
from bench.client import Pacer, RequestFailed, post_chat
from bench.sweep_threshold import embed_all
from bench.replay import parse_args, replay
from scripts.label_with_oracle import check_answer, load_items, run as run_labels, small_is_a, verdict
from scripts.review_labels import agreement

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
    judge_says(gw, '{"a_acceptable": true, "b_acceptable": true, "why": "ok"}')
    out = tmp_path / "labels.csv"
    assert await run_labels(c, [{"prompt": "What is a?"}], str(out), 2, 0) == 0
    calls = gw.pool.upstreams["small"].calls
    gw.pool.upstreams["small"]._answer = lambda payload: ""
    assert await run_labels(c, [{"prompt": "What is a?"}, {"prompt": "What is b?"}], str(out), 2, 0) == 0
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


def judge_says(gw, text):
    large = gw.pool.upstreams["large"]
    large._answer = lambda p: text if "ANSWER A:" in p["messages"][0]["content"] else "large answer"
    return large


async def test_labels_repeat_no_call_after_the_quota_ran_out(client_factory, tmp_path, monkeypatch):
    c, gw = await client_factory(failover_enabled=False)
    out, small = tmp_path / "labels.csv", gw.pool.upstreams["small"]
    large = judge_says(gw, 'Sure: {"a_acceptable": true, "b_acceptable": true, "why": "Both are right."}')
    real, asked = large.chat, []

    async def quota_after_one(payload):  # the large model answers, then the judge call hits the daily limit
        if asked:
            raise UpstreamError("large: HTTP 429: limit on requests per day (RPD)", 429)
        asked.append(1)
        return await real(payload)
    monkeypatch.setattr(large, "chat", quota_after_one)
    assert await run_labels(c, [{"prompt": "What is a?"}], str(out), 1, 0) == 1
    with (tmp_path / "labels.answers.jsonl").open("a", encoding="utf-8") as f:
        f.write('{"prompt": "What')  # killed mid-write
    assert (small.calls, large.calls) == (1, 1)

    monkeypatch.setattr(large, "chat", real)
    assert await run_labels(c, [{"prompt": "What is a?"}], str(out), 1, 0) == 0
    assert (small.calls, large.calls) == (1, 2)  # only the judge call was missing
    with out.open(newline="", encoding="utf-8") as f:
        assert [(r["label"], r["source"], r["why"].split("] ")[1]) for r in csv.DictReader(f)] == [
            ("small", "oracle-judge", "Both are right.")]


async def test_unclear_verdict_is_left_out_not_guessed(client_factory, tmp_path, capsys):
    c, gw = await client_factory()
    judge_says(gw, "I can't decide.")
    out = tmp_path / "labels.csv"
    assert await run_labels(c, [{"prompt": "What is a?"}], str(out), 1, 0) == 0
    with out.open(newline="", encoding="utf-8") as f:
        assert list(csv.DictReader(f)) == []
    assert "1 unclear (left out" in capsys.readouterr().out
    said = '{"a_acceptable": false, "b_acceptable": true, "why": "A says \\"5\\", not 6."}'
    assert verdict(said, True) == (False, '[small = A] A says "5", not 6.') and verdict(said, False)[0] is True


async def test_labels_of_other_models_are_not_mixed(client_factory, tmp_path):
    out = str(tmp_path / "labels.csv")
    c, gw = await client_factory()
    judge_says(gw, '{"a_acceptable": true, "b_acceptable": true}')
    await run_labels(c, [{"prompt": "What is a?"}], out, 1, 0)
    c, _ = await client_factory(large_model="another")
    with pytest.raises(SystemExit, match="other models"):
        await run_labels(c, [{"prompt": "What is b?"}], out, 1, 0)


async def test_router_prompts_are_separate_from_the_benchmark():
    root = Path(__file__).resolve().parent.parent
    prompts = [i["prompt"] for i in load_items(str(root / "data" / "router_prompts.jsonl"))]
    assert len(prompts) == len(set(prompts)) == 150
    rows = [json.loads(line) for line in (root / "bench" / "workload.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not {" ".join(p.lower().split()) for p in prompts} & {" ".join(r["prompt"].lower().split()) for r in rows}


async def test_order_is_random_per_prompt_and_the_verdict_follows_it(client_factory, tmp_path):
    c, gw = await client_factory()
    prompts, seen = [f"Open question {i}" for i in range(40)], []
    gw.pool.upstreams["small"]._answer = lambda p: "SMALL"

    def large(payload):  # a judge that only ever accepts answer A
        text = payload["messages"][0]["content"]
        if "ANSWER A:" not in text:
            return "LARGE"
        seen.append("ANSWER A:\nSMALL" in text)
        return '{"a_acceptable": true, "b_acceptable": false, "why": "x"}'
    gw.pool.upstreams["large"]._answer = large
    out = tmp_path / "labels.csv"
    assert await run_labels(c, [{"prompt": p} for p in prompts], str(out), 1, 0) == 0
    assert seen == [small_is_a(p) for p in prompts] and 10 < sum(seen) < 30
    with out.open(newline="", encoding="utf-8") as f:
        assert [r["label"] == "small" for r in csv.DictReader(f)] == seen


async def test_known_answers_decide_the_label_and_audit_the_judge(client_factory, tmp_path):
    c, gw = await client_factory()
    items = [{"prompt": "What is 2 + 2?", "check": "number", "answer": "4"},
             {"prompt": "What is 3 + 3?", "check": "number", "answer": "6"},
             {"prompt": "What is 5 + 5?", "check": "number", "answer": "10"}, {"prompt": "Write a poem."}]
    said = {"2 + 2": "Answer: 4", "3 + 3": "Answer: 7", "5 + 5": "ten"}  # right, wrong, no final line
    gw.pool.upstreams["small"]._answer = lambda p: next((a for q, a in said.items() if q in p["messages"][0]["content"]), "Roses")
    judge_says(gw, '{"a_acceptable": true, "b_acceptable": true, "why": "fine"}')
    out = tmp_path / "labels.csv"
    assert await run_labels(c, items, str(out), 1, 0) == 0
    with out.open(newline="", encoding="utf-8") as f:
        assert [(r["label"], r["source"]) for r in csv.DictReader(f)] == [
            ("small", "expected-answer"), ("large", "expected-answer"), ("small", "oracle-judge"), ("small", "oracle-judge")]
    saved = [json.loads(x) for x in (tmp_path / "labels.answers.jsonl").read_text(encoding="utf-8").splitlines() if x]
    a = agreement(items, {(r["prompt"], r["step"]): r["text"] for r in saved})
    assert a["counts"]["both"] == 2 and a["counts"]["agree"] == 1 and a["counts"]["accepted a wrong answer"] == 1
    calls = gw.pool.upstreams["large"].calls
    assert await run_labels(c, items, str(out), 1, 0) == 0 and gw.pool.upstreams["large"].calls == calls


@pytest.mark.parametrize("check,answer,said,ok", [
    ("number", "36", "**Answer:** 36%", True), ("number", "36", "Answer: 34", False), ("number", "36", "It is 36", None),
    ("text", "1989", "Answer: 9 November 1989", True),
    ("text", "marquez", "Answer: Gabriel García Márquez", True), ("text", "knave", "Answer: \\text{Knave}", True),
    ("text", "sek", "Answer: seksual", False), ("text", "help@example.com", "Answer: help@example.com", True),
    ("output", "[1, 3, 5, 6]", "Answer: 1 3 5 6", True), ("output", "[1, 3, 5, 6]", "Answer:\n```\n[1, 3, 5, 6]\n```", True),
    ("output", "a e g", "Answer: a g e", False), ("output", "f1 ValueError", "Answer: f1 ValueError", True)])
async def test_check_answer(check, answer, said, ok):
    assert check_answer({"check": check, "answer": answer}, said) is ok


async def test_fractions_may_be_rounded():
    item = {"check": "number", "answer": "32/3", "approx": True}
    assert check_answer(item, "Answer: 10.67") and not check_answer(item, "Answer: 10.5")


def test_run_until_done_labels_mode_resumes_labelling_on_the_router_prompts():
    """bench/run_until_done.ps1 -Mode labels: the 150 separate router prompts, never the workload, never --fresh."""
    ps1 = (Path(__file__).parent.parent / "bench" / "run_until_done.ps1").read_text(encoding="utf-8")
    assert '"baseline", "labels", "gateway"' in ps1
    labels = ps1[ps1.index('if ($Mode -eq "labels")'):ps1.index("} else {")]
    assert "scripts.label_with_oracle" in labels and '"data/router_prompts.jsonl"' in labels
    assert '"data/router_oracle.csv"' in labels and "--no-audit" not in labels
    assert '"--fresh"' not in ps1 and "workload" not in labels


def test_run_until_done_gateway_mode_refuses_in_memory_caches():
    """The gateway run spans days: it must stop before replaying if Redis or Qdrant isn't in use,
    because an in-memory cache would be wiped by any server restart and lower the hit rates."""
    ps1 = (Path(__file__).parent.parent / "bench" / "run_until_done.ps1").read_text(encoding="utf-8")
    check = ps1[ps1.index('if ($Mode -eq "gateway" -and'):]
    check = check[:check.index("\n")]
    assert '$health.kv_backend -ne "redis"' in check and "-not $health.kv_ok" in check
    assert '$health.vector_backend -ne "qdrant"' in check
    assert ps1.index('if ($Mode -eq "gateway" -and') < ps1.index("while ($true)")


def test_run_until_done_gateway_mode_requires_the_trained_router():
    ps1 = (Path(__file__).parent.parent / "bench" / "run_until_done.ps1").read_text(encoding="utf-8")
    assert 'if ($Mode -eq "gateway" -and $health.router_mode -ne "trained")' in ps1
    assert ps1.index('$health.router_mode -ne "trained"') < ps1.index("while ($true)")


def test_bench_profile_pins_the_trained_router():
    env = (Path(__file__).parent.parent / ".env.bench.example").read_text(encoding="utf-8")
    assert "ROUTER_MODEL_PATH=models/router.joblib" in env and "ROUTER_THRESHOLD=0.3" in env
