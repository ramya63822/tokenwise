"""End-to-end checks against the REAL models of a profile. Costs about 8 LLM requests.

    python -m scripts.live_check                                  # deployment profile (.env)
    TOKENWISE_PROFILE=bench python -m scripts.live_check          # benchmark profile (.env + .env.bench)
    python -m scripts.live_check --break-gemini                   # forced Gemini -> Groq failover, 3 requests
                                                                  # (needs a Groq fallback in .env)

The gateway runs inside this process with empty in-memory caches, so neither a running server nor the
Redis/Qdrant data is touched. --break-gemini points every Gemini URL (models and embeddings) at a closed
local port, which is what a full Gemini outage looks like to the gateway.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from urllib.parse import urlparse

import httpx

from app.config import Settings, get_settings
from app.main import create_app
from app.gateway import Gateway
from bench.report import final_number

DEAD_URL = "http://127.0.0.1:9/v1"
PUZZLE = ("A number leaves remainder 3 when divided by 5, remainder 2 when divided by 7 and remainder 2 when divided "
          "by 9. What is the smallest positive one? Finish with a line of the form \"Answer: <number>\".")  # 128
GROQ_LARGE = "openai/gpt-oss-120b"


def break_gemini(s: Settings) -> list[str]:
    broken = [t for t in ("small", "large", "fallback", "embedding")
              if urlparse(getattr(s, f"{t}_base_url")).hostname == "generativelanguage.googleapis.com"]
    for t in broken:
        setattr(s, f"{t}_base_url", DEAD_URL)
    return broken


class Checks:
    def __init__(self, c: httpx.AsyncClient, gw: Gateway):
        self.c, self.gw, self.failed = c, gw, 0

    async def ask(self, prompt: str, model: str = "auto", **kw) -> httpx.Response:
        body = {"model": model, "temperature": 0, "max_tokens": 2048,
                "messages": [{"role": "user", "content": prompt}], **kw}
        r = await self.c.post("/v1/chat/completions", json=body)
        await self.gw.drain()  # cache writes happen in the background
        return r

    def report(self, name: str, ok: bool, detail: str) -> None:
        self.failed += not ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}", flush=True)

    async def check(self, name: str, prompt: str, want: dict, answer=lambda a: bool(a.strip()), **kw) -> None:
        r = await self.ask(prompt, **kw)
        if r.status_code != 200:
            return self.report(name, False, f"HTTP {r.status_code} {r.text[:300]}")
        d = r.json()
        tw, choice = d["tokenwise"], d["choices"][0]
        text = choice["message"].get("content") or ""
        wrong = {k: tw.get(k) for k, v in want.items() if tw.get(k) != v}
        ok = not wrong and answer(text) and choice.get("finish_reason") != "length"
        self.report(name, ok, f"cache={tw['cache']} route={tw.get('route')} by={tw.get('served_by')} "
                    f"({tw.get('served_model')}) failovers={tw['failovers']} {tw['latency_ms'] / 1000:.1f}s "
                    f"tokens={tw['prompt_tokens']}+{tw['completion_tokens']} cost=${tw['cost_usd']:.6f}"
                    + (f" similarity={tw['similarity']}" if tw.get("similarity") else "")
                    + ("" if ok else f"\n      unexpected={wrong} finish={choice.get('finish_reason')} answer={text[-200:]!r}"))

    async def stream(self, name: str, prompt: str, upstream: str) -> None:
        r = await self.ask(prompt, model="tokenwise-small", stream=True)
        chunks = [json.loads(x[6:]) for x in r.text.splitlines() if x.startswith("data: {")]
        text = "".join((ch.get("delta") or {}).get("content") or "" for c in chunks for ch in c.get("choices") or [])
        usage = [c["usage"] for c in chunks if c.get("usage")]
        models = {c["model"] for c in chunks if c.get("model")}
        ok = (r.status_code == 200 and bool(text) and "data: [DONE]" in r.text and bool(usage)
              and models == {self.gw.pool.upstreams[upstream].model})
        self.report(name, ok, f"HTTP {r.status_code}, {len(chunks)} chunks, model={models}, usage reported={bool(usage)}"
                    + ("" if ok else f"\n      {r.text[:300]}"))


async def normal(t: Checks) -> None:
    kenya = lambda a: "Nairobi" in a  # noqa: E731
    await t.check("easy question -> small", "What is the capital of Kenya?", {"cache": "miss", "served_by": "small", "failovers": 0}, kenya)
    await t.check("same again -> exact hit", "What is the capital of Kenya?", {"cache": "exact"}, kenya)
    await t.check("paraphrase -> semantic hit", "Which city is the capital of Kenya?", {"cache": "semantic"}, kenya)
    await t.check("8 km in miles", "What is 8 km in miles?", {"cache": "miss", "served_by": "small"}, lambda a: "4.9" in a or "5.0" in a)
    await t.check("8 miles in km is not served from it", "What is 8 miles in km?", {"cache": "miss", "served_by": "small"},
                  lambda a: "12.8" in a or "12.9" in a)

    def is_json(a: str) -> bool:
        try:
            return {"name", "age"} <= set(json.loads(a))
        except (ValueError, TypeError):
            return False
    await t.check("JSON mode", "Return a JSON object with the keys name and age for: Asha is 31.", {"served_by": "small"},
                  is_json, response_format={"type": "json_object"})
    await t.stream("streaming", "Name three primary colours.", "small")
    await t.check("hard question -> large", PUZZLE, {"cache": "miss", "served_by": "large", "failovers": 0},
                  lambda a: final_number(a) == "128", model="tokenwise-large")


async def gemini_down(t: Checks) -> None:
    groq = {"served_by": "fallback", "served_model": GROQ_LARGE}
    await t.check("small tier fails over to Groq", "What is the capital of Kenya?", {**groq, "failovers": 2},
                  lambda a: "Nairobi" in a, model="tokenwise-small")
    await t.check("large tier fails over to Groq", PUZZLE, {**groq, "failovers": 1, "downgraded": True},
                  lambda a: final_number(a) == "128", model="tokenwise-large")
    await t.stream("streaming fails over to Groq", "Name three primary colours.", "fallback")


async def run(s: Settings, broken: bool) -> int:
    gw = Gateway(s)
    app = create_app(s, gw)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway", timeout=300,
                                     headers={"Authorization": f"Bearer {next(iter(gw.keys))}"}) as c:
            h = (await c.get("/health")).json()
            print(f"profile={h['profile']} failover={h['failover']} mock={h['mock_provider']} models={h['models']}")
            t = Checks(c, gw)
            await (gemini_down(t) if broken else normal(t))
    print("ALL PASSED" if not t.failed else f"{t.failed} FAILED")
    return t.failed


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--break-gemini", action="store_true")
    args = ap.parse_args()
    s = get_settings().model_copy(update={"redis_url": "", "qdrant_url": "", "langfuse_public_key": ""})
    if s.use_mock_provider:
        raise SystemExit("USE_MOCK_PROVIDER=true: this script checks real models.")
    if args.break_gemini:
        broken = break_gemini(s)
        if "fallback" in broken or not s.fallback_model:
            raise SystemExit("This profile has no fallback outside Gemini, so it can't survive a Gemini outage.")
        print("Gemini made unreachable for:", ", ".join(broken))
    sys.exit(1 if asyncio.run(run(s, args.break_gemini)) else 0)


if __name__ == "__main__":
    main()
