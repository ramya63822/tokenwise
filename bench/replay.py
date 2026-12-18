"""Replay a workload against a running TokenWise and record every response.

    # 1) baseline: everything on the large model, cache bypassed
    python -m bench.replay --mode baseline --url https://YOUR-APP.onrender.com --key $KEY
    # 2) gateway: model=auto, caches on (start from an empty cache: pass --admin-key to flush)
    python -m bench.replay --mode gateway --url https://YOUR-APP.onrender.com --key $KEY --admin-key $ADMIN

Requests are sent in workload order with modest concurrency, so later paraphrases can hit
entries written by earlier ones, the same as real traffic.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx


async def one(c: httpx.AsyncClient, row: dict, mode: str, temperature: float, retries: int = 3) -> dict:
    body = {"model": "tokenwise-large" if mode == "baseline" else "auto", "temperature": temperature,
            "max_tokens": 300, "messages": [{"role": "user", "content": row["prompt"]}]}
    headers = {"x-tokenwise-cache": "bypass"} if mode == "baseline" else {}
    for attempt in range(retries):
        t = time.perf_counter()
        try:
            r = await c.post("/v1/chat/completions", json=body, headers=headers)
        except httpx.HTTPError as e:
            err = str(e)
        else:
            wall = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                data = r.json()
                tw = data.get("tokenwise", {})
                return {**row, "mode": mode, "status": 200, "client_latency_ms": round(wall, 1),
                        "answer": data["choices"][0]["message"].get("content") or "", **{f"tw_{k}": v for k, v in tw.items()}}
            err = f"HTTP {r.status_code}: {r.text[:200]}"
            if r.status_code not in (429, 502, 503):
                break
        await asyncio.sleep(2 ** attempt)
    return {**row, "mode": mode, "status": "error", "error": err}


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "gateway"], required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--admin-key", default="")
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.workload)]
    if args.limit:
        rows = rows[: args.limit]
    out = Path(args.out or f"bench/results/{args.mode}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    async with httpx.AsyncClient(base_url=args.url, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        if args.mode == "gateway" and args.admin_key:
            r = await c.post("/admin/cache/flush", headers={"Authorization": f"Bearer {args.admin_key}"})
            print("cache flush:", r.status_code, r.text[:100])
        sem = asyncio.Semaphore(args.concurrency)
        done = 0

        async def run(row):
            nonlocal done
            async with sem:
                res = await one(c, row, args.mode, args.temperature)
            done += 1
            if done % 50 == 0:
                print(f"  {done}/{len(rows)}")
            return res

        t0 = time.time()
        results = await asyncio.gather(*(run(r) for r in rows))
    with out.open("w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    errors = sum(1 for r in results if r["status"] != 200)
    print(f"{args.mode}: {len(results)} requests in {time.time() - t0:.0f}s, {errors} errors -> {out}")


if __name__ == "__main__":
    asyncio.run(main())
