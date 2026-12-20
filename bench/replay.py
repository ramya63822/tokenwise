"""Replay a workload against a running TokenWise and record every response.

    # 1) baseline: everything on the large model, cache bypassed. --unique sends each distinct prompt
    #    once; bench.report weights it by how often the workload repeats it
    python -m bench.replay --mode baseline --unique --key $KEY --rpm 8
    # 2) gateway: model=auto, caches on (start from an empty cache: pass --admin-key to flush).
    #    Always the full workload in order: cache hits depend on the repeats.
    python -m bench.replay --mode gateway --key $KEY --admin-key $ADMIN --rpm 8

Requests are sent in workload order with modest concurrency, so later paraphrases can hit
entries written by earlier ones, the same as real traffic.

Each result is appended as soon as it arrives. Run the same command again to resume: ids that
already succeeded are skipped, failed ones are retried. --fresh discards the file and starts over.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

from bench.client import Pacer, RequestFailed, post_chat

STOP_AFTER_FAILURES = 5  # in a row, each after all its retries: e.g. the daily quota is used up


def load_previous(out: Path, rows: list[dict], run: dict) -> list[dict]:
    """Successful rows of an earlier, interrupted run. Refuses to mix runs that differ in settings,
    models or mock/real provider, because the report would silently blend them."""
    if not out.exists():
        return []
    prompts = {r["id"]: r["prompt"] for r in rows}
    kept = []
    for line in out.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # half-written last line of a killed run
        if r.get("run") != run or prompts.get(r["id"]) != r["prompt"]:
            raise SystemExit(f"{out} comes from a different run (settings, models, mock/real or workload).\n"
                             f"  file: {r.get('run')}\n  now:  {run}\n"
                             "Pass --fresh to discard it, or --out to write elsewhere.")
        if r["status"] == 200:
            kept.append(r)
    return kept


def first_of_each_prompt(rows: list[dict]) -> list[dict]:
    seen: dict[str, dict] = {}
    for r in rows:
        seen.setdefault(" ".join(r["prompt"].split()), r)
    return list(seen.values())


async def replay(c: httpx.AsyncClient, args: argparse.Namespace) -> bool:
    """Returns True when every selected row has a successful result."""
    with open(args.workload, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    if args.unique:
        if args.mode != "baseline":
            raise SystemExit("--unique is for the baseline only: the gateway run needs the repeats to get cache hits.")
        rows = first_of_each_prompt(rows)
    out = Path(args.out or f"bench/results/{args.mode}.jsonl")
    out.parent.mkdir(parents=True, exist_ok=True)

    r = await c.get("/health")
    r.raise_for_status()
    health = r.json()
    run = {"mode": args.mode, "mock": health["mock_provider"], "models": health["models"],
           "temperature": args.temperature, "max_tokens": args.max_tokens}
    if args.mode == "gateway" and health["failover"] and not health["mock_provider"]:
        raise SystemExit("The gateway has failover on. A throttled small model would be answered by the large one and "
                         "cached, which distorts cost, routing and quality.\nStart it with TOKENWISE_PROFILE=bench.")
    previous = [] if args.fresh else load_previous(out, rows, run)
    tmp = out.with_suffix(".tmp")  # drop old error rows without risking the good ones
    tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in previous), encoding="utf-8")
    tmp.replace(out)

    done_ids = {r["id"] for r in previous}
    selected = rows[: args.limit] if args.limit else rows
    todo = [r for r in selected if r["id"] not in done_ids]
    if previous:
        print(f"resuming: {len(selected) - len(todo)} already done, {len(todo)} to go")
    if args.mode == "gateway":
        if previous:  # flushing now would throw away the hits the remaining rows should get
            print("cache not flushed (resumed run)")
            if health["semantic_entries"] == 0:
                print("WARNING: the semantic cache is empty, so hit rates will be understated. "
                      "Use Redis/Qdrant for a resumable run, or start over with --fresh.")
        elif args.admin_key:
            r = await c.post("/admin/cache/flush", headers={"Authorization": f"Bearer {args.admin_key}"})
            print("cache flush:", r.status_code, r.text[:100])

    baseline = args.mode == "baseline"
    pacer, sem = Pacer(args.rpm), asyncio.Semaphore(args.concurrency)
    ok = failed = in_a_row = truncated = 0
    stop = ""
    t0 = time.time()

    with out.open("a", encoding="utf-8") as f:
        async def one(row: dict) -> None:
            nonlocal ok, failed, in_a_row, truncated, stop
            async with sem:
                if stop:
                    return
                body = {"model": "tokenwise-large" if baseline else "auto", "temperature": args.temperature,
                        "max_tokens": args.max_tokens, "messages": [{"role": "user", "content": row["prompt"]}]}
                try:
                    data, ms = await post_chat(c, body, pacer, {"x-tokenwise-cache": "bypass"} if baseline else None,
                                               want_tier="large" if baseline else None, backoff_s=args.backoff)
                except RequestFailed as e:
                    res = {**row, "mode": args.mode, "run": run, "status": "error", "error": str(e)}
                    failed, in_a_row = failed + 1, in_a_row + 1
                    if e.fatal or in_a_row >= STOP_AFTER_FAILURES:
                        stop = stop or str(e)
                else:
                    choice = data["choices"][0]
                    res = {**row, "mode": args.mode, "run": run, "status": 200, "client_latency_ms": round(ms, 1),
                           "answer": choice["message"].get("content") or "",
                           "finish_reason": choice.get("finish_reason"),
                           **{f"tw_{k}": v for k, v in data.get("tokenwise", {}).items()}}
                    ok, in_a_row = ok + 1, 0
                    truncated += res["finish_reason"] == "length"
                f.write(json.dumps(res, ensure_ascii=False) + "\n")
                f.flush()
                if (ok + failed) % 50 == 0:
                    print(f"  {ok + failed}/{len(todo)}")

        await asyncio.gather(*(one(r) for r in todo))

    print(f"{args.mode}: {ok} ok, {failed} errors, {len(todo) - ok - failed} not attempted "
          f"in {time.time() - t0:.0f}s -> {out}")
    if truncated:
        print(f"WARNING: {truncated} answers were cut off at --max-tokens {args.max_tokens} "
              "(thinking tokens count towards it).")
    if stop:
        print(f"Stopped early: {stop}\nRun the same command again later to resume.")
    return ok == len(todo)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "gateway"], required=True)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--admin-key", default="")
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--unique", action="store_true", help="baseline only: send each distinct prompt once")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute, retries included (0 = unlimited)")
    ap.add_argument("--backoff", type=float, default=5.0, help="first wait after a 429, doubled each time (max 60 s)")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=2048, help="includes thinking tokens; same for both runs")
    ap.add_argument("--fresh", action="store_true", help="discard earlier results instead of resuming")
    ap.add_argument("--out", default="")
    return ap.parse_args(argv)


async def main() -> None:
    args = parse_args()
    async with httpx.AsyncClient(base_url=args.url, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        complete = await replay(c, args)
    sys.exit(0 if complete else 1)


if __name__ == "__main__":
    asyncio.run(main())
