"""Build ORACLE router labels: for each prompt, get answers from the small and the large model
(through a running TokenWise, cache bypassed), then ask a judge model whether the small answer
is as good as the large one. label = small if acceptable, else large.

    python -m scripts.label_with_oracle --prompts data/prompts.txt --out data/router_oracle.csv \
        --gateway http://localhost:8000 --key tw_dev_key --rpm 8

Costs real tokens: ~3 calls per prompt, so 300 prompts at --rpm 8 take about 2 hours.
Don't label prompts of the benchmark workload: the router would be tested on its training data.
Labels are appended as they arrive; run the same command again to resume.
Changing models? Use a new --out file, otherwise old and new labels mix.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import sys
from pathlib import Path

import httpx

from bench.client import Pacer, RequestFailed, post_chat

JUDGE = """You are grading two answers to the same user prompt.
Answer A comes from a small model, Answer B from a large model.
Is Answer A acceptable for the user, i.e. correct, complete and about as useful as Answer B?
Reply with JSON only: {{"acceptable": true|false, "why": "<one short sentence>"}}

PROMPT:
{prompt}

ANSWER A:
{a}

ANSWER B:
{b}"""


async def ask(c: httpx.AsyncClient, pacer: Pacer, tier: str, content: str, json_mode: bool = False) -> dict:
    body = {"model": f"tokenwise-{tier}", "temperature": 0, "max_tokens": 2048,  # includes thinking
            "messages": [{"role": "user", "content": content}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    # want_tier: a label is worthless if a throttled model's answer came from the other one
    data, _ = await post_chat(c, body, pacer, {"x-tokenwise-cache": "bypass"}, want_tier=tier)
    return data


def text(data: dict) -> str:
    return data["choices"][0]["message"].get("content") or ""


async def label(c: httpx.AsyncClient, pacer: Pacer, prompt: str) -> str:
    a = await ask(c, pacer, "small", prompt)
    if a["tokenwise"].get("escalated"):  # small model gave nothing usable; this answer is the large model's
        return "large"
    b = await ask(c, pacer, "large", prompt)
    verdict = await ask(c, pacer, "large", JUDGE.format(prompt=prompt, a=text(a), b=text(b)), json_mode=True)
    try:
        ok = bool(json.loads(text(verdict)).get("acceptable"))
    except (json.JSONDecodeError, AttributeError):
        ok = False
    return "small" if ok else "large"


async def run(c: httpx.AsyncClient, prompts: list[str], out: str, concurrency: int, rpm: float) -> int:
    """Appends each label as it arrives; prompts already in `out` are skipped. Returns how many are missing."""
    path = Path(out)
    done: set[str] = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            done = {r["prompt"] for r in csv.DictReader(f)}
    todo = [p for p in dict.fromkeys(prompts) if p not in done]
    print(f"{len(done)} labels already in {out}, {len(todo)} to go")
    pacer, sem = Pacer(rpm), asyncio.Semaphore(concurrency)
    n, stop = {"small": 0, "large": 0}, ""

    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["prompt", "label", "source"])

        async def one(prompt: str) -> None:
            nonlocal stop
            async with sem:
                if stop:
                    return
                try:
                    result = await label(c, pacer, prompt)
                except RequestFailed as e:  # already retried with backoff: quota used up or misconfigured
                    stop = stop or str(e)
                    return
                w.writerow([prompt, result, "oracle-judge"])
                f.flush()
                n[result] += 1

        await asyncio.gather(*(one(p) for p in todo))
    missing = len(todo) - n["small"] - n["large"]
    print(f"added {n['small']} small / {n['large']} large labels to {out}")
    if stop:
        print(f"Stopped early with {missing} prompts unlabelled: {stop}\nRun the same command again later to resume.")
    return missing


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="text file, one prompt per line")
    ap.add_argument("--out", default="data/router_oracle.csv")
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute, retries included (0 = unlimited)")
    args = ap.parse_args()

    with open(args.prompts, encoding="utf-8") as f:
        prompts = [line.strip() for line in f if line.strip()]
    async with httpx.AsyncClient(base_url=args.gateway, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        sys.exit(1 if await run(c, prompts, args.out, args.concurrency, args.rpm) else 0)


if __name__ == "__main__":
    asyncio.run(main())
