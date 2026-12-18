"""Build ORACLE router labels: for each prompt, get answers from the small and the large model
(through a running TokenWise, cache bypassed), then ask a judge model whether the small answer
is as good as the large one. label = small if acceptable, else large.

    python -m scripts.label_with_oracle --prompts data/prompts.txt --out data/router_oracle.csv \
        --gateway http://localhost:8000 --key tw_dev_key

Costs real tokens: ~3 calls per prompt. 300 prompts on Groq-class pricing is a few cents.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json

import httpx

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


async def ask(c: httpx.AsyncClient, model: str, content: str, json_mode: bool = False) -> str:
    body = {"model": model, "temperature": 0, "max_tokens": 600,
            "messages": [{"role": "user", "content": content}]}
    if json_mode:
        body["response_format"] = {"type": "json_object"}
    r = await c.post("/v1/chat/completions", json=body, headers={"x-tokenwise-cache": "bypass"})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"] or ""


async def label(c, sem, prompt):
    async with sem:
        a, b = await asyncio.gather(ask(c, "tokenwise-small", prompt), ask(c, "tokenwise-large", prompt))
        verdict = await ask(c, "tokenwise-large", JUDGE.format(prompt=prompt, a=a, b=b), json_mode=True)
        try:
            ok = bool(json.loads(verdict).get("acceptable"))
        except json.JSONDecodeError:
            ok = False
        return prompt, ("small" if ok else "large")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help="text file, one prompt per line")
    ap.add_argument("--out", default="data/router_oracle.csv")
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--concurrency", type=int, default=4)
    args = ap.parse_args()

    prompts = [l.strip() for l in open(args.prompts) if l.strip()]
    sem = asyncio.Semaphore(args.concurrency)
    async with httpx.AsyncClient(base_url=args.gateway, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        results = await asyncio.gather(*(label(c, sem, p) for p in prompts))
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "label", "source"])
        for p, l in results:
            w.writerow([p, l, "oracle-judge"])
    n_small = sum(1 for _, l in results if l == "small")
    print(f"wrote {len(results)} labels ({n_small} small / {len(results) - n_small} large) to {args.out}")


if __name__ == "__main__":
    asyncio.run(main())
