"""Build ORACLE router labels: for each prompt, get answers from the small and the large model
(through a running TokenWise, cache bypassed), then ask a judge model whether the small answer
is as good as the large one. label = small if acceptable, else large.

    python -m scripts.label_with_oracle --prompts data/router_prompts.jsonl --out data/router_oracle.csv \
        --gateway http://localhost:8000 --key tw_dev_key --rpm 8

Costs 3 calls per prompt, 2 of them to the large model. Every answer is saved as it arrives (next to
--out, in *.answers.jsonl), so a run stopped by the daily quota resumes without repeating a call: run
the same command again. Answers of other models are never mixed in.
Don't label prompts of the benchmark workload: the router would be tested on its training data.

Known limit: the judge is the large model itself, so it may prefer its own answer. It is not told which
model wrote which answer. Spot-check the labels: the "why" column holds its reason.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
from pathlib import Path

import httpx

from bench.client import Pacer, RequestFailed, post_chat

STOP_AFTER_FAILURES = 5  # in a row
MAX_TOKENS = 2048  # includes thinking; same as the benchmark

JUDGE = """Two assistants answered the same user prompt. Decide whether Answer A is good enough to send to the user.
Either answer may be wrong: check facts, calculations, code and every requirement in the prompt yourself.
Answer A is acceptable if it is correct, does everything the prompt asks, and is about as useful as Answer B.
Being shorter or worded differently is fine. A wrong result, a missed requirement or a cut-off answer is not.
Reply with JSON only: {{"acceptable": true|false, "why": "<one short sentence>"}}

PROMPT:
{prompt}

ANSWER A:
{a}

ANSWER B:
{b}"""


class Answers:
    """Every model answer, appended to a JSONL file the moment it arrives."""

    def __init__(self, path: Path, run: dict):
        self.run, self.saved = run, {}
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:  # half-written last line of a killed run
                    continue
                if r["run"] != run:
                    raise SystemExit(f"{path} holds answers of other models.\n  file: {r['run']}\n  now:  {run}\n"
                                     "Use a new --out file.")
                self.saved[r["prompt"], r["step"]] = r
        self.f = path.open("a", encoding="utf-8")
        if self.f.tell():
            self.f.write("\n")  # never append to a half-written line

    async def get(self, prompt: str, step: str, ask) -> dict:
        if (prompt, step) not in self.saved:
            data = await ask()
            choice = data["choices"][0]
            r = {"prompt": prompt, "step": step, "run": self.run, "text": choice["message"].get("content") or "",
                 "finish_reason": choice.get("finish_reason"), "escalated": bool(data["tokenwise"].get("escalated"))}
            self.f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.f.flush()
            self.saved[prompt, step] = r
        return self.saved[prompt, step]


def verdict(text: str) -> tuple[bool | None, str]:
    """(acceptable, why). None if the judge gave no usable verdict. JSON mode is not used because Groq
    rejects the whole request when the output isn't valid JSON, and a retry costs quota."""
    ok = re.search(r'"acceptable"\s*:\s*(true|false)', text, re.I)
    why = re.search(r'"why"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    return (ok.group(1).lower() == "true" if ok else None), (why.group(1).replace('\\"', '"') if why else "")


async def label(c: httpx.AsyncClient, pacer: Pacer, answers: Answers, prompt: str) -> tuple[str, str]:
    def ask(tier: str, content: str):
        body = {"model": f"tokenwise-{tier}", "temperature": 0, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "user", "content": content}]}
        # want_tier: a label is worthless if a throttled model's answer came from the other one
        return lambda: _post(c, body, pacer, tier)

    a = await answers.get(prompt, "small", ask("small", prompt))
    if a["escalated"]:  # small model gave nothing usable; this answer is the large model's
        return "large", "small model returned nothing"
    b = await answers.get(prompt, "large", ask("large", prompt))
    j = await answers.get(prompt, "judge", ask("large", JUDGE.format(prompt=prompt, a=a["text"], b=b["text"])))
    ok, why = verdict(j["text"])
    return ("unclear" if ok is None else "small" if ok else "large"), why


async def _post(c: httpx.AsyncClient, body: dict, pacer: Pacer, tier: str) -> dict:
    data, _ = await post_chat(c, body, pacer, {"x-tokenwise-cache": "bypass"}, want_tier=tier)
    return data


def load_prompts(path: str) -> list[str]:
    """.jsonl: the "prompt" field only, so notes such as "expected" can't reach a model. Else one per line."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line)["prompt"] for line in lines] if path.endswith(".jsonl") else lines


async def run(c: httpx.AsyncClient, prompts: list[str], out: str, concurrency: int, rpm: float) -> int:
    """Appends each label as it arrives; prompts already in `out` are skipped. Returns how many are missing."""
    path = Path(out)
    done: set[str] = set()
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            done = {r["prompt"] for r in csv.DictReader(f)}
    todo = [p for p in dict.fromkeys(prompts) if p not in done]
    r = await c.get("/health")
    r.raise_for_status()
    health = r.json()
    answers = Answers(path.with_suffix(".answers.jsonl"),
                      {"mock": health["mock_provider"], "models": {t: health["models"][t] for t in ("small", "large")}})
    print(f"{len(done)} labels already in {out}, {len(todo)} to go, {len(answers.saved)} model answers saved")
    pacer, sem = Pacer(rpm), asyncio.Semaphore(concurrency)
    n, stop, in_a_row = {"small": 0, "large": 0, "unclear": 0}, "", 0

    with answers.f, path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["prompt", "label", "source", "why"])

        async def one(prompt: str) -> None:
            nonlocal stop, in_a_row
            async with sem:
                if stop:
                    return
                try:
                    result, why = await label(c, pacer, answers, prompt)
                except RequestFailed as e:  # already retried with backoff
                    in_a_row += 1
                    if e.fatal or in_a_row >= STOP_AFTER_FAILURES:
                        stop = stop or str(e)
                    return
                in_a_row = 0
                n[result] += 1
                if result != "unclear":  # no guess: the router must not learn from a missing verdict
                    w.writerow([prompt, result, "oracle-judge", why])
                    f.flush()

        await asyncio.gather(*(one(p) for p in todo))
    missing = len(todo) - sum(n.values())
    print(f"added {n['small']} small / {n['large']} large labels to {out}")
    if n["unclear"]:
        print(f"{n['unclear']} prompts left out: the judge gave no clear verdict")
    if cut := sum(r["finish_reason"] == "length" for r in answers.saved.values()):
        print(f"WARNING: {cut} answers were cut off at {MAX_TOKENS} tokens")
    if missing:
        print(f"{missing} prompts unlabelled. {stop}\nRun the same command again later to resume.")
    return missing


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help='.jsonl with a "prompt" field, or text with one prompt per line')
    ap.add_argument("--out", default="data/router_oracle.csv")
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute, retries included (0 = unlimited)")
    args = ap.parse_args()

    async with httpx.AsyncClient(base_url=args.gateway, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        sys.exit(1 if await run(c, load_prompts(args.prompts), args.out, args.concurrency, args.rpm) else 0)


if __name__ == "__main__":
    asyncio.run(main())
