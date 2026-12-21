"""Build ORACLE router labels: can the small model handle this prompt, or does it need the large one?

Two methods (the "source" column says which one was used):
  expected-answer  prompts with a known answer ("check"/"answer" in the prompts file): the small model's
                   answer is compared with it. Correct = small, wrong = large. No judge involved.
  oracle-judge     open-ended prompts: the large model answers too, then a judge model says whether each of
                   the two answers is good enough. Small answer acceptable = small, else large.

    python -m scripts.label_with_oracle --prompts data/router_prompts.jsonl --out data/router_oracle.csv \
        --gateway http://localhost:8000 --key tw_dev_key --rpm 8
    python -m scripts.review_labels          # counts per method, judge accuracy, 20 random labels to check

The prompts with a known answer are also judged afterwards (--audit), only to measure how often the judge
agrees with the truth. That never changes a label.

Every model answer is saved as it arrives (next to --out, in *.answers.jsonl), so a run stopped by the daily
quota resumes without repeating a call: run the same command again. Answers of other models are never mixed in.
Don't label prompts of the benchmark workload: the router would be tested on its training data.

Known limit: the judge is the large model itself, so it may prefer its own answer. It is not told which model
wrote which answer, and their order is random per prompt.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import hashlib
import json
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import httpx

from bench.client import Pacer, RequestFailed, post_chat
from bench.report import final_number, fold, same_number

STOP_AFTER_FAILURES = 5  # in a row
MAX_TOKENS = 2048  # includes thinking; same as the benchmark

JUDGE = """Two assistants answered the same user prompt. Decide for each answer whether it is good enough to send to the user.
Either answer may be wrong, or both: check facts, calculations, code and every requirement in the prompt yourself.
An answer is acceptable if it is correct, does everything the prompt asks, and is not clearly less useful than the other.
Being shorter or worded differently is fine. A wrong result, a missed requirement or a cut-off answer is not.
The order of the answers is random and means nothing.
Reply with JSON only: {{"a_acceptable": true|false, "b_acceptable": true|false, "why": "<one short sentence>"}}

PROMPT:
{prompt}

ANSWER A:
{a}

ANSWER B:
{b}"""

# Added to prompts with a known answer, so that the final answer can be found in the text
FINAL_LINE = {"number": "\n\nFinish with a line of the form \"Answer: <number>\".",
              "text": "\n\nFinish with a line of the form \"Answer: <short answer>\".",
              "output": "\n\nFinish with a line of the form \"Answer: <the exact result on one line, items separated by "
                        "spaces>\"."}


def check_answer(item: dict, answer: str) -> bool | None:
    """Is the final line correct? None if there is no final line to check (then the judge decides)."""
    tail = re.split(r"answer\W*?:", answer, flags=re.I)
    line = next((x for x in tail[-1].splitlines() if re.search(r"\w", x) and not x.startswith("```")), "")
    if len(tail) < 2 or not line:
        return None
    options = item["answer"].split("|")
    if item["check"] == "number":
        got = final_number("Answer: " + line)
        if got is None or got.endswith("/0"):
            return False
        return any(same_number(got, e) or (item.get("approx", False) and abs(Fraction(got) - Fraction(e))
                                           <= abs(Fraction(e)) / 1000) for e in options)
    line = fold(re.sub(r"\\[a-z]+", " ", line))
    if item["check"] == "output":
        return any(re.findall(r"\w+", line) == re.findall(r"\w+", fold(e)) for e in options)
    return any(re.search(rf"(?<!\w){re.escape(fold(e))}(?!\w)", line) for e in options)


def small_is_a(prompt: str) -> bool:
    """Random per prompt, but the same on every run, so a resumed run reads saved verdicts correctly."""
    return hashlib.sha256(prompt.encode()).digest()[0] % 2 == 0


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


def verdict(text: str, small_a: bool) -> tuple[bool | None, str]:
    """(small answer acceptable, why). None if the judge gave no usable verdict. JSON mode is not used because
    Groq rejects the whole request when the output isn't valid JSON, and a retry costs quota."""
    ok = re.search(rf'"{"a" if small_a else "b"}_acceptable"\s*:\s*(true|false)', text, re.I)
    why = re.search(r'"why"\s*:\s*"((?:[^"\\]|\\.)*)"', text)
    note = f"[small = {'A' if small_a else 'B'}] "
    return (ok.group(1).lower() == "true" if ok else None), note + (why.group(1).replace('\\"', '"') if why else "")


class Labeller:
    def __init__(self, c: httpx.AsyncClient, pacer: Pacer, answers: Answers):
        self.c, self.pacer, self.answers = c, pacer, answers

    async def ask(self, item: dict, step: str, tier: str, content: str) -> dict:
        body = {"model": f"tokenwise-{tier}", "temperature": 0, "max_tokens": MAX_TOKENS,
                "messages": [{"role": "user", "content": content}]}
        # want_tier: a label is worthless if a throttled model's answer came from the other one
        return await self.answers.get(item["prompt"], step, lambda: _post(self.c, body, self.pacer, tier))

    async def small(self, item: dict) -> dict:
        return await self.ask(item, "small", "small", item["prompt"] + FINAL_LINE.get(item.get("check"), ""))

    async def judge(self, item: dict) -> tuple[str, str]:
        prompt = item["prompt"] + FINAL_LINE.get(item.get("check"), "")
        s = await self.small(item)
        lg = await self.ask(item, "large", "large", prompt)
        small_a = small_is_a(item["prompt"])
        a, b = (s, lg) if small_a else (lg, s)
        j = await self.ask(item, "judge", "large", JUDGE.format(prompt=prompt, a=a["text"], b=b["text"]))
        ok, why = verdict(j["text"], small_a)
        return ("unclear" if ok is None else "small" if ok else "large"), why

    async def label(self, item: dict) -> tuple[str, str, str]:
        """(label, source, why)"""
        s = await self.small(item)
        known = "check" in item
        if s["escalated"]:  # small model gave nothing usable; this answer is the large model's
            return "large", "expected-answer" if known else "oracle-judge", "small model returned nothing"
        if known and (ok := check_answer(item, s["text"])) is not None:
            last = re.split(r"answer\W*?:", s["text"], flags=re.I)[-1].strip()[:80]
            return "small" if ok else "large", "expected-answer", f"expected {item['answer']}, small model said {last}"
        label, why = await self.judge(item)
        return label, "oracle-judge", why


async def _post(c: httpx.AsyncClient, body: dict, pacer: Pacer, tier: str) -> dict:
    data, _ = await post_chat(c, body, pacer, {"x-tokenwise-cache": "bypass"}, want_tier=tier)
    return data


def load_items(path: str) -> list[dict]:
    """.jsonl as in data/router_prompts.jsonl, or text with one prompt per line."""
    lines = [line.strip() for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    return [json.loads(line) for line in lines] if path.endswith(".jsonl") else [{"prompt": line} for line in lines]


async def run(c: httpx.AsyncClient, items: list[dict], out: str, concurrency: int, rpm: float, audit: bool = True) -> int:
    """Appends each label as it arrives; prompts already in `out` are skipped. Returns how many steps are missing."""
    path = Path(out)
    labelled: dict[str, str] = {}
    if path.exists():
        with path.open(newline="", encoding="utf-8") as f:
            labelled = {r["prompt"]: r["source"] for r in csv.DictReader(f)}
    todo = [i for i in {i["prompt"]: i for i in items}.values() if i["prompt"] not in labelled]
    r = await c.get("/health")
    r.raise_for_status()
    health = r.json()
    answers = Answers(path.with_suffix(".answers.jsonl"),
                      {"mock": health["mock_provider"], "models": {t: health["models"][t] for t in ("small", "large")}})
    print(f"{len(labelled)} labels already in {out}, {len(todo)} to go, {len(answers.saved)} model answers saved")
    lab, sem = Labeller(c, Pacer(rpm), answers), asyncio.Semaphore(concurrency)
    added: Counter = Counter()
    stop, in_a_row, missing = "", 0, 0

    with answers.f, path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if f.tell() == 0:
            w.writerow(["prompt", "label", "source", "why"])

        async def each(work, item: dict) -> None:
            nonlocal stop, in_a_row, missing
            async with sem:
                if stop:
                    missing += 1
                    return
                try:
                    await work(item)
                    in_a_row = 0
                except RequestFailed as e:  # already retried with backoff
                    missing, in_a_row = missing + 1, in_a_row + 1
                    if e.fatal or in_a_row >= STOP_AFTER_FAILURES:
                        stop = stop or str(e)

        async def label(item: dict) -> None:
            result, source, why = await lab.label(item)
            added[result, source] += 1
            if result != "unclear":  # no guess: the router must not learn from a missing verdict
                w.writerow([item["prompt"], result, source, why])
                f.flush()
                labelled[item["prompt"]] = source

        await asyncio.gather(*(each(label, i) for i in todo))
        if audit:
            await asyncio.gather(*(each(lab.judge, i) for i in items if labelled.get(i["prompt"]) == "expected-answer"
                                   and not answers.saved.get((i["prompt"], "small"), {}).get("escalated")))
    for (result, source), n in sorted(added.items()):
        print(f"  {source}: {n} {result}" + (" (left out: no clear verdict)" if result == "unclear" else ""))
    if cut := sum(r["finish_reason"] == "length" for r in answers.saved.values()):
        print(f"WARNING: {cut} answers were cut off at {MAX_TOKENS} tokens")
    if missing:
        print(f"{missing} labels or audits missing. {stop}\nRun the same command again later to resume.")
    return missing


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True, help=".jsonl as in data/router_prompts.jsonl, or text with one prompt per line")
    ap.add_argument("--out", default="data/router_oracle.csv")
    ap.add_argument("--gateway", default="http://localhost:8000")
    ap.add_argument("--key", default="tw_dev_key")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--rpm", type=float, default=0, help="max requests per minute, retries included (0 = unlimited)")
    ap.add_argument("--no-audit", action="store_true", help="don't judge the prompts that have a known answer")
    args = ap.parse_args()

    async with httpx.AsyncClient(base_url=args.gateway, timeout=120,
                                 headers={"Authorization": f"Bearer {args.key}"}) as c:
        sys.exit(1 if await run(c, load_items(args.prompts), args.out, args.concurrency, args.rpm,
                             not args.no_audit) else 0)


if __name__ == "__main__":
    asyncio.run(main())
