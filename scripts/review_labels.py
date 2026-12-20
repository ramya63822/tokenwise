"""Check the oracle labels before training on them (no model calls).

    python -m scripts.review_labels [--n 20] [--seed 0]

Prints how many labels each method gave, how often the judge agrees with the known answers, and --n random
labels with their reason. A judge that fails here must not be trusted on the open-ended prompts either, and
agreement here is an optimistic guide: open-ended prompts are harder to judge.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter
from pathlib import Path

from scripts.label_with_oracle import check_answer, load_items, small_is_a, verdict


def agreement(items: list[dict], answers: dict[tuple[str, str], str]) -> dict:
    """Judge vs known answer on the same small-model answers."""
    n: Counter = Counter()
    wrong: list[str] = []
    for i in items:
        p = i["prompt"]
        if "check" not in i or (p, "judge") not in answers or (p, "small") not in answers:
            continue
        truth = check_answer(i, answers[p, "small"])
        if truth is None:
            continue
        said, why = verdict(answers[p, "judge"], small_is_a(p))
        n["both"] += 1
        n["agree"] += said is truth
        n["accepted a wrong answer"] += said is True and not truth
        n["rejected a correct answer"] += said is False and truth
        n["no verdict"] += said is None
        n["small model wrong"] += not truth
        n["both models wrong"] += not truth and check_answer(i, answers.get((p, "large"), "")) is False
        if said is not truth:
            wrong.append(f"{p[:90]!r}: known answer says {'correct' if truth else 'wrong'}, judge: {why}")
    return {"counts": dict(n), "disagreements": wrong}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", default="data/router_oracle.csv")
    ap.add_argument("--prompts", default="data/router_prompts.jsonl")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    with open(args.labels, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    answers = {}
    for line in Path(args.labels).with_suffix(".answers.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r["escalated"]:
            answers[r["prompt"], r["step"]] = r["text"]

    items = load_items(args.prompts)
    print(f"{len(rows)} labels for {len(items)} prompts")
    for (source, label), n in sorted(Counter((r["source"], r["label"]) for r in rows).items()):
        print(f"  {source}: {n} {label}")
    a = agreement(items, answers)
    c = a["counts"]
    if c:
        print(f"\nJudge agrees with the known answer on {c['agree']}/{c['both']} prompts ({100 * c['agree'] / c['both']:.0f}%)")
        print("  " + ", ".join(f"{k}: {c.get(k, 0)}" for k in ("accepted a wrong answer", "rejected a correct answer",
                                                                "no verdict", "small model wrong", "both models wrong")))
        for d in a["disagreements"]:
            print("  -", d)
    print(f"\n{args.n} random labels (seed {args.seed}):")
    for r in random.Random(args.seed).sample(rows, min(args.n, len(rows))):
        print(f"\n[{r['label']}, {r['source']}] {' '.join(r['prompt'].split())[:160]}\n    why: {r['why']}")


if __name__ == "__main__":
    main()
