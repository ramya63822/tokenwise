"""Build a replay workload with realistic repetition (bench/workload.jsonl): --n requests drawn from
popular and long-tail groups, plus the 60 hard prompts of bench/hard_prompts.py, each asked once.

Each line: {id, group, kind, prompt, expected, negative_of}
  group        - prompts in the same group mean the same thing (paraphrases)
  expected     - acceptable answer substrings (case-insensitive) when the answer is checkable
  negative_of  - for hard negatives: the group this prompt LOOKS like but must not match
Popular groups are drawn more often (Zipf-like), which is how real traffic behaves.

    python -m bench.build_workload --n 1500
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from bench.hard_prompts import hard_groups

CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Kenya": "Nairobi", "Peru": "Lima", "Egypt": "Cairo",
    "Germany": "Berlin", "Italy": "Rome", "Spain": "Madrid", "Thailand": "Bangkok", "Argentina": "Buenos Aires",
    "Norway": "Oslo", "Ghana": "Accra", "Indonesia": "Jakarta", "Chile": "Santiago", "Portugal": "Lisbon",
}
# country -> (capital, largest city): classic hard negatives for semantic caches
CAP_VS_LARGEST = {
    "Australia": ("Canberra", "Sydney"), "Canada": ("Ottawa", "Toronto"), "India": ("New Delhi", "Mumbai"),
    "Turkey": ("Ankara", "Istanbul"), "Brazil": ("Brasília", "São Paulo"), "Nigeria": ("Abuja", "Lagos"),
    "Pakistan": ("Islamabad", "Karachi"), "Switzerland": ("Bern", "Zurich"), "New Zealand": ("Wellington", "Auckland"),
    "Morocco": ("Rabat", "Casablanca"), "Vietnam": ("Hanoi", "Ho Chi Minh"), "United States": ("Washington", "New York"),
}
CAP_TEMPL = ["What is the capital of {c}?", "Which city is the capital of {c}?", "{c}'s capital city is?",
             "Tell me the capital of {c}.", "capital of {c}", "Name the capital city of {c}."]
LARGEST_TEMPL = ["What is the largest city in {c}?", "Which city in {c} has the biggest population?",
                 "Name the most populous city of {c}.", "biggest city in {c}"]

CONCEPTS = ["recursion", "gradient descent", "a REST API", "Docker", "overfitting", "the CAP theorem",
            "database indexing", "OAuth 2.0", "a vector database", "Kafka", "Big-O notation", "a hash map",
            "TCP vs UDP", "eventual consistency", "transformers in NLP", "unit testing", "CI/CD", "load balancing"]
DEF_TEMPL = ["Explain {x} in simple terms.", "What is {x}? Keep it short.", "Can you explain {x} briefly?",
             "Give me a simple explanation of {x}.", "ELI5: {x}", "Briefly, what does {x} mean?"]

CODE_TASKS = [
    ("reverse a string in Python", ["[::-1]", "reversed"]),
    ("remove duplicates from a list in Python while keeping order", ["dict.fromkeys", "seen"]),
    ("read a CSV file with pandas", ["read_csv"]),
    ("count word frequencies in Python", ["Counter", "count"]),
    ("check if a string is a palindrome in Python", ["[::-1]", "reversed"]),
    ("sort a list of dicts by a key in Python", ["sorted", "key="]),
    ("select the top 5 rows by salary in SQL", ["ORDER BY", "LIMIT"]),
    ("merge two dictionaries in Python", ["|", "**", "update"]),
]
CODE_TEMPL = ["How do I {t}?", "Show me how to {t}.", "What's the best way to {t}?", "Code to {t}", "Quick snippet: {t}"]

CONVERSIONS = [(5, "km", "miles", 0.621371), (10, "km", "miles", 0.621371), (100, "fahrenheit", "celsius", None),
               (30, "celsius", "fahrenheit", None), (2, "kg", "pounds", 2.20462), (12, "inches", "cm", 2.54)]
CONV_TEMPL = ["Convert {n} {a} to {b}.", "How many {b} is {n} {a}?", "{n} {a} in {b}?", "What is {n} {a} in {b}?"]

UNIQUE_AUDIENCES = ["a 10-year-old", "a product manager", "a backend engineer", "a nurse", "a farmer", "a historian"]
UNIQUE_TASKS = ["Write a two-line poem about {x}.", "Give three interview questions about {x}.",
                "List two common mistakes people make with {x}.", "Explain {x} to {a} using an analogy."]


def convert(n, a, b, f) -> list[str]:
    """Accepted answers. Both 1 and 2 decimals: 12 inches is 30.48 cm, which does not contain "30.5"."""
    x = (n - 32) * 5 / 9 if a == "fahrenheit" else n * 9 / 5 + 32 if a == "celsius" else n * f
    return list(dict.fromkeys(f"{x:.{d}f}".rstrip("0").rstrip(".") for d in (1, 2)))


def groups() -> list[dict]:
    g: list[dict] = []
    for c, cap in CAPITALS.items():
        g.append({"group": f"capital:{c}", "kind": "fact", "prompts": [t.format(c=c) for t in CAP_TEMPL],
                  "expected": [cap]})
    for c, (cap, big) in CAP_VS_LARGEST.items():
        g.append({"group": f"capital:{c}", "kind": "fact", "prompts": [t.format(c=c) for t in CAP_TEMPL],
                  "expected": [cap]})
        g.append({"group": f"largest:{c}", "kind": "hard_negative", "prompts": [t.format(c=c) for t in LARGEST_TEMPL],
                  "expected": [big], "negative_of": f"capital:{c}"})
    for x in CONCEPTS:
        g.append({"group": f"define:{x}", "kind": "explain", "prompts": [t.format(x=x) for t in DEF_TEMPL], "expected": []})
    for t, exp in CODE_TASKS:
        g.append({"group": f"code:{t}", "kind": "code", "prompts": [tt.format(t=t) for tt in CODE_TEMPL], "expected": exp})
    for n, a, b, f in CONVERSIONS:
        g.append({"group": f"conv:{n}{a}->{b}", "kind": "convert",
                  "prompts": [t.format(n=n, a=a, b=b) for t in CONV_TEMPL], "expected": convert(n, a, b, f)})
        g.append({"group": f"conv:{n}{b}->{a}", "kind": "hard_negative",
                  "prompts": [t.format(n=n, a=b, b=a) for t in CONV_TEMPL], "expected": [],
                  "negative_of": f"conv:{n}{a}->{b}"})
    return g


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=1500)
    ap.add_argument("--unique-share", type=float, default=0.3, help="share of one-off long-tail prompts")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-hard", action="store_true", help="leave out the 60 hard prompts")
    ap.add_argument("--out", default="bench/workload.jsonl")
    args = ap.parse_args()
    rnd = random.Random(args.seed)

    gs = groups()
    rnd.shuffle(gs)
    weights = [1 / (i + 1) ** 0.8 for i in range(len(gs))]  # Zipf-like popularity

    rows = []
    for i in range(args.n):
        if rnd.random() < args.unique_share:
            # long tail: many distinct task x concept x audience combos, mostly seen once
            task, x, a = rnd.choice(UNIQUE_TASKS), rnd.choice(CONCEPTS), rnd.choice(UNIQUE_AUDIENCES)
            p = task.format(x=x, a=a)
            grp = f"longtail:{task}|{x}" + (f"|{a}" if "{a}" in task else "")
            rows.append({"id": i, "group": grp, "kind": "longtail", "prompt": p, "expected": [],
                         "negative_of": None})
            continue
        g = rnd.choices(gs, weights=weights)[0]
        rows.append({"id": i, "group": g["group"], "kind": g["kind"], "prompt": rnd.choice(g["prompts"]),
                     "expected": g["expected"], "negative_of": g.get("negative_of")})

    if not args.no_hard:  # own random generator: the --n requests and their order stay exactly the same
        rnd = random.Random(args.seed + 1)
        for h in hard_groups():
            rows.insert(rnd.randint(0, len(rows)), h)
        rows = [{"id": i, "group": r["group"], "kind": r["kind"], "prompt": r["prompt"], "expected": r["expected"],
                 "negative_of": r["negative_of"]} for i, r in enumerate(rows)]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    print(f"wrote {len(rows)} requests, {len({r['group'] for r in rows})} distinct groups -> {args.out}")
    print("by kind:", kinds)


if __name__ == "__main__":
    main()
