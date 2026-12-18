"""Generate a SEED labelled dataset for the router (data/router_seed.csv).

These labels come from templates, i.e. from our own assumptions about which prompts a small
model can handle. They are only good enough to bootstrap the classifier. For resume-grade
numbers, build oracle labels with scripts/label_with_oracle.py (small vs large answers judged
on real prompts) and retrain on those.
"""
from __future__ import annotations

import csv
import random
from pathlib import Path

random.seed(7)

SMALL = {
    "fact": ["What is the capital of {country}?", "Who wrote {book}?", "What does {acr} stand for?",
             "Define {term} in one sentence.", "When was {company} founded?"],
    "rewrite": ["Fix the grammar: '{sent}'", "Rephrase this more politely: '{sent}'",
                "Translate to Hindi: '{sent}'", "Summarize in one line: '{sent}'"],
    "simple_code": ["How do I reverse a list in Python?", "What is the SQL keyword to remove duplicate rows?",
                    "How do I check the Python version from the terminal?",
                    "What does git stash do?", "Convert a string to lowercase in JavaScript."],
    "convert": ["Convert {n} km to miles.", "What is {n} Celsius in Fahrenheit?", "Spell {term} backwards."],
}
LARGE = {
    "design": ["Design a {sys} that handles {n}k requests per second. Discuss trade-offs, failure modes and data model.",
               "Architect a multi-tenant {sys}; must isolate tenants, support rollbacks and explain the consistency model.",
               "Compare three approaches to building a {sys} and recommend one with justification and risks."],
    "debug": ["Debug this code and explain the root cause:\n```python\ndef avg(xs):\n    return sum(xs)/len(xs)\nprint(avg([]))\n```",
              "Why does this SQL return duplicates and how do I fix it?\n```sql\nSELECT o.id, c.name FROM orders o JOIN customers c ON c.city = o.city;\n```",
              "Refactor this function for readability and performance, keeping behaviour identical:\n```python\ndef f(a):\n  r=[]\n  for i in range(len(a)):\n    if a[i] not in r: r.append(a[i])\n  return r\n```"],
    "reasoning": ["Prove that the sum of the first {n} odd numbers is a perfect square, step by step.",
                  "A train leaves at {n}:00 going 60 km/h and another at {n}:30 going 90 km/h. When does the second catch up? Show reasoning.",
                  "Analyze the trade-offs between {term} and {term2} for a startup with 3 engineers; give a decision framework."],
    "plan": ["Create a 6-week study plan to learn {term} with weekly milestones, resources and checkpoints; must fit 10 hours/week.",
             "Write a migration strategy from a monolith to microservices for a {sys}, with phases, risks and rollback plans."],
}
FILL = {
    "country": ["France", "Japan", "Kenya", "Peru", "Canada", "India", "Norway"],
    "book": ["Pride and Prejudice", "1984", "The Hobbit", "Godaan", "War and Peace"],
    "acr": ["HTTP", "RAM", "GDP", "NASA", "SQL", "CPU"],
    "term": ["recursion", "inflation", "Docker", "gradient descent", "Kafka", "GraphQL", "Kubernetes"],
    "term2": ["REST", "serverless", "PostgreSQL", "MongoDB"],
    "company": ["Infosys", "Google", "Tata Motors", "Microsoft"],
    "sent": ["me and him goes to market yesterday", "send the file asap", "i has finished the work",
             "the meeting got cancel due to rain"],
    "n": ["3", "12", "25", "40", "7", "100"],
    "sys": ["URL shortener", "payment ledger", "chat service", "food-delivery tracker", "feature-flag service",
            "rate limiter", "search autocomplete"],
}


def fill(t: str) -> str:
    out = t
    for k, vals in FILL.items():
        while "{" + k + "}" in out:
            out = out.replace("{" + k + "}", random.choice(vals), 1)
    return out


def main(n_per_label: int = 150) -> None:
    rows = set()
    for label, groups in (("small", SMALL), ("large", LARGE)):
        templates = [t for g in groups.values() for t in g]
        tries = 0
        target = len(rows) + n_per_label
        while len(rows) < target and tries < 5000:
            rows.add((fill(random.choice(templates)), label))
            tries += 1
    out = Path("data/router_seed.csv")
    out.parent.mkdir(exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["prompt", "label", "source"])
        for p, l in sorted(rows):
            w.writerow([p, l, "seed-template"])
    print(f"wrote {len(rows)} rows to {out}")


if __name__ == "__main__":
    main()
