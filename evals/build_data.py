"""Build the offline eval set from embeddings already saved by bench/sweep_threshold.py.

    python -m evals.build_data --embeddings bench/results/embeddings.jsonl

Makes NO API calls: every vector comes from the saved file (gitignored, ~50 MB). If a prompt
is missing there, it stops and tells you to run the sweep first. Writes two small files that
ARE committed, so CI can run the evals without keys:

  evals/data/cases.json       the prompts of each eval set, with their meaning-group
  evals/data/embeddings.npz   one float16 vector per distinct prompt, plus the model name
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

_ws = re.compile(r"\s+")
OUT = Path("evals/data")


def norm(p: str) -> str:
    return _ws.sub(" ", p).strip()  # same as app.cache._norm, which is what the gateway embeds


def load_jsonl(path: str) -> list[dict]:
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def build_cases(workload: list[dict], holdout: list[dict], seed: int = 0) -> dict:
    groups: dict[str, list[str]] = defaultdict(list)  # group -> distinct wordings, first-seen order
    kind: dict[str, str] = {}
    for r in workload:
        p = norm(r["prompt"])
        if p not in groups[r["group"]]:
            groups[r["group"]].append(p)
        kind[r["group"]] = r["kind"]

    held_out = [{"prompt": norm(r["prompt"]), "group": r["group"]} for r in holdout]

    negs, seen = [], set()
    for r in workload:
        p = norm(r["prompt"])
        if r["kind"] == "hard_negative" and p not in seen:
            seen.add(p)
            negs.append({"prompt": p, "group": r["group"], "negative_of": r["negative_of"]})
    counterparts = [{"prompt": p, "group": g}
                    for g in sorted({n["negative_of"] for n in negs}) for p in groups[g]]

    rng = random.Random(seed)
    pairs = []
    for g in sorted(groups):  # one random pair per group with 2+ wordings, so no group dominates
        if len(groups[g]) > 1:
            a, b = rng.choice(list(combinations(groups[g], 2)))
            pairs.append({"stored": a, "query": b, "group": g, "kind": kind[g]})

    return {"held_out": held_out, "hard_negatives": negs, "counterparts": counterparts,
            "paraphrase_pairs": pairs}


def all_prompts(cases: dict) -> list[str]:
    ps = [c["prompt"] for k in ("held_out", "hard_negatives", "counterparts") for c in cases[k]]
    ps += [p for c in cases["paraphrase_pairs"] for p in (c["stored"], c["query"])]
    return sorted(set(ps))


def load_saved(path: Path) -> tuple[str, dict[str, list[float]]]:
    vecs, models = {}, set()
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:  # half-written last line of an interrupted sweep
            continue
        models.add(r["model"])
        vecs[r["prompt"]] = r["vec"]
    if len(models) != 1:
        raise SystemExit(f"{path} mixes embedding models {sorted(models)}; rebuild it with one model")
    return models.pop(), vecs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--embeddings", default="bench/results/embeddings.jsonl")
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--holdout", default="bench/conversion_holdout.jsonl")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    cases = build_cases(load_jsonl(args.workload), load_jsonl(args.holdout), args.seed)
    model, saved = load_saved(Path(args.embeddings))
    prompts = all_prompts(cases)
    missing = [p for p in prompts if p not in saved]
    if missing:
        raise SystemExit(f"{len(missing)} prompts have no saved embedding (e.g. {missing[0]!r}); "
                         "run python -m bench.sweep_threshold first")

    full = np.asarray([saved[p] for p in prompts], dtype=np.float32)
    half = full.astype(np.float16)
    # How much float16 moves a similarity: compare all pairwise cosines before and after.
    unit = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)
    drift = float(np.abs(unit(full) @ unit(full).T - unit(half.astype(np.float32)) @ unit(half.astype(np.float32)).T).max())

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cases.json").write_text(json.dumps(cases, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    np.savez_compressed(OUT / "embeddings.npz", prompts=np.asarray(prompts), vectors=half, model=np.asarray(model))
    size = (OUT / "embeddings.npz").stat().st_size
    print(f"{len(prompts)} prompts x {full.shape[1]} dims from {model}, float16, {size / 1e6:.1f} MB")
    print(f"largest change in any cosine similarity from float16: {drift:.6f}")
    print({k: len(v) for k, v in cases.items()})


if __name__ == "__main__":
    main()
