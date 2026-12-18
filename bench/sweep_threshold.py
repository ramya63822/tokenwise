"""Offline similarity-threshold sweep: hit rate vs false-hit rate. Needs no LLM calls, only
embeddings, so run it with the same EMBEDDING_* settings you deploy with.

    python -m bench.sweep_threshold --workload bench/workload.jsonl

Simulates the cache online: walk the workload in order; a request is a semantic hit if its
nearest earlier *stored* prompt has similarity >= t; misses are stored (as the gateway does).
A hit is false when the matched prompt belongs to a different meaning-group.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
from pathlib import Path

import numpy as np

from app.cache import consistent
from app.config import Settings
from app.embeddings import build_embedder

_ws = re.compile(r"\s+")


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--thresholds", default="0.80,0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98")
    ap.add_argument("--out", default="bench/results/threshold_sweep.csv")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.workload)]
    emb = build_embedder(Settings())
    uniq = sorted({_ws.sub(" ", r["prompt"]).strip() for r in rows})
    vecs = {}
    for i, p in enumerate(uniq):
        vecs[p] = np.asarray(await emb.embed(p), dtype=np.float32)
        if (i + 1) % 100 == 0:
            print(f"  embedded {i + 1}/{len(uniq)}")
    await emb.aclose()

    def simulate(t: float, guard: bool) -> dict:
        stored_vecs: list[np.ndarray] = []
        stored: list[tuple[str, str]] = []  # (prompt, group)
        exact = hits = false = 0
        seen_exact: set[str] = set()
        for r in rows:
            p = _ws.sub(" ", r["prompt"]).strip()
            if p in seen_exact:
                exact += 1
                continue
            v = vecs[p]
            served = False
            if stored_vecs:
                sims = np.vstack(stored_vecs) @ v
                for j in np.argsort(-sims)[:3]:
                    if sims[j] < t:
                        break
                    if guard and not consistent(p, stored[j][0])[0]:
                        continue
                    hits += 1
                    false += stored[j][1] != r["group"]
                    served = True
                    break
            if not served:
                stored_vecs.append(v)
                stored.append((p, r["group"]))
                seen_exact.add(p)
        n = len(rows)
        return {"threshold": t, "guard": guard, "exact_hit_rate": round(exact / n, 4),
                "semantic_hit_rate": round(hits / n, 4), "total_hit_rate": round((exact + hits) / n, 4),
                "false_hit_rate": round(false / hits, 4) if hits else 0.0, "false_hits": false}

    out_rows = [simulate(float(x), g) for g in (False, True) for x in args.thresholds.split(",")]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
        w.writeheader()
        w.writerows(out_rows)
    print(f"\nembedder: {emb.name}\n")
    print("| threshold | guard | total hit | semantic hit | false-hit rate |\n|---|---|---|---|---|")
    for r in out_rows:
        print(f"| {r['threshold']:.2f} | {'on' if r['guard'] else 'off'} | {100 * r['total_hit_rate']:.1f}% | "
              f"{100 * r['semantic_hit_rate']:.1f}% | {100 * r['false_hit_rate']:.2f}% ({r['false_hits']}) |")
    print(f"\nwrote {args.out}. Pick the lowest threshold whose false-hit rate is under your target (e.g. 1%).")


if __name__ == "__main__":
    asyncio.run(main())
