"""Offline similarity-threshold sweep: hit rate vs false-hit rate. Needs no LLM calls, only
embeddings, so run it with the same EMBEDDING_* settings you deploy with.

    python -m bench.sweep_threshold --workload bench/workload.jsonl --rpm 60

Embeddings are saved as they arrive, so an interrupted run (or a daily quota) resumes where it stopped.

Simulates the cache online: walk the workload in order; a request is a semantic hit if its
nearest earlier *stored* prompt has similarity >= t; misses are stored (as the gateway does).
A hit is false when the matched prompt belongs to a different meaning-group.
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import json
import random
import re
from pathlib import Path

import httpx
import numpy as np

from app.cache import consistent
from app.config import Settings
from app.embeddings import Embedder, build_embedder
from bench.client import MAX_BACKOFF_S, RETRY_STATUS, Pacer, RequestFailed, retry_after

_ws = re.compile(r"\s+")


async def embed_all(emb: Embedder, prompts: list[str], pacer: Pacer, store: Path,
                    retries: int = 6, backoff_s: float = 5.0) -> dict[str, np.ndarray]:
    vecs: dict[str, np.ndarray] = {}
    if store.exists():
        for line in store.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # half-written last line of an interrupted run
                continue
            if r["model"] == emb.name and len(r["vec"]) == emb.dim:
                vecs[r["prompt"]] = np.asarray(r["vec"], dtype=np.float32)
    todo = [p for p in prompts if p not in vecs]
    print(f"  {len(prompts) - len(todo)} embeddings already saved, {len(todo)} to fetch", flush=True)
    store.parent.mkdir(parents=True, exist_ok=True)
    with open(store, "a", encoding="utf-8") as f:
        f.write("\n" if store.stat().st_size else "")  # never append to a half-written line
        for i, p in enumerate(todo):
            for attempt in range(retries):
                await pacer.acquire()
                delay = min(MAX_BACKOFF_S, backoff_s * 2 ** attempt) * random.uniform(1.0, 1.2)
                try:
                    vec = await emb.embed(p)
                    break
                except httpx.HTTPStatusError as e:
                    err = f"HTTP {e.response.status_code}: {e.response.text[:300]}"
                    if e.response.status_code not in RETRY_STATUS:
                        raise RequestFailed(err) from e
                    delay = max(delay, retry_after(e.response))
                except httpx.HTTPError as e:
                    err = type(e).__name__
                if attempt == retries - 1:
                    raise RequestFailed(f"{err} ({i}/{len(todo)} fetched and saved; run again to resume)")
                pacer.pause(delay)
            vecs[p] = np.asarray(vec, dtype=np.float32)
            f.write(json.dumps({"model": emb.name, "prompt": p, "vec": vec}) + "\n")
            f.flush()
            if (i + 1) % 50 == 0:
                print(f"  embedded {i + 1}/{len(todo)}", flush=True)
    return vecs


def simulate(rows: list[dict], vecs: dict[str, np.ndarray], t: float, guard: bool) -> dict:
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


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--thresholds", default="0.80,0.84,0.86,0.88,0.90,0.92,0.94,0.96,0.98")
    ap.add_argument("--out", default="bench/results/threshold_sweep.csv")
    ap.add_argument("--rpm", type=float, default=0, help="max embedding requests per minute (0 = unlimited)")
    ap.add_argument("--embeddings", default="bench/results/embeddings.jsonl", help="saved vectors, reused on re-runs")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.workload, encoding="utf-8")]
    emb = build_embedder(Settings())
    uniq = sorted({_ws.sub(" ", r["prompt"]).strip() for r in rows})
    try:
        vecs = await embed_all(emb, uniq, Pacer(args.rpm), Path(args.embeddings))
    except RequestFailed as e:
        raise SystemExit(f"embedding stopped: {e}")
    finally:
        await emb.aclose()

    out_rows = [simulate(rows, vecs, float(x), g) for g in (False, True) for x in args.thresholds.split(",")]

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
