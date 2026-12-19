"""Turn replay results into the numbers for the README and resume.

    python -m bench.report --baseline bench/results/baseline.jsonl --gateway bench/results/gateway.jsonl
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

_ws = re.compile(r"\s+")


def norm(s: str) -> str:
    return _ws.sub(" ", s or "").strip()


def load(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p and Path(p).exists() else []


def correct(row: dict) -> bool | None:
    exp = row.get("expected") or []
    if not exp:
        return None
    ans = (row.get("answer") or "").lower()
    return any(e.lower() in ans for e in exp)


def pct(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 1) if vals else None


def lat(rows: list[dict]) -> dict:
    v = [r["client_latency_ms"] for r in rows if r.get("status") == 200]
    return {"n": len(v), "p50_ms": pct(v, 50), "p95_ms": pct(v, 95)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="bench/results/baseline.jsonl")
    ap.add_argument("--gateway", default="bench/results/gateway.jsonl")
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--out", default="bench/results/report.md")
    args = ap.parse_args()

    base, gw = load(args.baseline), load(args.gateway)
    workload = [json.loads(l) for l in open(args.workload)]
    prompt_group = {norm(r["prompt"]): r["group"] for r in workload}

    ok_gw = [r for r in gw if r.get("status") == 200]
    n = len(ok_gw)
    caches = Counter(r.get("tw_cache") for r in ok_gw)
    sem_hits = [r for r in ok_gw if r.get("tw_cache") == "semantic"]
    false_hits = [r for r in sem_hits if prompt_group.get(norm(r.get("tw_matched_prompt", ""))) != r["group"]]
    hard_neg = [r for r in ok_gw if r["kind"] == "hard_negative"]
    hard_neg_false = [r for r in hard_neg if r.get("tw_cache") == "semantic"
                      and prompt_group.get(norm(r.get("tw_matched_prompt", ""))) != r["group"]]
    misses = [r for r in ok_gw if r.get("tw_cache") in ("miss", "skipped")]
    routes = Counter(r.get("tw_route") for r in misses)
    escalated = sum(1 for r in misses if r.get("tw_escalated"))

    gw_cost = sum(r.get("tw_cost_usd", 0) for r in ok_gw)
    gw_baseline_est = sum(r.get("tw_baseline_cost_usd", 0) for r in ok_gw)
    base_ok = [r for r in base if r.get("status") == 200]
    base_cost = sum(r.get("tw_cost_usd", 0) for r in base_ok)
    ref_cost = base_cost if base_ok and len(base_ok) == n else gw_baseline_est
    ref_label = "measured baseline run" if base_ok and len(base_ok) == n else "estimated (same tokens on large model)"

    def acc(rows):
        marks = [c for c in (correct(r) for r in rows) if c is not None]
        return (round(sum(marks) / len(marks), 4), len(marks)) if marks else (None, 0)

    acc_gw, n_checked = acc(ok_gw)
    acc_base, _ = acc(base_ok)

    summary = {
        "requests": n, "errors": len(gw) - n,
        "cache": {"exact_hit_rate": round(caches["exact"] / n, 4) if n else 0,
                  "semantic_hit_rate": round(caches["semantic"] / n, 4) if n else 0,
                  "total_hit_rate": round((caches["exact"] + caches["semantic"]) / n, 4) if n else 0,
                  "not_cacheable": caches["skipped"],
                  "semantic_false_hits": len(false_hits),
                  "semantic_false_hit_rate": round(len(false_hits) / len(sem_hits), 4) if sem_hits else 0.0,
                  "hard_negatives": len(hard_neg), "hard_negatives_wrongly_served": len(hard_neg_false)},
        "routing": {"misses": len(misses), "to_small": routes["small"], "to_large": routes["large"],
                    "small_share": round(routes["small"] / len(misses), 4) if misses else 0,
                    "cascade_escalations": escalated},
        "cost_usd": {"gateway": round(gw_cost, 6), "reference_all_large": round(ref_cost, 6),
                     "reference_source": ref_label,
                     "saved_pct": round(100 * (1 - gw_cost / ref_cost), 2) if ref_cost else None},
        "quality": {"checkable_items": n_checked, "gateway_accuracy": acc_gw, "baseline_accuracy": acc_base,
                    "parity": round(acc_gw / acc_base, 4) if acc_gw is not None and acc_base else None},
        "latency": {"baseline_all_large": lat(base_ok), "gateway_all": lat(ok_gw),
                    "gateway_exact_hit": lat([r for r in ok_gw if r.get("tw_cache") == "exact"]),
                    "gateway_semantic_hit": lat(sem_hits),
                    "gateway_miss": lat(misses)},
    }

    md = [f"# TokenWise benchmark report\n",
          f"Workload: {n} requests ({len({r['group'] for r in ok_gw})} distinct meaning-groups, "
          f"{len(hard_neg)} hard negatives).\n",
          "| Metric | Value |", "|---|---|",
          f"| Total cache hit rate | {100 * summary['cache']['total_hit_rate']:.1f}% "
          f"(exact {100 * summary['cache']['exact_hit_rate']:.1f}%, semantic {100 * summary['cache']['semantic_hit_rate']:.1f}%) |",
          f"| Semantic false-hit rate | {100 * summary['cache']['semantic_false_hit_rate']:.2f}% ({len(false_hits)}/{len(sem_hits)}) |",
          f"| Hard negatives wrongly served from cache | {len(hard_neg_false)}/{len(hard_neg)} |",
          f"| Cache misses routed to small model | {100 * summary['routing']['small_share']:.1f}% |",
          f"| Cascade escalations | {escalated} |",
          f"| Token cost: gateway vs all-large | ${gw_cost:.4f} vs ${ref_cost:.4f} ({ref_label}) |",
          f"| **Cost saved** | **{summary['cost_usd']['saved_pct']}%** |",
          f"| Accuracy on {n_checked} checkable items: gateway / baseline | {acc_gw} / {acc_base} |",
          f"| **Quality parity** | **{summary['quality']['parity']}** |",
          "", "| Latency (client-side) | n | p50 ms | p95 ms |", "|---|---|---|---|"]
    for k, v in summary["latency"].items():
        md.append(f"| {k} | {v['n']} | {v['p50_ms']} | {v['p95_ms']} |")
    if false_hits:
        md += ["", "## Semantic false hits (inspect these)", ""]
        md += [f"- “{r['prompt']}” was served the cached answer for “{r.get('tw_matched_prompt')}” "
               f"(sim {r.get('tw_similarity')})" for r in false_hits[:20]]

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text("\n".join(md) + "\n", encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2))
    print("\n".join(md))


if __name__ == "__main__":
    main()
