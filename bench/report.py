"""Turn replay results into the numbers for the README and resume.

    python -m bench.report --baseline bench/results/baseline.jsonl --gateway bench/results/gateway.jsonl

The baseline may hold each distinct prompt only once (replay --unique). Every gateway request is then
compared with the baseline answer to the same prompt, so a prompt asked 20 times counts 20 times.
That repeats one measurement, it does not add evidence: the report states how many answers were really
measured, and the 95% ranges resample whole meaning-groups instead of single requests.
"""
from __future__ import annotations

import argparse
import json
import re
import unicodedata
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import numpy as np

_ws = re.compile(r"\s+")
_frac = re.compile(r"\\[dt]?frac\s*\{\s*(-?\d+)\s*\}\s*\{\s*(\d+)\s*\}")
_number = re.compile(r"-?\d+\s*/\s*\d+|-?\d+(?:\.\d+)?|-?\.\d+")


def norm(s: str) -> str:
    return _ws.sub(" ", s or "").strip()


def load(p: str) -> list[dict]:
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p and Path(p).exists() else []


def final_number(answer: str) -> str | None:
    """First number after the last "Answer:", e.g. "**Answer:** $1,250" -> "1250"."""
    tail = re.split(r"answer\W*?:", answer or "", flags=re.I)
    if len(tail) < 2:
        return None
    text = _frac.sub(r"\1/\2", tail[-1])
    text = re.sub(r"(?<=\d)(?:,|\{,\}|\\,)(?=\d{3}(?!\d))", "", text).replace("\u2212", "-")
    m = _number.search(text)
    return m.group().replace(" ", "") if m else None


def same_number(got: str | None, expected: str) -> bool:
    if got is None or got.endswith("/0"):
        return False
    g, e = Fraction(got), Fraction(expected)
    decimals = len(got.partition(".")[2])  # 0.367 is accepted for 11/30, 0.4 is not
    return g == e or (decimals >= 3 and round(e, decimals) == g)


def fold(s: str) -> str:
    """Lower case without accents: "Brasilia" is a correct answer for "Brasília"."""
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def correct(row: dict) -> bool | None:
    exp = row.get("expected") or []
    if not exp:
        return None
    if row.get("kind") == "hard":  # a number in the working must not count, only the final one
        return any(same_number(final_number(row.get("answer") or ""), e) for e in exp)
    ans = fold(row.get("answer") or "")
    return any(fold(e) in ans for e in exp)


def pct(vals: list[float], q: float) -> float | None:
    return round(float(np.percentile(vals, q)), 1) if vals else None


def lat(rows: list[dict]) -> dict:
    v = [r["client_latency_ms"] for r in rows if r.get("status") == 200]
    return {"n": len(v), "p50_ms": pct(v, 50), "p95_ms": pct(v, 95)}


def mean(vals) -> float:
    vals = list(vals)
    return sum(vals) / len(vals)


def quality(pairs: list[tuple[str, str, float, float]], rounds: int = 5000) -> dict | None:
    """pairs: (meaning-group, prompt, gateway correct, baseline correct) per checkable request."""
    if not pairs:
        return None
    per_group: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(3))
    for group, _, g, b in pairs:
        per_group[group] += (g, b, 1)
    m = np.array(list(per_group.values()))
    total = m.sum(axis=0)
    picks = np.random.default_rng(0).integers(0, len(m), (rounds, len(m)))
    s = m[picks].sum(axis=1)
    gw, base = s[:, 0] / s[:, 2], s[:, 1] / s[:, 2]

    def rng(x) -> list[float]:
        return [round(float(v), 4) for v in np.percentile(x, [2.5, 97.5])]
    return {"requests": len(pairs), "distinct_prompts": len({p for _, p, _, _ in pairs}), "groups": len(m),
            "gateway_accuracy": round(total[0] / total[2], 4), "gateway_range": rng(gw),
            "baseline_accuracy": round(total[1] / total[2], 4), "baseline_range": rng(base),
            "difference": round((total[0] - total[1]) / total[2], 4), "difference_range": rng(gw - base),
            "parity": round(total[0] / total[1], 4) if total[1] else None}


def effective_n(prompts: list[str]) -> int:
    """Kish: how many equally weighted answers carry as much information as this weighted set."""
    w = list(Counter(prompts).values())
    return round(sum(w) ** 2 / sum(x * x for x in w)) if w else 0


def done_prefix(gw: list[dict], workload: list[dict]) -> int:
    """N such that workload requests 0..N-1 all have a successful gateway row (the replay sends them in order)."""
    ok = {r["id"] for r in gw if r.get("status") == 200}
    n = 0
    for r in sorted(workload, key=lambda r: r["id"]):
        if r["id"] not in ok:
            break
        n += 1
    return n


def summarise(base: list[dict], gw: list[dict], workload: list[dict]) -> tuple[dict, list[dict]]:
    prompt_group = {norm(r["prompt"]): r["group"] for r in workload}
    ok_gw = [r for r in gw if r.get("status") == 200]
    if not ok_gw:
        raise SystemExit("no successful gateway rows")
    n = len(ok_gw)
    caches = Counter(r.get("tw_cache") for r in ok_gw)

    def wrong_hit(r: dict) -> bool:
        return (r.get("tw_cache") == "semantic"
                and prompt_group.get(norm(r.get("tw_matched_prompt", ""))) != r["group"])
    sem_hits = [r for r in ok_gw if r.get("tw_cache") == "semantic"]
    false_hits = [r for r in sem_hits if wrong_hit(r)]
    hard_neg = [r for r in ok_gw if r["kind"] == "hard_negative"]
    misses = [r for r in ok_gw if r.get("tw_cache") in ("miss", "skipped")]
    routes = Counter(r.get("tw_route") for r in misses)

    # ---- the baseline's answer(s) to each distinct prompt
    base_ok = [r for r in base if r.get("status") == 200]
    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for r in base_ok:
        by_prompt[norm(r["prompt"])].append(r)
    missing = {norm(r["prompt"]) for r in ok_gw} - set(by_prompt)
    measured = not missing

    def base_cost(rows: list[dict]) -> float:
        if not measured:
            return sum(r.get("tw_baseline_cost_usd", 0) for r in rows)
        return sum(mean(b.get("tw_cost_usd", 0) for b in by_prompt[norm(r["prompt"])]) for r in rows)

    def costs(rows: list[dict]) -> dict:
        g, b = sum(r.get("tw_cost_usd", 0) for r in rows), base_cost(rows)
        return {"gateway": round(g, 6), "all_large": round(b, 6),
                "saved_pct": round(100 * (1 - g / b), 2) if b else None}

    def pairs(rows: list[dict]):
        if not measured:
            return []
        return [(r["group"], norm(r["prompt"]), float(correct(r)),
                 mean(float(correct({**b, "expected": r["expected"], "kind": r["kind"]}))
                      for b in by_prompt[norm(r["prompt"])]))
                for r in rows if correct(r) is not None]

    sent = [norm(r["prompt"]) for r in ok_gw]
    expanded = [b for p in sent for b in by_prompt.get(p, [])[:1]]
    hard = [r for r in ok_gw if r["kind"] == "hard"]
    summary = {
        "models": ok_gw[0].get("run", {}).get("models"), "mock": ok_gw[0].get("run", {}).get("mock"),
        "requests": n, "errors": len(workload) - n, "distinct_prompts": len(set(sent)),
        "groups": len({r["group"] for r in ok_gw}),
        "cut_off": {"gateway": sum(r.get("finish_reason") == "length" for r in ok_gw),
                    "baseline": sum(r.get("finish_reason") == "length" for r in base_ok)},
        "cache": {"exact_hit_rate": round(caches["exact"] / n, 4),
                  "semantic_hit_rate": round(caches["semantic"] / n, 4),
                  "total_hit_rate": round((caches["exact"] + caches["semantic"]) / n, 4),
                  "not_cacheable": caches["skipped"],
                  "semantic_false_hits": len(false_hits),
                  "semantic_false_hit_rate": round(len(false_hits) / len(sem_hits), 4) if sem_hits else 0.0,
                  "hard_negatives": len(hard_neg),
                  "hard_negatives_wrongly_served": sum(wrong_hit(r) for r in hard_neg)},
        "routing": {"misses": len(misses), "to_small": routes["small"], "to_large": routes["large"],
                    "small_share": round(routes["small"] / len(misses), 4) if misses else 0,
                    "cascade_escalations": sum(1 for r in misses if r.get("tw_escalated"))},
        "baseline": {"answers_measured": len(base_ok), "prompts_missing": len(missing),
                     "source": "measured" if measured else "estimated (gateway's tokens at the large model's price)",
                     "effective_sample": effective_n(sent)},
        "cost_usd": {"all": costs(ok_gw), "misses_only": costs(misses)},
        "quality": {"all": quality(pairs(ok_gw)), "hard_only": quality(pairs(hard)),
                    "by_kind": {k: quality(pairs([r for r in ok_gw if r["kind"] == k]))
                                for k in sorted({r["kind"] for r in ok_gw})}},
        "latency": {"all-large, weighted by popularity": lat(expanded),
                    "all-large, each measured answer once": lat(base_ok),
                    "gateway, all requests": lat(ok_gw),
                    "gateway, exact hit": lat([r for r in ok_gw if r.get("tw_cache") == "exact"]),
                    "gateway, semantic hit": lat(sem_hits),
                    "gateway, miss": lat(misses)},
    }
    return summary, false_hits


def render(s: dict, false_hits: list[dict]) -> str:
    c, q, b = s["cache"], s["quality"], s["baseline"]
    p = lambda x: f"{100 * x:.1f}%"  # noqa: E731
    r = lambda x: f"{100 * x[0]:.1f} to {100 * x[1]:.1f}"  # noqa: E731
    md = ["# TokenWise benchmark report", ""]
    if s.get("partial"):
        f, o = s["partial"]["first"], s["partial"]["of"]
        md[0] = f"# TokenWise benchmark report: PARTIAL (first {f:,} of {o:,} requests)"
        md += [f"> **PARTIAL RUN: only the first {f:,} of {o:,} workload requests.** Later requests repeat and "
               "paraphrase earlier ones, so cache hit rates and savings from a prefix are likely lower than the "
               "full run's. Label every number from this report as partial.", ""]
    if s["mock"]:
        md += ["> **MOCK PROVIDER: these numbers are fake. Do not publish them.**", ""]
    md += [f"Models: {', '.join(f'{k} = {v}' for k, v in (s['models'] or {}).items())}", "",
           f"Workload (synthetic): {s['requests']} requests, {s['distinct_prompts']} distinct prompts, {s['groups']} "
           f"meaning-groups, {c['hard_negatives']} hard negatives. Requests without a result: {s['errors']}.", "",
           f"All-large baseline: **{b['answers_measured']} answers measured**, weighted to {s['requests']} requests "
           f"(worth about {b['effective_sample']} equally weighted answers)." if b["source"] == "measured" else
           f"**Baseline incomplete: {b['prompts_missing']} prompts not measured. Costs are {b['source']}; "
           "quality is not compared.**", "",
           "| Metric | Value |", "|---|---|",
           f"| Total cache hit rate | {p(c['total_hit_rate'])} (exact {p(c['exact_hit_rate'])}, "
           f"semantic {p(c['semantic_hit_rate'])}) |",
           f"| Wrong semantic hits | {c['semantic_false_hits']} ({100 * c['semantic_false_hit_rate']:.2f}% of semantic hits) |",
           f"| Hard negatives wrongly served from cache | {c['hard_negatives_wrongly_served']}/{c['hard_negatives']} |",
           f"| Cache misses routed to small model | {s['routing']['to_small']}/{s['routing']['misses']} "
           f"({p(s['routing']['small_share'])}) |",
           f"| Cascade escalations | {s['routing']['cascade_escalations']} |"]
    for label, k in (("**Cost saved, caching + routing**", "all"), ("Cost saved on cache misses only (routing)", "misses_only")):
        x = s["cost_usd"][k]
        md.append(f"| {label} | {x['saved_pct']}% (${x['gateway']:.4f} vs ${x['all_large']:.4f} all-large, list prices) |")
    md.append(f"| Answers cut off at the token limit | gateway {s['cut_off']['gateway']}, baseline {s['cut_off']['baseline']} |")
    if q["all"]:
        md += ["", "| Accuracy (95% range) | Requests / distinct prompts | Gateway | All-large | Difference, points |",
               "|---|---|---|---|---|"]
        for label, x in [("All checkable", q["all"])] + [(k, v) for k, v in q["by_kind"].items() if v]:
            md.append(f"| {label} | {x['requests']} / {x['distinct_prompts']} | {p(x['gateway_accuracy'])} "
                      f"({r(x['gateway_range'])}) | {p(x['baseline_accuracy'])} ({r(x['baseline_range'])}) | "
                      f"{100 * x['difference']:+.1f} ({r(x['difference_range'])}) |")
        md += ["", f"Quality parity (gateway / all-large): **{q['all']['parity']}**"]
    md += ["", "| Latency (client-side) | n | p50 ms | p95 ms |", "|---|---|---|---|"]
    md += [f"| {k} | {v['n']} | {v['p50_ms']} | {v['p95_ms']} |" for k, v in s["latency"].items()]
    if false_hits:
        md += ["", "## Wrong semantic hits (inspect these)", ""]
        md += [f"- “{x['prompt']}” was served the cached answer for “{x.get('tw_matched_prompt')}” "
               f"(sim {x.get('tw_similarity')})" for x in false_hits[:20]]
    return "\n".join(md) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="bench/results/baseline.jsonl")
    ap.add_argument("--gateway", default="bench/results/gateway.jsonl")
    ap.add_argument("--workload", default="bench/workload.jsonl")
    ap.add_argument("--out", default="bench/results/report.md")
    ap.add_argument("--partial", action="store_true",
                    help="unfinished run: report the first N workload requests that all have an answer")
    args = ap.parse_args()

    workload, gw = load(args.workload), load(args.gateway)
    n_done = done_prefix(gw, workload)
    partial = None
    if n_done < len(workload):
        if not args.partial:
            raise SystemExit(f"Gateway run unfinished: the first {n_done} of {len(workload)} requests have answers. "
                             "Finish it, or pass --partial to report those only.")
        partial = {"first": n_done, "of": len(workload)}
        workload, gw = workload[:n_done], [r for r in gw if r["id"] < n_done]
        if args.out == ap.get_default("out"):
            args.out = "bench/results/report_partial.md"
    summary, false_hits = summarise(load(args.baseline), gw, workload)
    summary["partial"] = partial
    text = render(summary, false_hits)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8")
    Path(args.out).with_suffix(".json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
