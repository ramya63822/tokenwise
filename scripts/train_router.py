"""Train the complexity router on oracle labels, compare it with the rules router, and pick a threshold.

    python -m scripts.train_router --data data/router_oracle.csv --exclude data/router_label_exclusions.csv

With ~150 labels and under 20 "large" ones, a single train/test split would put ~4 large prompts in the test
set, so every number here comes from out-of-fold predictions: repeated stratified 5-fold CV, where each
prompt is scored by a model that never saw it, averaged over the repeats. The rules router needs no
training and is scored on the same prompts. Error ranges are 95% bootstrap intervals over prompts, with
the same resamples for both routers so their difference is paired.

Cost is relative to sending everything to the large model (1.0). Sending a prompt to the small model costs
`1 / cost_ratio`, where cost_ratio = large/small output price of the benchmark models. Quality loss is
"underrouted": prompts labelled large that the router sends to the small model.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.router import FEATURE_NAMES, Router, extract_features
from app.schemas import ChatMessage, ChatRequest

THRESHOLDS = [round(t, 2) for t in np.arange(0.05, 0.96, 0.05)]


def featurize(prompt: str) -> list[float]:
    f = extract_features(ChatRequest(messages=[ChatMessage(role="user", content=prompt)]))
    return [f[n] for n in FEATURE_NAMES]


def rules_p_large(prompt: str) -> float:
    return Router(None, 0.5, "s", "l").p_large(dict(zip(FEATURE_NAMES, featurize(prompt))))


def make_model() -> object:
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))


def oof_probs(X: np.ndarray, y: np.ndarray, repeats: int) -> np.ndarray:
    """Out-of-fold p_large per prompt, averaged over `repeats` different 5-fold splits."""
    acc = np.zeros(len(y))
    for rep in range(repeats):
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=rep).split(X, y):
            acc[te] += make_model().fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return acc / repeats


def at_threshold(p: np.ndarray, y: np.ndarray, t: float, cost_ratio: float) -> dict:
    large = p >= t
    n_pos = max(1, int(y.sum()))
    return {
        "underrouted": float(((~large) & (y == 1)).sum() / n_pos),  # share of large-needing prompts sent small
        "worse_answers": float(((~large) & (y == 1)).mean()),  # share of ALL prompts that get a worse answer
        "share_large": float(large.mean()),
        "rel_cost": float(large.mean() + (~large).mean() / cost_ratio),
        "overrouted": float((large & (y == 0)).sum() / max(1, int((y == 0).sum()))),
    }


def summarize(p: np.ndarray, y: np.ndarray, boots: list[np.ndarray], cost_ratio: float) -> dict:
    def ci(vals):
        return [round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]

    out = {"auc": round(float(roc_auc_score(y, p)), 3),
           "auc_ci": ci([roc_auc_score(y[b], p[b]) for b in boots]), "thresholds": {}}
    for t in THRESHOLDS:
        point = at_threshold(p, y, t, cost_ratio)
        bs = [at_threshold(p[b], y[b], t, cost_ratio) for b in boots]
        out["thresholds"][t] = {k: round(v, 3) for k, v in point.items()} | {
            "underrouted_ci": ci([m["underrouted"] for m in bs]), "rel_cost_ci": ci([m["rel_cost"] for m in bs])}
    return out


def pick_threshold(summary: dict, max_underrouted: float) -> float | None:
    """Cheapest threshold whose underrouted rate is at most max_underrouted."""
    ok = [(m["rel_cost"], t) for t, m in summary["thresholds"].items() if m["underrouted"] <= max_underrouted]
    return min(ok)[1] if ok else None


def load(data: str, exclude: str | None) -> tuple[list[dict], list[dict]]:
    rows = list(csv.DictReader(open(data, encoding="utf-8", newline="")))
    if not exclude:
        return rows, []
    drop = {r["prompt"] for r in csv.DictReader(open(exclude, encoding="utf-8", newline=""))}
    missing = drop - {r["prompt"] for r in rows}
    if missing:
        raise SystemExit(f"{len(missing)} excluded prompts are not in {data}")
    return [r for r in rows if r["prompt"] not in drop], [r for r in rows if r["prompt"] in drop]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/router_oracle.csv")
    ap.add_argument("--exclude", default=None, help="CSV of prompts to leave out, with a reason column")
    ap.add_argument("--out", default="models/router.joblib")
    ap.add_argument("--repeats", type=int, default=50)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--cost-ratio", type=float, default=0.71 / 0.36, help="large/small output price (.env.bench)")
    ap.add_argument("--max-underrouted", type=float, default=0.25)
    args = ap.parse_args()

    rows, dropped = load(args.data, args.exclude)
    X = np.array([featurize(r["prompt"]) for r in rows])
    y = np.array([1 if r["label"] == "large" else 0 for r in rows])
    rng = np.random.default_rng(0)
    boots = []
    while len(boots) < args.boot:  # resample prompts; keep resamples that contain both classes
        b = rng.integers(0, len(y), len(y))
        if 0 < y[b].sum() < len(b):
            boots.append(b)

    p_tr, p_ru = oof_probs(X, y, args.repeats), np.array([rules_p_large(r["prompt"]) for r in rows])
    trained, rules = summarize(p_tr, y, boots, args.cost_ratio), summarize(p_ru, y, boots, args.cost_ratio)
    diff = [roc_auc_score(y[b], p_tr[b]) - roc_auc_score(y[b], p_ru[b]) for b in boots]
    auc_diff_ci = [round(float(np.percentile(diff, 2.5)), 3), round(float(np.percentile(diff, 97.5)), 3)]
    t_pick = pick_threshold(trained, args.max_underrouted)
    metrics = {
        "data": args.data, "excluded": len(dropped), "n": int(len(y)), "n_large": int(y.sum()),
        "method": f"out-of-fold, {args.repeats}x stratified 5-fold; 95% CI = {args.boot} bootstrap resamples",
        "cost_ratio": round(args.cost_ratio, 3), "max_underrouted": args.max_underrouted,
        "baselines": {"all_large": {"rel_cost": 1.0, "underrouted": 0.0},
                      "all_small": {"rel_cost": round(1 / args.cost_ratio, 3), "underrouted": 1.0,
                                    "worse_answers": round(float(y.mean()), 3)}},
        "auc_trained_minus_rules": round(trained["auc"] - rules["auc"], 3), "auc_diff_ci": auc_diff_ci,
        "trained": trained, "rules": rules, "picked_threshold": t_pick,
        "rules_picked_threshold": pick_threshold(rules, args.max_underrouted),
    }

    model = make_model().fit(X, y)  # final model on all kept labels
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "metrics": metrics}, args.out)
    Path(args.out).with_name("router_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print(f"{metrics['n']} labels ({metrics['n_large']} large), {len(dropped)} excluded; {metrics['method']}")
    print(f"AUC  trained {trained['auc']} {trained['auc_ci']}   rules {rules['auc']} {rules['auc_ci']}   difference {metrics['auc_trained_minus_rules']} {auc_diff_ci}")
    print(f"{'t':>5} | {'trained: underrouted [95% CI]':>30} {'to large':>8} {'cost':>5} | "
          f"{'rules: underrouted [95% CI]':>28} {'to large':>8} {'cost':>5}")
    for t in THRESHOLDS:
        a, b = trained["thresholds"][t], rules["thresholds"][t]
        print(f"{t:5.2f} | {a['underrouted']:11.0%} {str(a['underrouted_ci']):>18} {a['share_large']:8.0%} "
              f"{a['rel_cost']:5.2f} | {b['underrouted']:9.0%} {str(b['underrouted_ci']):>18} "
              f"{b['share_large']:8.0%} {b['rel_cost']:5.2f}")
    print(f"picked (cheapest with underrouted <= {args.max_underrouted:.0%}): trained t={t_pick}, "
          f"rules t={metrics['rules_picked_threshold']}; all-small cost {1 / args.cost_ratio:.2f}")


if __name__ == "__main__":
    main()
