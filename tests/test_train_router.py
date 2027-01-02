"""scripts/train_router.py: threshold metrics, threshold choice, exclusions, and the saved bundle loads."""
import csv

import numpy as np
import pytest

from app.router import Router
from scripts.train_router import at_threshold, load, oof_probs, pick_threshold, summarize, featurize


def test_at_threshold_counts_underrouting_and_relative_cost():
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.1, 0.8, 0.2])  # at 0.5: one large-needing prompt sent small, one small sent large
    m = at_threshold(p, y, 0.5, cost_ratio=2.0)
    assert m["underrouted"] == 0.5 and m["worse_answers"] == 0.25 and m["overrouted"] == 0.5
    assert m["share_large"] == 0.5 and m["rel_cost"] == pytest.approx(0.5 + 0.5 / 2)


def test_pick_threshold_is_cheapest_within_the_underrouting_limit():
    s = {"thresholds": {0.2: {"rel_cost": 0.9, "underrouted": 0.0}, 0.5: {"rel_cost": 0.7, "underrouted": 0.2},
                        0.8: {"rel_cost": 0.5, "underrouted": 0.6}}}
    assert pick_threshold(s, 0.25) == 0.5
    assert pick_threshold(s, -1) is None


def test_load_drops_excluded_prompts_and_refuses_unknown_ones(tmp_path):
    data, excl = tmp_path / "labels.csv", tmp_path / "excl.csv"
    with open(data, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["prompt", "label", "source", "why"])
        w.writerows([["a, with comma", "large", "oracle-judge", ""], ["b", "small", "expected-answer", ""]])
    excl.write_text('prompt,label,reason\n"a, with comma",large,both failed\n', encoding="utf-8")
    kept, dropped = load(str(data), str(excl))
    assert [r["prompt"] for r in kept] == ["b"] and [r["prompt"] for r in dropped] == ["a, with comma"]
    excl.write_text("prompt,label,reason\nnot there,large,x\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        load(str(data), str(excl))


def test_oof_scores_every_prompt_with_a_model_that_did_not_see_it():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(40, 3)); y = (X[:, 0] > 0.5).astype(int)
    p = oof_probs(X, y, repeats=2)
    assert p.shape == (40,) and ((p >= 0) & (p <= 1)).all()
    s = summarize(p, y, [rng.integers(0, 40, 40) for _ in range(20)], cost_ratio=2.0)
    assert s["auc"] > 0.8 and len(s["auc_ci"]) == 2


def test_saved_bundle_loads_as_trained_router(tmp_path):
    import joblib
    from scripts.train_router import make_model
    from app.router import FEATURE_NAMES
    X = np.array([featurize(p) for p in ["hi", "Prove that sqrt(2) is irrational, step by step.", "hello", "x = 2^10?"]])
    path = tmp_path / "r.joblib"
    joblib.dump({"model": make_model().fit(X, [0, 1, 0, 1]), "features": FEATURE_NAMES}, path)
    assert Router(str(path), 0.3, "s", "l").mode == "trained"
