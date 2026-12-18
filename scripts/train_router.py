"""Train the complexity router on a labelled CSV (prompt,label[,source]) and save it.

    python -m scripts.train_router --data data/router_oracle.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.router import FEATURE_NAMES, extract_features
from app.schemas import ChatMessage, ChatRequest


def featurize(prompt: str) -> list[float]:
    f = extract_features(ChatRequest(messages=[ChatMessage(role="user", content=prompt)]))
    return [f[n] for n in FEATURE_NAMES]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/router_seed.csv")
    ap.add_argument("--out", default="models/router.joblib")
    ap.add_argument("--threshold", type=float, default=0.5)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(args.data, newline="")))
    X = np.array([featurize(r["prompt"]) for r in rows])
    y = np.array([1 if r["label"] == "large" else 0 for r in rows])

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced"))
    cv = cross_val_score(model, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=0), scoring="accuracy")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=0)
    model.fit(Xtr, ytr)
    pred = (model.predict_proba(Xte)[:, 1] >= args.threshold).astype(int)
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", pos_label=1, zero_division=0)
    tn, fp, fn, tp = confusion_matrix(yte, pred, labels=[0, 1]).ravel()
    metrics = {
        "data": args.data, "n": int(len(y)), "n_large": int(y.sum()),
        "cv_accuracy_mean": round(float(cv.mean()), 4), "cv_accuracy_std": round(float(cv.std()), 4),
        "holdout_accuracy": round(float(accuracy_score(yte, pred)), 4),
        "holdout_large_precision": round(float(p), 4), "holdout_large_recall": round(float(r), 4),
        "holdout_f1": round(float(f1), 4),
        # The quality risk: prompts that needed the large model but were sent to the small one
        "underrouted_rate": round(float(fn / max(1, fn + tp)), 4),
        "share_routed_small": round(float((pred == 0).mean()), 4),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    model.fit(X, y)  # final model on all data
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": FEATURE_NAMES, "metrics": metrics}, args.out)
    Path(args.out).with_name("router_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
