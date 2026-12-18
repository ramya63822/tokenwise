"""Complexity router: decides whether a request can go to the small/cheap model.

Two modes:
  * trained  - a scikit-learn classifier saved by scripts/train_router.py (preferred)
  * rules    - a hand-weighted logistic score over the same features (cold start)
Both output p_large; the request goes to the large model when p_large >= threshold.
"""
from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass

from .schemas import ChatRequest, message_text

REASONING = re.compile(
    r"\b(prove|proof|derive|step[- ]by[- ]step|analy[sz]e|trade-?offs?|architect\w*|design|optimi[sz]e|"
    r"debug|refactor|compare|contrast|evaluate|critique|why does|why is|explain why|reason\w*|show (your )?work|plan|strategy|"
    r"algorithm|complexity|edge cases?|implement|migrate|root cause)\b", re.I)
CODE = re.compile(r"```|\bdef |\bclass |\bimport |\breturn\b|=>|;\s*$|\{|\}|SELECT\s|#include", re.I | re.M)
CONSTRAINT = re.compile(r"\b(must|exactly|at least|at most|without|only|ensure|constraints?|requirements?)\b", re.I)
MATH = re.compile(r"[=+\-*/^]|\b\d+(\.\d+)?\b|\b(integral|derivative|probability|matrix|equation)\b", re.I)
SIMPLE = re.compile(r"\b(what is|who is|define|translate|capital of|synonym|spell|convert|summari[sz]e in one|"
                    r"tl;?dr|fix (the )?grammar|rephrase|one word|yes or no)\b", re.I)

FEATURE_NAMES = [
    "log_chars", "n_messages", "has_code", "n_reasoning", "n_constraints", "math_density",
    "n_numbered_lines", "n_questions", "json_required", "has_tools", "simple_cue",
]

# Hand-set weights for the cold-start rules mode (replace with a trained model ASAP)
RULE_WEIGHTS = {
    "log_chars": 0.55, "n_messages": 0.15, "has_code": 1.1, "n_reasoning": 0.9, "n_constraints": 0.35,
    "math_density": 2.0, "n_numbered_lines": 0.25, "n_questions": 0.2, "json_required": 0.4,
    "has_tools": 1.5, "simple_cue": -1.6,
}
RULE_BIAS = -4.2


def extract_features(req: ChatRequest) -> dict[str, float]:
    text = "\n".join(message_text(m) for m in req.messages)
    user_text = "\n".join(message_text(m) for m in req.messages if m.role == "user")
    words = max(1, len(user_text.split()))
    rf = (req.response_format or {}).get("type")
    return {
        "log_chars": math.log1p(len(text)),
        "n_messages": float(len(req.messages)),
        "has_code": 1.0 if CODE.search(user_text) else 0.0,
        "n_reasoning": float(min(5, len(REASONING.findall(user_text)))),
        "n_constraints": float(min(5, len(CONSTRAINT.findall(user_text)))),
        "math_density": min(1.0, len(MATH.findall(user_text)) / words),
        "n_numbered_lines": float(min(8, len(re.findall(r"^\s*(\d+[.)]|[-*])\s", user_text, re.M)))),
        "n_questions": float(min(5, user_text.count("?"))),
        "json_required": 1.0 if rf in ("json_object", "json_schema") else 0.0,
        "has_tools": 1.0 if req.tools else 0.0,
        "simple_cue": 1.0 if SIMPLE.search(user_text) else 0.0,
    }


@dataclass
class RouteDecision:
    tier: str  # small | large
    p_large: float
    mode: str  # trained | rules | forced
    reason: str


class Router:
    def __init__(self, model_path: str | None, threshold: float, small_model: str, large_model: str):
        self.threshold = threshold
        self.small_model, self.large_model = small_model, large_model
        self.clf = None
        if model_path and os.path.exists(model_path):
            import joblib

            bundle = joblib.load(model_path)
            if bundle.get("features") == FEATURE_NAMES:
                self.clf = bundle["model"]

    @property
    def mode(self) -> str:
        return "trained" if self.clf is not None else "rules"

    def p_large(self, feats: dict[str, float]) -> float:
        if self.clf is not None:
            return float(self.clf.predict_proba([[feats[n] for n in FEATURE_NAMES]])[0][1])
        z = RULE_BIAS + sum(RULE_WEIGHTS[k] * feats[k] for k in FEATURE_NAMES)
        return 1 / (1 + math.exp(-z))

    def decide(self, req: ChatRequest) -> RouteDecision:
        m = req.model.lower()
        if m in ("tokenwise-small", "small", self.small_model.lower()):
            return RouteDecision("small", 0.0, "forced", "client requested small model")
        if m in ("tokenwise-large", "large", self.large_model.lower()):
            return RouteDecision("large", 1.0, "forced", "client requested large model")
        feats = extract_features(req)
        if feats["has_tools"]:
            return RouteDecision("large", 1.0, "rules", "tool calling always goes to the large model")
        p = self.p_large(feats)
        tier = "large" if p >= self.threshold else "small"
        top = sorted(((k, v) for k, v in feats.items() if v), key=lambda kv: -abs(kv[1]))[:3]
        return RouteDecision(tier, round(p, 4), self.mode, ", ".join(f"{k}={v:.2f}" for k, v in top))
