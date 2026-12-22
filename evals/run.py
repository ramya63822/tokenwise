"""Offline evals for the semantic cache: no API calls, no keys. Fails (exit 1) when a check fails.

    python -m evals.run

Runs the gateway's own cache code (semantic_view -> ResponseCache.get_semantic, with the
entity/number guard, top-3 candidates and the threshold) over saved real embeddings in
evals/data/. The threshold and embedding model are the deployed ones, read from render.yaml,
so changing either there without re-checking fails this job. See EVALS.md.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import yaml

from app.cache import MemoryVectorStore, ResponseCache, semantic_view
from app.embeddings import Embedder
from app.kv import MemoryKV
from app.schemas import ChatRequest

DATA = Path(__file__).parent / "data"
ROOT = Path(__file__).parent.parent

# Lowest paraphrase hit rate that passes. Measured 2026-12-22 with gemini-embedding-2 at 0.92,
# guard on: see EVALS.md for the number and why the floor sits a few points under it.
PARAPHRASE_FLOOR = 0.60


class SavedEmbedder(Embedder):
    """Looks vectors up in the committed file. An unknown prompt is an error, never an API call."""

    def __init__(self, path: Path = DATA / "embeddings.npz"):
        with np.load(path) as z:
            self.name = str(z["model"])
            vecs = z["vectors"].astype(np.float32)
            self._vecs = dict(zip(z["prompts"].tolist(), vecs / np.linalg.norm(vecs, axis=1, keepdims=True)))
        self.dim = vecs.shape[1]

    async def embed(self, text: str) -> list[float]:
        if text not in self._vecs:
            raise KeyError(f"no saved embedding for {text!r}; rebuild with python -m evals.build_data")
        return self._vecs[text].tolist()


def deployed_settings(path: Path = ROOT / "render.yaml") -> dict[str, str]:
    env = yaml.safe_load(path.read_text(encoding="utf-8"))["services"][0]["envVars"]
    return {e["key"]: str(e["value"]) for e in env if "value" in e}


class Cache:
    """One empty semantic cache, used the way the gateway uses it."""

    def __init__(self, emb: SavedEmbedder, threshold: float, guard: bool):
        self.emb = emb
        self.rc = ResponseCache(MemoryKV(), MemoryVectorStore(), emb, threshold, ttl_s=86_400,
                                exact_enabled=False, guard_enabled=guard)

    async def _view(self, prompt: str):
        view = semantic_view(ChatRequest(model="auto", messages=[{"role": "user", "content": prompt}]), "eval")
        assert view is not None
        return view[0], view[1], await self.emb.embed(view[0])

    async def lookup(self, prompt: str) -> str | None:
        """The stored prompt that would be served, or None for a miss."""
        p, scope, vec = await self._view(prompt)
        hit, _ = await self.rc.get_semantic(vec, scope, p)
        return hit.matched_prompt if hit else None

    async def store(self, prompt: str) -> None:
        p, scope, vec = await self._view(prompt)
        await self.rc.put_semantic(vec, p, scope, {"stored": p})


@dataclass
class Result:
    name: str
    value: str
    target: str
    passed: bool
    detail: str = ""


async def held_out(cases, emb, t, guard) -> tuple[int, int]:
    """Online, like the sweep: walk the prompts in order, serve a hit or store the miss.
    Returns (wrong hits, semantic hits). Exact repeats are exact-cache hits and skipped."""
    cache, group, seen = Cache(emb, t, guard), {}, set()
    wrong = hits = 0
    for c in cases["held_out"]:
        if c["prompt"] in seen:
            continue
        served = await cache.lookup(c["prompt"])
        if served is None:
            await cache.store(c["prompt"])
            group[c["prompt"]] = c["group"]
            seen.add(c["prompt"])
        else:
            hits += 1
            wrong += group[served] != c["group"]
    return wrong, hits


async def hard_negatives(cases, emb, t, guard) -> tuple[int, int, list[str]]:
    """Both directions: every counterpart stored, then each hard negative asked (and the reverse).
    The two sides are different meaning-groups, so any hit is a wrong answer.
    Returns (served, lookups, examples)."""
    served, lookups, examples = 0, 0, []
    for stored, asked in (("counterparts", "hard_negatives"), ("hard_negatives", "counterparts")):
        cache = Cache(emb, t, guard)
        for c in cases[stored]:
            await cache.store(c["prompt"])
        for c in cases[asked]:
            lookups += 1
            m = await cache.lookup(c["prompt"])
            if m is not None:
                served += 1
                examples.append(f"{c['prompt']!r} served {m!r}")
    return served, lookups, examples


async def paraphrases(cases, emb, t, guard) -> tuple[int, int]:
    """Each pair alone: store one wording, ask the other. Returns (hits, pairs)."""
    hits = 0
    for c in cases["paraphrase_pairs"]:
        cache = Cache(emb, t, guard)
        await cache.store(c["stored"])
        hits += await cache.lookup(c["query"]) == c["stored"]
    return hits, len(cases["paraphrase_pairs"])


async def evaluate(threshold: float | None = None, floor: float = PARAPHRASE_FLOOR) -> tuple[list[Result], dict]:
    cases = json.loads((DATA / "cases.json").read_text(encoding="utf-8"))
    emb = SavedEmbedder()
    deployed = deployed_settings()
    t = threshold if threshold is not None else float(deployed["SEMANTIC_THRESHOLD"])
    guard = deployed.get("SEMANTIC_GUARD_ENABLED", "true").lower() != "false"

    results = [Result("Saved vectors match the deployed embedder", emb.name, deployed.get("EMBEDDING_MODEL", "?"),
                      emb.name == deployed.get("EMBEDDING_MODEL"))]

    wrong, hits = await held_out(cases, emb, t, guard)
    off_wrong, off_hits = await held_out(cases, emb, t, False)
    rate = wrong / hits if hits else 0.0
    results.append(Result(f"Held-out conversions ({len(cases['held_out'])} prompts): false-hit rate",
                          f"{100 * rate:.1f}% ({wrong}/{hits})", "= 0%", wrong == 0,
                          f"guard off: {off_wrong}/{off_hits}"))

    served, lookups, ex = await hard_negatives(cases, emb, t, guard)
    off_served, _, _ = await hard_negatives(cases, emb, t, False)
    results.append(Result(f"Hard negatives ({len(cases['hard_negatives'])} vs {len(cases['counterparts'])} "
                          "counterparts, both ways): served", f"{served}/{lookups}", "= 0", served == 0,
                          f"guard off: {off_served}/{lookups}" + "".join(f"\n    {e}" for e in ex[:5])))

    p_hits, pairs = await paraphrases(cases, emb, t, guard)
    off_hits_p, _ = await paraphrases(cases, emb, t, False)
    p_rate = p_hits / pairs
    results.append(Result(f"Paraphrase pairs ({pairs}): hit rate", f"{100 * p_rate:.1f}% ({p_hits}/{pairs})",
                          f">= {100 * floor:.0f}%", p_rate >= floor,
                          f"guard off: {off_hits_p}/{pairs} (the rest are below the threshold)"))
    return results, {"threshold": t, "guard": guard, "model": emb.name}


def render(results: list[Result], meta: dict) -> str:
    lines = [f"**Offline evals**: {meta['model']}, threshold {meta['threshold']:.2f}, "
             f"guard {'on' if meta['guard'] else 'off'}, no API calls", "",
             "| Check | Result | Pass if | Status |", "|---|---|---|---|"]
    lines += [f"| {r.name} | {r.value} | {r.target} | {'PASS' if r.passed else '**FAIL**'} |" for r in results]
    notes = [f"- {r.name.split(':')[0]}: {r.detail}" for r in results if r.detail]
    return "\n".join(lines + ([""] + notes if notes else [])) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, help="try another threshold (default: render.yaml)")
    args = ap.parse_args()
    results, meta = asyncio.run(evaluate(args.threshold))
    text = render(results, meta)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
            f.write(text)
    failed = [r.name for r in results if not r.passed]
    if failed:
        print(f"{len(failed)} check(s) failed", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
