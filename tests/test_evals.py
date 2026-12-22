"""The offline eval suite (evals/): it passes on the committed data, it can fail, and it never calls an API."""
import asyncio

import pytest

from evals import run
from evals.build_data import all_prompts, build_cases


def evaluate(monkeypatch, **deployed):
    real = run.deployed_settings()
    monkeypatch.setattr(run, "deployed_settings", lambda: {**real, **deployed})
    results, meta = asyncio.run(run.evaluate())
    return {r.name.split(" (")[0].split(":")[0]: r for r in results}, meta


def test_committed_evals_pass_at_the_deployed_settings(monkeypatch):
    results, meta = evaluate(monkeypatch)
    assert meta["threshold"] == 0.92 and meta["guard"]
    assert all(r.passed for r in results.values()), run.render(list(results.values()), meta)


def test_evals_fail_when_the_guard_is_off(monkeypatch):
    """The gate has teeth: without the guard, held-out conversions and hard negatives get wrong hits."""
    results, _ = evaluate(monkeypatch, SEMANTIC_GUARD_ENABLED="false")
    assert not results["Held-out conversions"].passed
    assert not results["Hard negatives"].passed


def test_evals_fail_when_the_threshold_is_too_high(monkeypatch):
    results, _ = evaluate(monkeypatch, SEMANTIC_THRESHOLD="0.99")
    assert not results["Paraphrase pairs"].passed


def test_evals_fail_when_the_deployed_embedder_changes(monkeypatch):
    results, _ = evaluate(monkeypatch, EMBEDDING_MODEL="text-embedding-3-small")
    assert not results["Saved vectors match the deployed embedder"].passed


def test_saved_embedder_refuses_unknown_prompts_instead_of_calling_an_api():
    with pytest.raises(KeyError, match="no saved embedding"):
        asyncio.run(run.SavedEmbedder().embed("a prompt that was never embedded"))


def test_build_cases_takes_one_pair_per_group_and_both_sides_of_each_hard_negative():
    wl = [
        {"group": "capital:France", "kind": "fact", "prompt": "capital of France?", "negative_of": None},
        {"group": "capital:France", "kind": "fact", "prompt": "What is France's capital?", "negative_of": None},
        {"group": "capital:France", "kind": "fact", "prompt": "France capital city", "negative_of": None},
        {"group": "capital:France", "kind": "fact", "prompt": "capital  of France?", "negative_of": None},
        {"group": "largest:France", "kind": "hard_negative", "prompt": "largest city in France",
         "negative_of": "capital:France"},
        {"group": "largest:France", "kind": "hard_negative", "prompt": "largest city in France",
         "negative_of": "capital:France"},
    ]
    ho = [{"group": "conv:9cm->inches", "prompt": "9 cm in inches"}]
    cases = build_cases(wl, ho)
    assert len(cases["paraphrase_pairs"]) == 1 and cases["paraphrase_pairs"][0]["group"] == "capital:France"
    assert [n["prompt"] for n in cases["hard_negatives"]] == ["largest city in France"]  # repeats counted once
    assert len(cases["counterparts"]) == 3  # whitespace variants are the same prompt, as in the gateway
    assert "9 cm in inches" in all_prompts(cases)
