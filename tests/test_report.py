"""Hard prompts, grading and the weighted baseline."""
import json
from pathlib import Path

import pytest

from bench.hard_prompts import hard_groups
from bench.replay import first_of_each_prompt, parse_args, replay
from bench.report import correct, effective_n, final_number, render, summarise

WORKLOAD = Path(__file__).resolve().parent.parent / "bench" / "workload.jsonl"


def test_hard_prompts_are_60_distinct_and_in_the_workload():
    hard = hard_groups()
    assert len({h["prompt"] for h in hard}) == len({h["group"] for h in hard}) == 60
    rows = [json.loads(line) for line in WORKLOAD.read_text(encoding="utf-8").splitlines()]
    assert {(r["prompt"], *r["expected"]) for r in rows if r["kind"] == "hard"} == {(h["prompt"], *h["expected"]) for h in hard}
    assert len(rows) == 1560 and len(first_of_each_prompt(rows)) == 502


@pytest.mark.parametrize("answer,expected,ok", [
    ("7 + 5 = 12\n\nAnswer: 12", "12", True),
    ("**Answer:** $1,250.", "1250", True),
    ("**Answer: 12**", "12", True),
    ("Answer: \\(\\frac{11}{30}\\)", "11/30", True),
    ("Answer: \\boxed{157}", "157", True),
    ("Answer: 22/60", "11/30", True),
    ("Answer: 0.367", "11/30", True),
    ("Answer: 0.4", "11/30", False),
    ("Answer: 2771.48", "2771.48", True),
    ("Answer: 112", "12", False),
    ("First guess, answer: 12. Corrected.\nAnswer: 13", "12", False),
    ("We pass 12 on the way", "12", False),  # no final line
    ("Answer: none", "12", False), ("Answer: 3/0", "3", False), ("", "12", False)])
def test_hard_answers_are_graded_on_the_final_number(answer, expected, ok):
    assert correct({"kind": "hard", "expected": [expected], "answer": answer}) is ok


def test_grading_accepts_exact_conversions_and_missing_accents():
    rows = [json.loads(line) for line in WORKLOAD.read_text(encoding="utf-8").splitlines()]
    inches = next(r for r in rows if r["group"] == "conv:12inches->cm")
    assert correct({**inches, "answer": "12 inches is 30.48 cm"})
    assert correct({"kind": "fact", "expected": ["Brasília"], "answer": "It is Brasilia."})
    assert final_number("no marker") is None


def row(i, prompt, group, answer, cost, ms, kind="fact", **tw):
    return {"id": i, "prompt": prompt, "group": group, "kind": kind, "expected": ["yes"], "status": 200, "answer": answer,
            "client_latency_ms": ms, "finish_reason": "stop", "tw_cost_usd": cost, "run": {"models": {"large": "m"}, "mock": False}, **tw}


def test_unique_baseline_is_weighted_by_popularity():
    hit = {"tw_cache": "exact"}
    gw = [row(0, "a", "A", "yes", 1.0, 100, tw_cache="miss", tw_route="small"), row(1, "a", "A", "yes", 0, 5, **hit),
          row(2, "a", "A", "yes", 0, 5, **hit), row(3, "b", "B", "no", 2.0, 100, tw_cache="miss", tw_route="large")]
    base = [row(0, "a", "A", "no", 4.0, 1000), row(3, "b", "B", "yes", 8.0, 2000)]
    s, _ = summarise(base, gw, gw)
    assert s["cost_usd"]["all"] == {"gateway": 3.0, "all_large": 20.0, "saved_pct": 85.0}  # 3 x 4 + 8
    assert s["cost_usd"]["misses_only"] == {"gateway": 3.0, "all_large": 12.0, "saved_pct": 75.0}
    q = s["quality"]["all"]
    assert (q["requests"], q["distinct_prompts"]) == (4, 2)
    assert (q["gateway_accuracy"], q["baseline_accuracy"]) == (0.75, 0.25)  # "a" counts three times
    assert s["baseline"]["answers_measured"] == 2 and s["baseline"]["effective_sample"] == effective_n(list("aaab")) == 2
    assert s["latency"]["all-large, weighted by popularity"]["p50_ms"] == 1000
    assert s["latency"]["all-large, each measured answer once"]["p50_ms"] == 1500
    assert "2 answers measured" in render(s, []) and "MOCK" not in render(s, [])


def test_incomplete_baseline_is_not_presented_as_measured():
    gw = [row(i, p, p, "yes", 1.0, 10, tw_cache="miss", tw_route="small", tw_baseline_cost_usd=2.0) for i, p in enumerate("ab")]
    s, _ = summarise([row(0, "a", "a", "yes", 4.0, 10)], gw, gw)
    assert s["quality"]["all"] is None and s["cost_usd"]["all"]["all_large"] == 4.0
    assert "Baseline incomplete: 1 prompts" in render(s, [])


@pytest.mark.asyncio
async def test_unique_replay_sends_each_prompt_once(client_factory, tmp_path):
    c, gw = await client_factory()
    w, out = tmp_path / "w.jsonl", tmp_path / "o.jsonl"
    w.write_text("".join(json.dumps({"id": i, "group": p, "kind": "fact", "expected": [], "prompt": f"fact {p}"}) + "\n"
                         for i, p in enumerate("abacab")), encoding="utf-8")
    assert await replay(c, parse_args(["--mode", "baseline", "--unique", "--workload", str(w), "--out", str(out)]))
    assert gw.pool.upstreams["large"].calls == 3
    assert sorted(json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()) == [0, 1, 3]
    with pytest.raises(SystemExit, match="baseline only"):
        await replay(c, parse_args(["--mode", "gateway", "--unique", "--workload", str(w), "--out", str(out)]))


def test_done_prefix_stops_at_the_first_request_without_an_answer():
    from bench.report import done_prefix
    wl = [row(i, p, p, "yes", 1.0, 10) for i, p in enumerate("abcd")]
    gw = [wl[0], wl[1], {**wl[2], "status": "error"}, wl[3]]
    assert done_prefix(gw, wl) == 2 and done_prefix(wl, wl) == 4 and done_prefix([], wl) == 0


def test_unfinished_run_needs_partial_and_is_labelled_partial(tmp_path, monkeypatch):
    import sys
    from bench import report
    wl = [row(i, p, p, "yes", 1.0, 10, tw_cache="miss", tw_route="small") for i, p in enumerate("abcd")]
    files = {}
    for name, rows in (("w", wl), ("g", wl[:3]), ("b", wl)):
        files[name] = tmp_path / f"{name}.jsonl"
        files[name].write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    out = tmp_path / "r.md"
    argv = ["report", "--workload", str(files["w"]), "--gateway", str(files["g"]), "--baseline", str(files["b"]),
            "--out", str(out)]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="first 3 of 4"):
        report.main()
    monkeypatch.setattr(sys, "argv", argv + ["--partial"])
    report.main()
    md = out.read_text(encoding="utf-8")
    assert md.startswith("# TokenWise benchmark report: PARTIAL (first 3 of 4 requests)") and "PARTIAL RUN" in md
    s = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert s["partial"] == {"first": 3, "of": 4} and s["requests"] == 3 and s["errors"] == 0
