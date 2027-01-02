# Benchmark

How the benchmark numbers in the README are produced. Back to [README](../README.md).

**Two setups, on purpose.** The benchmark numbers are measured on **Groq** (`gpt-oss-20b` small, `gpt-oss-120b` large, low reasoning effort). The live demo runs **Gemini** (`gemini-3.5-flash-lite` small, `gemini-3.6-flash` large) and falls back to `gemini-3.8-flash`. (While the benchmark runs, the demo stays off Groq so that it can't use up the quota; afterwards the fallback becomes `gpt-oss-120b` on Groq, which also covers a full Gemini outage. That failover is built and tested.) The gateway code is the same, but these numbers do not describe the demo's models. The reason is the free tiers: Gemini allows 20 large-model requests a day and Groq 100, and a benchmark needs about 500.

## Commands

The benchmark runs on its own profile: `TOKENWISE_PROFILE=bench` reads `.env.bench` on top of `.env`, so the deployed config is never edited. It uses the Groq models and turns failover off, because a throttled small model would otherwise be answered by the large one and that answer cached.

```bash
cp .env.bench.example .env.bench                 # GROQ_API_KEY goes in .env or .env.bench
TOKENWISE_PROFILE=bench python -m scripts.live_check    # 8 checks on the real models
python -m scripts.live_check                             # the same on the deployment profile
python -m scripts.live_check --break-gemini              # forced Gemini -> Groq failover (needs the Groq fallback)
TOKENWISE_PROFILE=bench uvicorn app.main:app             # the gateway the replays talk to
# or let a script start that server and resume the replay until it is complete (Windows):
#   powershell -ExecutionPolicy Bypass -File bench\run_until_done.ps1 [-Mode labels|gateway]   (labels = router labelling, below)

# 0. Workload: 1,500 requests (Zipf-popular paraphrase groups + long tail + hard negatives)
#    + 60 hard prompts with computed answers (bench/hard_prompts.py)
python -m bench.build_workload --n 1500

# 1. Pick the similarity threshold offline (embeddings only, no LLM calls).
#    Run with the same EMBEDDING_* env vars as production.
python -m bench.sweep_threshold --rpm 60        # hit rate vs false-hit rate, guard on/off
python -m bench.plot_sweep                       # draws the threshold chart (below)

# 2. Train the router on ORACLE labels (is the small model's answer good enough?)
#    data/router_prompts.jsonl: 150 prompts written separately. Never take them from the workload:
#    the router would be tested on its own training data. ("expected" is the author's guess, never used.)
#    44 have a known answer and are labelled by checking the small model's answer against it; the other 106
#    are labelled by a judge that sees both answers in random order.
#    Every answer is saved, so a run stopped by the daily quota resumes without repeating a call.
python -m scripts.label_with_oracle --prompts data/router_prompts.jsonl --gateway $URL --key $KEY --rpm 8
#   (Windows: bench\run_until_done.ps1 -Mode labels runs this until all 150 are labelled, resuming as the quota refills)
python -m scripts.review_labels                    # labels per method, judge accuracy, 20 random labels
python -m scripts.train_router --data data/router_oracle.csv --exclude data/router_label_exclusions.csv
#   out-of-fold CV (50x 5-fold) + bootstrap 95% CIs, rules router on the same labels, threshold table;
#   writes models/router.joblib + router_metrics.json. Exclusions = labels with no routing signal, each with a reason.
#   The bench profile pins ROUTER_THRESHOLD (.env.bench); -Mode gateway refuses to start unless router_mode=trained.
# commit models/router.joblib and redeploy: /health shows router_mode=trained

# 3. Replay. --rpm keeps under the provider's per-minute limit. A used-up daily quota stops the run (Groq refills 1 request per 14.4 min);
#    rerun the same command later to resume (--fresh starts over). The gateway run spans days,
#    so give the bench profile Redis and Qdrant: the in-memory cache is lost on a restart.
python -m bench.replay --mode baseline --unique --url $URL --key $KEY --rpm 8
python -m bench.replay --mode gateway  --url $URL --key $KEY --admin-key $ADMIN --rpm 8
python -m bench.report                             # -> bench/results/report.md + report.json

# 4. Load test
TOKENWISE_KEY=$KEY locust -f bench/locustfile.py --host $URL -u 20 -r 5 -t 2m --headless
```

**Weighted baseline.** The baseline sends each of the 502 distinct prompts once, and the report counts each answer as often as the workload asks that prompt. The gateway still gets all 1,560 requests in order, because its cache hits depend on the repeats. Weighting repeats a measurement, it doesn't add evidence, so the report gives the number of answers really measured, 95% ranges that resample whole meaning-groups, and latency both weighted and unweighted.
**Quality** is measured on items with a checkable answer: same check for the gateway run and the all-large baseline, and parity = gateway accuracy / baseline accuracy. Hard prompts are graded on the final number only. The code-idiom check is a weak one (it looks for a keyword).
**Savings** depend mostly on how often prompts repeat, which is an assumption of this synthetic workload. The report therefore also shows the saving on cache misses alone, which is what routing contributes.
**False hits** are semantic hits whose matched prompt belongs to a different meaning group.

> `data/router_seed.csv` is template-generated and only bootstraps the classifier (its ~100% CV accuracy is meaningless because the templates are trivially separable). Report router metrics from oracle labels only.

## Choosing the similarity threshold

![Semantic hit rate and wrong-answer rate at each similarity threshold, guard on and off](../bench/results/threshold_sweep.png)

Offline sweep with real `gemini-embedding-2` embeddings on the **synthetic** workload of 1,560 requests (502 unique prompts). Wrong hits / semantic hits at the chosen threshold, 0.92:

| Prompts | Guard off | Guard on, before the unit-direction check | Guard on, now |
|---|---|---|---|
| Workload (1,560 requests) | 20 / 542 | 20 / 518 | **0 / 513** |
| 96 new conversion prompts, not in the workload | 24 / 53 | 24 / 53 | **0 / 34** |

The new prompts (`bench/conversion_holdout.jsonl`) were written before the fix, but by the same author and only for the four unit pairs the guard covers. Zero wrong hits here does not mean zero in production.

The same checks run on every pull request as offline evals: see [EVALS.md](../EVALS.md).
