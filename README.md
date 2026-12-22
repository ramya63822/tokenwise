# TokenWise

**An OpenAI-compatible LLM gateway with two-layer semantic caching, complexity-based model routing, a JSON-validation cascade, failover, spend guardrails and OpenTelemetry tracing.**

Point any OpenAI SDK at TokenWise instead of the provider. It answers repeated and paraphrased questions from cache, sends easy prompts to a cheap model and hard ones to a strong model, and records the cost and latency of every request.

🔗 **Live demo:** `https://<your-app>.onrender.com` · **API docs:** `/docs` · **Metrics:** `/metrics`

> First load can take ~1 minute if the free server was asleep.

---

## Results

**Two setups, on purpose.** The benchmark numbers are measured on **Groq** (`gpt-oss-20b` small, `gpt-oss-120b` large, low reasoning effort). The live demo runs **Gemini** (`gemini-3.5-flash-lite` small, `gemini-3.6-flash` large) and falls back to `gemini-3.8-flash`. (While the benchmark runs, the demo stays off Groq so that it can't use up the quota; afterwards the fallback becomes `gpt-oss-120b` on Groq, which also covers a full Gemini outage. That failover is built and tested.) The gateway code is the same, but these numbers do not describe the demo's models. The reason is the free tiers: Gemini allows 20 large-model requests a day and Groq 100, and a benchmark needs about 500.

> **Not measured yet.** The table gets filled from `bench/results/report.md`. Mock-provider numbers are fake and never go here.

| Metric | Value |
|---|---|
| Workload (synthetic) | 1,560 requests, 502 distinct prompts, 186 hard negatives, 60 hard multi-step prompts |
| All-large baseline | each distinct prompt measured once, weighted by how often it is asked |
| Cache hit rate (exact / semantic) | – |
| Semantic false-hit rate | – |
| Misses routed to small model | – |
| **Token cost saved vs all-large** | – |
| **Quality parity (gateway / all-large accuracy), with 95% range** | – |
| p95 latency: cache hit vs all-large | – |

### Choosing the similarity threshold

![Semantic hit rate and wrong-answer rate at each similarity threshold, guard on and off](bench/results/threshold_sweep.png)

Offline sweep with real `gemini-embedding-2` embeddings on the **synthetic** workload of 1,560 requests (502 unique prompts). Wrong hits / semantic hits at the chosen threshold, 0.92:

| Prompts | Guard off | Guard on, before the unit-direction check | Guard on, now |
|---|---|---|---|
| Workload (1,560 requests) | 20 / 542 | 20 / 518 | **0 / 513** |
| 96 new conversion prompts, not in the workload | 24 / 53 | 24 / 53 | **0 / 34** |

The new prompts (`bench/conversion_holdout.jsonl`) were written before the fix, but by the same author and only for the four unit pairs the guard covers. Zero wrong hits here does not mean zero in production.

These checks run on every pull request as offline evals (saved embeddings, no API calls). A PR fails if a held-out or hard-negative prompt gets a wrong cached answer, or the paraphrase hit rate drops below its floor. Datasets, metrics and limitations: [EVALS.md](EVALS.md).

---

## Architecture

```
client (OpenAI SDK)
   │  POST /v1/chat/completions   model=auto | tokenwise-small | tokenwise-large
   ▼
┌─────────────────────────── TokenWise (FastAPI, async) ───────────────────────────┐
│ auth + per-key rate limit ─► request limits (prompt size, max_tokens clamp)      │
│        │                                                                         │
│        ▼  cacheable?  (temp ≤ 0.3, no tools, no PII, text only, no bypass)       │
│  L1 exact cache ── Redis ── sha256(normalised request, tenant)        hit ─► $0  │
│        │ miss                                                                    │
│  L2 semantic cache ── embed prompt ─► Qdrant top-3, filtered by                  │
│        │              tenant · model · system-prompt hash · format · TTL         │
│        │              ─► similarity ≥ threshold ─► entity/number guard  hit ─► $0│
│        │ miss                                                                    │
│  daily budget check (per tenant + global wallet cap)                             │
│        ▼                                                                         │
│  router: 11 prompt features ─► logistic regression ─► p(large)                   │
│        ▼                                                                         │
│  upstream pool: small → large → fallback   (circuit breaker per upstream,        │
│        │                                    failover on 4xx auth/429/5xx/timeout)│
│        ▼                                                                         │
│  cascade: small output empty / invalid JSON / missing schema keys ─► retry large │
│        ▼                                                                         │
│  cost accounting ─► async cache write ─► metrics ─► OpenTelemetry spans          │
└──────────────────────────────────────────────────────────────────────────────────┘
        │                         │                        │
   Upstash Redis           Qdrant Cloud (free)       Langfuse (OTLP)
```

Every response carries `x-tokenwise-*` headers (`cache`, `route`, `cost-usd`, `saved-usd`, `latency-ms`, `similarity`) and a `tokenwise` object in the JSON body explaining the decision.

### Design decisions worth asking me about
- **Semantic caches are dangerous.** "Capital of France" vs "capital of Japan" embed almost identically. The **entity/number guard** only serves a semantic hit if every number and capitalised entity on either side appears in the other prompt. `bench/sweep_threshold.py` measures false hits with and without it.
- **Unit conversions need a direction check.** "5 km in miles" and "5 miles in km" contain the same words and number, and score up to 0.97 similarity, so no useful threshold separates them. The guard reads the unit attached to the number as the source and rejects a match that converts the other way (km/miles, kg/pounds, °C/°F, inches/cm).
- **Hard negatives are in the benchmark on purpose:** "largest city in Australia" vs "capital of Australia". The guard can't catch these, so the threshold has to.
- **Scope isolation:** cache entries are partitioned by tenant, requested model, system-prompt hash and response format, so a pirate-persona app never gets another app's answer.
- **Multi-turn requests use only the exact cache.** The same last question can mean different things in different conversations.
- **The cascade only runs when failure is detectable** (empty output, invalid JSON, missing required schema keys), and its cost counts both calls.
- **Streaming:** failover is possible only before the first byte, so the gateway pulls the first chunk before committing the HTTP response. Cache hits are replayed as SSE.
- **Cache writes are fire-and-forget**, and a vector-DB or embedding outage degrades to "miss" rather than failing the request.

---

## Run locally (no API keys needed)

```bash
pip install -r requirements-dev.txt
cp .env.example .env            # USE_MOCK_PROVIDER=true by default
uvicorn app.main:app --reload
# open http://localhost:8000
pytest -q                       # caching, guard, routing, cascade, failover, budgets, streaming
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="tw_dev_key")
r = client.chat.completions.create(model="auto", temperature=0,
                                   messages=[{"role": "user", "content": "What is the capital of Peru?"}])
print(r.choices[0].message.content)
```

---

## Deploy (free tier)

| Piece | Service |
|---|---|
| Gateway + playground | Render web service (Docker, free plan) via `render.yaml` |
| Exact cache, rate limits, budgets | Upstash Redis (free) |
| Semantic cache | Qdrant Cloud free cluster (0.5 vCPU / 1 GB RAM / 4 GB disk) |
| Tracing | Langfuse Cloud Hobby plan (OTLP endpoint) |
| Models | any OpenAI-compatible API. Here: Gemini's free tier (`gemini-3.5-flash-lite` small, `gemini-3.6-flash` large) with `gemini-3.8-flash` as fallback, later `openai/gpt-oss-120b` on Groq |
| Embeddings | any OpenAI-compatible `/embeddings` endpoint. Set `EMBEDDING_DIM` to the model's output size |

1. Push this repo to GitHub.
2. Create the Upstash Redis database, the Qdrant free cluster and a Langfuse project. Copy their URLs and keys.
3. In Render: **New → Blueprint →** this repo. Fill in the secrets it asks for. Set `GATEWAY_KEYS` like `tw_live_xxx:ramya:1.0:60` (key:tenant:daily_budget_usd:requests_per_min).
4. Set `GLOBAL_DAILY_BUDGET_USD` low (e.g. 1.0) so a public demo can never burn your wallet.
5. Add the repo secret `TOKENWISE_URL` so `.github/workflows/keep-warm.yml` pings `/health` every 10 minutes. That stops Render from sleeping and keeps the Qdrant cluster active (free clusters are suspended after a week unused).

---

## Benchmark (how the resume numbers are produced)

The benchmark runs on its own profile: `TOKENWISE_PROFILE=bench` reads `.env.bench` on top of `.env`, so the deployed config is never edited. It uses the Groq models and turns failover off, because a throttled small model would otherwise be answered by the large one and that answer cached.

```bash
cp .env.bench.example .env.bench                 # GROQ_API_KEY goes in .env or .env.bench
TOKENWISE_PROFILE=bench python -m scripts.live_check    # 8 checks on the real models
python -m scripts.live_check                             # the same on the deployment profile
python -m scripts.live_check --break-gemini              # forced Gemini -> Groq failover (needs the Groq fallback)
TOKENWISE_PROFILE=bench uvicorn app.main:app             # the gateway the replays talk to
# or let a script start that server and resume the replay until it is complete (Windows):
#   powershell -ExecutionPolicy Bypass -File bench\run_until_done.ps1 [-Mode gateway]

# 0. Workload: 1,500 requests (Zipf-popular paraphrase groups + long tail + hard negatives)
#    + 60 hard prompts with computed answers (bench/hard_prompts.py)
python -m bench.build_workload --n 1500

# 1. Pick the similarity threshold offline (embeddings only, no LLM calls).
#    Run with the same EMBEDDING_* env vars as production.
python -m bench.sweep_threshold --rpm 60        # hit rate vs false-hit rate, guard on/off
python -m bench.plot_sweep                       # draws the chart above

# 2. Train the router on ORACLE labels (is the small model's answer good enough?)
#    data/router_prompts.jsonl: 150 prompts written separately. Never take them from the workload:
#    the router would be tested on its own training data. ("expected" is the author's guess, never used.)
#    44 have a known answer and are labelled by checking the small model's answer against it; the other 106
#    are labelled by a judge that sees both answers in random order.
#    Every answer is saved, so a run stopped by the daily quota resumes without repeating a call.
python -m scripts.label_with_oracle --prompts data/router_prompts.jsonl --gateway $URL --key $KEY --rpm 8
python -m scripts.review_labels                    # labels per method, judge accuracy, 20 random labels
python -m scripts.train_router --data data/router_oracle.csv   # writes models/router.joblib + router_metrics.json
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

---

## Project layout

```
app/
  main.py         FastAPI routes: /v1/chat/completions, /v1/models, /api/playground, /metrics, /health, /admin/cache/flush
  gateway.py      the pipeline (cache → budget → route → call → cascade → account → store)
  cache.py        exact + semantic cache, scope, entity/number guard, Qdrant & in-memory stores
  router.py       feature extraction, rules (cold start) and trained classifier
  providers.py    OpenAI-compatible upstreams, mock upstream, circuit breaker, failover pool
  guardrails.py   auth, rate limiting, budgets, PII detection, cacheability rules
  telemetry.py    OpenTelemetry → Langfuse, in-process metrics (JSON + Prometheus)
  embeddings.py   hash (offline) and OpenAI-compatible embedders
  static/         playground UI
bench/            workload builder, threshold sweep, replay, report, locustfile
evals/            offline evals run in CI (saved embeddings, no API calls); see EVALS.md
scripts/          seed data, oracle labelling, router training, live checks on real models
.env.bench.example  benchmark profile (Groq models, no failover)
tests/            pytest tests (unit + API, fault injection via the mock provider)
```

## License
MIT
