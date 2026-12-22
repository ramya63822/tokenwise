# TokenWise

[![CI](https://github.com/ramya63822/tokenwise/actions/workflows/ci.yml/badge.svg)](https://github.com/ramya63822/tokenwise/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**An OpenAI-compatible LLM gateway that cuts cost with a semantic cache and cheap-vs-strong model routing, without serving wrong cached answers.**

Point any OpenAI SDK at TokenWise instead of the provider. It answers repeated and paraphrased questions from a two-layer cache, sends easy prompts to a small model and hard ones to a large one, retries broken JSON on the large model, fails over between providers, enforces budgets and traces every request.

> **Status:** Full replay benchmark (1,560 synthetic requests) in progress, results ~Dec 30.

## Architecture

![TokenWise architecture: client, cacheability check, exact and semantic cache, budget check, router, upstream pool with cascade and failover, cost accounting, observability](docs/architecture.png)

<details>
<summary>Text version</summary>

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

</details>

Every response carries `x-tokenwise-*` headers (`cache`, `route`, `cost-usd`, `saved-usd`, `latency-ms`, `similarity`) that explain the decision.

## Results so far

All measured, none estimated. The cost, quality and latency numbers will come from the full benchmark.

| What | Result |
|---|---|
| **Unit-swap guard** ("5 km in miles" must not get the answer to "5 miles in km") | wrong semantic hits on 96 held-out conversion prompts: **24 / 53 → 0 / 34** (real `gemini-embedding-2` embeddings, threshold 0.92) |
| **Similarity threshold sweep** on the synthetic workload (1,560 requests) | chose **0.92**: guard off 20 / 542 wrong hits, guard on **0 / 513** ([chart](bench/results/threshold_sweep.png)) |
| **Eval-gated CI** (offline, no API calls) | every PR must keep 0 wrong hits on held-out conversions and 0 / 127 hard negatives served, and paraphrase hit rate ≥ 60% (now 63.0%, 46 / 73). See [EVALS.md](EVALS.md) |
| **Tests** | 145 pytest tests: caching, guard, routing, cascade, failover, budgets, streaming |
| **Live failover** (Dec 20, 2026) | forced Gemini outage: a small request, a large request and a stream were all answered by Groq `gpt-oss-120b` (3 / 3 checks passed) |

![Semantic hit rate and wrong-answer rate at each similarity threshold, guard on and off](bench/results/threshold_sweep.png)

## Why it's hard (design decisions)

- **Semantic caches serve wrong answers.** "Capital of France" and "capital of Japan" embed almost identically; "5 km in miles" and "5 miles in km" score up to 0.97. Before serving a semantic hit, a guard checks that numbers, named entities and the conversion direction match on both sides. The threshold comes from a measured sweep, and "largest city" vs "capital" hard negatives are in the benchmark on purpose.
- **Outages are not savings.** If the large model is down and a smaller one answers, the gateway records no saving and doesn't cache that answer. Otherwise an outage would look like a cost win and its weaker answer would be served until the TTL ends.
- **Thinking tokens are billed.** Gemini's OpenAI-compatible API bills thinking tokens as output but reports them only in `total_tokens`. The gateway charges `total − prompt` as output, so reasoning models aren't undercounted.
- **A fair benchmark.** The all-large baseline answers the same prompts with the same `max_tokens` and temperature. Each of the 502 distinct prompts is measured once and weighted by how often it's asked, with 95% ranges that resample whole meaning-groups. Quality is graded only on checkable answers. The router's training prompts are kept separate from the benchmark, and failover is off during the benchmark so a throttled small model is never quietly answered by the large one. Mock-provider numbers are never reported.
- **Isolation and streaming.** Cache entries are scoped by tenant, model, system-prompt hash and response format. Streaming can still fail over because the gateway reads the first chunk before committing the response.

## Quickstart (mock provider, no API keys)

```bash
git clone https://github.com/ramya63822/tokenwise && cd tokenwise
pip install -r requirements-dev.txt
cp .env.example .env              # USE_MOCK_PROVIDER=true
uvicorn app.main:app --reload     # playground http://localhost:8000, API docs /docs
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="tw_dev_key")
r = client.chat.completions.create(model="auto", temperature=0,
                                   messages=[{"role": "user", "content": "What is the capital of Peru?"}])
print(r.choices[0].message.content)
```

`pytest -q` runs the tests and `python -m evals.run` the offline evals. To use real models: [docs/DEPLOY.md](docs/DEPLOY.md). To reproduce the benchmark: [docs/BENCHMARK.md](docs/BENCHMARK.md).

## Tech stack

Python 3.12 · FastAPI · httpx · Pydantic · Redis (Upstash) · Qdrant · NumPy · scikit-learn · OpenTelemetry + Langfuse · pytest · GitHub Actions · Docker · Render · Gemini and Groq (OpenAI-compatible APIs)

## Roadmap

- [x] Eval-gated CI: offline cache evals on every PR ([EVALS.md](EVALS.md))
- [ ] Full benchmark results: cost saved, quality parity and latency against an all-large baseline (~Dec 30)
- [ ] Router trained on oracle labels (150 separate prompts), with its accuracy added to the CI evals
- [ ] Live demo on Render's free tier

<details>
<summary>Project layout</summary>

```
app/
  main.py         FastAPI routes: /v1/chat/completions, /v1/models, /api/playground, /metrics, /health, /admin/cache/flush
  gateway.py      the pipeline (cache → budget → route → call → cascade → account → store); start reading here
  cache.py        exact + semantic cache, scope, entity/number guard, Qdrant & in-memory stores
  router.py       feature extraction, rules (cold start) and trained classifier
  providers.py    OpenAI-compatible upstreams, mock upstream, circuit breaker, failover pool
  guardrails.py   auth, rate limiting, budgets, PII detection, cacheability rules
  telemetry.py    OpenTelemetry → Langfuse, in-process metrics (JSON + Prometheus)
  embeddings.py   hash (offline) and OpenAI-compatible embedders
  static/         playground UI
bench/            workload builder, threshold sweep, replay, report, locustfile
evals/            offline evals run in CI (saved embeddings, no API calls)
scripts/          oracle labelling, router training, live checks on real models
docs/             architecture image, BENCHMARK.md, DEPLOY.md
tests/            pytest tests (unit + API, fault injection via the mock provider)
```

</details>

## License

[MIT](LICENSE)
