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

The long version of each, with the options I weighed and the evidence, is under [Design decisions](#design-decisions).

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

---

# For engineers

## How a request flows

```mermaid
flowchart TD
    A["Client: POST /v1/chat/completions<br/>model = auto / tokenwise-small / tokenwise-large"] --> B["Auth, per-key rate limit,<br/>prompt-size and max_tokens limits"]
    B --> C{"Cacheable?<br/>temperature ≤ 0.3, no tools,<br/>no PII, text only"}
    C -- no --> G
    C -- yes --> D{"L1 exact cache (Redis)<br/>sha256 of normalised request + tenant"}
    D -- hit --> R["Response, cost $0"]
    D -- miss --> E["Embed prompt, L2 semantic cache (Qdrant)<br/>top 3 in scope: tenant, model,<br/>system-prompt hash, response format, TTL"]
    E --> F{"similarity ≥ 0.92<br/>and guard passes?<br/>numbers, entities, conversion direction"}
    F -- yes --> R
    F -- no --> G["Budget check<br/>per tenant + global wallet cap"]
    G --> H["Router: 11 prompt features → p(large)"]
    H --> I["Upstream pool with circuit breakers<br/>small → large → fallback"]
    I --> J{"Small model output empty, invalid JSON<br/>or missing schema keys?"}
    J -- yes --> K["Cascade: retry once on large"]
    J -- no --> L
    K --> L["Cost accounting<br/>downgraded by an outage = no saving"]
    L --> M["Async cache write<br/>not if downgraded or not cacheable"]
    M --> N["Response + x-tokenwise-* headers,<br/>metrics, OpenTelemetry span"]
```

<details>
<summary>The same, step by step</summary>

1. **Auth and limits** (`app/guardrails.py`). The API key maps to a tenant, a daily budget and a requests-per-minute limit. Oversized prompts are rejected and `max_tokens` is clamped.
2. **Cacheable?** Only low-temperature, text-only requests without tools or PII (emails, phone, card, Aadhaar and PAN numbers, API keys). Anything else skips both caches, so a PII prompt is never stored.
3. **L1 exact cache** (`app/cache.py`). The key is a sha256 of the normalised request and the tenant. A hit costs $0 (the lookup took 0.4 ms in the example below).
4. **L2 semantic cache.** Single-turn prompts only, because in a conversation the same last question can mean different things. The prompt is embedded and the three nearest stored prompts in the same scope are checked in order of similarity. The first one that is at or above the threshold and passes the guard is served. If the embedder or vector DB is down, the lookup counts as a miss instead of failing the request.
5. **Budget check.** Per tenant and a global wallet cap, so a public demo can't run up a bill.
6. **Router** (`app/router.py`). 11 features (length, code, reasoning words, constraints, math density…) go into a logistic model. Until it is trained on oracle labels, hand-set rule weights are used, and `/health` shows `router_mode`.
7. **Upstream pool** (`app/providers.py`). Each tier has a failover chain: small → large → fallback, and large → fallback → small. Each upstream has its own circuit breaker. 401, 403, 404, 408, 409, 425, 429, 5xx and timeouts fail over. For streams, the gateway reads the first chunk before it sends the HTTP response, so it can still fail over.
8. **Cascade.** If the small model's answer is empty, or `response_format` asked for JSON and the answer isn't valid JSON or lacks required schema keys, the request is retried once on the large model. Both calls are charged.
9. **Cost accounting.** Cost uses the configured per-token prices, with thinking tokens counted. The saving is compared with the same tokens on the large model, and it is zero when an outage forced a weaker model.
10. **Cache write** in the background, then metrics (`/metrics`, `/metrics/prometheus`) and an OpenTelemetry span (exported to Langfuse).

</details>

## Example

Real requests, captured on Dec 22, 2026 from a local gateway with the deployment config (Gemini models, `gemini-embedding-2`, in-memory cache). Costs come from the configured per-token prices.

```bash
curl -s -D - http://localhost:8000/v1/chat/completions \
  -H "Authorization: Bearer tw_dev_key" -H "Content-Type: application/json" \
  -d '{"model": "auto", "temperature": 0,
       "messages": [{"role": "user", "content": "What is the capital of Peru?"}]}'
```

The first request misses both caches. The router sends it to the small model (p(large) = 0.027):

```http
HTTP/1.1 200 OK
x-tokenwise-cache: miss
x-tokenwise-route: small
x-tokenwise-cost-usd: 0.00002240
x-tokenwise-saved-usd: 0.00001360
x-tokenwise-latency-ms: 1971.4
```

```json
{"choices": [{"finish_reason": "stop", "index": 0,
   "message": {"role": "assistant", "content": "The capital of Peru is **Lima**."}}],
 "model": "gemini-3.5-flash-lite",
 "usage": {"prompt_tokens": 8, "completion_tokens": 8, "total_tokens": 16},
 "tokenwise": {"cache": "miss", "route": "small", "route_mode": "rules", "route_p_large": 0.0266,
   "route_reason": "log_chars=3.37, n_messages=1.00, n_questions=1.00",
   "served_by": "small", "served_model": "gemini-3.5-flash-lite", "escalated": false, "failovers": 0,
   "cost_usd": 2.24e-05, "baseline_cost_usd": 3.6e-05, "saved_usd": 1.36e-05,
   "timings_ms": {"exact_lookup": 0.4, "semantic_lookup": 878.58}}}
```

A paraphrase, `"Which city is the capital of Peru?"`, is then served from the semantic cache, with no model call:

```http
x-tokenwise-cache: semantic
x-tokenwise-similarity: 0.9816
x-tokenwise-cost-usd: 0.00000000
x-tokenwise-saved-usd: 0.00003600
x-tokenwise-latency-ms: 515.1
```

```json
"tokenwise": {"cache": "semantic", "similarity": 0.9816, "matched_prompt": "What is the capital of Peru?",
  "cost_usd": 0.0, "baseline_cost_usd": 3.6e-05, "saved_usd": 3.6e-05}
```

Then `"How many miles is 5 km?"` (miss, answered "about 3.1 miles") and `"How many km is 5 miles?"`. The second is close enough in embedding space to be a candidate, but the guard rejects it because the conversion goes the other way. It is a miss and the model answers "about 8.05 kilometers"; `/metrics` shows `"semantic_guard_rejections": 1`. Gemini's `thought_signature` field is cut from the bodies above, and the request ids are omitted.

## Design decisions

Each one: the problem, the options, what I chose, and the evidence.

<details>
<summary><b>1. Semantic cache guard and unit swaps</b>: close embeddings are not the same question</summary>

- **Problem.** "Capital of France" and "capital of Japan" embed almost identically. "5 km in miles" and "5 miles in km" contain the same words and number, and score up to 0.97, so no useful threshold separates them. A false hit is worse than a miss: the user gets a confident wrong answer.
- **Options.** (a) Raise the threshold: it loses paraphrase hits and still lets unit swaps through. (b) Verify every hit with a cross-encoder or an LLM: it adds cost and latency to exactly the requests that were supposed to be free. (c) A cheap deterministic check of what must match, applied after the threshold.
- **Choice.** (c). Every number and capitalised word (a likely entity) on either side must appear in the other prompt, and a unit conversion must go in the same direction (km/miles, kg/pounds, °C/°F, inches/cm). The threshold, 0.92, comes from an offline sweep.
- **Evidence** (real `gemini-embedding-2` embeddings, threshold 0.92):

  | Set | Guard off | Guard on |
  |---|---|---|
  | Synthetic workload, 1,560 requests: wrong / semantic hits | 20 / 542 | **0 / 513** |
  | 96 held-out conversion prompts: wrong / semantic hits | 24 / 53 | **0 / 34** |
  | Hard negatives (56) against their counterparts (71), both directions: served | 26 / 127 | **0 / 127** |
  | 73 paraphrase pairs: hits | 46 / 73 | 46 / 73 |

  The guard costs little. On the workload, semantic hits drop from 542 to 513: the 20 wrong ones and 9 others. It blocks none of the 73 paraphrase pairs. The first version of the guard, without the direction check, still let all 20 wrong workload hits through (20 / 518). The direction check removed all of them.
</details>

<details>
<summary><b>2. Outages are not savings</b>: a weaker model answering is not a cost win</summary>

- **Problem.** Saving = (same tokens on the large model) − (actual cost). If the large model is down and the small model or the fallback answers, that difference looks like a saving, and the weaker answer would be cached and served until the TTL ends.
- **Options.** Count it as a saving; fail the request; or answer but account for it honestly.
- **Choice.** Answer, but mark the response `downgraded`. Its baseline is what it actually cost (saving 0), it is not cached, and the benchmark client retries downgraded answers in gateway runs.
- **Evidence.** `test_outage_downgrade_is_not_a_saving_and_not_cached` (streaming and non-streaming), `test_escalation_served_by_small_is_a_downgrade`, `test_gateway_run_retries_downgraded_answers`.
</details>

<details>
<summary><b>3. Thinking tokens are billed</b>: reasoning models report usage differently</summary>

- **Problem.** Gemini's OpenAI-compatible endpoint charges thinking tokens as output but leaves them out of `completion_tokens`. They show up only in `total_tokens`. Trusting `completion_tokens` undercounts the cost of reasoning models, which flatters the gateway.
- **Options.** Trust `completion_tokens`; estimate thinking from latency or length; derive output as `total_tokens − prompt_tokens`.
- **Choice.** Output tokens = max(`completion_tokens`, `total_tokens − prompt_tokens`). For OpenAI-style usage, where total = prompt + completion, nothing changes. `max_tokens` includes thinking tokens and is the same (2,048) in both benchmark runs.
- **Evidence.** `test_thinking_tokens_are_charged`, `test_billed_usage_leaves_openai_style_usage_alone`. So far, none of the 240 baseline answers measured (of 502; Dec 22) was cut off at 2,048 tokens.
</details>

<details>
<summary><b>4. A fair benchmark</b>: compare against all-large, on the same prompts and limits</summary>

- **Problem.** "Saved X%" means nothing without a fair baseline: same prompts, same limits, quality checked, and no free-tier shortcuts mixed in. And the free tier allows 100 large-model requests a day.
- **Options.** (a) Replay all 1,560 requests on the large model: 16 days of quota, mostly repeats. (b) Send each of the 502 distinct prompts once and weight each answer by how often the workload asks it. (c) Sample.
- **Choice.** (b) for the baseline, while the gateway gets all 1,560 requests in order, because its cache hits depend on the repeats. Both runs use temperature 0 and `max_tokens` 2,048. Quality is graded only on answers that can be checked (expected answers; hard prompts on the final number), as parity = gateway accuracy / baseline accuracy. Weighting repeats a measurement but adds no evidence, so the report also shows how many answers were really measured. Its 95% ranges resample whole meaning-groups, and latency is shown both weighted and unweighted. The router's training prompts (150) are written separately from the workload; the nearest workload prompt has similarity 0.769.
- **Evidence.** A run fingerprint (models, temperature, `max_tokens`, mock or real) is stored with every result, and a resumed run refuses to mix fingerprints. It caught a real configuration bug (below). Mock-provider runs are labelled fake by the report and never reported.
</details>

<details>
<summary><b>5. No failover during the benchmark</b>: one model per tier, or the numbers lie</summary>

- **Problem.** With 100 requests a day, the small model gets rate-limited. Normal failover would then answer with the large model, and that answer would be cached, counted as a "small" route and graded as small-model quality. With the deployment fallback, Gemini answers would also mix into a Groq benchmark.
- **Options.** Keep failover and filter afterwards; or turn it off for the benchmark.
- **Choice.** A separate profile, `TOKENWISE_PROFILE=bench` (`.env.bench`): Groq `gpt-oss-20b` and `gpt-oss-120b`, `FAILOVER_ENABLED=false`, no fallback. The gateway replay refuses to start if `/health` shows failover on. A used-up daily quota stops the run, and it resumes later without repeating requests.
- **Evidence.** `test_failover_off_keeps_the_large_model_out_of_the_cache`, `test_gateway_replay_refuses_failover_on_real_models`. In practice: VS Code had copied `.env` into the terminal's environment, so the server came up with Gemini models under the bench profile. The run fingerprint check refused to resume, and no Gemini answer reached the results. Profile values now win over environment variables (`test_profile_beats_env_vars_copied_from_dotenv`).
</details>

## Evaluation methodology

<details>
<summary>Workload, hard negatives, held-out prompts, router labels and CI evals</summary>

**Workload** (`bench/build_workload.py`, synthetic): 1,560 requests, 502 distinct prompts.
- 1,500 requests from Zipf-popular meaning-groups, each asked in several wordings, plus a long tail of one-off prompts.
- 60 hard multi-step prompts with answers computed in code (`bench/hard_prompts.py`).

| Kind | Requests |
|---|---|
| Long tail (asked once) | 461 |
| Facts | 395 |
| Explanations | 322 |
| Hard negatives | 186 |
| Code | 96 |
| Hard multi-step | 60 |
| Unit conversions | 40 |

**Hard negatives.** These are prompts built to look like another group but need a different answer: "largest city in Australia" vs "capital of Australia", reversed conversions, other numbers. There are 186 requests, 56 distinct prompts in 18 groups. Any semantic hit across the two groups counts as a false hit.

**Held-out prompts.** 96 unit-conversion prompts (`bench/conversion_holdout.jsonl`) in 24 meanings, none of which are in the workload. They were not used to choose the threshold. They were written by the same author as the guard, so they are held out, not independent.

**Router labels** (after the baseline; not measured yet). There are 150 prompts (`data/router_prompts.jsonl`), separate from the workload. For each one, the label says whether the small model's answer is good enough.
- 44 have a known answer and are labelled by checking the small model's final answer, with no judge.
- The other 106 go to a judge (the large model). It sees both answers in random A/B order and isn't told which model wrote which.
- The judge also grades the 44 known-answer prompts, to measure its agreement with the checked labels (`scripts/review_labels.py`).
- Router accuracy will be reported only from these labels. `data/router_seed.csv` is template-generated, and its ~100% accuracy means nothing.

**Evals in CI** ([EVALS.md](EVALS.md)). On every PR, `python -m evals.run` replays 303 saved real embeddings (float16, 1.7 MB) through the gateway's cache code, with no API calls. It fails the PR if any held-out conversion or hard negative gets a wrong hit, or if paraphrase hits drop below 60% (now 63.0%). Tests show that it fails with the guard off.

</details>

## Limitations

<details>
<summary>What these results do and don't show</summary>

- **Synthetic workload.** The savings will depend mostly on how often prompts repeat, and that repeat rate is an assumption of the generator, not measured traffic. The report therefore also shows the saving on cache misses alone, which is what routing contributes.
- **One author.** The workload templates, hard negatives, held-out prompts and router prompts were all written by me with Claude. "Held out" means not used for tuning, not independent.
- **The judge may favour its own answers.** It is the same model as the large tier. Blinding, random order and checked labels where possible reduce this but don't remove it, and its agreement isn't measured yet.
- **Small samples.** 0 wrong hits out of 34 held-out hits, and 0 served out of 127 hard-negative lookups, are consistent with a real error rate of a few percent.
- **The guard is lexical and English-centric.** It relies on digits and capitalised words, and knows four unit pairs. A lowercase entity ("capital of france" vs "capital of japan") or a litres/gallons conversion falls back to the threshold alone.
- **The benchmark models are not the demo models.** The benchmark runs on Groq `gpt-oss-20b`/`120b` and the demo on Gemini, because of free-tier quotas. The code is the same; the numbers don't transfer.
- **The router isn't trained yet.** It runs on hand-set rule weights, and on the 60 hard prompts it sends only 16 to the large model.
- **Costs come from configured prices** read from provider docs, not invoices. The free tiers cost nothing.
- **Not production-proven.** There is no load test yet. Free-tier Render sleeps, and without Redis/Qdrant the cache lives in memory and is lost on restart. Multi-turn requests use only the exact cache.

</details>

## Why not LiteLLM or Portkey?

For production, use one of them. [LiteLLM](https://docs.litellm.ai/docs/proxy/caching) (MIT) and the open-source [Portkey gateway](https://github.com/portkey-ai/gateway) already do the plumbing for 100+ providers: fallbacks, retries, routing, budgets, guardrails, logging, exact and semantic caching (semantic caching is on Portkey's paid plans). TokenWise is smaller and has fewer integrations.

It exists to work through and measure the parts that decide whether a cost-saving gateway is safe:
- whether a semantic hit is really the same question (the guard)
- whether cheap routing keeps quality (oracle labels, parity against an all-large baseline)
- whether reported savings are real (downgrades, thinking tokens)

Their docs, as far as I read them, describe semantic caching as a similarity threshold. A check like this guard could be added in front of either one.

---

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
