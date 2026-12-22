# CLAUDE.md: context for working on TokenWise

## What this is
TokenWise is my (Ramya Sree S. V., final-year B.Tech AI & DS, 2027 grad) portfolio project for AI Engineer / Forward Deployed Engineer roles. It is an OpenAI-compatible LLM gateway with:
- two-layer cache: exact (Redis) + semantic (Qdrant), scoped by tenant / model / system-prompt hash / response format, with TTL
- an entity/number consistency guard before serving a semantic hit ("capital of France" must not serve "capital of Japan")
- complexity router (11 prompt features → logistic regression, rules fallback) choosing small vs large model
- JSON cascade: small-model output that is empty / invalid JSON / missing schema keys is retried on the large model
- failover chain + per-upstream circuit breaker, streaming with failover before the first byte
- guardrails: per-key rate limits, per-tenant daily budgets, global wallet cap, PII → never cached, prompt-size limits
- OpenTelemetry tracing to Langfuse's OTLP endpoint, /metrics (JSON) and /metrics/prometheus
- playground UI at `/` (app/static/index.html)

Goal: a public live URL on free tiers + a benchmark with real numbers for my resume.

## Commands
```bash
pip install -r requirements-dev.txt
cp .env.example .env                 # USE_MOCK_PROVIDER=true = no API keys needed
uvicorn app.main:app --reload        # http://localhost:8000, /docs, /metrics, /health
pytest -q                            # must stay green (119+ tests)
python -m evals.run                  # offline cache evals, CI "evals" job; no API calls (EVALS.md)
python -m evals.build_data           # rebuild evals/data from bench/results/embeddings.jsonl (no calls)
python -m scripts.live_check         # real models; --break-gemini = forced failover to Groq
python -m bench.build_workload --n 1500
python -m bench.sweep_threshold      # offline threshold sweep, embeddings only
python -m scripts.label_with_oracle --prompts data/router_prompts.jsonl --gateway $URL --key $KEY
python -m scripts.review_labels       # show Ramya 20 random labels + judge agreement BEFORE training
python -m scripts.train_router --data data/router_oracle.csv
# replays: gateway started with TOKENWISE_PROFILE=bench (.env.bench on top of .env = Groq models, no failover;
# .env.bench values beat env vars, because VS Code's useEnvFile copies .env into the environment)
# bench\run_until_done.ps1 [-Mode gateway] = start that server + resume the replay every 30 min until done
python -m bench.replay --mode baseline --unique --url $URL --key $KEY
python -m bench.replay --mode gateway  --url $URL --key $KEY --admin-key $ADMIN
python -m bench.report
```

## Code map
- `app/gateway.py`: the pipeline (cache lookup → budget → route → upstream call → cascade → cost → async cache write → metrics/spans). Start reading here.
- `app/cache.py`: exact key, semantic scope, `consistent()` guard, Memory/Qdrant vector stores
- `app/router.py`: features, rule weights, trained-model loading
- `app/providers.py`: OpenAICompatUpstream, MockUpstream (fault injection: `fail_next`, `json_valid`), CircuitBreaker, UpstreamPool
- `app/guardrails.py`, `app/telemetry.py`, `app/embeddings.py`, `app/kv.py`, `app/config.py` (all settings via env vars)
- `bench/`: workload, sweep, replay, report, locustfile · `scripts/`: router data + training · `evals/`: offline evals + saved float16 embeddings · `tests/`

## Rules for you (Claude)
1. **Never invent or estimate benchmark numbers.** Numbers from `USE_MOCK_PROVIDER=true` runs are fake and must never go into the README Results table or my resume. Only numbers from `bench/report.py` on real models count, always stated with the dataset size.
2. `data/router_seed.csv` is template-generated; its ~100% accuracy is meaningless. Report router metrics only from oracle labels.
3. Keep `pytest -q` green. Add a test for every behaviour change; use the mock provider for fault injection. Keep `python -m evals.run` green too; if a cache change moves a result on purpose, update the floor in evals/run.py and EVALS.md in the same PR and say why.
4. Keep everything on free tiers: Render free web service (sleeps after 15 idle min, ephemeral disk, no free background workers), Upstash Redis, Qdrant Cloud free cluster (suspended after ~1 week unused), Langfuse Hobby (limited monthly units, so sample traces during load tests).
5. Never commit secrets. `.env` is gitignored; production secrets live in Render env vars.
6. Keep the API OpenAI-compatible: the `openai` Python SDK must work unchanged against `/v1`.
7. Explain what you changed and why in plain words; I need to be able to defend every design decision in interviews.
8. Before relying on a library API or a provider's free-tier limits, check the current docs, because they change.

## Status (update as we go)
- [x] Day 1–2: gateway, caches, guard, router, cascade, failover, guardrails, tracing, tests, bench harness, UI (built Dec 18 2026)
- [ ] Accounts + keys: Groq, Upstash Redis, Qdrant Cloud, Langfuse, embeddings provider
- [x] Local run against real models (Gemini small + large through the gateway; large free tier: 20 requests/day)
- [x] Two profiles: deployment = Gemini, benchmark = Groq gpt-oss-20b/120b (.env.bench)
- [ ] AFTER the gateway run: switch the demo fallback from gemini-3.8-flash back to gpt-oss-120b on Groq (render.yaml, .env, .env.example, test_profiles.py, README); until then the demo must not use the 100 Groq requests/day
- [x] Live checks with the Groq key: bench profile + forced Gemini → Groq failover (2026-12-20)
- [ ] Deploy to Render, keep-warm secret set, live URL in README
- [x] Threshold sweep with the real embedder → SEMANTIC_THRESHOLD=0.92 (see README)
- [x] 150 router prompts, separate from the benchmark (data/router_prompts.jsonl)
- [ ] Oracle labels → trained router committed (`/health` shows router_mode=trained)
- [ ] Baseline + gateway replay → README Results table
- [x] Offline eval suite in CI (evals job: held-out conversions, hard negatives, paraphrase floor)
- [ ] Router accuracy check in evals, after training on oracle labels
- [ ] Locust load test
- [ ] README polish: architecture diagram image, demo GIF, resume bullets
