# Prompts for finishing TokenWise with Claude in VS Code

Open the `tokenwise` folder in VS Code, start Claude, and paste these one at a time. Wait for each step to finish and check it before moving on. `CLAUDE.md` gives Claude the project context automatically.

---

## 0. Orientation (first session)
```
Read CLAUDE.md, then skim app/gateway.py, app/cache.py and app/router.py.
Set up a virtual environment, install requirements-dev.txt, copy .env.example to .env and run pytest.
Then start the server with the mock provider and show me it works with a curl to /v1/chat/completions
and /health. Finally, explain the request pipeline to me in 10 bullet points, the way I should explain
it in an interview.
```

## 1. Switch to real models (local)
```
I've created a Groq API key. Help me switch .env from the mock provider to real models:
small = llama-3.1-8b-instant, large = llama-3.3-70b-versatile (check Groq's current model list and
per-token prices and update SMALL_/LARGE_PRICE_* to match; tell me the source). Keep the in-memory
caches for now. Run 5 test requests (easy, hard, a repeat, a JSON-mode request, a streaming one) and
show me the x-tokenwise-* headers for each.
```

## 2. Real embeddings + threshold sweep
```
Set up a real embedding model for the semantic cache using an OpenAI-compatible /embeddings endpoint
with a free tier (check current options and limits, recommend one, and tell me which env vars to set,
including EMBEDDING_DIM). Then run `python -m bench.build_workload --n 1500` and
`python -m bench.sweep_threshold`. Show me the table, plot hit rate vs false-hit rate (guard on vs off)
to bench/results/threshold_sweep.png, and recommend a SEMANTIC_THRESHOLD with a false-hit rate under 1%.
List the false hits that remain at that threshold so I can understand them.
```

## 3. Hosted Redis + Qdrant + Langfuse
```
I've created Upstash Redis, a Qdrant Cloud free cluster and a Langfuse project. Help me set
REDIS_URL, QDRANT_URL, QDRANT_API_KEY and the LANGFUSE_* vars in .env. Start the server, send a few
requests, and confirm: /health shows kv_backend=redis and vector_backend=qdrant, a repeated prompt is an
exact hit, and traces appear in Langfuse with cache/route/cost attributes. If the spans don't show up
as generations in Langfuse, check Langfuse's current OpenTelemetry docs and fix the attribute names.
```

## 4. Deploy to Render
```
Walk me through deploying with render.yaml as a Render Blueprint, step by step. Before that, review the
Dockerfile for the free instance's memory limit and fix anything risky. After deploy: set the
TOKENWISE_URL GitHub secret for the keep-warm workflow, run the CI workflow, and update the README live
demo link and the GitHub link in app/static/index.html to my real URLs (github.com/ramya63822/tokenwise).
Set GLOBAL_DAILY_BUDGET_USD and the playground budget low so the public demo can't burn money.
```

## 5. Train the router on oracle labels
```
Build oracle labels for the router: create data/prompts.txt with ~300 distinct prompts (mix the
workload prompts with realistic harder ones: coding, debugging, system design, multi-step reasoning;
write those yourself, varied, not templated). Run scripts/label_with_oracle.py against my deployed
gateway, then scripts/train_router.py. Show me router_metrics.json, explain the underrouted_rate
(quality risk) vs share_routed_small (savings) trade-off, and try 2–3 ROUTER_THRESHOLD values to pick one.
Commit models/router.joblib and confirm /health shows router_mode=trained after redeploy.
```

## 6. Run the benchmark
```
Run the full benchmark against the deployed gateway: baseline replay, then gateway replay (flush the
cache first with the admin key), then bench/report.py. Put the report table into the README Results
section exactly as measured. Point out anything suspicious (errors, low quality parity, false hits)
and investigate before we accept the numbers. Don't round in our favour.
```

## 7. Load test
```
Run a Locust load test (headless, 20 users, 2 minutes) against the deployed URL with a temporary
high-budget key. Report requests/sec, failure rate and p50/p95 per path, add them to the README,
then remove the temporary key.
```

## 8. Polish + resume
```
Polish the README for recruiters: architecture diagram as an image (Mermaid or SVG), a 60–90 second
demo GIF script I can record, and a "Design decisions" section I can defend in interviews. Then write
3 resume bullets for TokenWise using ONLY the numbers in bench/results/report.json and router_metrics.json,
each with the dataset size. Keep the wording honest: don't imply production traffic or users.
```

---

### Handy one-liners
- "Run pytest and fix any failures without changing what the tests check."
- "Explain this function to me like an interviewer will ask about it: <name>."
- "Add a test that proves <behaviour>, using the mock provider's fault injection."
- "Review the last commit for bugs, security issues and free-tier risks."
- "Update the Status checklist in CLAUDE.md."
