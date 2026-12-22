# Deploy (free tier)

Back to [README](../README.md). The live demo runs on Gemini; the benchmark runs on Groq (see [BENCHMARK.md](BENCHMARK.md)).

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
