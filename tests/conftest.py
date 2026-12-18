import httpx
import pytest_asyncio

from app.config import Settings
from app.gateway import Gateway
from app.main import create_app

KEY = "tw_test"


def make_settings(**kw) -> Settings:
    base = dict(use_mock_provider=True, mock_latency_scale=0, redis_url="", qdrant_url="",
                embedding_provider="hash", router_model_path="", gateway_keys=f"{KEY}:test:1.0:1000",
                admin_key="admin", global_daily_budget_usd=5.0, langfuse_public_key="", langfuse_secret_key="",
                semantic_threshold=0.9, _env_file=None)
    base.update(kw)
    return Settings(**base)


@pytest_asyncio.fixture
async def client_factory():
    made = []

    async def make(**kw):
        s = make_settings(**kw)
        gw = Gateway(s)
        app = create_app(s, gw)
        ctx = app.router.lifespan_context(app)
        await ctx.__aenter__()
        c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t",
                              headers={"Authorization": f"Bearer {KEY}"})
        made.append((c, ctx))
        return c, gw

    yield make
    for c, ctx in made:
        await c.aclose()
        await ctx.__aexit__(None, None, None)


def chat(prompt, **kw):
    body = {"model": "auto", "temperature": 0, "messages": [{"role": "user", "content": prompt}]}
    body.update(kw)
    return body
