"""Deployment vs benchmark profile: which models, keys and failover rules each one uses."""
import json
from pathlib import Path

import httpx
import pytest
import yaml

from app.config import Settings, get_settings
from app.providers import UpstreamPool, build_pool
from scripts.live_check import break_gemini, run
from tests.conftest import chat, make_settings
from tests.test_upstream_params import fake_upstream

ROOT = Path(__file__).resolve().parent.parent
GROQ, GEMINI = "https://api.groq.com/openai/v1", "https://generativelanguage.googleapis.com/v1beta/openai"


@pytest.fixture
def profile_dir(tmp_path, monkeypatch):
    """A working directory with a filled-in .env and the example bench profile."""
    get_settings.cache_clear()
    (tmp_path / ".env").write_text(
        f"SMALL_API_KEY=gemini-key\nLARGE_API_KEY=gemini-key\nGROQ_API_KEY=groq-key\nFALLBACK_MODEL=x\n"
        f"FALLBACK_BASE_URL={GROQ}\nEMBEDDING_PROVIDER=openai\nEMBEDDING_API_KEY=gemini-key\nEMBEDDING_BASE_URL={GEMINI}\n",
        encoding="utf-8")
    (tmp_path / ".env.bench").write_text((ROOT / ".env.bench.example").read_text(encoding="utf-8"), encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("TOKENWISE_PROFILE", raising=False)
    yield tmp_path
    get_settings.cache_clear()


def test_bench_profile_overrides_models_but_keeps_the_rest(profile_dir, monkeypatch):
    default = get_settings()
    assert default.small_model.startswith("gemini") and default.small_api_key == "gemini-key"
    assert default.fallback_api_key == "groq-key" and default.failover_enabled

    get_settings.cache_clear()
    monkeypatch.setenv("TOKENWISE_PROFILE", "bench")
    s = get_settings()
    assert (s.small_model, s.large_model, s.fallback_model) == ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "")
    assert s.small_api_key == s.large_api_key == "groq-key" and s.embedding_api_key == "gemini-key"
    assert s.small_extra_body == s.large_extra_body and s.small_extra_body["reasoning_effort"] == "low"
    assert s.tokenwise_profile == "bench" and not s.failover_enabled and s.cache_ttl_s > 14 * 86400
    assert set(build_pool(s).upstreams) == {"small", "large"}


def test_profile_beats_env_vars_copied_from_dotenv(profile_dir, monkeypatch):
    """VS Code's python.terminal.useEnvFile puts every .env line into the environment."""
    for k, v in {"SMALL_MODEL": "gemini-3.5-flash-lite", "LARGE_MODEL": "gemini-3.6-flash", "FALLBACK_MODEL": "gemini-3.8-flash",
                 "FAILOVER_ENABLED": "true", "LARGE_EXTRA_BODY": "{}", "TOKENWISE_PROFILE": "bench"}.items():
        monkeypatch.setenv(k, v)
    s = get_settings()
    assert (s.small_model, s.large_model, s.fallback_model) == ("openai/gpt-oss-20b", "openai/gpt-oss-120b", "")
    assert not s.failover_enabled and s.large_extra_body["reasoning_effort"] == "low"
    assert s.small_api_key == "groq-key" and set(build_pool(s).upstreams) == {"small", "large"}


def test_missing_profile_file_is_an_error(profile_dir, monkeypatch):
    monkeypatch.setenv("TOKENWISE_PROFILE", "bench")
    (profile_dir / ".env.bench").unlink()
    with pytest.raises(RuntimeError, match="does not exist"):
        get_settings()


def test_gemini_key_is_never_used_for_groq():
    s = make_settings(groq_api_key="groq-key", small_base_url=GROQ, small_api_key="gemini-key",
                      large_base_url=GEMINI, large_api_key="gemini-key")
    assert (s.small_api_key, s.large_api_key) == ("groq-key", "gemini-key")


def test_render_yaml_does_not_use_groq_during_the_benchmark(monkeypatch):
    """TEMPORARY, see render.yaml. After the gateway run: back to gpt-oss-120b on Groq."""
    env = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))["services"][0]["envVars"]
    for e in env:
        monkeypatch.setenv(e["key"], e.get("value") or {"FALLBACK_API_KEY": "gemini-key"}.get(e["key"], ""))
    s = Settings(_env_file=None)
    assert (s.small_model, s.large_model) == ("gemini-3.5-flash-lite", "gemini-3.6-flash")
    assert s.large_extra_body == {"reasoning_effort": "low"}
    assert (s.fallback_model, s.fallback_base_url, s.fallback_api_key) == ("gemini-3.8-flash", GEMINI, "gemini-key")
    assert (s.fallback_price_in, s.fallback_price_out) == (0.75, 3.75) and s.fallback_timeout_s == 20 and s.failover_enabled
    assert "groq" not in json.dumps(env).lower()


@pytest.mark.asyncio
async def test_failover_off_keeps_the_large_model_out_of_the_cache(client_factory):
    """Throttled small model: with failover the large one answers and is cached for later paraphrases."""
    c, gw = await client_factory(failover_enabled=False)
    small, large = gw.pool.upstreams["small"], gw.pool.upstreams["large"]
    small.fail_next, small.fail_status = 1, 429
    body = chat("What is the capital of Peru?")
    assert (await c.post("/v1/chat/completions", json=body)).status_code == 502 and large.calls == 0
    await gw.drain()
    tw = (await c.post("/v1/chat/completions", json=body)).json()["tokenwise"]
    assert (tw["cache"], tw["served_by"]) == ("miss", "small")

    small.json_valid = False  # the cascade is routing, not failover: it must still work
    tw = (await c.post("/v1/chat/completions", json=chat("as json", model="small", response_format={"type": "json_object"}))
          ).json()["tokenwise"]
    assert tw["escalated"] and tw["served_by"] == "large"


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 403, 404])
async def test_revoked_key_or_retired_model_fails_over(client_factory, status):
    c, gw = await client_factory()
    gw.pool = UpstreamPool({"small": fake_upstream("small", [], status=status), "large": fake_upstream("large", [], status=status),
                            "fallback": fake_upstream("fallback", [])})
    tw = (await c.post("/v1/chat/completions", json=chat("hi", model="small"))).json()["tokenwise"]
    assert tw["served_by"] == "fallback" and tw["failovers"] == 2


@pytest.mark.asyncio
async def test_live_check_gemini_outage_reaches_groq(monkeypatch, capsys):
    """The forced-failover check itself, with a stand-in for Groq."""
    s = make_settings(use_mock_provider=False, small_base_url=GEMINI, large_base_url=GEMINI, groq_api_key="groq-key",
                      fallback_model="openai/gpt-oss-120b", fallback_base_url=GROQ, embedding_provider="openai",
                      embedding_base_url=GEMINI, embedding_dim=8)
    assert break_gemini(s) == ["small", "large", "embedding"]
    seen = []

    def groq(request):
        if request.url.host != "api.groq.com":
            raise httpx.ConnectError("refused")
        seen.append(request.headers["authorization"])
        body = json.loads(request.content)
        assert body["model"] == "openai/gpt-oss-120b"
        usage = {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}
        text = "Nairobi. Answer: 128"
        if body["stream"]:
            chunk = {"model": body["model"], "choices": [{"index": 0, "delta": {"content": text}}], "usage": usage}
            return httpx.Response(200, text=f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n")
        return httpx.Response(200, json={"model": body["model"], "usage": usage, "choices": [
            {"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})

    real = httpx.AsyncClient

    def client(*a, **kw):
        if not isinstance(kw.get("transport"), httpx.ASGITransport):
            kw["transport"] = httpx.MockTransport(groq)
        return real(*a, **kw)
    monkeypatch.setattr(httpx, "AsyncClient", client)
    assert await run(s, broken=True) == 0, capsys.readouterr().out
    assert seen == ["Bearer groq-key"] * 3
