"""Central configuration, loaded from environment variables (or a .env file)."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import urlparse

from dotenv import dotenv_values
from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# A JSON object in an env var. NoDecode: we parse it ourselves so that an empty value means {}.
JsonObject = Annotated[dict[str, Any], NoDecode]


@dataclass(frozen=True)
class GatewayKey:
    key: str
    tenant: str
    daily_budget_usd: float
    rpm: int


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    app_env: str = "dev"
    tokenwise_profile: str = ""  # "bench" -> .env.bench is read on top of .env (see get_settings)
    log_level: str = "INFO"

    # ---- Upstream models (any OpenAI-compatible endpoint: Groq, Gemini, OpenRouter, OpenAI...) ----
    use_mock_provider: bool = False
    mock_latency_scale: float = 1.0  # 0 in tests

    groq_api_key: str = ""  # used for every upstream whose base URL is Groq

    small_model: str = "gemini-3.5-flash-lite"
    small_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    small_api_key: str = ""
    small_price_in: float = 0.30  # USD per 1M input tokens
    small_price_out: float = 2.50  # USD per 1M output tokens
    small_extra_body: JsonObject = {}  # default request params, e.g. {"reasoning_effort": "minimal"}
    small_stream_usage: bool = True  # send stream_options.include_usage; false -> estimate tokens

    large_model: str = "gemini-3.6-flash"
    large_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai"
    large_api_key: str = ""
    large_price_in: float = 0.75
    large_price_out: float = 3.75
    large_extra_body: JsonObject = {}
    large_stream_usage: bool = True

    # Optional backup provider used when the primary for a tier fails (failover)
    fallback_model: str = ""
    fallback_base_url: str = ""
    fallback_api_key: str = ""
    fallback_price_in: float = 0.0
    fallback_price_out: float = 0.0
    fallback_extra_body: JsonObject = {}
    fallback_stream_usage: bool = True

    # How long to wait on an upstream before failing over. Without streaming this is the wait for the
    # whole answer; with streaming, for the first chunk and between chunks.
    failover_enabled: bool = True  # false for benchmarks: see .env.bench.example
    request_timeout_s: float = 60.0
    small_timeout_s: float | None = None  # per-tier override; empty -> request_timeout_s
    large_timeout_s: float | None = None
    fallback_timeout_s: float | None = None
    breaker_failure_threshold: int = 3
    breaker_cooldown_s: float = 30.0

    # ---- Caching ----
    redis_url: str = ""  # empty -> in-memory
    qdrant_url: str = ""  # empty -> in-memory vector store
    qdrant_api_key: str = ""
    qdrant_collection: str = "tokenwise_semantic_cache"

    embedding_provider: str = "hash"  # "hash" (lexical, offline) | "openai" (any OpenAI-compatible /embeddings)
    embedding_base_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 384

    semantic_threshold: float = 0.92
    cache_ttl_s: int = 86_400
    cache_max_temperature: float = 0.3
    semantic_cache_enabled: bool = True
    exact_cache_enabled: bool = True
    semantic_guard_enabled: bool = True  # entity/number consistency check before serving a semantic hit

    # ---- Router ----
    router_model_path: str = "models/router.joblib"
    router_threshold: float = 0.5
    cascade_enabled: bool = True

    # ---- Guardrails ----
    # Format: key:tenant:daily_budget_usd:rpm, comma separated
    gateway_keys: str = "tw_dev_key:dev:1.0:60"
    admin_key: str = ""
    global_daily_budget_usd: float = 2.0
    max_output_tokens: int = 1024
    max_prompt_chars: int = 24_000
    playground_enabled: bool = True
    playground_rpm_per_ip: int = 10
    playground_daily_budget_usd: float = 0.25

    # ---- Observability (OpenTelemetry -> Langfuse OTLP endpoint) ----
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "https://cloud.langfuse.com"
    otel_service_name: str = "tokenwise"

    cors_origins: str = "*"

    @field_validator("small_extra_body", "large_extra_body", "fallback_extra_body", mode="before")
    @classmethod
    def _parse_json_object(cls, v: Any) -> Any:
        if not isinstance(v, str):
            return v
        try:
            obj = json.loads(v) if v.strip() else {}
        except json.JSONDecodeError as e:
            raise ValueError(f"must be a JSON object: {e}") from e
        if not isinstance(obj, dict):
            raise ValueError("must be a JSON object")
        return obj

    @field_validator("small_timeout_s", "large_timeout_s", "fallback_timeout_s", mode="before")
    @classmethod
    def _blank_timeout(cls, v: Any) -> Any:
        return None if isinstance(v, str) and not v.strip() else v

    @model_validator(mode="after")
    def _use_groq_key(self) -> "Settings":
        """One GROQ_API_KEY for all Groq upstreams. It also wins over a tier's own key, so a Gemini key
        left over in .env is never sent to Groq when a profile only changes the URL."""
        for tier in ("small", "large", "fallback"):
            if self.groq_api_key and urlparse(getattr(self, f"{tier}_base_url")).hostname == "api.groq.com":
                setattr(self, f"{tier}_api_key", self.groq_api_key)
        return self

    def parsed_keys(self) -> dict[str, GatewayKey]:
        keys: dict[str, GatewayKey] = {}
        for raw in filter(None, (p.strip() for p in self.gateway_keys.split(","))):
            parts = raw.split(":")
            if len(parts) != 4:
                raise ValueError(f"GATEWAY_KEYS entry must be key:tenant:budget:rpm, got {raw!r}")
            k, tenant, budget, rpm = parts
            keys[k] = GatewayKey(k, tenant, float(budget), int(rpm))
        return keys


@lru_cache
def get_settings() -> Settings:
    """TOKENWISE_PROFILE=bench reads .env.bench on top of .env. A missing profile file is an error:
    silently running the deployment models would produce a benchmark of the wrong thing.

    Every value in the profile file also beats environment variables. Normally an environment variable wins
    over a file, but some tools copy .env into the environment (VS Code's "python.terminal.useEnvFile"), and
    then .env's SMALL_MODEL=gemini... would quietly replace the profile's models."""
    profile = os.environ.get("TOKENWISE_PROFILE", "").strip()
    if not profile:
        return Settings()
    path = Path(f".env.{profile}")
    if not path.exists():
        raise RuntimeError(f"TOKENWISE_PROFILE={profile} but {path} does not exist (copy {path}.example)")
    pinned = {k.lower(): v for k, v in dotenv_values(path).items() if v is not None}
    return Settings(_env_file=(".env", path), **pinned)
