"""Embedding providers for the semantic cache."""
from __future__ import annotations

import hashlib
import re

import httpx
import numpy as np


class Embedder:
    dim: int
    name: str

    async def embed(self, text: str) -> list[float]: ...
    async def aclose(self) -> None: return None


class HashEmbedder(Embedder):
    """Offline lexical embedder: hashed word unigrams/bigrams + character trigrams, L2-normalised.

    It catches rewordings that share vocabulary but is NOT truly semantic. Use it for tests
    and local dev; use a real embedding model ("openai" provider) for benchmark numbers."""

    name = "hash-lexical"
    _tok = re.compile(r"[a-z0-9]+")

    def __init__(self, dim: int = 384):
        self.dim = dim

    def _idx(self, feat: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feat.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed_sync(self, text: str) -> list[float]:
        v = np.zeros(self.dim, dtype=np.float32)
        words = self._tok.findall(text.lower())
        feats: list[tuple[str, float]] = [(f"w:{w}", 1.0) for w in words]
        feats += [(f"b:{a}_{b}", 0.7) for a, b in zip(words, words[1:])]
        joined = " ".join(words)
        feats += [(f"c:{joined[i:i + 3]}", 0.3) for i in range(max(0, len(joined) - 2))]
        for f, w in feats:
            i, sign = self._idx(f)
            v[i] += sign * w
        n = float(np.linalg.norm(v))
        return (v / n).tolist() if n else v.tolist()

    async def embed(self, text: str) -> list[float]:
        return self.embed_sync(text)


class OpenAICompatEmbedder(Embedder):
    """Any OpenAI-compatible /embeddings endpoint (OpenAI, Gemini's OpenAI-compat API, Jina, etc.)."""

    def __init__(self, base_url: str, api_key: str, model: str, dim: int):
        self.name = model
        self.dim = dim
        self.model = model
        self._client = httpx.AsyncClient(base_url=base_url.rstrip("/"),
                                         headers={"Authorization": f"Bearer {api_key}"}, timeout=20.0)

    async def embed(self, text: str) -> list[float]:
        r = await self._client.post("/embeddings", json={"model": self.model, "input": text[:8000]})
        r.raise_for_status()
        vec = r.json()["data"][0]["embedding"]
        if len(vec) != self.dim:
            raise ValueError(f"embedding dim {len(vec)} != EMBEDDING_DIM {self.dim}")
        return vec

    async def aclose(self) -> None:
        await self._client.aclose()


def build_embedder(s) -> Embedder:
    if s.embedding_provider == "openai":
        return OpenAICompatEmbedder(s.embedding_base_url, s.embedding_api_key, s.embedding_model, s.embedding_dim)
    return HashEmbedder(s.embedding_dim)
