"""Two-layer response cache.

Layer 1 - exact: hash of the normalised request -> stored response (Redis / memory).
Layer 2 - semantic: embedding of the user prompt -> nearest stored prompt, served only if
cosine similarity >= threshold AND the entry is in the same scope (tenant, requested model,
system-prompt hash, response-format hash) AND not older than the TTL.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

import numpy as np

from .embeddings import Embedder
from .kv import KV
from .schemas import ChatRequest, message_text

_ws = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _ws.sub(" ", text).strip()


def _h(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def exact_key(req: ChatRequest, tenant: str) -> str:
    body = {
        "tenant": tenant,
        "model": req.model,
        "messages": [{"role": m.role, "content": _norm(message_text(m))} for m in req.messages],
        "temperature": req.temperature,
        "top_p": req.top_p,
        "max_tokens": req.max_tokens,
        "response_format": req.response_format,
        "stop": req.stop,
    }
    return f"tw:exact:{tenant}:{_h(body)}"


@dataclass
class SemanticScope:
    tenant: str
    model: str
    system_hash: str
    format_hash: str

    def as_payload(self) -> dict[str, str]:
        return {"tenant": self.tenant, "model": self.model, "system_hash": self.system_hash,
                "format_hash": self.format_hash}


def semantic_view(req: ChatRequest, tenant: str) -> tuple[str, SemanticScope] | None:
    """Return (prompt_text, scope) if the request is single-turn (optional system + one user
    message). Multi-turn conversations are not semantically cached: the same last question can
    mean different things in different conversations."""
    system = [m for m in req.messages if m.role in ("system", "developer")]
    users = [m for m in req.messages if m.role == "user"]
    others = [m for m in req.messages if m.role not in ("system", "developer", "user")]
    if len(users) != 1 or others:
        return None
    prompt = _norm(message_text(users[0]))
    if not prompt:
        return None
    sys_text = _norm(" ".join(message_text(m) for m in system))
    scope = SemanticScope(tenant, req.model, _h(sys_text)[:16],
                          _h([req.response_format, req.max_tokens])[:16])
    return prompt, scope


_QWORDS = {"what", "which", "who", "whom", "whose", "where", "when", "why", "how", "is", "are", "can", "could",
           "would", "should", "do", "does", "did", "tell", "give", "show", "name", "explain", "define", "list",
           "write", "please", "i", "the", "a", "an", "in", "eli5", "quick", "briefly", "convert", "code"}
_tok = re.compile(r"[A-Za-z][\w'-]*|\d+(?:[.,]\d+)?")


def key_terms(text: str) -> set[str]:
    """Numbers and capitalised words (likely entities), lower-cased. The first word of the text
    and common question/command words are ignored so 'What is...' vs 'Which...' don't matter."""
    terms: set[str] = set()
    for i, t in enumerate(_tok.findall(text)):
        if t[0].isdigit():
            terms.add(t.replace(",", ""))
        elif t[0].isupper() and i > 0 and t.lower() not in _QWORDS:
            terms.add(t.lower().removesuffix("'s"))
    return terms


# Unit pairs whose swapped conversions ("5 km in miles" / "5 miles in km") embed almost identically.
_UNIT_PAIRS = [
    {"km": r"km|kms|kilomet(?:er|re)s?", "miles": r"miles?|mi"},
    {"kg": r"kgs?|kilos?|kilogram(?:me)?s?", "pounds": r"pounds?|lbs?"},
    {"celsius": r"celsius|centigrade|°\s*c|c", "fahrenheit": r"fahrenheit|°\s*f|f"},
    {"inches": r"inch(?:es)?|in|\"", "cm": r"cms?|centimet(?:er|re)s?"},
]
_NUM = (r"(?<![\w.])(?:\d[\d,]*(?:\.\d+)?|an?|half|one|two|three|four|five|six|seven|eight|nine|ten|twelve|"
        r"twenty|fifty|hundred|thousand)")
_DEG = r"(?:deg(?:rees?)?\s*)?"
_END = r"(?![a-z0-9])"


def _pair_patterns(pair: dict[str, str]):
    (a, pa), (b, pb) = pair.items()
    out = []
    for src, ps, dst, pd in ((a, pa, b, pb), (b, pb, a, pa)):
        numbered = re.compile(rf"{_NUM}[\s-]*{_DEG}(?:{ps}){_END}", re.I)
        # "in" is nearly always the preposition, so as a target it only counts right after to/into/many
        bare = pd.replace("|in|", "|(?<=to )in|(?<=many )in|")
        target = re.compile(rf"(?<![a-z])(?:{bare}){_END}", re.I)
        arrow = re.compile(rf"(?<![a-z])(?:{ps})\s*(?:to|into|in|->|→)\s*{_DEG}(?:{pd}){_END}", re.I)
        out.append((src, dst, numbered, target, arrow))
    return out


_CONVERSIONS = [_pair_patterns(p) for p in _UNIT_PAIRS]


def conversion(text: str) -> tuple[str, str] | None:
    """(source, target) units of a conversion prompt, else None. The unit attached to the number is
    the source: "How many miles is 5 km?" and "5 km in miles?" are both km -> miles. With no number
    ("formula for km to miles") the order around to/into/in decides."""
    for pair in _CONVERSIONS:
        numbered = [p for p in pair if p[2].search(text)]
        if len(numbered) == 1:
            src, dst, num, target, _ = numbered[0]
            if target.search(num.sub(" ", text)):
                return src, dst
        elif not numbered:
            for src, dst, _, _, arrow in pair:
                if arrow.search(text):
                    return src, dst
    return None


def consistent(query: str, cached: str) -> tuple[bool, str]:
    """Entity/number guard for semantic hits: every key term on either side must appear in the
    other prompt. Catches 'capital of France' vs 'capital of Japan', '5 km' vs '10 km'.
    Unit conversions must also go in the same direction: '5 km in miles' vs '5 miles in km'."""
    conv_q, conv_c = conversion(query), conversion(cached)
    if conv_q != conv_c:
        return False, f"conversions differ: {conv_q} vs {conv_c}"
    q_low, c_low = query.lower(), cached.lower()
    missing = sorted({t for t in key_terms(cached) if t not in q_low} | {t for t in key_terms(query) if t not in c_low})
    nums_q = {t for t in key_terms(query) if t[0].isdigit()}
    nums_c = {t for t in key_terms(cached) if t[0].isdigit()}
    if nums_q != nums_c:
        return False, f"numbers differ: {sorted(nums_q)} vs {sorted(nums_c)}"
    if missing:
        return False, f"entities differ: {missing[:4]}"
    return True, ""


@dataclass
class SemanticHit:
    response: dict[str, Any]
    score: float
    matched_prompt: str


class VectorStore:
    backend = "base"

    async def ensure(self, dim: int) -> None: ...
    async def search(self, vec: list[float], scope: SemanticScope, min_created: float,
                     k: int = 3) -> list[tuple[float, dict]]: ...
    async def upsert(self, vec: list[float], payload: dict) -> None: ...
    async def clear(self) -> None: ...
    async def count(self) -> int: return 0
    async def aclose(self) -> None: return None


class MemoryVectorStore(VectorStore):
    backend = "memory"

    def __init__(self, max_items: int = 20_000):
        self.vecs: list[np.ndarray] = []
        self.payloads: list[dict] = []
        self.max_items = max_items

    async def search(self, vec, scope, min_created, k=3):
        if not self.vecs:
            return []
        q = np.asarray(vec, dtype=np.float32)
        want = scope.as_payload()
        sims = np.vstack(self.vecs) @ q
        out: list[tuple[float, dict]] = []
        for i in np.argsort(-sims):
            p = self.payloads[i]
            if p["created_at"] >= min_created and all(p[f] == v for f, v in want.items()):
                out.append((float(sims[i]), p))
                if len(out) >= k:
                    break
        return out

    async def upsert(self, vec, payload):
        self.vecs.append(np.asarray(vec, dtype=np.float32))
        self.payloads.append(payload)
        if len(self.vecs) > self.max_items:
            self.vecs.pop(0)
            self.payloads.pop(0)

    async def clear(self):
        self.vecs.clear()
        self.payloads.clear()

    async def count(self):
        return len(self.vecs)


class QdrantVectorStore(VectorStore):
    backend = "qdrant"

    def __init__(self, url: str, api_key: str, collection: str):
        from qdrant_client import AsyncQdrantClient

        self.client = AsyncQdrantClient(url=url, api_key=api_key or None, timeout=10)
        self.collection = collection

    async def ensure(self, dim: int) -> None:
        from qdrant_client import models as qm

        if not await self.client.collection_exists(self.collection):
            await self.client.create_collection(
                self.collection, vectors_config=qm.VectorParams(size=dim, distance=qm.Distance.COSINE))
            for field in ("tenant", "model", "system_hash", "format_hash"):
                await self.client.create_payload_index(self.collection, field, qm.PayloadSchemaType.KEYWORD)
            await self.client.create_payload_index(self.collection, "created_at", qm.PayloadSchemaType.FLOAT)

    async def search(self, vec, scope, min_created, k=3):
        from qdrant_client import models as qm

        must = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v)) for k, v in scope.as_payload().items()]
        must.append(qm.FieldCondition(key="created_at", range=qm.Range(gte=min_created)))
        res = await self.client.query_points(self.collection, query=vec, query_filter=qm.Filter(must=must),
                                             limit=k, with_payload=True)
        return [(float(p.score), dict(p.payload or {})) for p in res.points]

    async def upsert(self, vec, payload):
        from qdrant_client import models as qm

        await self.client.upsert(self.collection, points=[
            qm.PointStruct(id=str(uuid.uuid4()), vector=vec, payload=payload)])

    async def clear(self):
        await self.client.delete_collection(self.collection)

    async def count(self):
        try:
            return (await self.client.count(self.collection, exact=False)).count
        except Exception:
            return -1

    async def aclose(self):
        await self.client.close()


class ResponseCache:
    def __init__(self, kv: KV, store: VectorStore, embedder: Embedder, threshold: float, ttl_s: int,
                 exact_enabled: bool = True, semantic_enabled: bool = True, guard_enabled: bool = True):
        self.kv, self.store, self.embedder = kv, store, embedder
        self.threshold, self.ttl_s = threshold, ttl_s
        self.exact_enabled, self.semantic_enabled = exact_enabled, semantic_enabled
        self.guard_enabled = guard_enabled
        self._ensured = False

    async def _ensure(self) -> None:
        if not self._ensured:
            await self.store.ensure(self.embedder.dim)
            self._ensured = True

    async def get_exact(self, key: str) -> dict | None:
        if not self.exact_enabled:
            return None
        raw = await self.kv.get(key)
        return json.loads(raw) if raw else None

    async def put_exact(self, key: str, response: dict) -> None:
        if self.exact_enabled:
            await self.kv.set(key, json.dumps(response), self.ttl_s)

    async def embed(self, prompt: str) -> list[float]:
        return await self.embedder.embed(prompt)

    async def get_semantic(self, vec: list[float], scope: SemanticScope, prompt: str = "",
                           threshold: float | None = None) -> tuple[SemanticHit | None, int]:
        """Returns (hit, n_rejected_by_guard). Candidates above the threshold are checked with
        the entity/number guard in similarity order; the first consistent one is served."""
        if not self.semantic_enabled:
            return None, 0
        await self._ensure()
        t = threshold if threshold is not None else self.threshold
        rejected = 0
        for score, payload in await self.store.search(vec, scope, time.time() - self.ttl_s):
            if score < t:
                break
            if self.guard_enabled and prompt:
                ok, _ = consistent(prompt, payload.get("prompt", ""))
                if not ok:
                    rejected += 1
                    continue
            return SemanticHit(json.loads(payload["response"]), score, payload.get("prompt", "")), rejected
        return None, rejected

    async def put_semantic(self, vec: list[float], prompt: str, scope: SemanticScope, response: dict) -> None:
        if not self.semantic_enabled:
            return
        await self._ensure()
        await self.store.upsert(vec, {**scope.as_payload(), "prompt": prompt[:2000],
                                      "response": json.dumps(response), "created_at": time.time()})

    async def flush(self) -> dict[str, int]:
        n = await self.kv.delete_prefix("tw:exact:")
        await self.store.clear()
        self._ensured = False
        return {"exact_deleted": n}


def build_store(s) -> VectorStore:
    if s.qdrant_url:
        return QdrantVectorStore(s.qdrant_url, s.qdrant_api_key, s.qdrant_collection)
    return MemoryVectorStore()
