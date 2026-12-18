"""Auth, rate limits, spend budgets, request limits, PII detection and cacheability rules."""
from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass

from .config import GatewayKey
from .kv import KV
from .schemas import ChatRequest, has_non_text_content, message_text

PII_PATTERNS = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d[\s-]?){10}(?!\d)"),
    "aadhaar": re.compile(r"(?<!\d)\d{4}\s?\d{4}\s?\d{4}(?!\d)"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "card": re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)"),
    "api_key": re.compile(r"\b(sk|gsk|pk|AIza)[-_A-Za-z0-9]{16,}\b"),
}


def _luhn_ok(digits: str) -> bool:
    d = [int(c) for c in digits if c.isdigit()]
    if not 13 <= len(d) <= 19:
        return False
    total = 0
    for i, n in enumerate(reversed(d)):
        if i % 2:
            n *= 2
            n -= 9 if n > 9 else 0
        total += n
    return total % 10 == 0


def detect_pii(text: str) -> list[str]:
    found = []
    for name, pat in PII_PATTERNS.items():
        for m in pat.finditer(text):
            if name == "card" and not _luhn_ok(m.group()):
                continue
            found.append(name)
            break
    return found


class GuardrailError(Exception):
    def __init__(self, message: str, status: int, code: str):
        super().__init__(message)
        self.status, self.code = status, code


def authenticate(keys: dict[str, GatewayKey], authorization: str | None) -> GatewayKey:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise GuardrailError("Missing bearer token. Use Authorization: Bearer <gateway key>.", 401, "missing_key")
    key = authorization.split(None, 1)[1].strip()
    gk = keys.get(key)
    if gk is None:
        raise GuardrailError("Invalid gateway key.", 401, "invalid_key")
    return gk


def _today() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d")


class RateLimiter:
    """Fixed one-minute window per identity (key or IP)."""

    def __init__(self, kv: KV):
        self.kv = kv

    async def check(self, identity: str, rpm: int) -> None:
        window = int(dt.datetime.now(dt.timezone.utc).timestamp() // 60)
        n = await self.kv.incr(f"tw:rl:{identity}:{window}", 120)
        if n > rpm:
            raise GuardrailError(f"Rate limit exceeded ({rpm} requests/minute).", 429, "rate_limited")


class BudgetTracker:
    """Daily USD spend per tenant plus a global cap that protects the owner's wallet."""

    def __init__(self, kv: KV, global_daily_budget: float):
        self.kv = kv
        self.global_daily_budget = global_daily_budget

    def _k(self, tenant: str) -> str:
        return f"tw:spend:{tenant}:{_today()}"

    async def check(self, tenant: str, tenant_budget: float) -> None:
        if await self.kv.get_float(self._k("__global__")) >= self.global_daily_budget:
            raise GuardrailError("Global daily budget exhausted; try again tomorrow.", 429, "global_budget_exhausted")
        if await self.kv.get_float(self._k(tenant)) >= tenant_budget:
            raise GuardrailError(f"Daily budget of ${tenant_budget:.2f} exhausted for this key.", 429,
                                 "budget_exhausted")

    async def record(self, tenant: str, usd: float) -> None:
        if usd <= 0:
            return
        await self.kv.incrbyfloat(self._k(tenant), usd, 2 * 86_400)
        await self.kv.incrbyfloat(self._k("__global__"), usd, 2 * 86_400)

    async def spent(self, tenant: str) -> float:
        return await self.kv.get_float(self._k(tenant))


def enforce_limits(req: ChatRequest, max_prompt_chars: int, max_output_tokens: int) -> None:
    total = sum(len(message_text(m)) for m in req.messages)
    if total > max_prompt_chars:
        raise GuardrailError(f"Prompt too long ({total} chars > {max_prompt_chars}).", 413, "prompt_too_long")
    if req.max_tokens is None or req.max_tokens > max_output_tokens:
        req.max_tokens = max_output_tokens
    if req.n not in (None, 1):
        raise GuardrailError("n > 1 is not supported by this gateway.", 400, "unsupported_n")


@dataclass
class Cacheability:
    cacheable: bool
    reason: str
    pii: list[str]


def cacheability(req: ChatRequest, max_temperature: float, bypass: bool) -> Cacheability:
    text = " ".join(message_text(m) for m in req.messages)
    pii = detect_pii(text)
    if bypass:
        return Cacheability(False, "client bypass header", pii)
    if pii:
        return Cacheability(False, f"PII detected ({', '.join(pii)})", pii)
    if req.tools or req.tool_choice:
        return Cacheability(False, "tool calls are not cached", pii)
    if (req.temperature if req.temperature is not None else 1.0) > max_temperature:
        return Cacheability(False, f"temperature > {max_temperature}", pii)
    if has_non_text_content(req.messages):
        return Cacheability(False, "non-text content", pii)
    return Cacheability(True, "ok", pii)
