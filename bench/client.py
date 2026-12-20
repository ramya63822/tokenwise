"""Shared client for the bench and labelling scripts: request pacing (--rpm) and backoff."""
from __future__ import annotations

import asyncio
import random
import re
import time

import httpx

RETRY_STATUS = {429, 502, 503, 504}
# Retrying cannot help with these: every following request would fail the same way.
FATAL_CODES = {"budget_exhausted", "global_budget_exhausted", "missing_key", "invalid_key"}
MAX_BACKOFF_S = 60.0  # provider limits are per minute
# A used-up daily quota won't come back within a run. Groq: "... on requests per day (RPD)", Gemini: "...PerDay..."
DAILY_QUOTA = re.compile(r"per day|PerDay")


class RequestFailed(Exception):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal


class Pacer:
    """Spaces requests evenly at `rpm` (0 = unlimited). pause() holds back every worker, because a
    429 is about the whole project, not about the one request that received it."""

    def __init__(self, rpm: float = 0):
        self.interval = 60.0 / rpm if rpm else 0.0
        self._next = 0.0
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        async with self._lock:
            while (wait := self._next - time.monotonic()) > 0:  # re-check: pause() may have moved it
                await asyncio.sleep(wait)
            self._next = time.monotonic() + self.interval

    def pause(self, seconds: float) -> None:
        self._next = max(self._next, time.monotonic() + seconds)


def _error_code(r: httpx.Response) -> str | None:
    try:
        return r.json()["error"]["code"]
    except (ValueError, KeyError, TypeError):
        return None


def retry_after(r: httpx.Response) -> float:
    try:
        return float(r.headers.get("retry-after", 0))
    except ValueError:
        return 0.0


async def post_chat(c: httpx.AsyncClient, body: dict, pacer: Pacer, headers: dict | None = None,
                    want_tier: str | None = None, retries: int = 6,
                    backoff_s: float = 5.0) -> tuple[dict, float]:
    """POST a chat completion; returns (response json, latency in ms of the successful attempt).

    want_tier: when that model is throttled the gateway fails over to the other one and still
    returns 200. A run that measures one specific model must not record such an answer, so it is
    treated like a 429. (A cascade escalation is a real result and is returned.)
    Answers the gateway marks `downgraded` (large model down, weaker one answered) are always
    retried: they would make a run look cheaper than it is."""
    err = ""
    for attempt in range(retries):
        await pacer.acquire()
        delay = min(MAX_BACKOFF_S, backoff_s * 2 ** attempt) * random.uniform(1.0, 1.2)
        t = time.perf_counter()
        try:
            r = await c.post("/v1/chat/completions", json=body, headers=headers or {})
        except httpx.HTTPError as e:
            err = f"{type(e).__name__}: {e}"
        else:
            ms = (time.perf_counter() - t) * 1000
            if r.status_code == 200:
                data = r.json()
                tw = data.get("tokenwise", {})
                if tw.get("downgraded"):
                    err = f"large model unavailable, gateway failed over to {tw.get('served_by')}"
                elif not want_tier or tw.get("served_by") == want_tier or tw.get("escalated"):
                    return data, ms
                else:
                    err = f"{want_tier} model unavailable, gateway failed over to {tw.get('served_by')}"
            else:
                err = f"HTTP {r.status_code}: {r.text[:400]}"
                if _error_code(r) in FATAL_CODES or DAILY_QUOTA.search(r.text):
                    raise RequestFailed(err, fatal=True)
                if r.status_code not in RETRY_STATUS:
                    raise RequestFailed(err)
                delay = max(delay, retry_after(r))
        if attempt < retries - 1:
            pacer.pause(delay)
    raise RequestFailed(err)
