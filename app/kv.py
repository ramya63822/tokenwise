"""Tiny key-value abstraction: Redis in production, an in-memory dict for dev/tests.
Used by the exact cache, the rate limiter and the budget tracker."""
from __future__ import annotations

import time
from collections import OrderedDict


class KV:
    async def get(self, key: str) -> str | None: ...
    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None: ...
    async def incr(self, key: str, ttl_s: int) -> int: ...
    async def incrbyfloat(self, key: str, amount: float, ttl_s: int) -> float: ...
    async def get_float(self, key: str) -> float: ...
    async def delete_prefix(self, prefix: str) -> int: ...
    async def ping(self) -> bool: return True
    async def aclose(self) -> None: return None
    backend = "base"


class MemoryKV(KV):
    backend = "memory"

    def __init__(self, max_items: int = 50_000):
        self._d: OrderedDict[str, tuple[str, float | None]] = OrderedDict()
        self.max_items = max_items

    def _alive(self, key: str) -> tuple[str, float | None] | None:
        item = self._d.get(key)
        if item is None:
            return None
        if item[1] is not None and item[1] < time.time():
            del self._d[key]
            return None
        self._d.move_to_end(key)
        return item

    async def get(self, key: str) -> str | None:
        item = self._alive(key)
        return item[0] if item else None

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None:
        self._d[key] = (value, time.time() + ttl_s if ttl_s else None)
        self._d.move_to_end(key)
        while len(self._d) > self.max_items:
            self._d.popitem(last=False)

    async def incr(self, key: str, ttl_s: int) -> int:
        item = self._alive(key)
        val = int(item[0]) + 1 if item else 1
        exp = item[1] if item else time.time() + ttl_s
        self._d[key] = (str(val), exp)
        return val

    async def incrbyfloat(self, key: str, amount: float, ttl_s: int) -> float:
        item = self._alive(key)
        val = float(item[0]) + amount if item else amount
        exp = item[1] if item else time.time() + ttl_s
        self._d[key] = (repr(val), exp)
        return val

    async def get_float(self, key: str) -> float:
        v = await self.get(key)
        return float(v) if v else 0.0

    async def delete_prefix(self, prefix: str) -> int:
        keys = [k for k in self._d if k.startswith(prefix)]
        for k in keys:
            del self._d[k]
        return len(keys)


class RedisKV(KV):
    backend = "redis"

    def __init__(self, url: str):
        import redis.asyncio as redis

        self.r = redis.from_url(url, decode_responses=True)

    async def get(self, key: str) -> str | None:
        return await self.r.get(key)

    async def set(self, key: str, value: str, ttl_s: int | None = None) -> None:
        await self.r.set(key, value, ex=ttl_s)

    async def incr(self, key: str, ttl_s: int) -> int:
        pipe = self.r.pipeline()
        pipe.incr(key)
        pipe.expire(key, ttl_s, nx=True)
        val, _ = await pipe.execute()
        return int(val)

    async def incrbyfloat(self, key: str, amount: float, ttl_s: int) -> float:
        pipe = self.r.pipeline()
        pipe.incrbyfloat(key, amount)
        pipe.expire(key, ttl_s, nx=True)
        val, _ = await pipe.execute()
        return float(val)

    async def get_float(self, key: str) -> float:
        v = await self.r.get(key)
        return float(v) if v else 0.0

    async def delete_prefix(self, prefix: str) -> int:
        n = 0
        async for k in self.r.scan_iter(match=f"{prefix}*", count=500):
            n += await self.r.delete(k)
        return n

    async def ping(self) -> bool:
        try:
            return bool(await self.r.ping())
        except Exception:
            return False

    async def aclose(self) -> None:
        await self.r.aclose()


def build_kv(redis_url: str) -> KV:
    return RedisKV(redis_url) if redis_url else MemoryKV()
