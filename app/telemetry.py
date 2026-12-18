"""Observability: OpenTelemetry tracing (exported to Langfuse's OTLP endpoint when keys are set)
and in-process metrics served at /metrics (JSON) and /metrics/prometheus."""
from __future__ import annotations

import base64
import threading
import time
from collections import Counter, defaultdict, deque

import numpy as np
from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor

_provider: TracerProvider | None = None


def setup_tracing(s) -> trace.Tracer:
    global _provider
    if _provider is None:
        _provider = TracerProvider(resource=Resource.create({"service.name": s.otel_service_name}))
        if s.langfuse_public_key and s.langfuse_secret_key:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

            token = base64.b64encode(f"{s.langfuse_public_key}:{s.langfuse_secret_key}".encode()).decode()
            exporter = OTLPSpanExporter(
                endpoint=f"{s.langfuse_host.rstrip('/')}/api/public/otel/v1/traces",
                headers={"Authorization": f"Basic {token}"},
            )
            _provider.add_span_processor(BatchSpanProcessor(exporter))
        trace.set_tracer_provider(_provider)
    return trace.get_tracer("tokenwise")


def shutdown_tracing() -> None:
    if _provider is not None:
        _provider.shutdown()


class Metrics:
    """Thread-safe counters + rolling latency windows (last 5,000 samples per path)."""

    def __init__(self, window: int = 5000):
        self._lock = threading.Lock()
        self.started = time.time()
        self.counters: Counter[str] = Counter()
        self.latency: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self.cost_actual = 0.0
        self.cost_baseline = 0.0  # what every request would have cost on the large model
        self.tokens_in = 0
        self.tokens_out = 0

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self.counters[name] += n

    def observe(self, *, cache: str, route: str, latency_ms: float, cost: float, baseline: float,
                tokens_in: int, tokens_out: int, failovers: int, escalated: bool) -> None:
        with self._lock:
            self.counters["requests_total"] += 1
            self.counters[f"cache_{cache}"] += 1
            if cache == "miss":
                self.counters[f"route_{route}"] += 1
            if escalated:
                self.counters["cascade_escalations"] += 1
            self.counters["failovers"] += failovers
            self.latency["all"].append(latency_ms)
            self.latency[f"cache_{cache}"].append(latency_ms)
            self.cost_actual += cost
            self.cost_baseline += baseline
            self.tokens_in += tokens_in
            self.tokens_out += tokens_out

    @staticmethod
    def _pct(values: deque[float]) -> dict[str, float | int]:
        if not values:
            return {"count": 0}
        a = np.fromiter(values, dtype=float)
        return {"count": int(a.size), "p50_ms": round(float(np.percentile(a, 50)), 1),
                "p95_ms": round(float(np.percentile(a, 95)), 1), "p99_ms": round(float(np.percentile(a, 99)), 1)}

    def snapshot(self) -> dict:
        with self._lock:
            c = dict(self.counters)
            total = c.get("requests_total", 0)
            hits = c.get("cache_exact", 0) + c.get("cache_semantic", 0)
            saved = self.cost_baseline - self.cost_actual
            return {
                "uptime_s": round(time.time() - self.started),
                "requests_total": total,
                "cache": {"exact": c.get("cache_exact", 0), "semantic": c.get("cache_semantic", 0),
                          "miss": c.get("cache_miss", 0), "skipped": c.get("cache_skipped", 0),
                          "hit_rate": round(hits / total, 4) if total else 0.0,
                          "semantic_guard_rejections": c.get("semantic_guard_rejections", 0)},
                "routes": {"small": c.get("route_small", 0), "large": c.get("route_large", 0),
                           "escalated": c.get("cascade_escalations", 0)},
                "failovers": c.get("failovers", 0),
                "errors": {k: v for k, v in c.items() if k.startswith("error_")},
                "cost_usd": {"actual": round(self.cost_actual, 6), "baseline_all_large": round(self.cost_baseline, 6),
                             "saved": round(saved, 6),
                             "saved_pct": round(100 * saved / self.cost_baseline, 2) if self.cost_baseline else 0.0},
                "tokens": {"in": self.tokens_in, "out": self.tokens_out},
                "latency": {k: self._pct(v) for k, v in self.latency.items()},
            }

    def prometheus(self) -> str:
        s = self.snapshot()
        lines = [
            f"tokenwise_requests_total {s['requests_total']}",
            *[f'tokenwise_cache_total{{result="{k}"}} {v}' for k, v in s["cache"].items() if k not in ("hit_rate", "semantic_guard_rejections")],
            f"tokenwise_semantic_guard_rejections_total {s['cache']['semantic_guard_rejections']}",
            f"tokenwise_cache_hit_ratio {s['cache']['hit_rate']}",
            *[f'tokenwise_route_total{{tier="{k}"}} {v}' for k, v in s["routes"].items()],
            f"tokenwise_failovers_total {s['failovers']}",
            f"tokenwise_cost_usd_total {s['cost_usd']['actual']}",
            f"tokenwise_cost_baseline_usd_total {s['cost_usd']['baseline_all_large']}",
        ]
        for path, st in s["latency"].items():
            for q in ("p50_ms", "p95_ms", "p99_ms"):
                if q in st:
                    lines.append(f'tokenwise_latency_ms{{path="{path}",quantile="{q[1:3]}"}} {st[q]}')
        return "\n".join(lines) + "\n"
