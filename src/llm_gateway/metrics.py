"""Thread-safe in-process metrics with Prometheus text exposition."""

from __future__ import annotations

import bisect
import threading
import time
from collections import defaultdict
from typing import Any

REQUEST_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0, 600.0)
TTFT_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)


class Histogram:
    def __init__(self, buckets: tuple[float, ...]) -> None:
        self.buckets = tuple(sorted(buckets))
        self.counts = [0] * (len(self.buckets) + 1)
        self.sum = 0.0
        self.count = 0
        self.max_value = 0.0

    def observe(self, value: float) -> None:
        value = max(0.0, float(value))
        index = bisect.bisect_left(self.buckets, value)
        self.counts[index] += 1
        self.sum += value
        self.count += 1
        if value > self.max_value:
            self.max_value = value

    def summary(self) -> dict[str, Any]:
        return {
            "count": self.count,
            "sum_s": self.sum,
            "mean_s": (self.sum / self.count) if self.count else None,
            "min_s": None if not self.count else self._min(),
            "approx_p50_s": self.quantile(0.50),
            "approx_p95_s": self.quantile(0.95),
            "approx_p99_s": self.quantile(0.99),
            "max_s": self.max_value if self.count else None,
        }

    def _min(self) -> float | None:
        for index, count in enumerate(self.counts):
            if count:
                lower = self.buckets[index - 1] if index > 0 else 0.0
                return lower
        return None

    def quantile(self, q: float) -> float | None:
        if not self.count:
            return None
        target = max(1, int(q * self.count + 0.999999))
        cumulative = 0
        for index, count in enumerate(self.counts):
            cumulative += count
            if cumulative >= target:
                if index < len(self.buckets):
                    return self.buckets[index]
                return self.max_value
        return self.max_value


class MetricsRegistry:
    def __init__(self, *, clock=time.monotonic) -> None:
        self._lock = threading.Lock()
        self._started = clock()
        self._clock = clock
        self.requests: defaultdict[tuple[tuple[str, str], ...], int] = defaultdict(int)
        self.errors: defaultdict[tuple[tuple[str, str], ...], int] = defaultdict(int)
        self.tokens: defaultdict[tuple[tuple[str, str], ...], int] = defaultdict(int)
        self.cost: defaultdict[tuple[tuple[str, str], ...], float] = defaultdict(float)
        self.cache_lookups: defaultdict[tuple[tuple[str, str], ...], int] = defaultdict(int)
        self.rate_limited = 0
        self.fallback_successes = 0
        self.inflight = 0
        self.request_duration = Histogram(REQUEST_BUCKETS)
        self.ttft = Histogram(TTFT_BUCKETS)

    @staticmethod
    def _labels(**labels: str) -> tuple[tuple[str, str], ...]:
        return tuple(sorted((str(k), str(v)) for k, v in labels.items()))

    def inflight_started(self) -> None:
        with self._lock:
            self.inflight += 1

    def inflight_finished(self) -> None:
        with self._lock:
            self.inflight = max(0, self.inflight - 1)

    def record_cache_lookup(self, result: str) -> None:
        with self._lock:
            self.cache_lookups[self._labels(result=result)] += 1

    def record_rate_limited(self) -> None:
        with self._lock:
            self.rate_limited += 1

    def record_success(
        self,
        *,
        tier: str,
        model: str,
        latency_s: float,
        usage: Any,
        cost_usd: float,
        fallback_used: bool,
        cache_hit: bool,
        ttft_s: float | None = None,
        account_usage: bool = True,
    ) -> None:
        with self._lock:
            self.requests[
                self._labels(route=tier, model=model, status="ok", fallback=str(fallback_used).lower())
            ] += 1
            self.request_duration.observe(latency_s)
            if ttft_s is not None:
                self.ttft.observe(ttft_s)
            if account_usage:
                directions = {"input": usage.prompt_tokens, "output": usage.completion_tokens}
                for direction, count in directions.items():
                    if count:
                        self.tokens[self._labels(direction=direction, model=model)] += int(count)
                if cost_usd > 0:
                    self.cost[self._labels(model=model)] += float(cost_usd)
            if fallback_used:
                self.fallback_successes += 1

    def record_failure(self, *, code: str, route: str = "unknown", model: str = "unknown", latency_s: float | None = None) -> None:
        with self._lock:
            self.requests[self._labels(route=route, model=model, status="error", fallback="false")] += 1
            self.errors[self._labels(code=code)] += 1
            if latency_s is not None:
                self.request_duration.observe(latency_s)

    def record_duration(self, latency_s: float) -> None:
        with self._lock:
            self.request_duration.observe(latency_s)

    @staticmethod
    def _fmt_labels(labels: tuple[tuple[str, str], ...]) -> str:
        if not labels:
            return ""
        escaped = []
        for key, value in labels:
            safe = value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")
            escaped.append(f'{key}="{safe}"')
        return "{" + ",".join(escaped) + "}"

    def prometheus_text(self) -> str:
        with self._lock:
            lines: list[str] = []
            lines.append("# HELP llm_gateway_build_info Build information.")
            lines.append("# TYPE llm_gateway_build_info gauge")
            lines.append('llm_gateway_build_info{version="0.1.0"} 1')
            lines.append("# HELP llm_gateway_inflight_requests Requests currently in flight.")
            lines.append("# TYPE llm_gateway_inflight_requests gauge")
            lines.append(f"llm_gateway_inflight_requests {self.inflight}")
            lines.append("# HELP llm_gateway_requests_total Completed requests by route, model and status.")
            lines.append("# TYPE llm_gateway_requests_total counter")
            for labels, value in sorted(self.requests.items()):
                lines.append(f"llm_gateway_requests_total{self._fmt_labels(labels)} {value}")
            lines.append("# HELP llm_gateway_errors_total Failed requests by error code.")
            lines.append("# TYPE llm_gateway_errors_total counter")
            for labels, value in sorted(self.errors.items()):
                lines.append(f"llm_gateway_errors_total{self._fmt_labels(labels)} {value}")
            lines.append("# HELP llm_gateway_rate_limited_total Requests rejected by the gateway rate limiter.")
            lines.append("# TYPE llm_gateway_rate_limited_total counter")
            lines.append(f"llm_gateway_rate_limited_total {self.rate_limited}")
            lines.append("# HELP llm_gateway_fallback_successes_total Requests that succeeded via a fallback target.")
            lines.append("# TYPE llm_gateway_fallback_successes_total counter")
            lines.append(f"llm_gateway_fallback_successes_total {self.fallback_successes}")
            lines.append("# HELP llm_gateway_cache_lookups_total Cache lookups by result.")
            lines.append("# TYPE llm_gateway_cache_lookups_total counter")
            for labels, value in sorted(self.cache_lookups.items()):
                lines.append(f"llm_gateway_cache_lookups_total{self._fmt_labels(labels)} {value}")
            lines.append("# HELP llm_gateway_tokens_total Tokens processed by model and direction.")
            lines.append("# TYPE llm_gateway_tokens_total counter")
            for labels, value in sorted(self.tokens.items()):
                lines.append(f"llm_gateway_tokens_total{self._fmt_labels(labels)} {value}")
            lines.append("# HELP llm_gateway_estimated_cost_usd_total Estimated request cost in USD.")
            lines.append("# TYPE llm_gateway_estimated_cost_usd_total counter")
            for labels, value in sorted(self.cost.items()):
                lines.append(f"llm_gateway_estimated_cost_usd_total{self._fmt_labels(labels)} {value:.10f}")
            for name, help_text, histogram in [
                ("llm_gateway_request_duration_seconds", "End-to-end gateway request duration.", self.request_duration),
                ("llm_gateway_ttft_seconds", "Time to first streamed content token.", self.ttft),
            ]:
                lines.append(f"# HELP {name} {help_text}")
                lines.append(f"# TYPE {name} histogram")
                cumulative = 0
                for bound, count in zip(histogram.buckets, histogram.counts, strict=False):
                    cumulative += count
                    lines.append(f'{name}_bucket{{le="{bound}"}} {cumulative}')
                lines.append(f'{name}_bucket{{le="+Inf"}} {histogram.count}')
                lines.append(f"{name}_sum {histogram.sum:.9f}")
                lines.append(f"{name}_count {histogram.count}")
            return "\n".join(lines) + "\n"

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            by_status: dict[str, int] = defaultdict(int)
            for labels, value in self.requests.items():
                by_status[dict(labels).get("status", "unknown")] += value
            tokens_by_direction: dict[str, int] = defaultdict(int)
            for labels, value in self.tokens.items():
                tokens_by_direction[dict(labels)["direction"]] += value
            return {
                "uptime_s": self._clock() - self._started,
                "inflight": self.inflight,
                "requests_by_status": dict(by_status),
                "rate_limited_total": self.rate_limited,
                "fallback_successes_total": self.fallback_successes,
                "errors_total": sum(self.errors.values()),
                "tokens_total": dict(tokens_by_direction),
                "estimated_cost_usd_total": round(sum(self.cost.values()), 8),
                "request_duration": self.request_duration.summary(),
                "ttft": self.ttft.summary(),
                "cache_lookups": {
                    "+".join(f"{k}={v}" for k, v in labels): count
                    for labels, count in self.cache_lookups.items()
                },
            }
