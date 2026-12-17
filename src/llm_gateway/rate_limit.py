"""Per-client token-bucket rate limiting."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(slots=True)
class RateLimitDecision:
    allowed: bool
    remaining: float
    retry_after_s: float
    limit: int


@dataclass(slots=True)
class _Bucket:
    tokens: float
    updated_at: float
    last_seen_at: float


class RateLimiter:
    """Token bucket: burst capacity, refill rate = requests_per_minute / 60."""

    def __init__(
        self,
        *,
        requests_per_minute: int,
        burst: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if requests_per_minute <= 0 or burst <= 0:
            raise ValueError("requests_per_minute and burst must be positive")
        self.limit = int(requests_per_minute)
        self.burst = float(burst)
        self.rate_per_second = self.limit / 60.0
        self._clock = clock
        self._buckets: dict[str, _Bucket] = {}
        self._lock = threading.Lock()
        self.allowed = 0
        self.rejected = 0

    def check(self, client_id: str, cost: float = 1.0) -> RateLimitDecision:
        if cost <= 0 or cost > self.burst:
            raise ValueError("cost must be in (0, burst]")
        with self._lock:
            now = self._clock()
            bucket = self._buckets.get(client_id)
            if bucket is None:
                bucket = _Bucket(tokens=self.burst, updated_at=now, last_seen_at=now)
                self._buckets[client_id] = bucket
            elapsed = max(0.0, now - bucket.updated_at)
            bucket.tokens = min(self.burst, bucket.tokens + elapsed * self.rate_per_second)
            bucket.updated_at = now
            bucket.last_seen_at = now
            self._maybe_prune(now)
            if bucket.tokens + 1e-12 >= cost:
                bucket.tokens -= cost
                self.allowed += 1
                return RateLimitDecision(True, bucket.tokens, 0.0, self.limit)
            self.rejected += 1
            deficit = cost - bucket.tokens
            retry_after = deficit / self.rate_per_second
            return RateLimitDecision(False, bucket.tokens, retry_after, self.limit)

    def _maybe_prune(self, now: float) -> None:
        # Maximum idle time for a full bucket to refill, plus a small margin.
        ttl = self.burst / self.rate_per_second + 60.0
        if len(self._buckets) > 4096:
            stale = [key for key, bucket in self._buckets.items() if now - bucket.last_seen_at > ttl]
            for key in stale:
                del self._buckets[key]

    def stats(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "allowed": self.allowed,
                "rejected": self.rejected,
                "active_clients": len(self._buckets),
                "requests_per_minute": self.limit,
                "burst": int(self.burst),
            }
