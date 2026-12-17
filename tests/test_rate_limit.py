import pytest

from llm_gateway.rate_limit import RateLimiter


class Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_burst_then_rejection_then_refill():
    clock = Clock()
    limiter = RateLimiter(requests_per_minute=60, burst=3, clock=clock)
    assert [limiter.check("alice").allowed for _ in range(3)] == [True, True, True]
    rejected = limiter.check("alice")
    assert rejected.allowed is False
    assert rejected.retry_after_s == pytest.approx(1.0)
    assert rejected.remaining == 0.0
    clock.now += 0.5
    still_rejected = limiter.check("alice")
    assert still_rejected.allowed is False
    assert still_rejected.retry_after_s == pytest.approx(0.5)
    clock.now += 0.5
    assert limiter.check("alice").allowed is True


def test_clients_have_independent_buckets():
    limiter = RateLimiter(requests_per_minute=60, burst=1, clock=Clock())
    assert limiter.check("alice").allowed is True
    assert limiter.check("alice").allowed is False
    assert limiter.check("bob").allowed is True
    stats = limiter.stats()
    assert stats["allowed"] == 2
    assert stats["rejected"] == 1
    assert stats["active_clients"] == 2


def test_bucket_never_exceeds_burst_after_idle_time():
    clock = Clock()
    limiter = RateLimiter(requests_per_minute=600, burst=2, clock=clock)
    assert limiter.check("a").allowed
    assert limiter.check("a").allowed
    clock.now += 3600
    decision = limiter.check("a")
    assert decision.allowed
    assert decision.remaining == pytest.approx(1.0)


def test_invalid_cost_and_settings():
    with pytest.raises(ValueError):
        RateLimiter(requests_per_minute=0, burst=1)
    limiter = RateLimiter(requests_per_minute=60, burst=2)
    with pytest.raises(ValueError):
        limiter.check("a", cost=0)
    with pytest.raises(ValueError):
        limiter.check("a", cost=3)
