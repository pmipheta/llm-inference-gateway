from llm_gateway.cache import ResponseCache


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def test_cache_hit_returns_independent_copy():
    cache = ResponseCache(ttl_s=10, max_entries=4)
    original = {"content": "hello", "nested": {"items": [1, 2]}}
    cache.set("k", original)
    first = cache.get("k")
    assert first == original
    first["nested"]["items"].append(3)
    second = cache.get("k")
    assert second["nested"]["items"] == [1, 2]
    assert original["nested"]["items"] == [1, 2]


def test_cache_miss_and_ttl_expiration_use_injected_clock():
    clock = Clock()
    cache = ResponseCache(ttl_s=10, max_entries=4, clock=clock)
    assert cache.get("missing") is None
    cache.set("key", {"value": 1})
    assert cache.get("key") == {"value": 1}
    clock.now += 9.99
    assert cache.get("key") == {"value": 1}
    clock.now += 0.02
    assert cache.get("key") is None
    stats = cache.stats()
    assert stats["hits"] == 2
    assert stats["misses"] == 2
    assert stats["expirations"] == 1
    assert stats["entries"] == 0


def test_cache_lru_eviction_and_stats():
    clock = Clock()
    cache = ResponseCache(ttl_s=100, max_entries=2, clock=clock)
    cache.set("a", {"v": "a"})
    cache.set("b", {"v": "b"})
    assert cache.get("a") == {"v": "a"}  # a is now most recently used
    cache.set("c", {"v": "c"})
    assert cache.get("b") is None
    assert cache.get("a") == {"v": "a"}
    assert cache.get("c") == {"v": "c"}
    stats = cache.stats()
    assert stats["evictions"] == 1
    assert stats["entries"] == 2
    assert stats["hit_rate"] == 0.75


def test_cache_overwrite_and_clear():
    cache = ResponseCache(ttl_s=100, max_entries=2)
    cache.set("a", {"v": 1})
    cache.set("a", {"v": 2})
    assert cache.get("a") == {"v": 2}
    assert cache.size == 1
    cache.clear()
    assert cache.size == 0
    assert cache.stats()["sets"] == 2
