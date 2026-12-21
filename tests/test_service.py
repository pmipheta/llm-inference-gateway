"""Service-level tests for routing, caching, limits, fallback, streaming, and metrics."""

from __future__ import annotations

import asyncio
import json

import pytest
from conftest import FakeBackend, make_config

from llm_gateway.errors import (
    BackendError,
    BackendTimeout,
    BadRequest,
    GatewayError,
    ModelNotFound,
    RateLimitError,
)
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.service import GatewayReply, GatewayService


def chat(content: str, *, model: str = "auto", **extra) -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=[{"role": "user", "content": content}], **extra)


def service_with_fakes() -> tuple[GatewayService, dict[str, FakeBackend]]:
    backends = {"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")}
    return GatewayService(make_config(), backends=backends), backends


async def read_sse(reply: GatewayReply) -> list:
    assert reply.stream is not None
    raw = b"".join([chunk async for chunk in reply.stream])
    events: list = []
    for line in raw.decode("utf-8").splitlines():
        if not line.startswith("data: "):
            continue
        data = line[6:]
        events.append("[DONE]" if data == "[DONE]" else json.loads(data))
    return events


async def test_default_rule_routes_easy_to_small_and_math_to_strong():
    service, backends = service_with_fakes()
    easy = await service.chat_completion(chat("Extract the order id from: order A-123."), client_id="ip:test")
    assert easy.body is not None
    assert easy.body["model"] == "fake-small"
    assert easy.body["choices"][0]["message"]["content"] == "answer from fake-small"
    assert easy.body["gateway"]["policy"] == "rules"
    assert easy.body["gateway"]["tier"] == "small"
    assert easy.body["gateway"]["route_reason"] == "rule:default"
    assert easy.headers["x-gateway-model"] == "fake-small"
    assert easy.headers["x-gateway-tier"] == "small"
    hard = await service.chat_completion(chat("Calculate 17 + 25 and show the result."), client_id="ip:test")
    assert hard.body["model"] == "fake-strong"
    assert hard.body["gateway"]["route_reason"] == "rule:math"
    assert hard.headers["x-gateway-tier"] == "strong"
    assert len(backends["small_backend"].requests) == 1
    assert len(backends["strong_backend"].requests) == 1
    assert backends["strong_backend"].requests[0].model == "fake-strong"
    assert service.metrics.inflight == 0


async def test_explicit_tier_alias_policy_override_and_unknown_model():
    service, _ = service_with_fakes()
    explicit = await service.chat_completion(chat("Extract this.", model="strong"), client_id="c")
    assert explicit.body["model"] == "fake-strong"
    assert explicit.body["gateway"]["policy"] == "explicit"
    override = await service.chat_completion(chat("Calculate 2+2", model="route:always_small"), client_id="c")
    assert override.body["model"] == "fake-small"
    assert override.body["gateway"]["policy"] == "always_small"
    with pytest.raises(ModelNotFound):
        await service.chat_completion(chat("hi", model="does-not-exist"), client_id="c")
    with pytest.raises(ModelNotFound):
        await service.chat_completion(chat("hi", model="route:does-not-exist"), client_id="c")


async def test_exact_cache_hit_tenant_isolation_temperature_and_bypass():
    service, backends = service_with_fakes()
    small = backends["small_backend"]
    first = await service.chat_completion(chat("Extract the label."), client_id="tenant-a")
    second = await service.chat_completion(chat("Extract the label."), client_id="tenant-a")
    assert first.body["gateway"]["cache"] == "miss"
    assert second.body["gateway"]["cache"] == "hit"
    assert second.headers["x-gateway-cache"] == "hit"
    assert second.body["model"] == "fake-small"
    assert second.body["choices"] == first.body["choices"]
    assert second.body["gateway"]["estimated_cost_usd"] == 0.0
    assert second.body["gateway"]["cost_basis"] == "cache_hit"
    assert second.body["gateway"]["attempts"] == 0
    assert second.headers["x-request-id"] != first.headers["x-request-id"]
    assert len(small.requests) == 1

    stochastic = await service.chat_completion(chat("Extract the label.", temperature=0.5), client_id="tenant-a")
    other_tenant = await service.chat_completion(chat("Extract the label."), client_id="tenant-b")
    bypass = await service.chat_completion(chat("Extract the label."), client_id="tenant-a", bypass_cache=True)
    assert stochastic.body["gateway"]["cache"] == "bypass"
    assert other_tenant.body["gateway"]["cache"] == "miss"
    assert bypass.body["gateway"]["cache"] == "bypass"
    assert len(small.requests) == 4
    assert service.cache.stats()["entries"] == 2  # one entry per tenant-scoped key
    snapshot = service.metrics.snapshot()
    # Four real generations are accounted for; the cache hit must not inflate token or cost counters.
    assert snapshot["tokens_total"] == {"input": 28, "output": 12}
    assert snapshot["estimated_cost_usd_total"] == pytest.approx(4 * (7 * 1.0 + 3 * 2.0) / 1_000_000)
    assert service.metrics.inflight == 0


async def test_disable_cache_through_config():
    config = make_config()
    config.cache.enabled = False
    backends = {"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")}
    service = GatewayService(config, backends=backends)
    first = await service.chat_completion(chat("Extract once."), client_id="c")
    second = await service.chat_completion(chat("Extract once."), client_id="c")
    assert first.body["gateway"]["cache"] == second.body["gateway"]["cache"] == "disabled"
    assert len(backends["small_backend"].requests) == 2
    assert service.cache.stats()["entries"] == 0


async def test_rate_limit_rejects_excess_and_isolates_clients():
    config = make_config()
    config.rate_limit.requests_per_minute = 60
    config.rate_limit.burst = 1
    backends = {"small_backend": FakeBackend("small_backend"), "strong_backend": FakeBackend("strong_backend")}
    service = GatewayService(config, backends=backends)
    await service.chat_completion(chat("first"), client_id="alice")
    with pytest.raises(RateLimitError) as info:
        await service.chat_completion(chat("second"), client_id="alice")
    assert info.value.status_code == 429
    assert info.value.code == "rate_limit_exceeded"
    assert int(info.value.headers["Retry-After"]) >= 1
    assert "rate_limit_error" == info.value.error_type
    assert service.metrics.rate_limited == 1
    await service.chat_completion(chat("hello from bob"), client_id="bob")
    assert len(backends["small_backend"].requests) == 2
    assert service.metrics.inflight == 0


def fallback_config():
    return make_config(
        tiers={
            "small": {
                "primary": {"backend": "small_backend", "model": "fake-small"},
                "fallback": {"backend": "strong_backend", "model": "backup-small"},
            },
            "strong": {"primary": {"backend": "strong_backend", "model": "fake-strong"}},
        }
    )


async def test_retry_then_fallback_and_fallback_responses_are_not_cached():
    config = fallback_config()
    config.gateway.max_retries = 1
    small = FakeBackend("small_backend", fail_complete_times=5)
    strong = FakeBackend("strong_backend")
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": strong})
    first = await service.chat_completion(chat("Extract something easy."), client_id="c")
    meta = first.body["gateway"]
    assert first.body["model"] == "backup-small"
    assert meta["fallback_used"] is True
    assert meta["fallback_from_model"] == "fake-small"
    assert meta["attempts"] == 3
    assert first.headers["x-gateway-fallback"] == "true"
    assert len(small.requests) == 2 and len(strong.requests) == 1
    assert service.cache.stats()["sets"] == 0
    second = await service.chat_completion(chat("Extract something easy."), client_id="c")
    assert second.body["gateway"]["cache"] == "miss"
    assert second.body["gateway"]["fallback_used"] is True
    assert len(small.requests) == 4 and len(strong.requests) == 2
    assert service.metrics.snapshot()["fallback_successes_total"] == 2
    assert service.metrics.inflight == 0


async def test_nonretryable_primary_error_skips_retries_but_uses_fallback():
    config = fallback_config()
    config.gateway.max_retries = 3
    small = FakeBackend(
        "small_backend", fail_complete_times=5,
        error_factory=lambda: BackendError("bad request", retryable=False, status_code=502, code="bad_upstream"),
    )
    strong = FakeBackend("strong_backend")
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": strong})
    reply = await service.chat_completion(chat("Extract."), client_id="c")
    assert reply.body["model"] == "backup-small"
    assert reply.body["gateway"]["fallback_used"] is True
    assert len(small.requests) == 1
    assert len(strong.requests) == 1


async def test_all_backends_fail_and_timeout_maps_to_504():
    config = make_config()
    config.gateway.max_retries = 1
    failing = FakeBackend("small_backend", fail_complete_times=100)
    service = GatewayService(config, backends={"small_backend": failing, "strong_backend": FakeBackend("strong_backend")})
    with pytest.raises(GatewayError) as info:
        await service.chat_completion(chat("Extract this."), client_id="c")
    assert info.value.status_code == 503
    assert info.value.code == "all_backends_failed"
    assert info.value.error_type == "server_error"
    assert len(failing.requests) == 2  # one initial attempt + one retry
    assert service.metrics.snapshot()["errors_total"] == 1
    assert service.cache.stats()["entries"] == 0
    assert service.metrics.inflight == 0

    timeout = FakeBackend("small_backend", fail_complete_times=100, error_factory=lambda: BackendTimeout("too slow"))
    service2 = GatewayService(make_config(), backends={"small_backend": timeout, "strong_backend": FakeBackend("strong_backend")})
    with pytest.raises(GatewayError) as timeout_info:
        await service2.chat_completion(chat("Extract this."), client_id="c")
    assert timeout_info.value.status_code == 504
    assert service2.metrics.inflight == 0


async def test_max_tokens_limit_and_n_validation():
    service, backends = service_with_fakes()
    with pytest.raises(BadRequest) as info:
        await service.chat_completion(chat("Extract.", max_tokens=65), client_id="c")
    assert info.value.status_code == 400
    assert info.value.code == "max_tokens_exceeded"
    assert len(backends["small_backend"].requests) == 0
    with pytest.raises(ValueError):
        ChatCompletionRequest(model="auto", messages=[{"role": "user", "content": "hi"}], n=2)
    default = await service.chat_completion(chat("Extract."), client_id="c")
    assert backends["small_backend"].requests[-1].max_tokens == 32
    assert default.body["usage"]["total_tokens"] == 10


async def test_streaming_success_final_usage_cache_and_metrics():
    service, backends = service_with_fakes()
    request = chat("Extract the label.", stream=True)
    reply = await service.chat_completion(request, client_id="c")
    assert reply.body is None and reply.stream is not None
    assert reply.headers["x-gateway-model"] == "fake-small"
    assert reply.headers["x-gateway-cache"] == "miss"
    events = await read_sse(reply)
    assert events[-1] == "[DONE]"
    chunks = events[:-1]
    deltas = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk.get("choices"))
    assert deltas == "answer from fake-small"
    final = chunks[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["usage"] == {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
    assert final["gateway"]["cache"] == "miss"
    assert final["gateway"]["backend_latency_ms"] >= 0
    assert service.metrics.ttft.count == 1
    assert service.metrics.inflight == 0
    assert len(backends["small_backend"].stream_requests) == 1

    cached_reply = await service.chat_completion(request, client_id="c")
    cached_events = await read_sse(cached_reply)
    cached_chunks = cached_events[:-1]
    cached_text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in cached_chunks if chunk.get("choices"))
    assert cached_text == deltas
    assert cached_chunks[-1]["gateway"]["cache"] == "hit"
    assert cached_chunks[-1]["gateway"]["cost_basis"] == "cache_hit"
    assert cached_chunks[-1]["usage"] == final["usage"]
    assert cached_reply.headers["x-gateway-cache"] == "hit"
    assert len(backends["small_backend"].stream_requests) == 1
    assert service.metrics.ttft.count == 1  # cache replay is not a new first-token measurement
    assert service.metrics.inflight == 0
    assert service.metrics.snapshot()["tokens_total"] == {"input": 7, "output": 3}


async def test_streaming_fallback_before_first_token_and_non_cached():
    config = fallback_config()
    config.gateway.max_retries = 1
    small = FakeBackend("small_backend", fail_stream_open_times=5)
    strong = FakeBackend("strong_backend")
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": strong})
    reply = await service.chat_completion(chat("Extract the label.", stream=True), client_id="c")
    assert reply.headers["x-gateway-model"] == "backup-small"
    assert reply.headers["x-gateway-fallback"] == "true"
    events = await read_sse(reply)
    chunks = events[:-1]
    text = "".join(chunk["choices"][0]["delta"].get("content", "") for chunk in chunks if chunk.get("choices"))
    assert text == "answer from backup-small"
    assert chunks[-1]["gateway"]["fallback_used"] is True
    assert chunks[-1]["gateway"]["attempts"] == 3
    assert len(small.stream_requests) == 2
    assert len(strong.stream_requests) == 1
    assert service.cache.stats()["entries"] == 0
    assert service.metrics.inflight == 0
    assert service.metrics.snapshot()["fallback_successes_total"] == 1


async def test_streaming_failure_after_first_chunk_emits_error_without_fallback_or_cache():
    config = fallback_config()
    small = FakeBackend("small_backend", fail_stream_after_chunks=1)
    strong = FakeBackend("strong_backend")
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": strong})
    reply = await service.chat_completion(chat("Extract the label.", stream=True), client_id="c")
    events = await read_sse(reply)
    assert events[-1] == "[DONE]"
    assert isinstance(events[-2], dict) and events[-2]["error"]["type"] == "server_error"
    assert events[-2]["error"]["code"] == "backend_unavailable"
    content_events = [e for e in events if isinstance(e, dict) and e.get("choices")]
    assert len(content_events) >= 1
    assert len(strong.stream_requests) == 0  # cannot transparently switch after bytes were committed
    assert service.cache.stats()["entries"] == 0
    assert service.metrics.inflight == 0
    assert service.metrics.snapshot()["errors_total"] >= 1
    # The semaphore must be released after the interrupted stream.
    assert service._semaphores["small_backend"]._value == small.max_inflight


async def test_backend_concurrency_is_bounded_and_queue_timeout_is_enforced():
    config = make_config()
    config.gateway.queue_timeout_s = 0.02
    config.gateway.max_retries = 0
    backends = {
        "small_backend": FakeBackend("small_backend", max_inflight=1, delay=0.1),
        "strong_backend": FakeBackend("strong_backend"),
    }
    service = GatewayService(config, backends=backends)
    first = asyncio.create_task(service.chat_completion(chat("Extract one."), client_id="c"))
    await asyncio.sleep(0.01)
    with pytest.raises(GatewayError) as info:
        await service.chat_completion(chat("Extract two."), client_id="c")
    assert info.value.status_code == 503
    assert info.value.code == "queue_timeout"
    reply = await first
    assert reply.body["model"] == "fake-small"
    assert backends["small_backend"].max_concurrent == 1
    assert service.metrics.inflight == 0


async def test_concurrent_requests_queue_and_all_succeed():
    config = make_config()
    config.gateway.queue_timeout_s = 2.0
    small = FakeBackend("small_backend", max_inflight=1, delay=0.02)
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": FakeBackend("strong_backend")})
    replies = await asyncio.gather(*[service.chat_completion(chat(f"Extract item {i}"), client_id=f"client-{i}") for i in range(4)])
    assert all(reply.body["choices"][0]["message"]["content"] == "answer from fake-small" for reply in replies)
    assert small.max_concurrent == 1
    assert service.metrics.inflight == 0


async def test_queue_depth_limit_rejects_excess_with_429():
    config = make_config()
    config.gateway.queue_timeout_s = 2.0
    config.gateway.max_retries = 0
    config.backends["small_backend"].max_inflight = 1
    config.backends["small_backend"].max_queue_depth = 1
    small = FakeBackend("small_backend", max_inflight=1, delay=0.08)
    service = GatewayService(config, backends={"small_backend": small, "strong_backend": FakeBackend("strong_backend")})
    first = asyncio.create_task(service.chat_completion(chat("Extract one."), client_id="c1"))
    await asyncio.sleep(0.01)
    second = asyncio.create_task(service.chat_completion(chat("Extract two."), client_id="c2"))
    await asyncio.sleep(0.01)
    with pytest.raises(GatewayError) as info:
        await service.chat_completion(chat("Extract three."), client_id="c3")
    assert info.value.status_code == 429 and info.value.code == "queue_full"
    assert info.value.headers.get("Retry-After") == "1"
    await asyncio.gather(first, second)
    assert small.max_concurrent == 1
    assert service.metrics.inflight == 0
