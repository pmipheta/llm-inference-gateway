"""Gateway orchestration: routing, caching, limits, fallback, streaming, and metrics."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, replace
from typing import Any

from . import __version__
from .backends.base import Backend, BackendRequest, CompletionResult, StreamEvent, UsageData
from .backends.factory import build_backend
from .cache import ResponseCache
from .config import GatewayConfig, TargetSettings, TierSettings
from .errors import (
    BackendError,
    BackendProtocolError,
    BadRequest,
    GatewayError,
    ModelNotFound,
    RateLimitError,
)
from .metrics import MetricsRegistry
from .pricing import CostEstimate, CostEstimator
from .rate_limit import RateLimiter
from .routing import Router, RoutingDecision, build_routers, router_text
from .schemas import ChatCompletionRequest, estimate_tokens

SSE_DONE = b"data: [DONE]\n\n"


def _sse(payload: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8") + b"\n\n"


@dataclass
class GatewayReply:
    body: dict[str, Any] | None
    headers: dict[str, str]
    stream: AsyncIterator[bytes] | None = None
    status_code: int = 200


@dataclass
class _OpenedStream:
    target: TargetSettings
    stream_iter: AsyncIterator[StreamEvent]
    first_event: StreamEvent | None
    started_at: float


class GatewayService:
    """Stateful gateway core, independent from the FastAPI transport layer."""

    def __init__(
        self,
        config: GatewayConfig,
        *,
        backends: dict[str, Backend] | None = None,
        routers: dict[str, Router] | None = None,
        clock: Callable[[], float] = time.perf_counter,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self.config = config
        self.backends: dict[str, Backend] = backends or {
            name: build_backend(name, settings) for name, settings in config.backends.items()
        }
        missing = set(config.backends) - set(self.backends)
        if missing:
            raise ValueError(f"Missing backend implementations: {sorted(missing)}")
        self.routers = routers or build_routers(config)
        self.cache = ResponseCache(ttl_s=config.cache.ttl_s, max_entries=config.cache.max_entries)
        self.rate_limiter = RateLimiter(
            requests_per_minute=config.rate_limit.requests_per_minute,
            burst=config.rate_limit.burst,
        )
        self.metrics = MetricsRegistry()
        self.cost_estimator = CostEstimator(config.pricing)
        self._clock = clock
        self._wall_clock = wall_clock
        self._semaphores: dict[str, asyncio.Semaphore] = {
            name: asyncio.Semaphore(max(1, backend.max_inflight)) for name, backend in self.backends.items()
        }
        self._queued: dict[str, int] = {name: 0 for name in self.backends}
        self._logger = logging.getLogger("llm_gateway")
        self.started_at = wall_clock()

    # ------------------------------------------------------------------ lifecycle
    async def start(self) -> None:
        for backend in self.backends.values():
            await backend.start()

    async def aclose(self) -> None:
        for backend in self.backends.values():
            await backend.aclose()

    def public_models(self) -> list[dict[str, Any]]:
        ids = ["auto", *self.config.tiers.keys(), *(f"route:{name}" for name in self.routers)]
        seen: set[str] = set()
        models: list[dict[str, Any]] = []
        for model_id in ids:
            if model_id in seen:
                continue
            seen.add(model_id)
            models.append({"id": model_id, "object": "model", "owned_by": "llm-inference-gateway"})
        return models

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "service": "llm-inference-gateway",
            "version": __version__,
            "default_policy": self.config.routing.default_policy,
            "tiers": sorted(self.config.tiers),
            "backends": {
                name: {
                    "type": "mock" if getattr(backend, "simulated", False) else "openai_http",
                    "simulated": bool(getattr(backend, "simulated", False)),
                    "max_inflight": backend.max_inflight,
                    "max_queue_depth": self.config.backends[name].max_queue_depth,
                }
                for name, backend in self.backends.items()
            },
        }

    def admin_stats(self) -> dict[str, Any]:
        return {
            "service": "llm-inference-gateway",
            "version": __version__,
            "uptime_s": max(0.0, self._wall_clock() - self.started_at),
            "simulated_backends": sorted(
                name for name, backend in self.backends.items() if getattr(backend, "simulated", False)
            ),
            "metrics": self.metrics.snapshot(),
            "cache": {"enabled": self.config.cache.enabled, **self.cache.stats()},
            "rate_limit": {
                "enabled": self.config.rate_limit.enabled,
                **self.rate_limiter.stats(),
            },
            "routers": [router.describe() for router in self.routers.values()],
            "tiers": {
                name: {
                    "primary": tier.primary.model_dump(),
                    "fallback": tier.fallback.model_dump() if tier.fallback else None,
                }
                for name, tier in self.config.tiers.items()
            },
        }

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _new_id(prefix: str, length: int = 24) -> str:
        return f"{prefix}{uuid.uuid4().hex[:length]}"

    def _route(self, requested_model: str, text: str) -> RoutingDecision:
        if requested_model in ("auto", "gateway"):
            router = self.routers[self.config.routing.default_policy]
            return router.route(text)
        if requested_model.startswith("route:"):
            name = requested_model.split(":", 1)[1]
            if name not in self.routers:
                raise ModelNotFound(requested_model)
            return self.routers[name].route(text)
        if requested_model in self.config.tiers:
            return RoutingDecision(requested_model, "explicit", f"explicit tier alias {requested_model!r}")
        raise ModelNotFound(requested_model)

    def _resolve_max_tokens(self, request: ChatCompletionRequest) -> int:
        max_tokens = request.max_tokens if request.max_tokens is not None else self.config.gateway.default_max_tokens
        if max_tokens > self.config.gateway.max_tokens_limit:
            raise BadRequest(
                f"max_tokens={max_tokens} exceeds this gateway's limit of {self.config.gateway.max_tokens_limit}",
                code="max_tokens_exceeded",
            )
        return max_tokens

    def _enforce_rate_limit(self, client_id: str) -> None:
        if not self.config.rate_limit.enabled:
            return
        decision = self.rate_limiter.check(client_id)
        if not decision.allowed:
            self.metrics.record_rate_limited()
            raise RateLimitError(
                f"Rate limit exceeded: {decision.limit} requests per minute. Retry after {decision.retry_after_s:.2f}s.",
                decision.retry_after_s,
            )

    @staticmethod
    def _normalize_usage(usage: UsageData | None, messages: list[dict[str, str]], content: str) -> UsageData:
        if usage is None:
            prompt_est = sum(estimate_tokens(message.get("content", "")) for message in messages)
            return UsageData.make(prompt_est, estimate_tokens(content), estimated=True)
        prompt_tokens = max(0, int(usage.prompt_tokens))
        completion_tokens = max(0, int(usage.completion_tokens))
        total_tokens = max(prompt_tokens + completion_tokens, int(usage.total_tokens))
        return UsageData(prompt_tokens, completion_tokens, total_tokens, usage.estimated)

    def _cache_eligible(self, request: ChatCompletionRequest, bypass_cache: bool) -> bool:
        if not self.config.cache.enabled or bypass_cache:
            return False
        return any(abs(request.temperature - value) <= 1e-9 for value in self.config.cache.cache_temperatures)

    @staticmethod
    def _cache_key(
        *,
        client_scope: str,
        actual_model: str,
        messages: list[dict[str, str]],
        request: ChatCompletionRequest,
        max_tokens: int,
    ) -> str:
        payload = {
            "cache_version": 1,
            "client_scope": client_scope,
            "actual_model": actual_model,
            "messages": messages,
            "temperature": float(request.temperature),
            "top_p": float(request.top_p),
            "max_tokens": max_tokens,
            "stop": request.stop_list(),
            "seed": request.seed,
        }
        canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _headers(
        self,
        *,
        trace_id: str,
        decision: RoutingDecision,
        actual_model: str,
        cache_status: str,
        fallback_used: bool,
    ) -> dict[str, str]:
        return {
            "x-request-id": trace_id,
            "x-gateway-policy": decision.policy,
            "x-gateway-tier": decision.tier,
            "x-gateway-model": actual_model,
            "x-gateway-cache": cache_status,
            "x-gateway-fallback": str(bool(fallback_used)).lower(),
        }

    def _gateway_meta(
        self,
        *,
        requested_model: str,
        decision: RoutingDecision,
        actual_model: str,
        cache_status: str,
        fallback_used: bool,
        fallback_from_model: str | None,
        attempts: int,
        usage: UsageData,
        cost: CostEstimate,
        latency_s: float,
        backend_elapsed_s: float,
    ) -> dict[str, Any]:
        return {
            "requested_model": requested_model,
            "policy": decision.policy,
            "tier": decision.tier,
            "route_reason": decision.reason,
            "route_metadata": decision.metadata,
            "actual_model": actual_model,
            "cache": cache_status,
            "fallback_used": bool(fallback_used),
            "fallback_from_model": fallback_from_model,
            "attempts": attempts,
            "usage_estimated": bool(usage.estimated),
            "estimated_cost_usd": cost.amount,
            "cost_currency": cost.currency,
            "cost_basis": cost.basis,
            "latency_ms": round(max(0.0, latency_s) * 1000.0, 3),
            "backend_latency_ms": round(max(0.0, backend_elapsed_s) * 1000.0, 3),
        }

    def _log_request(self, fields: dict[str, Any]) -> None:
        if self.config.gateway.log_requests:
            self._logger.info(json.dumps({"event": "request_complete", **fields}, separators=(",", ":"), ensure_ascii=False))

    # ------------------------------------------------------------------ backend slots and calls
    async def _acquire_slot(self, backend_name: str) -> None:
        semaphore = self._semaphores[backend_name]
        queue_limit = self.config.backends[backend_name].max_queue_depth
        if queue_limit is not None and semaphore.locked() and self._queued[backend_name] >= queue_limit:
            raise GatewayError(
                f"Backend {backend_name!r} is busy and its admission queue is full. Retry shortly.",
                status_code=429,
                error_type="rate_limit_error",
                code="queue_full",
                retryable=True,
                headers={"Retry-After": "1"},
            )
        self._queued[backend_name] += 1
        try:
            async with asyncio.timeout(self.config.gateway.queue_timeout_s):
                await semaphore.acquire()
        except TimeoutError as exc:
            raise GatewayError(
                f"Timed out waiting for capacity on backend {backend_name!r}",
                status_code=503,
                error_type="server_error",
                code="queue_timeout",
                retryable=True,
                headers={"Retry-After": "1"},
            ) from exc
        finally:
            self._queued[backend_name] -= 1

    def _release_slot(self, backend_name: str) -> None:
        self._semaphores[backend_name].release()

    async def _complete_target(self, target: TargetSettings, params: BackendRequest) -> tuple[CompletionResult, float]:
        await self._acquire_slot(target.backend)
        started = self._clock()
        try:
            result = await self.backends[target.backend].complete(replace(params, model=target.model))
            return result, max(0.0, self._clock() - started)
        except TypeError as exc:
            # A badly behaved test double could return the wrong shape; normalize as a backend error.
            raise BackendProtocolError(f"Backend {target.backend!r} returned an invalid result") from exc
        finally:
            self._release_slot(target.backend)

    async def _complete_with_fallback(
        self, tier: TierSettings, params: BackendRequest, *, tier_name: str, trace_id: str
    ) -> tuple[CompletionResult, TargetSettings, bool, int, float]:
        targets: list[tuple[TargetSettings, bool]] = [(tier.primary, False)]
        if tier.fallback is not None and tier.fallback != tier.primary:
            targets.append((tier.fallback, True))
        last_error: BackendError | None = None
        attempts = 0
        for target, is_fallback in targets:
            for attempt_index in range(self.config.gateway.max_retries + 1):
                attempts += 1
                try:
                    result, elapsed = await self._complete_target(target, params)
                    return result, target, is_fallback, attempts, elapsed
                except GatewayError:
                    raise
                except BackendError as exc:
                    last_error = exc
                    self._logger.warning(
                        json.dumps(
                            {
                                "event": "backend_attempt_failed",
                                "trace_id": trace_id,
                                "tier": tier_name,
                                "backend": target.backend,
                                "target_model": target.model,
                                "fallback": is_fallback,
                                "attempt": attempt_index + 1,
                                "code": exc.code,
                                "retryable": exc.retryable,
                                "message": exc.message[:200],
                            }
                        )
                    )
                    if not exc.retryable:
                        break
                    if attempt_index < self.config.gateway.max_retries:
                        await asyncio.sleep(self.config.gateway.retry_backoff_s * (2**attempt_index))
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # defensive isolation from a broken adapter
                    self._logger.exception("Unexpected backend exception")
                    last_error = BackendError(
                        f"Unexpected backend error: {type(exc).__name__}",
                        retryable=False,
                        status_code=502,
                        code="backend_internal_error",
                    )
                    break
            # Continue to the fallback target after this target's attempts are exhausted.
        raise self._final_backend_error(last_error, tier_name)

    @staticmethod
    def _final_backend_error(last_error: BackendError | None, tier_name: str) -> GatewayError:
        if last_error is None:
            return GatewayError("No backend target was configured", status_code=500, code="no_backend_target")
        status = last_error.status_code if last_error.status_code in (400, 429, 502, 503, 504) else 502
        error_type = "invalid_request_error" if status == 400 else "server_error"
        code = last_error.code if status == 400 else "all_backends_failed"
        message = f"All backend attempts failed for tier {tier_name!r}: {last_error.message}"
        return GatewayError(message, status_code=status, error_type=error_type, code=code, retryable=True)

    async def _open_stream_target(self, target: TargetSettings, params: BackendRequest) -> _OpenedStream:
        await self._acquire_slot(target.backend)
        backend = self.backends[target.backend]
        stream_iter = backend.stream(replace(params, model=target.model))
        started = self._clock()
        try:
            first_event = await stream_iter.__anext__()
        except StopAsyncIteration as exc:
            self._release_slot(target.backend)
            await self._safe_close_stream(stream_iter)
            raise BackendProtocolError(f"Backend {target.backend!r} returned an empty stream") from exc
        except BaseException as exc:
            self._release_slot(target.backend)
            await self._safe_close_stream(stream_iter)
            if isinstance(exc, (BackendError, asyncio.CancelledError, KeyboardInterrupt)):
                raise
            raise BackendError(
                f"Unexpected stream error from backend {target.backend!r}: {type(exc).__name__}",
                retryable=False,
                status_code=502,
                code="backend_internal_error",
            ) from exc
        return _OpenedStream(target=target, stream_iter=stream_iter, first_event=first_event, started_at=started)

    @staticmethod
    async def _safe_close_stream(stream_iter: AsyncIterator[StreamEvent]) -> None:
        close = getattr(stream_iter, "aclose", None)
        if close is None:
            return
        try:
            await close()
        except Exception:
            pass

    async def _open_stream_with_fallback(
        self, tier: TierSettings, params: BackendRequest, *, tier_name: str, trace_id: str
    ) -> tuple[_OpenedStream, bool, int]:
        targets: list[tuple[TargetSettings, bool]] = [(tier.primary, False)]
        if tier.fallback is not None and tier.fallback != tier.primary:
            targets.append((tier.fallback, True))
        last_error: BackendError | None = None
        attempts = 0
        for target, is_fallback in targets:
            for attempt_index in range(self.config.gateway.max_retries + 1):
                attempts += 1
                try:
                    opened = await self._open_stream_target(target, params)
                    return opened, is_fallback, attempts
                except GatewayError:
                    raise
                except BackendError as exc:
                    last_error = exc
                    self._logger.warning(
                        json.dumps(
                            {
                                "event": "backend_stream_open_failed",
                                "trace_id": trace_id,
                                "tier": tier_name,
                                "backend": target.backend,
                                "target_model": target.model,
                                "fallback": is_fallback,
                                "attempt": attempt_index + 1,
                                "code": exc.code,
                                "retryable": exc.retryable,
                            }
                        )
                    )
                    if not exc.retryable:
                        break
                    if attempt_index < self.config.gateway.max_retries:
                        await asyncio.sleep(self.config.gateway.retry_backoff_s * (2**attempt_index))
        raise self._final_backend_error(last_error, tier_name)

    # ------------------------------------------------------------------ main entry point
    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        *,
        client_id: str,
        trace_id: str | None = None,
        bypass_cache: bool = False,
    ) -> GatewayReply:
        started = self._clock()
        trace_id = trace_id or self._new_id("gw-", 16)
        completion_id = self._new_id("chatcmpl-")
        created = int(self._wall_clock())
        self.metrics.inflight_started()
        handed_off = False
        decision: RoutingDecision | None = None
        actual_model = "unknown"
        try:
            self._enforce_rate_limit(client_id)
            messages = [message.model_dump() for message in request.messages]
            text = router_text(messages)
            decision = self._route(request.model, text)
            max_tokens = self._resolve_max_tokens(request)
            tier = self.config.tiers[decision.tier]
            params = BackendRequest(
                model=tier.primary.model,
                messages=messages,
                temperature=request.temperature,
                top_p=request.top_p,
                max_tokens=max_tokens,
                stop=request.stop_list(),
                seed=request.seed,
                stream_options=request.stream_options,
            )
            primary_model = tier.primary.model
            cache_eligible = self._cache_eligible(request, bypass_cache)
            scope = hashlib.sha256(client_id.encode("utf-8")).hexdigest()[:24]
            cache_key = self._cache_key(
                client_scope=scope,
                actual_model=primary_model,
                messages=messages,
                request=request,
                max_tokens=max_tokens,
            )

            payload: dict[str, Any] | None = None
            cache_status: str
            if not self.config.cache.enabled:
                cache_status = "disabled"
                self.metrics.record_cache_lookup("disabled")
            elif not cache_eligible:
                cache_status = "bypass"
                self.metrics.record_cache_lookup("bypass")
            else:
                payload = self.cache.get(cache_key)
                cache_status = "hit" if payload is not None else "miss"
                self.metrics.record_cache_lookup(cache_status)

            if payload is not None:
                usage = UsageData(
                    prompt_tokens=int(payload["usage"]["prompt_tokens"]),
                    completion_tokens=int(payload["usage"]["completion_tokens"]),
                    total_tokens=int(payload["usage"]["total_tokens"]),
                    estimated=bool(payload.get("usage_estimated", False)),
                )
                actual_model = str(payload["actual_model"])
                cost = CostEstimate(0.0, self.cost_estimator.currency, "cache_hit")
                latency = self._clock() - started
                meta = self._gateway_meta(
                    requested_model=request.model,
                    decision=decision,
                    actual_model=actual_model,
                    cache_status="hit",
                    fallback_used=False,
                    fallback_from_model=None,
                    attempts=0,
                    usage=usage,
                    cost=cost,
                    latency_s=latency,
                    backend_elapsed_s=0.0,
                )
                headers = self._headers(
                    trace_id=trace_id, decision=decision, actual_model=actual_model,
                    cache_status="hit", fallback_used=False,
                )
                self.metrics.record_success(
                    tier=decision.tier, model=actual_model, latency_s=latency, usage=usage,
                    cost_usd=0.0, fallback_used=False, cache_hit=True, account_usage=False,
                )
                if request.stream:
                    handed_off = True
                    generator = self._cached_stream(
                        completion_id=completion_id, created=created, content=str(payload["content"]),
                        finish_reason=str(payload.get("finish_reason") or "stop"),
                        usage=usage, meta=meta,
                    )
                    return GatewayReply(body=None, headers=headers, stream=generator)
                body = {
                    "id": completion_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": actual_model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": str(payload["content"])},
                            "finish_reason": str(payload.get("finish_reason") or "stop"),
                        }
                    ],
                    "usage": usage.as_dict(),
                    "gateway": meta,
                }
                self._log_request({**meta, "trace_id": trace_id, "status": "ok"})
                return GatewayReply(body=body, headers=headers)

            if request.stream:
                opened, fallback_used, attempts = await self._open_stream_with_fallback(
                    tier, params, tier_name=decision.tier, trace_id=trace_id
                )
                actual_model = opened.target.model
                fallback_from = primary_model if fallback_used else None
                headers = self._headers(
                    trace_id=trace_id, decision=decision, actual_model=actual_model,
                    cache_status=cache_status, fallback_used=fallback_used,
                )
                handed_off = True
                generator = self._stream_miss(
                    started=started, trace_id=trace_id, completion_id=completion_id, created=created,
                    decision=decision, requested_model=request.model, tier=decision.tier,
                    opened=opened, fallback_used=fallback_used, fallback_from=fallback_from,
                    attempts=attempts, usage_messages=messages, cache_key=cache_key,
                    cache_eligible=cache_eligible, cache_status=cache_status,
                )
                return GatewayReply(body=None, headers=headers, stream=generator)

            result, target, fallback_used, attempts, backend_elapsed = await self._complete_with_fallback(
                tier, params, tier_name=decision.tier, trace_id=trace_id
            )
            actual_model = target.model
            usage = self._normalize_usage(result.usage, messages, result.content)
            cost = self.cost_estimator.estimate(actual_model, usage, backend_elapsed)
            latency = self._clock() - started
            meta = self._gateway_meta(
                requested_model=request.model,
                decision=decision,
                actual_model=actual_model,
                cache_status=cache_status,
                fallback_used=fallback_used,
                fallback_from_model=primary_model if fallback_used else None,
                attempts=attempts,
                usage=usage,
                cost=cost,
                latency_s=latency,
                backend_elapsed_s=backend_elapsed,
            )
            if cache_eligible and not fallback_used:
                self.cache.set(
                    cache_key,
                    {
                        "content": result.content,
                        "finish_reason": result.finish_reason or "stop",
                        "usage": usage.as_dict(),
                        "usage_estimated": usage.estimated,
                        "actual_model": actual_model,
                    },
                )
            headers = self._headers(
                trace_id=trace_id, decision=decision, actual_model=actual_model,
                cache_status=cache_status, fallback_used=fallback_used,
            )
            body = {
                "id": completion_id,
                "object": "chat.completion",
                "created": created,
                "model": actual_model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": result.content},
                        "finish_reason": result.finish_reason or "stop",
                    }
                ],
                "usage": usage.as_dict(),
                "gateway": meta,
            }
            self.metrics.record_success(
                tier=decision.tier, model=actual_model, latency_s=latency, usage=usage,
                cost_usd=cost.amount, fallback_used=fallback_used, cache_hit=False,
            )
            self._log_request({**meta, "trace_id": trace_id, "status": "ok"})
            return GatewayReply(body=body, headers=headers)

        except asyncio.CancelledError:
            raise
        except GatewayError as exc:
            latency = self._clock() - started
            self.metrics.record_failure(
                code=exc.code,
                route=decision.tier if decision else "unknown",
                model=actual_model,
                latency_s=latency,
            )
            self._logger.warning(
                json.dumps(
                    {
                        "event": "request_failed",
                        "trace_id": trace_id,
                        "code": exc.code,
                        "status": exc.status_code,
                        "latency_ms": round(latency * 1000, 2),
                    }
                )
            )
            raise
        finally:
            if not handed_off:
                self.metrics.inflight_finished()

    # ------------------------------------------------------------------ streaming generators
    async def _cached_stream(
        self,
        *,
        completion_id: str,
        created: int,
        content: str,
        finish_reason: str,
        usage: UsageData,
        meta: dict[str, Any],
    ) -> AsyncIterator[bytes]:
        # Metrics were recorded by chat_completion for cache hits. This generator emits bytes only.
        model = str(meta["actual_model"])
        try:
            if content:
                chunk = {
                    "id": completion_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
                }
                yield _sse(chunk)
            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": usage.as_dict(),
                "gateway": meta,
            }
            yield _sse(final)
            yield SSE_DONE
        finally:
            self.metrics.inflight_finished()

    async def _stream_miss(
        self,
        *,
        started: float,
        trace_id: str,
        completion_id: str,
        created: int,
        decision: RoutingDecision,
        requested_model: str,
        tier: str,
        opened: _OpenedStream,
        fallback_used: bool,
        fallback_from: str | None,
        attempts: int,
        usage_messages: list[dict[str, str]],
        cache_key: str,
        cache_eligible: bool,
        cache_status: str,
    ) -> AsyncIterator[bytes]:
        model = opened.target.model
        content_parts: list[str] = []
        usage: UsageData | None = None
        finish_reason = "stop"
        ttft: float | None = None
        try:
            first: StreamEvent | None = opened.first_event
            while True:
                if first is not None:
                    event = first
                    first = None
                else:
                    try:
                        event = await opened.stream_iter.__anext__()
                    except StopAsyncIteration:
                        break
                if event.usage is not None:
                    usage = event.usage
                if event.finish_reason is not None:
                    finish_reason = event.finish_reason
                if event.content:
                    if ttft is None:
                        ttft = max(0.0, self._clock() - started)
                    content_parts.append(event.content)
                    chunk = {
                        "id": completion_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model,
                        "choices": [{"index": 0, "delta": {"content": event.content}, "finish_reason": None}],
                    }
                    yield _sse(chunk)
            content = "".join(content_parts)
            usage = self._normalize_usage(usage, usage_messages, content)
            latency = max(0.0, self._clock() - started)
            backend_elapsed = max(0.0, self._clock() - opened.started_at)
            cost = self.cost_estimator.estimate(model, usage, backend_elapsed)
            meta = self._gateway_meta(
                requested_model=requested_model,
                decision=decision,
                actual_model=model,
                cache_status=cache_status,
                fallback_used=fallback_used,
                fallback_from_model=fallback_from,
                attempts=attempts,
                usage=usage,
                cost=cost,
                latency_s=latency,
                backend_elapsed_s=backend_elapsed,
            )
            if cache_eligible and not fallback_used:
                self.cache.set(
                    cache_key,
                    {
                        "content": content,
                        "finish_reason": finish_reason or "stop",
                        "usage": usage.as_dict(),
                        "usage_estimated": usage.estimated,
                        "actual_model": model,
                    },
                )
            self.metrics.record_success(
                tier=tier, model=model, latency_s=latency, usage=usage,
                cost_usd=cost.amount, fallback_used=fallback_used, cache_hit=False, ttft_s=ttft,
            )
            self._log_request({**meta, "trace_id": trace_id, "status": "ok", "ttft_ms": round(ttft * 1000, 2) if ttft is not None else None})
            final = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason or "stop"}],
                "usage": usage.as_dict(),
                "gateway": meta,
            }
            yield _sse(final)
            yield SSE_DONE
        except (asyncio.CancelledError, GeneratorExit):
            raise
        except BackendError as exc:
            latency = max(0.0, self._clock() - started)
            self.metrics.record_failure(code=exc.code, route=tier, model=model, latency_s=latency)
            self._logger.warning(
                json.dumps(
                    {
                        "event": "stream_interrupted",
                        "trace_id": trace_id,
                        "tier": tier,
                        "model": model,
                        "code": exc.code,
                        "latency_ms": round(latency * 1000, 2),
                    }
                )
            )
            error_payload = {
                "error": {
                    "message": "The response stream was interrupted after it started; the partial answer is incomplete.",
                    "type": "server_error",
                    "code": exc.code,
                }
            }
            yield _sse(error_payload)
            yield SSE_DONE
        except Exception:  # keep the connection well-formed for unexpected generator failures
            latency = max(0.0, self._clock() - started)
            self._logger.exception("Unexpected streaming failure")
            self.metrics.record_failure(code="stream_internal_error", route=tier, model=model, latency_s=latency)
            yield _sse(
                {
                    "error": {
                        "message": "The response stream failed unexpectedly and is incomplete.",
                        "type": "server_error",
                        "code": "stream_internal_error",
                    }
                }
            )
            yield SSE_DONE
        finally:
            await self._safe_close_stream(opened.stream_iter)
            self._release_slot(opened.target.backend)
            self.metrics.inflight_finished()
