"""HTTP adapter for OpenAI-compatible chat-completions servers."""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import httpx

from ..errors import BackendError, BackendProtocolError, BackendTimeout, BackendUnavailable
from ..schemas import estimate_tokens
from .base import Backend, BackendRequest, CompletionResult, StreamEvent, UsageData


def _usage_from_payload(payload: Any) -> UsageData | None:
    if not isinstance(payload, dict):
        return None
    prompt = payload.get("prompt_tokens", 0)
    completion = payload.get("completion_tokens", 0)
    try:
        prompt_i, completion_i = max(0, int(prompt)), max(0, int(completion))
    except (TypeError, ValueError):
        return None
    total = payload.get("total_tokens", prompt_i + completion_i)
    try:
        total_i = max(prompt_i + completion_i, int(total))
    except (TypeError, ValueError):
        total_i = prompt_i + completion_i
    return UsageData(prompt_i, completion_i, total_i, False)


def _http_error(status_code: int, detail: str) -> BackendError:
    snippet = " ".join(detail.split())[:300]
    if status_code in (408, 429) or status_code >= 500:
        if status_code == 504:
            return BackendTimeout(f"Upstream HTTP 504: {snippet}", upstream_status=504)
        return BackendUnavailable(f"Upstream HTTP {status_code}: {snippet}", upstream_status=status_code)
    return BackendError(
        f"Upstream rejected the request with HTTP {status_code}: {snippet}",
        retryable=False,
        status_code=400 if status_code in (400, 422) else 502,
        code="upstream_rejected" if status_code in (400, 422) else "upstream_http_error",
        upstream_status=status_code,
    )


class OpenAIHTTPBackend(Backend):
    """Talks to vLLM, llama.cpp server, LM Studio, Ollama /v1, or a hosted API."""

    def __init__(
        self,
        name: str,
        *,
        base_url: str,
        api_key_env: str | None = None,
        timeout_s: float = 120.0,
        max_inflight: int = 8,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        super().__init__()
        self.name = name
        self.max_inflight = max_inflight
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.simulated = False
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if api_key_env:
            token = os.environ.get(api_key_env)
            if not token:
                raise ValueError(f"Environment variable {api_key_env!r} is required for backend {name!r}")
            headers["Authorization"] = f"Bearer {token}"
        timeout = httpx.Timeout(timeout_s, connect=min(10.0, timeout_s), pool=min(10.0, timeout_s))
        limits = httpx.Limits(max_connections=max_inflight * 2 + 4, max_keepalive_connections=max_inflight + 2)
        self._client = httpx.AsyncClient(headers=headers, timeout=timeout, limits=limits, transport=transport)

    @property
    def endpoint(self) -> str:
        return f"{self.base_url}/chat/completions"

    def _payload(self, request: BackendRequest, *, stream: bool) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": request.model,
            "messages": request.messages,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "max_tokens": request.max_tokens,
            "stream": stream,
        }
        if request.stop:
            payload["stop"] = request.stop
        if request.seed is not None:
            payload["seed"] = request.seed
        if stream and request.stream_options:
            payload["stream_options"] = request.stream_options
        return payload

    async def complete(self, request: BackendRequest) -> CompletionResult:
        try:
            async with asyncio.timeout(self.timeout_s):
                response = await self._client.post(self.endpoint, json=self._payload(request, stream=False))
        except httpx.TimeoutException as exc:
            raise BackendTimeout(f"Backend {self.name!r} timed out after {self.timeout_s}s") from exc
        except TimeoutError as exc:
            raise BackendTimeout(f"Backend {self.name!r} exceeded the total timeout") from exc
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Could not reach backend {self.name!r}: {type(exc).__name__}") from exc

        if response.status_code >= 400:
            raise _http_error(response.status_code, response.text)
        try:
            data = response.json()
            choice = data["choices"][0]
            message = choice.get("message") or {}
            content = message.get("content")
            if content is None and isinstance(choice.get("text"), str):
                content = choice["text"]
            if not isinstance(content, str):
                raise TypeError("missing text content")
            usage = _usage_from_payload(data.get("usage"))
            finished = str(choice.get("finish_reason") or "stop")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise BackendProtocolError(f"Backend {self.name!r} returned an unexpected response shape") from exc
        if usage is None:
            prompt_est = sum(estimate_tokens(m.get("content", "")) for m in request.messages)
            usage = UsageData.make(prompt_est, estimate_tokens(content), estimated=True)
        return CompletionResult(content=content, finish_reason=finished, usage=usage)

    async def stream(self, request: BackendRequest) -> AsyncIterator[StreamEvent]:
        payload = self._payload(request, stream=True)
        finish_reason: str | None = None
        emitted_usage: UsageData | None = None
        try:
            async with self._client.stream("POST", self.endpoint, json=payload) as response:
                if response.status_code >= 400:
                    detail = (await response.aread()).decode("utf-8", errors="replace")
                    raise _http_error(response.status_code, detail)
                async for line in response.aiter_lines():
                    if not line or line.startswith(":") or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        raise BackendProtocolError(f"Backend {self.name!r} sent malformed SSE JSON") from exc
                    if not isinstance(chunk, dict):
                        raise BackendProtocolError(f"Backend {self.name!r} sent a non-object SSE chunk")
                    if chunk.get("error"):
                        err = chunk["error"]
                        message = err.get("message", str(err)) if isinstance(err, dict) else str(err)
                        raise BackendError(
                            f"Backend {self.name!r} stream error: {str(message)[:300]}",
                            retryable=True,
                            code="upstream_stream_error",
                        )
                    usage = _usage_from_payload(chunk.get("usage"))
                    if usage is not None:
                        emitted_usage = usage
                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    choice = choices[0] or {}
                    delta = choice.get("delta") or {}
                    content = delta.get("content") if isinstance(delta, dict) else None
                    if choice.get("finish_reason") is not None:
                        finish_reason = str(choice["finish_reason"])
                    if isinstance(content, str) and content:
                        yield StreamEvent(content=content)
        except (BackendTimeout, BackendProtocolError, BackendUnavailable, BackendError):
            raise
        except httpx.TimeoutException as exc:
            raise BackendTimeout(f"Backend {self.name!r} timed out while streaming") from exc
        except httpx.HTTPError as exc:
            raise BackendUnavailable(f"Backend {self.name!r} stream interrupted: {type(exc).__name__}") from exc
        if emitted_usage is not None:
            yield StreamEvent(usage=emitted_usage)
        if finish_reason is not None:
            yield StreamEvent(finish_reason=finish_reason)

    async def aclose(self) -> None:
        await self._client.aclose()
