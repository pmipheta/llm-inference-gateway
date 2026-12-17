"""Small synchronous client for the existing OpenAI-compatible gateway."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx


class ModelClientError(RuntimeError):
    pass


@dataclass
class ModelReply:
    text: str
    model: str
    tier: str
    latency_ms: float
    usage: dict[str, int] = field(default_factory=dict)
    gateway: dict[str, Any] = field(default_factory=dict)


class ModelClient(Protocol):
    def complete(
        self, messages: list[dict[str, str]], tier: str, *, max_tokens: int = 512, temperature: float = 0.0
    ) -> ModelReply: ...


class GatewayModelClient:
    """Calls the existing gateway with an explicit tier and cache bypassed for agent steps."""

    def __init__(self, base_url: str = "http://127.0.0.1:8000", timeout_s: float = 240.0, api_key: str | None = None):
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.api_key = api_key

    def complete(
        self, messages: list[dict[str, str]], tier: str, *, max_tokens: int = 512, temperature: float = 0.0
    ) -> ModelReply:
        headers = {"x-gateway-no-cache": "true", "x-client-id": "agent-layer"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": tier,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        started = time.perf_counter()
        try:
            response = httpx.post(
                self.base_url + "/v1/chat/completions", json=payload, headers=headers, timeout=self.timeout_s
            )
        except httpx.HTTPError as exc:
            raise ModelClientError(f"gateway request failed: {exc}") from exc
        elapsed = (time.perf_counter() - started) * 1000
        if response.status_code != 200:
            raise ModelClientError(f"gateway HTTP {response.status_code}: {response.text[:1000]}")
        try:
            data = response.json()
            choice = data["choices"][0]
            text = choice["message"].get("content") or ""
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelClientError(f"unexpected gateway response: {response.text[:1000]}") from exc
        gateway = data.get("gateway") or {}
        return ModelReply(
            text=str(text),
            model=str(data.get("model") or gateway.get("actual_model") or tier),
            tier=str(gateway.get("tier") or tier),
            latency_ms=float(gateway.get("backend_latency_ms") or elapsed),
            usage={k: int(v) for k, v in (data.get("usage") or {}).items() if isinstance(v, (int, float))},
            gateway=gateway,
        )
