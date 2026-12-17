"""Strong-only quality config and API contract tests."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from llm_gateway.app import create_app
from llm_gateway.config import load_gateway_config
from llm_gateway.routing.policies import build_routers

ROOT = Path(__file__).resolve().parents[1]


def test_strong_only_config_has_only_strong_tier_and_backend():
    config = load_gateway_config(ROOT / "configs" / "vulkan-strong-only.yaml")
    assert list(config.tiers) == ["strong"]
    assert list(config.backends) == ["vulkan-strong"]
    assert config.backends["vulkan-strong"].openai.base_url == "http://127.0.0.1:8003/v1"
    assert config.tiers["strong"].primary.model == "qwen-strong"
    assert config.routing.default_policy == "always_strong"
    assert list(config.routing.policies) == ["always_strong"]


def test_strong_only_router_always_returns_strong():
    config = load_gateway_config(ROOT / "configs" / "vulkan-strong-only.yaml")
    routers = build_routers(config)
    decision = routers["always_strong"].route("any prompt")
    assert decision.tier == "strong"
    assert decision.policy == "always_strong"


def test_strong_only_gateway_exposes_only_auto_strong_and_constant_route():
    config = load_gateway_config(ROOT / "configs" / "vulkan-strong-only.yaml")
    with TestClient(create_app(config)) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["tiers"] == ["strong"]
        assert health.json()["default_policy"] == "always_strong"
        ids = {item["id"] for item in client.get("/v1/models").json()["data"]}
        assert ids == {"auto", "strong", "route:always_strong"}
