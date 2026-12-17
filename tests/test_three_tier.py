"""Tests for the Option B three-tier gateway configuration (small / medium / strong)."""

from __future__ import annotations

from pathlib import Path

import pytest
from conftest import FakeBackend, make_config
from pydantic import ValidationError

from llm_gateway.config import load_gateway_config
from llm_gateway.schemas import ChatCompletionRequest
from llm_gateway.service import GatewayService

ROOT = Path(__file__).resolve().parents[1]


def three_tier_config():
    return make_config(
        backends={
            "small_backend": {"type": "mock", "max_inflight": 4},
            "medium_backend": {"type": "mock", "max_inflight": 4},
            "strong_backend": {"type": "mock", "max_inflight": 4},
        },
        tiers={
            "small": {"primary": {"backend": "small_backend", "model": "fake-small"}, "fallback": None},
            "medium": {"primary": {"backend": "medium_backend", "model": "fake-medium"}, "fallback": None},
            "strong": {"primary": {"backend": "strong_backend", "model": "fake-strong"}, "fallback": None},
        },
        routing={
            "default_policy": "rules",
            "policies": {
                "rules": {
                    "type": "rules",
                    "default_tier": "strong",
                    "rules": [
                        {"name": "extract", "tier": "small", "patterns": ["Return only the JSON object"]},
                        {"name": "classify", "tier": "medium", "patterns": ["Classify the customer message"]},
                    ],
                },
                "always_small": {"type": "constant", "tier": "small"},
                "always_medium": {"type": "constant", "tier": "medium"},
                "always_strong": {"type": "constant", "tier": "strong"},
            },
        },
    )


def chat(content: str, model: str = "auto") -> ChatCompletionRequest:
    return ChatCompletionRequest(model=model, messages=[{"role": "user", "content": content}])


async def test_three_tier_rules_and_explicit_aliases_route_correctly():
    config = three_tier_config()
    backends = {
        "small_backend": FakeBackend("small_backend"),
        "medium_backend": FakeBackend("medium_backend"),
        "strong_backend": FakeBackend("strong_backend"),
    }
    service = GatewayService(config, backends=backends)
    assert service.health()["tiers"] == ["medium", "small", "strong"]
    ids = {entry["id"] for entry in service.public_models()}
    assert {"auto", "small", "medium", "strong", "route:always_medium"} <= ids

    extraction = await service.chat_completion(chat("Extract the fields. Return only the JSON object."), client_id="c1")
    assert extraction.body["model"] == "fake-small"
    assert extraction.body["gateway"]["tier"] == "small"

    classification = await service.chat_completion(chat("Classify the customer message as billing or technical."), client_id="c2")
    assert classification.body["model"] == "fake-medium"
    assert classification.body["gateway"]["tier"] == "medium"
    assert classification.body["gateway"]["route_reason"] == "rule:classify"

    reasoning = await service.chat_completion(chat("Prove whether this scheduling problem is feasible."), client_id="c3")
    assert reasoning.body["model"] == "fake-strong"
    assert reasoning.body["gateway"]["tier"] == "strong"
    assert reasoning.body["gateway"]["route_reason"] == "rule:default"

    explicit = await service.chat_completion(chat("Hello", model="medium"), client_id="c4")
    assert explicit.body["model"] == "fake-medium"
    assert explicit.body["gateway"]["policy"] == "explicit"
    forced = await service.chat_completion(chat("Extract something", model="route:always_medium"), client_id="c5")
    assert forced.body["model"] == "fake-medium"
    assert len(backends["small_backend"].requests) == 1
    assert len(backends["medium_backend"].requests) == 3
    assert len(backends["strong_backend"].requests) == 1
    assert service.metrics.inflight == 0


def test_option_b_vulkan_config_is_valid_and_has_three_backends_and_tiers():
    config = load_gateway_config(ROOT / "configs" / "vulkan.yaml")
    assert list(config.tiers) == ["small", "medium", "strong"]
    assert config.tiers["small"].primary.model == "qwen-small"
    assert config.tiers["medium"].primary.model == "qwen-medium"
    assert config.tiers["strong"].primary.model == "qwen-strong"
    assert config.tiers["small"].primary.backend == "vulkan-small"
    assert config.tiers["medium"].primary.backend == "vulkan-medium"
    assert config.tiers["strong"].primary.backend == "vulkan-strong"
    urls = {name: backend.openai.base_url for name, backend in config.backends.items()}
    assert urls == {
        "vulkan-small": "http://127.0.0.1:8001/v1",
        "vulkan-medium": "http://127.0.0.1:8002/v1",
        "vulkan-strong": "http://127.0.0.1:8003/v1",
    }
    policies = config.routing.policies
    assert config.routing.default_policy == "always_strong"
    assert policies["always_medium"].tier == "medium"
    assert policies["learned_v2"].type == "learned_v2"
    assert Path(policies["learned_v2"].artifact).name == "router_learned_v2.joblib"
    assert Path(policies["learned_v2"].artifact).is_file()
    rules_policy = policies["rules"]
    assert rules_policy.default_tier == "strong"
    by_name = {rule.name: rule for rule in rules_policy.rules}
    assert by_name["structured-extraction"].tier == "small"
    assert by_name["closed-set-classification"].tier == "medium"
    assert by_name["grounded-qa"].tier == "medium"
    assert by_name["math-reasoning"].tier == "strong"
    assert by_name["code-tracing"].tier == "strong"


def test_invalid_tier_name_is_rejected():
    with pytest.raises(ValidationError):
        make_config(tiers={"tiny": {"primary": {"backend": "small_backend", "model": "fake-small"}}})


def test_vulkan_learned_v2_artifact_loads_and_routes_three_tiers():
    from llm_gateway.routing.learned_v2 import LearnedV2Router
    from llm_gateway.routing.policies import build_routers

    config = load_gateway_config(ROOT / "configs" / "vulkan.yaml")
    routers = build_routers(config)
    router = routers["learned_v2"]
    assert isinstance(router, LearnedV2Router)
    assert router.classes == ["medium", "small", "strong"]
    assert 0.0 < router.escalation_threshold < 1.0
    assert router.artifact_metadata["n_examples"] == 250
    assert router.artifact_metadata["selected_family"] == "full"

    decision = router.route("Return only the JSON object: order ORD-1, refund $5.")
    assert decision.policy == "learned_v2"
    assert decision.tier in {"small", "medium", "strong"}
    assert decision.metadata["predicted_tier"] in {"small", "medium", "strong"}
    assert decision.metadata["predicted_tier"] == max(decision.metadata["probabilities"], key=decision.metadata["probabilities"].get)
    assert abs(sum(decision.metadata["probabilities"].values()) - 1.0) < 1e-5
    assert decision.metadata["probabilities"][decision.metadata["predicted_tier"]] <= 1.0
