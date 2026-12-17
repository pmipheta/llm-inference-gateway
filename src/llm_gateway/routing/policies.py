"""Router implementations and construction from configuration."""

from __future__ import annotations

import json
import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config import (
    ConstantPolicySettings,
    GatewayConfig,
    LearnedPolicySettings,
    LearnedV2PolicySettings,
    PolicySettings,
    RuleSettings,
    RulesPolicySettings,
)
from .features import FEATURE_NAMES, extract_router_features


@dataclass(frozen=True, slots=True)
class RoutingDecision:
    tier: str
    policy: str
    reason: str
    metadata: dict[str, Any] = field(default_factory=dict)


class Router(ABC):
    name: str
    policy_type: str

    @abstractmethod
    def route(self, text: str) -> RoutingDecision:
        raise NotImplementedError

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.policy_type}


class ConstantRouter(Router):
    policy_type = "constant"

    def __init__(self, name: str, tier: str) -> None:
        self.name = name
        self.tier = tier

    def route(self, text: str) -> RoutingDecision:
        return RoutingDecision(self.tier, self.name, "constant policy")

    def describe(self) -> dict[str, Any]:
        return {"name": self.name, "type": self.policy_type, "tier": self.tier}


class RulesRouter(Router):
    policy_type = "rules"

    def __init__(self, name: str, rules: list[RuleSettings], default_tier: str = "small") -> None:
        self.name = name
        self.default_tier = default_tier
        self.rules = [
            (rule, tuple(re.compile(pattern, re.IGNORECASE | re.MULTILINE) for pattern in rule.patterns))
            for rule in rules
        ]

    def route(self, text: str) -> RoutingDecision:
        for rule, patterns in self.rules:
            for pattern in patterns:
                match = pattern.search(text)
                if match:
                    return RoutingDecision(
                        rule.tier,
                        self.name,
                        f"rule:{rule.name}",
                        {"matched": match.group(0)[:80]},
                    )
        return RoutingDecision(self.default_tier, self.name, "rule:default")

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.policy_type,
            "default_tier": self.default_tier,
            "rules": [
                {"name": rule.name, "tier": rule.tier, "description": rule.description}
                for rule, _ in self.rules
            ],
        }


def _sigmoid(value: float) -> float:
    if value >= 0:
        z = math.exp(-min(value, 700.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -700.0))
    return z / (1.0 + z)


class LearnedRouter(Router):
    """Standardized logistic regression that predicts whether the small tier will pass."""

    policy_type = "learned"

    def __init__(self, name: str, artifact_path: str, threshold_override: float | None = None) -> None:
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Learned router artifact for policy {name!r} was not found: {path}. "
                "Train it first with: python -m llm_gateway.router_train ..."
            )
        artifact = json.loads(path.read_text(encoding="utf-8"))
        if artifact.get("format_version") != 1:
            raise ValueError("Unsupported router artifact format_version")
        if artifact.get("feature_names") != list(FEATURE_NAMES):
            raise ValueError("Router artifact feature_names do not match extract_router_features")
        self.name = name
        self.weights = [float(w) for w in artifact["weights"]]
        self.bias = float(artifact["bias"])
        self.means = [float(m) for m in artifact["feature_means"]]
        self.scales = [float(s) for s in artifact["feature_scales"]]
        if not (len(self.weights) == len(self.means) == len(self.scales) == len(FEATURE_NAMES)):
            raise ValueError("Router artifact has inconsistent vector lengths")
        if any(scale <= 0 for scale in self.scales):
            raise ValueError("Router artifact scales must be positive")
        self.threshold = float(threshold_override if threshold_override is not None else artifact["threshold"])
        if not 0.0 < self.threshold < 1.0:
            raise ValueError("Router threshold must be between 0 and 1")
        self.artifact_metadata = artifact.get("metadata", {})

    def predict_small_pass_probability(self, text: str) -> float:
        features = extract_router_features(text)
        z = self.bias
        for value, weight, mean, scale in zip(features, self.weights, self.means, self.scales, strict=True):
            z += weight * ((value - mean) / scale)
        return _sigmoid(z)

    def route(self, text: str) -> RoutingDecision:
        probability = self.predict_small_pass_probability(text)
        tier = "small" if probability >= self.threshold else "strong"
        reason = f"learned:p_small_pass={probability:.3f},threshold={self.threshold:.3f}"
        return RoutingDecision(
            tier,
            self.name,
            reason,
            {"p_small_pass": round(probability, 6), "threshold": self.threshold},
        )

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.policy_type,
            "threshold": self.threshold,
            "features": list(FEATURE_NAMES),
            "artifact_metadata": self.artifact_metadata,
        }


def build_router(policy_name: str, settings: PolicySettings) -> Router:
    if isinstance(settings, ConstantPolicySettings):
        return ConstantRouter(policy_name, settings.tier)
    if isinstance(settings, RulesPolicySettings):
        return RulesRouter(policy_name, settings.rules, settings.default_tier)
    if isinstance(settings, LearnedPolicySettings):
        return LearnedRouter(policy_name, settings.artifact, threshold_override=settings.threshold)
    if isinstance(settings, LearnedV2PolicySettings):
        from .learned_v2 import LearnedV2Router

        return LearnedV2Router(policy_name, settings.artifact)
    raise TypeError(f"Unsupported routing policy settings: {type(settings).__name__}")


def build_routers(config: GatewayConfig) -> dict[str, Router]:
    return {name: build_router(name, policy) for name, policy in config.routing.policies.items()}
