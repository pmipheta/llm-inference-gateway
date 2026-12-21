"""Typed configuration for the gateway and inference engine."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

TierName = Literal["small", "medium", "strong"]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ServerSettings(StrictModel):
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "info"
    api_keys: list[str] = Field(default_factory=list)


class GatewaySettings(StrictModel):
    default_policy: str = "rules"
    default_max_tokens: int = Field(default=256, ge=1)
    max_tokens_limit: int = Field(default=512, ge=1)
    max_retries: int = Field(default=1, ge=0, le=10)
    retry_backoff_s: float = Field(default=0.1, ge=0.0)
    queue_timeout_s: float = Field(default=30.0, gt=0.0)
    log_requests: bool = True


class CacheSettings(StrictModel):
    enabled: bool = True
    ttl_s: float = Field(default=300.0, gt=0.0)
    max_entries: int = Field(default=1024, ge=1)
    cache_temperatures: list[float] = Field(default_factory=lambda: [0.0])


class RateLimitSettings(StrictModel):
    enabled: bool = True
    requests_per_minute: int = Field(default=600, ge=1)
    burst: int = Field(default=60, ge=1)


class OpenAISettings(StrictModel):
    base_url: str
    api_key_env: str | None = None
    timeout_s: float = Field(default=120.0, gt=0.0)


class MockSettings(StrictModel):
    latency_ms: float = Field(default=80.0, ge=0.0)
    jitter_ms: float = Field(default=20.0, ge=0.0)
    token_latency_ms: float = Field(default=2.0, ge=0.0)
    output_words: int = Field(default=24, ge=1, le=512)
    failure_rate: float = Field(default=0.0, ge=0.0, le=1.0)
    seed: int = 7


class BackendSettings(StrictModel):
    type: Literal["openai_http", "mock"]
    max_inflight: int = Field(default=8, ge=1)
    max_queue_depth: int | None = Field(default=None, ge=0)
    openai: OpenAISettings | None = None
    mock: MockSettings = Field(default_factory=MockSettings)

    @model_validator(mode="after")
    def _check_type_fields(self) -> BackendSettings:
        if self.type == "openai_http" and self.openai is None:
            raise ValueError("backends.<name>.openai is required for type=openai_http")
        if self.type == "mock" and self.openai is not None:
            raise ValueError("openai settings are only valid for type=openai_http")
        return self


class TargetSettings(StrictModel):
    backend: str
    model: str


class TierSettings(StrictModel):
    primary: TargetSettings
    fallback: TargetSettings | None = None


class ConstantPolicySettings(StrictModel):
    type: Literal["constant"]
    tier: TierName


class RuleSettings(StrictModel):
    name: str
    tier: TierName
    patterns: list[str] = Field(min_length=1)
    description: str = ""


class RulesPolicySettings(StrictModel):
    type: Literal["rules"]
    default_tier: TierName = "small"
    rules: list[RuleSettings] = Field(default_factory=list)


class LearnedPolicySettings(StrictModel):
    type: Literal["learned"]
    artifact: str
    threshold: float | None = Field(default=None, gt=0.0, lt=1.0)


class LearnedV2PolicySettings(StrictModel):
    """Three-tier TF-IDF + handcrafted-feature multinomial router artifact."""

    type: Literal["learned_v2"]
    artifact: str


PolicySettings = Annotated[
    ConstantPolicySettings | RulesPolicySettings | LearnedPolicySettings | LearnedV2PolicySettings,
    Field(discriminator="type"),
]


class RoutingSettings(StrictModel):
    default_policy: str
    policies: dict[str, PolicySettings]


class ModelPriceSettings(StrictModel):
    input_per_million: float = Field(default=0.0, ge=0.0)
    output_per_million: float = Field(default=0.0, ge=0.0)
    compute_per_second_usd: float = Field(default=0.0, ge=0.0)


class PricingSettings(StrictModel):
    currency: str = "USD"
    models: dict[str, ModelPriceSettings] = Field(default_factory=dict)


class GatewayConfig(StrictModel):
    server: ServerSettings = Field(default_factory=ServerSettings)
    gateway: GatewaySettings = Field(default_factory=GatewaySettings)
    cache: CacheSettings = Field(default_factory=CacheSettings)
    rate_limit: RateLimitSettings = Field(default_factory=RateLimitSettings)
    backends: dict[str, BackendSettings] = Field(min_length=1)
    tiers: dict[TierName, TierSettings]
    routing: RoutingSettings
    pricing: PricingSettings = Field(default_factory=PricingSettings)

    @model_validator(mode="after")
    def _validate_references(self) -> GatewayConfig:
        if self.gateway.default_max_tokens > self.gateway.max_tokens_limit:
            raise ValueError("gateway.default_max_tokens cannot exceed gateway.max_tokens_limit")
        for name, backend in self.backends.items():
            if backend.type == "openai_http" and backend.openai is None:
                raise ValueError(f"backend {name!r} needs openai settings")
        for tier_name, tier in self.tiers.items():
            for target in [tier.primary, tier.fallback]:
                if target is None:
                    continue
                if target.backend not in self.backends:
                    raise ValueError(f"tier {tier_name!r} references unknown backend {target.backend!r}")
        if self.routing.default_policy not in self.routing.policies:
            raise ValueError("routing.default_policy must name a configured policy")
        for policy_name, policy in self.routing.policies.items():
            if isinstance(policy, ConstantPolicySettings) and policy.tier not in self.tiers:
                raise ValueError(f"policy {policy_name!r} references unknown tier {policy.tier!r}")
            if isinstance(policy, RulesPolicySettings):
                for rule in policy.rules:
                    if rule.tier not in self.tiers:
                        raise ValueError(f"rule {rule.name!r} references unknown tier {rule.tier!r}")
            if isinstance(policy, LearnedPolicySettings) and not policy.artifact:
                raise ValueError(f"policy {policy_name!r} needs an artifact path")
        return self


class EngineServerSettings(StrictModel):
    host: str = "127.0.0.1"
    port: int = 8001
    log_level: str = "info"


class EngineConfig(StrictModel):
    server: EngineServerSettings = Field(default_factory=EngineServerSettings)
    device: str = "cuda"
    dtype: str = "bfloat16"
    default_max_new_tokens: int = Field(default=256, ge=1)
    max_new_tokens_limit: int = Field(default=512, ge=1)
    models: dict[str, str] = Field(min_length=1)


def load_yaml(path: str | os.PathLike[str]) -> dict[str, Any]:
    with open(path, encoding="utf-8") as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return data


def load_gateway_config(path: str | os.PathLike[str]) -> GatewayConfig:
    config_path = Path(path).resolve()
    config = GatewayConfig.model_validate(load_yaml(config_path))
    # Resolve relative learned-router artifacts against the config directory.
    for policy in config.routing.policies.values():
        if isinstance(policy, (LearnedPolicySettings, LearnedV2PolicySettings)) and not Path(policy.artifact).is_absolute():
            policy.artifact = str((config_path.parent / policy.artifact).resolve())
    return config


def load_engine_config(path: str | os.PathLike[str]) -> EngineConfig:
    return EngineConfig.model_validate(load_yaml(path))
