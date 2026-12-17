"""Cost estimation for hosted-token pricing or self-hosted compute time."""

from __future__ import annotations

from dataclasses import dataclass

from .backends.base import UsageData
from .config import PricingSettings


@dataclass(slots=True)
class CostEstimate:
    amount: float
    currency: str
    basis: str


class CostEstimator:
    """Estimates request cost from configured prices.

    Token prices use USD (or the configured currency) per million tokens. Compute pricing
    multiplies measured backend elapsed seconds by a configured USD-per-GPU-second rate.
    A missing price returns zero with basis="unpriced"; it never invents a price.
    """

    def __init__(self, settings: PricingSettings) -> None:
        self.settings = settings
        self.currency = settings.currency

    def estimate(self, model: str, usage: UsageData, compute_seconds: float = 0.0) -> CostEstimate:
        price = self.settings.models.get(model)
        if price is None:
            return CostEstimate(0.0, self.currency, "unpriced")
        token_cost = (
            usage.prompt_tokens * price.input_per_million
            + usage.completion_tokens * price.output_per_million
        ) / 1_000_000.0
        compute_cost = max(0.0, compute_seconds) * price.compute_per_second_usd
        parts: list[str] = []
        if token_cost > 0.0:
            parts.append("tokens")
        if compute_cost > 0.0:
            parts.append("compute_time")
        if not parts:
            basis = "configured_zero"
        else:
            basis = "+".join(parts)
        return CostEstimate(round(token_cost + compute_cost, 10), self.currency, basis)
