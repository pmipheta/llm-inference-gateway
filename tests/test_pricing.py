import pytest

from llm_gateway.backends.base import UsageData
from llm_gateway.config import ModelPriceSettings, PricingSettings
from llm_gateway.pricing import CostEstimator


def test_token_pricing_uses_input_and_output_separately():
    estimator = CostEstimator(
        PricingSettings(models={"m": ModelPriceSettings(input_per_million=2.0, output_per_million=6.0)})
    )
    result = estimator.estimate("m", UsageData.make(1_000_000, 500_000))
    assert result.amount == pytest.approx(5.0)
    assert result.basis == "tokens"


def test_compute_time_pricing():
    estimator = CostEstimator(PricingSettings(models={"local": ModelPriceSettings(compute_per_second_usd=0.001)}))
    result = estimator.estimate("local", UsageData.make(10, 20), compute_seconds=2.5)
    assert result.amount == pytest.approx(0.0025)
    assert result.basis == "compute_time"


def test_unpriced_model_does_not_invent_cost():
    estimator = CostEstimator(PricingSettings(models={}))
    result = estimator.estimate("unknown", UsageData.make(10, 20), compute_seconds=5.0)
    assert result.amount == 0.0
    assert result.basis == "unpriced"


def test_zero_price_is_marked_configured_zero():
    estimator = CostEstimator(PricingSettings(models={"free": ModelPriceSettings()}))
    result = estimator.estimate("free", UsageData.make(10, 20), compute_seconds=2.0)
    assert result.amount == 0.0
    assert result.basis == "configured_zero"
