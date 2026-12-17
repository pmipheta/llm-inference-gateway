import json
from pathlib import Path

import pytest

from llm_gateway.config import LearnedPolicySettings, RuleSettings, RulesPolicySettings
from llm_gateway.routing import (
    FEATURE_NAMES,
    ConstantRouter,
    LearnedRouter,
    RulesRouter,
    build_router,
    extract_router_features,
    router_text,
)

_WORK = Path(__file__).resolve().parent.parent / "artifacts" / "_unit_tmp"


def fresh_dir(name: str) -> Path:
    directory = _WORK / name
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def artifact(workdir, *, weights=None, bias=0.0, threshold=0.5):
    path = workdir / "router.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "feature_names": list(FEATURE_NAMES),
                "weights": weights if weights is not None else [0.0] * len(FEATURE_NAMES),
                "feature_means": [0.0] * len(FEATURE_NAMES),
                "feature_scales": [1.0] * len(FEATURE_NAMES),
                "bias": bias,
                "threshold": threshold,
                "metadata": {"trained_on": "unit-test"},
            }
        ),
        encoding="utf-8",
    )
    return str(path)


def test_feature_vector_shape_and_signal_direction():
    simple = extract_router_features("Extract the order id.")
    complex_prompt = "If each of 12 workers packs 30 boxes per hour, how many remain after 4 hours? Explain why."
    complex_features = extract_router_features(complex_prompt)
    assert len(simple) == len(complex_features) == len(FEATURE_NAMES)
    assert all(isinstance(value, float) for value in complex_features)
    by_name = dict(zip(FEATURE_NAMES, complex_features, strict=True))
    assert by_name["log_chars"] > dict(zip(FEATURE_NAMES, simple, strict=True))["log_chars"]
    assert by_name["question_marks"] == 1.0
    assert by_name["math_cues"] > 0
    assert by_name["logic_cues"] > 0
    assert by_name["multi_step_cues"] > 0
    assert by_name["explanation_cues"] > 0


def test_router_text_uses_last_user_turn():
    messages = [
        {"role": "system", "content": "system prompt mentions calculate"},
        {"role": "user", "content": "first question"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "extract the label"},
    ]
    assert router_text(messages) == "extract the label"


def test_constant_router():
    decision = ConstantRouter("always_strong", "strong").route("anything")
    assert decision.tier == "strong"
    assert decision.policy == "always_strong"


def test_rules_router_first_match_wins_and_default_applies():
    router = RulesRouter(
        "rules",
        [
            RuleSettings(name="code", tier="strong", patterns=[r"\btrace\b"]),
            RuleSettings(name="math", tier="strong", patterns=[r"\bcalculate\b", r"\bhow many\b"]),
        ],
        default_tier="small",
    )
    assert router.route("Extract the order id").tier == "small"
    assert router.route("Please CALCULATE the total").reason == "rule:math"
    assert router.route("How many apples?").tier == "strong"
    decision = router.route("Trace this code and calculate the output")
    assert decision.reason == "rule:code"
    assert decision.metadata == {"matched": "Trace"}


def test_learned_router_threshold_semantics():
    path = artifact(fresh_dir("threshold"), bias=1.0, threshold=0.7)  # sigmoid(1)=0.731 >= 0.7 -> small
    router = LearnedRouter("learned", path)
    decision = router.route("anything")
    assert decision.tier == "small"
    assert decision.metadata["p_small_pass"] == pytest.approx(0.7310586, abs=1e-6)
    override = LearnedRouter("learned", path, threshold_override=0.8)
    assert override.route("anything").tier == "strong"


def test_learned_router_uses_standardization():
    # Only the first feature gets a weight, so a value above the mean decreases pass probability.
    weights = [1.0] + [0.0] * (len(FEATURE_NAMES) - 1)
    path = fresh_dir("standardization") / "router.json"
    payload = {
        "format_version": 1, "feature_names": list(FEATURE_NAMES), "weights": weights,
        "feature_means": [0.0] * len(FEATURE_NAMES), "feature_scales": [2.0] * len(FEATURE_NAMES),
        "bias": 0.0, "threshold": 0.5,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    router = LearnedRouter("learned", str(path))
    # log1p(len) is positive, so a positive standardized feature and positive weight give p > 0.5 -> small.
    assert router.route("some text").tier == "small"
    payload["weights"] = [-1.0] + [0.0] * (len(FEATURE_NAMES) - 1)
    path.write_text(json.dumps(payload), encoding="utf-8")
    assert LearnedRouter("learned", str(path)).route("some text").tier == "strong"


def test_learned_router_missing_or_invalid_artifact():
    workdir = fresh_dir("invalid")
    with pytest.raises(FileNotFoundError, match="router_train"):
        LearnedRouter("learned", str(workdir / "missing.json"))
    path = workdir / "bad.json"
    path.write_text(json.dumps({"format_version": 2}), encoding="utf-8")
    with pytest.raises(ValueError, match="format_version"):
        LearnedRouter("learned", str(path))


def test_build_router_from_settings():
    rules = RulesPolicySettings(type="rules", default_tier="small", rules=[RuleSettings(name="r", tier="strong", patterns=["x"])])
    assert isinstance(build_router("r", rules), RulesRouter)
    learned = LearnedPolicySettings(type="learned", artifact=artifact(fresh_dir("build"), bias=0.0))
    assert isinstance(build_router("l", learned), LearnedRouter)
