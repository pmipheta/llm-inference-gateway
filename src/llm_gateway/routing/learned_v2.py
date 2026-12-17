"""Three-tier learned router (v2): TF-IDF text features + handcrafted cues.

The artifact is a joblib-serialized dictionary containing a fitted scikit-learn
Pipeline. The pipeline predicts the cheapest tier expected to answer correctly:
small if the fast model is enough, medium when the small model is insufficient,
otherwise strong. Optional confidence-gated escalation sends uncertain small/medium
predictions to strong.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .features import extract_router_features
from .policies import Router, RoutingDecision

TIER_ORDER = ("small", "medium", "strong")


def handcrafted_matrix(texts: Any) -> list[list[float]]:
    """FunctionTransformer entry point used inside the pickled pipeline."""
    return [extract_router_features(str(text)) for text in texts]


@dataclass
class LearnedV2Router(Router):
    name: str
    policy_type: str = "learned_v2"
    artifact_path: str = ""
    pipeline: Any = None
    classes: list[str] = field(default_factory=list)
    escalation_threshold: float | None = None
    artifact_metadata: dict[str, Any] = field(default_factory=dict)

    def __init__(self, name: str, artifact_path: str) -> None:
        path = Path(artifact_path)
        if not path.is_file():
            raise FileNotFoundError(
                f"Learned v2 router artifact for policy {name!r} was not found: {path}. "
                "Train it first with: python -m llm_gateway.router_v2_train ..."
            )
        try:
            import joblib
        except ImportError as exc:  # pragma: no cover - dependency is declared
            raise RuntimeError("joblib is required to load a learned_v2 router artifact") from exc
        artifact = joblib.load(path)
        if not isinstance(artifact, dict) or artifact.get("format_version") != 2:
            raise ValueError("Unsupported learned_v2 router artifact format_version")
        if artifact.get("model_type") != "learned_v2_multinomial":
            raise ValueError("Unsupported learned_v2 router model_type")
        self.name = name
        self.policy_type = "learned_v2"
        self.artifact_path = str(path)
        self.pipeline = artifact["pipeline"]
        self.classes = [str(c) for c in artifact["classes"]]
        if not self.classes or any(c not in TIER_ORDER for c in self.classes):
            raise ValueError("Learned v2 artifact has invalid classes")
        threshold = artifact.get("escalation_threshold")
        self.escalation_threshold = None if threshold is None else float(threshold)
        if self.escalation_threshold is not None and not 0.0 < self.escalation_threshold < 1.0:
            raise ValueError("escalation_threshold must be in (0, 1) or null")
        self.artifact_metadata = dict(artifact.get("metadata", {}))

    def predict_proba(self, text: str) -> dict[str, float]:
        values = self.pipeline.predict_proba([text])[0]
        return {label: float(value) for label, value in zip(self.classes, values, strict=True)}

    def route(self, text: str) -> RoutingDecision:
        probabilities = self.predict_proba(text)
        predicted = max(probabilities, key=probabilities.get)
        confidence = probabilities[predicted]
        final_tier = predicted
        escalated = False
        if (
            self.escalation_threshold is not None
            and predicted != "strong"
            and confidence < self.escalation_threshold
        ):
            final_tier = "strong"
            escalated = True
        reason = f"learned_v2:{predicted}->{final_tier}:p={confidence:.3f}"
        if escalated:
            reason += f",threshold={self.escalation_threshold:.3f}"
        metadata = {
            "predicted_tier": predicted,
            "escalated": escalated,
            "confidence": round(confidence, 6),
            "probabilities": {key: round(value, 6) for key, value in probabilities.items()},
        }
        if self.escalation_threshold is not None:
            metadata["escalation_threshold"] = self.escalation_threshold
        return RoutingDecision(final_tier, self.name, reason, metadata)

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "type": self.policy_type,
            "classes": self.classes,
            "escalation_threshold": self.escalation_threshold,
            "artifact_metadata": self.artifact_metadata,
        }
