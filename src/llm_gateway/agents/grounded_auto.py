"""Grounded Auto: task-family-aware quality-first dispatcher.

  code tracing -> verified python_snippet
  math word problems -> verified code-execution workflow
  knowledge -> local RAG with citation audit, otherwise strong fallback
  everything else -> always strong

Every non-tool answer falls back to always-strong. The dispatcher is a separate
client-side workflow; it calls the gateway for model generations.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib

from .client import GatewayModelClient, ModelClient
from .rag import RagService, audit_citations
from .verified import VerifiedToolSolver

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CLASSIFIER = ROOT / "configs" / "task_family_v1.joblib"
_CODE_FENCE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


@dataclass
class GroundedResult:
    question: str
    answer: str
    task_family: str
    route: str
    verified: bool
    confidence: float = 0.0
    citations: list[dict[str, Any]] | None = None
    code: str = ""
    detail: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class TaskFamilyClassifier:
    def __init__(self, artifact_path: str | Path = DEFAULT_CLASSIFIER):
        data = joblib.load(Path(artifact_path))
        if data.get("format_version") != 1:
            raise ValueError("unsupported task-family classifier artifact")
        self.pipeline = data["pipeline"]
        self.classes = list(data["classes"])
        self.metadata = data.get("metadata", {})

    def predict(self, text: str) -> tuple[str, float]:
        probabilities = self.pipeline.predict_proba([text])[0]
        best = int(probabilities.argmax())
        return str(self.classes[best]), float(probabilities[best])


class GroundedAutoService:
    def __init__(self, client: ModelClient | None = None, classifier: TaskFamilyClassifier | None = None,
                 rag: RagService | None = None, solver: VerifiedToolSolver | None = None):
        self.client = client or GatewayModelClient()
        self.classifier = classifier or TaskFamilyClassifier()
        self.rag = rag or RagService(client=self.client)
        self.solver = solver or VerifiedToolSolver(client=self.client)

    def _strong(self, question: str, max_tokens: int) -> tuple[str, int, int, float]:
        reply = self.client.complete([{"role": "user", "content": question}], "strong", max_tokens=max_tokens, temperature=0.0)
        return reply.text.strip(), int(reply.usage.get("prompt_tokens", 0)), int(reply.usage.get("completion_tokens", 0)), reply.latency_ms

    def answer(self, question: str, *, max_tokens: int = 512) -> GroundedResult:
        family, confidence = self.classifier.predict(question)
        if family == "math":
            result = self.solver.solve_math(question)
            if result.verified:
                return GroundedResult(question, result.answer, family, "verified_math", True, confidence, code=result.code,
                                      prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens, latency_ms=result.latency_ms)
        elif family == "code" and _CODE_FENCE.search(question):
            result = self.solver.solve_code_trace(question)
            if result.verified:
                return GroundedResult(question, result.answer, family, "verified_code", True, confidence, code=result.code,
                                      prompt_tokens=result.prompt_tokens, completion_tokens=result.completion_tokens, latency_ms=result.latency_ms)
        elif family in {"knowledge", "grounded_qa"} and max_tokens >= 64 and "passage:" not in question.lower():
            rag_answer = self.rag.answer(question, max_tokens=min(384, max_tokens))
            audit = audit_citations(rag_answer.answer, rag_answer.sources)
            insufficient = any(phrase in rag_answer.answer.lower() for phrase in ["not contain enough", "insufficient evidence", "does not contain"])
            if rag_answer.answered and audit["valid"] and not insufficient:
                return GroundedResult(question, rag_answer.answer, family, "rag", True, confidence, citations=rag_answer.sources,
                                      detail="citation audit passed", prompt_tokens=rag_answer.prompt_tokens,
                                      completion_tokens=rag_answer.completion_tokens, latency_ms=rag_answer.latency_ms)
        answer, prompt_tokens, completion_tokens, latency_ms = self._strong(question, max_tokens)
        return GroundedResult(question, answer, family, "strong_fallback", False, confidence,
                              prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, latency_ms=latency_ms)
