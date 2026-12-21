"""Hybrid BM25 + dense retrieval for the Gateway knowledge base."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .knowledge import KnowledgeBase

ROOT = Path(__file__).resolve().parents[3]


class EmbeddingUnavailable(RuntimeError):
    pass


class SentenceTransformerEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        self.model_name = model_name
        self._model: Any | None = None
        self.cache_folder = os.getenv("GATEWAY_HF_HOME") or str(ROOT / "artifacts" / "hf_cache")
        Path(self.cache_folder).mkdir(parents=True, exist_ok=True)

    def _get(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu", cache_folder=self.cache_folder)
            except Exception as exc:
                raise EmbeddingUnavailable(f"local embedding unavailable: {exc}") from exc
        return self._model

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        model = self._get()
        return np.asarray(model.encode(texts, normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True), dtype=np.float32)

    def embed_query(self, text: str) -> np.ndarray:
        model = self._get()
        prefix = "Represent this sentence for searching relevant passages: " if "bge" in self.model_name.lower() else ""
        return np.asarray(model.encode([prefix + text], normalize_embeddings=True, show_progress_bar=False, convert_to_numpy=True), dtype=np.float32)[0]


def resolve_hybrid_mode(report_path: str | Path | None = None) -> str:
    env = os.getenv("GATEWAY_RAG_MODE", "").lower()
    if env in {"hybrid", "bm25"}:
        return env
    path = Path(report_path) if report_path else ROOT / "reports" / "rag_hybrid_retrieval.json"
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("promotion_gate_passed") and data.get("default_retriever") in {"hybrid", "bm25"}:
            return str(data["default_retriever"])
    except (OSError, ValueError):
        pass
    return "bm25"


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: (-pair[1], pair[0]))


class HybridRetriever:
    def __init__(self, knowledge_base: KnowledgeBase, embedder: Any | None = None):
        self.knowledge_base = knowledge_base
        self.embedder = embedder or SentenceTransformerEmbedder()
        self._vectors: np.ndarray | None = None
        self._chunk_index = {chunk.id: index for index, chunk in enumerate(knowledge_base.chunks)}

    def _get_vectors(self) -> np.ndarray:
        if self._vectors is None:
            if not self.knowledge_base.chunks:
                self._vectors = np.zeros((0, 1), dtype=np.float32)
            else:
                self._vectors = np.asarray(self.embedder.embed_documents([c.text for c in self.knowledge_base.chunks]), dtype=np.float32)
        return self._vectors

    def _dense(self, query: str, k: int = 20) -> list[dict[str, Any]]:
        vectors = self._get_vectors()
        if vectors.size == 0 or vectors.shape[0] != len(self.knowledge_base.chunks):
            return []
        q = np.asarray(self.embedder.embed_query(query), dtype=np.float32)
        norms = np.linalg.norm(vectors, axis=1) * (np.linalg.norm(q) or 1.0)
        scores = (vectors @ q) / np.where(norms == 0, 1.0, norms)
        order = np.argsort(-scores, kind="stable")[:k]
        results = []
        for i in order:
            chunk = self.knowledge_base.chunks[int(i)]
            results.append({"id": chunk.id, "doc_id": chunk.doc_id, "title": chunk.title, "url": chunk.url,
                            "text": chunk.text, "dense_score": round(float(scores[int(i)]), 6)})
        return results

    def search(self, query: str, k: int = 5, *, mode: str = "hybrid") -> list[dict[str, Any]]:
        if mode == "bm25":
            return self.knowledge_base.search(query, k)
        if mode not in {"hybrid", "dense"}:
            raise ValueError("mode must be hybrid, bm25 or dense")
        dense = self._dense(query, 20)
        if mode == "dense":
            return [{**item, "score": item["dense_score"]} for item in dense[:k]]
        bm25 = self.knowledge_base.search(query, 20)
        by_id = {item["id"]: item for item in bm25 + dense}
        fused = reciprocal_rank_fusion([[item["id"] for item in bm25], [item["id"] for item in dense]])[:k]
        return [{**by_id[item_id], "score": round(score, 6)} for item_id, score in fused]
