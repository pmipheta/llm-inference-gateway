"""SQLite audit log and episodic memory for agent runs."""

from __future__ import annotations

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AgentStore:
    def __init__(self, path: str | Path = "artifacts/agent_runs.sqlite3"):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    task TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    approved INTEGER,
                    score REAL,
                    final_answer TEXT,
                    plan_json TEXT,
                    review_json TEXT,
                    attempts INTEGER DEFAULT 0,
                    latency_ms REAL DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    memory_enabled INTEGER DEFAULT 0,
                    memory_used_json TEXT,
                    tiers_used_json TEXT,
                    error TEXT,
                    metadata_json TEXT
                );
                CREATE TABLE IF NOT EXISTS steps (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    seq INTEGER NOT NULL,
                    kind TEXT NOT NULL,
                    role TEXT NOT NULL,
                    tier TEXT,
                    objective TEXT,
                    contract_json TEXT,
                    response_json TEXT,
                    status TEXT,
                    latency_ms REAL DEFAULT 0,
                    prompt_tokens INTEGER DEFAULT 0,
                    completion_tokens INTEGER DEFAULT 0,
                    model TEXT,
                    error TEXT,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY(run_id) REFERENCES runs(run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_steps_run ON steps(run_id, seq);
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    task_text TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    final_answer TEXT NOT NULL,
                    score REAL NOT NULL,
                    keywords TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_memories_type ON memories(task_type, created_at);
                """
            )
            conn.execute("PRAGMA journal_mode=WAL")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    @staticmethod
    def now() -> str:
        return datetime.now(UTC).isoformat()

    def start_run(
        self,
        run_id: str,
        task_id: str,
        task: str,
        task_type: str,
        memory_enabled: bool,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        now = self.now()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO runs(run_id, created_at, updated_at, task_id, task, task_type, status,
                   memory_enabled, metadata_json) VALUES (?,?,?,?,?,?,?,?,?)""",
                (run_id, now, now, task_id, task, task_type, "running", int(memory_enabled), json.dumps(metadata or {})),
            )

    def add_step(
        self,
        run_id: str,
        seq: int,
        kind: str,
        role: str,
        tier: str | None,
        objective: str,
        contract: dict[str, Any] | None,
        response: dict[str, Any] | None,
        status: str,
        latency_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        model: str | None = None,
        error: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO steps(run_id, seq, kind, role, tier, objective, contract_json, response_json,
                   status, latency_ms, prompt_tokens, completion_tokens, model, error, created_at)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    run_id,
                    seq,
                    kind,
                    role,
                    tier,
                    objective[:2000],
                    json.dumps(contract, default=str) if contract is not None else None,
                    json.dumps(response, default=str) if response is not None else None,
                    status,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    model,
                    error,
                    self.now(),
                ),
            )

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        approved: bool,
        score: float,
        final_answer: str,
        plan: dict[str, Any] | None,
        review: dict[str, Any] | None,
        attempts: int,
        latency_ms: float,
        prompt_tokens: int,
        completion_tokens: int,
        error: str | None,
        memory_used: list[str],
        tiers_used: list[str],
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE runs SET updated_at=?, status=?, approved=?, score=?, final_answer=?, plan_json=?,
                   review_json=?, attempts=?, latency_ms=?, prompt_tokens=?, completion_tokens=?, error=?,
                   memory_used_json=?, tiers_used_json=? WHERE run_id=?""",
                (
                    self.now(),
                    status,
                    int(approved),
                    score,
                    final_answer,
                    json.dumps(plan, default=str) if plan is not None else None,
                    json.dumps(review, default=str) if review is not None else None,
                    attempts,
                    latency_ms,
                    prompt_tokens,
                    completion_tokens,
                    error,
                    json.dumps(memory_used),
                    json.dumps(tiers_used),
                    run_id,
                ),
            )

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runs WHERE run_id=?", (run_id,)).fetchone()
            if row is None:
                return None
            result = dict(row)
            steps = conn.execute("SELECT * FROM steps WHERE run_id=? ORDER BY seq", (run_id,)).fetchall()
            result["steps"] = [dict(step) for step in steps]
            return result

    def list_runs(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT run_id, task_id, task, task_type, status, approved, score, attempts, latency_ms,
                   prompt_tokens, completion_tokens, tiers_used_json, created_at FROM runs
                   ORDER BY created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _keywords(text: str) -> set[str]:
        return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 3}

    def add_memory(self, run_id: str, task_type: str, task_text: str, summary: str, final_answer: str, score: float) -> None:
        if score < 0.8 or not final_answer.strip():
            return
        keywords = " ".join(sorted(self._keywords(task_text)))
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO memories(run_id, task_type, task_text, summary, final_answer, score, keywords, created_at)
                   VALUES (?,?,?,?,?,?,?,?)""",
                (run_id, task_type, task_text[:10000], summary[:2000], final_answer[:10000], score, keywords, self.now()),
            )

    def search_memories(self, task: str, task_type: str, limit: int = 3) -> list[dict[str, Any]]:
        """Lexical episodic-memory retrieval from internally approved runs only."""
        task_words = self._keywords(task)
        if not task_words:
            return []
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT run_id, summary, final_answer, score, keywords, created_at FROM memories
                   WHERE task_type=? ORDER BY created_at DESC LIMIT 500""",
                (task_type,),
            ).fetchall()
        ranked = []
        for row in rows:
            memory_words = set(row["keywords"].split())
            overlap = len(task_words & memory_words)
            if overlap:
                ranked.append((overlap, row))
        ranked.sort(key=lambda pair: (pair[0], pair[1]["score"]), reverse=True)
        return [
            {
                "run_id": row["run_id"],
                "summary": row["summary"],
                "final_answer": row["final_answer"],
                "score": row["score"],
                "overlap": overlap,
            }
            for overlap, row in ranked[:limit]
        ]

    def feedback_rows(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT run_id, task_id, task, task_type, status, approved, score, latency_ms,
                   prompt_tokens, completion_tokens, tiers_used_json, created_at, metadata_json,
                   (SELECT GROUP_CONCAT(DISTINCT tier) FROM steps
                    WHERE steps.run_id = runs.run_id AND kind = 'worker' AND status = 'ok') AS worker_tiers
                   FROM runs WHERE approved IS NOT NULL ORDER BY created_at"""
            ).fetchall()
        return [dict(row) for row in rows]

    def summary(self) -> dict[str, Any]:
        with self._connect() as conn:
            total = conn.execute("SELECT COUNT(*) AS n FROM runs").fetchone()["n"]
            approved = conn.execute("SELECT COUNT(*) AS n FROM runs WHERE approved=1").fetchone()["n"]
            rejected = conn.execute("SELECT COUNT(*) AS n FROM runs WHERE approved=0").fetchone()["n"]
            memories = conn.execute("SELECT COUNT(*) AS n FROM memories").fetchone()["n"]
            steps = conn.execute("SELECT COUNT(*) AS n FROM steps").fetchone()["n"]
        return {"runs": total, "approved": approved, "rejected": rejected, "memories": memories, "steps": steps}
