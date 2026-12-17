"""Export verified agent outcomes as router feedback and report retraining readiness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .contracts import RouterFeedback
from .store import AgentStore


def export_feedback(store: AgentStore, output_path: str | Path) -> dict[str, Any]:
    rows = store.feedback_rows()
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    exported = []
    skipped = 0
    eval_skipped = 0
    for row in rows:
        metadata = json.loads(row.get("metadata_json") or "{}")
        if metadata.get("agent_eval"):
            # Evaluation logs must never become router training feedback (held-out leakage).
            eval_skipped += 1
            continue
        tiers = [t for t in str(row.get("worker_tiers") or "").split(",") if t]
        if not tiers:
            skipped += 1
            continue
        tier = tiers[0] if len(tiers) == 1 else "mixed"
        feedback = RouterFeedback(
            run_id=row["run_id"], task_id=row["task_id"], task=row["task"], tier=tier,
            approved=bool(row["approved"]), quality_score=float(row["score"] or 0.0),
            latency_ms=float(row["latency_ms"] or 0.0), prompt_tokens=int(row["prompt_tokens"] or 0),
            completion_tokens=int(row["completion_tokens"] or 0),
        )
        exported.append(feedback.model_dump())
    output.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in exported), encoding="utf-8")
    single_tier = [item for item in exported if item["tier"] != "mixed"]
    approved_single = sum(1 for item in single_tier if item["approved"])
    rejected_single = sum(1 for item in single_tier if not item["approved"])
    report = {
        "total_exported": len(exported),
        "skipped_no_worker_tier": skipped,
        "skipped_evaluation_runs": eval_skipped,
        "single_worker_tier": len(single_tier),
        "approved_single_tier": approved_single,
        "rejected_single_tier": rejected_single,
        "by_tier": {tier: sum(1 for item in exported if item["tier"] == tier) for tier in ["small", "medium", "strong", "mixed"]},
        "readiness": {
            "min_verified_single_tier_examples": 50,
            "min_rejected_examples": 5,
            "ready_to_retrain": len(single_tier) >= 50 and approved_single >= 20 and rejected_single >= 5,
            "reason": "Collect more verified single-tier agent runs; do not retrain on a few logs or on mixed-tier runs.",
            "note": "Retraining learned_v2 needs outcome labels for all three tiers on the new prompts. The existing router_v2_train pipeline can only use examples with counterfactual tier outcomes; this export is the curated feedback pool for that offline step. No automatic self-modification is performed.",
        },
        "output": str(output),
    }
    report_path = output.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report
