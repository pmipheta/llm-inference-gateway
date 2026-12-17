"""Evaluation utilities: deterministic graders and summary metrics.

Runnable entry points live in .harness, .report, and llm_gateway.router_train.
Importing this package avoids eagerly importing runnable modules, which keeps
`python -m llm_gateway.evaluation.harness` free of runpy warnings.
"""

from .graders import GradeResult, grade_response
from .metrics import summarize_records

__all__ = ["GradeResult", "grade_response", "summarize_records"]
