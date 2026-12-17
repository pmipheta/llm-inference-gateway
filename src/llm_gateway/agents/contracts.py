"""Structured contracts and validated result schemas for the agent team."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

Tier = Literal["small", "medium", "strong"]
Role = Literal["planner", "worker", "reviewer"]
ResultStatus = Literal["done", "needs_revision", "failed"]


class StrictAgentModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TaskBudget(StrictAgentModel):
    max_tokens: int = Field(default=512, ge=16, le=2048)
    max_attempts: int = Field(default=2, ge=1, le=3)
    timeout_s: float = Field(default=180.0, ge=1.0, le=600.0)


class TaskContract(StrictAgentModel):
    """A bounded assignment from the orchestrator to one agent role."""

    contract_id: str
    task_id: str
    role: Role
    objective: str = Field(min_length=3, max_length=4000)
    inputs: dict[str, Any] = Field(default_factory=dict)
    constraints: list[str] = Field(default_factory=list, max_length=20)
    acceptance_criteria: list[str] = Field(default_factory=list, max_length=20)
    allowed_tools: list[str] = Field(default_factory=list, max_length=10)
    budget: TaskBudget = Field(default_factory=TaskBudget)
    output_schema: dict[str, Any] | None = None


def _none_to_list(value: Any) -> Any:
    return [] if value is None else value


def _none_to_text(value: Any) -> Any:
    return "" if value is None else value


class PlannedStep(StrictAgentModel):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,40}$")
    objective: str = Field(min_length=3, max_length=1500)
    tier: Tier = "strong"
    expected_output: str = Field(default="A concise validated result", max_length=500)
    allowed_tools: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("expected_output", mode="before")
    @classmethod
    def coerce_expected_output(cls, value: Any) -> Any:
        return "A concise validated result" if value is None else value

    @field_validator("allowed_tools", mode="before")
    @classmethod
    def coerce_allowed_tools(cls, value: Any) -> Any:
        return _none_to_list(value)


class Plan(StrictAgentModel):
    summary: str = Field(default="", max_length=1200)
    steps: list[PlannedStep] = Field(min_length=1, max_length=5)

    @field_validator("summary", mode="before")
    @classmethod
    def coerce_summary(cls, value: Any) -> Any:
        return _none_to_text(value)


class ToolRequest(StrictAgentModel):
    name: str = Field(min_length=1, max_length=50)
    arguments: dict[str, Any] = Field(default_factory=dict)


class AgentResult(StrictAgentModel):
    """Worker/planner output. tool_requests asks the orchestrator to run safe tools once."""

    contract_id: str
    status: ResultStatus = "done"
    summary: str = Field(default="", max_length=2000)
    result: Any = None
    evidence: list[str] = Field(default_factory=list, max_length=12)
    confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    open_questions: list[str] = Field(default_factory=list, max_length=8)
    tool_requests: list[ToolRequest] = Field(default_factory=list, max_length=5)
    used_tools: list[str] = Field(default_factory=list, max_length=5)

    @field_validator("evidence", "open_questions", "tool_requests", "used_tools", mode="before")
    @classmethod
    def coerce_lists(cls, value: Any) -> Any:
        return _none_to_list(value)

    @field_validator("confidence", mode="before")
    @classmethod
    def coerce_confidence(cls, value: Any) -> Any:
        return 0.0 if value is None else value

    @field_validator("status", mode="before")
    @classmethod
    def coerce_status(cls, value: Any) -> Any:
        return "done" if value is None else value

    @field_validator("summary", mode="before")
    @classmethod
    def coerce_summary(cls, value: Any) -> Any:
        return _none_to_text(value)


class ReviewResult(StrictAgentModel):
    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    failed_criteria: list[str] = Field(default_factory=list, max_length=20)
    feedback: str = Field(default="", max_length=4000)
    final_answer: str = Field(default="", max_length=20000)

    @field_validator("failed_criteria", mode="before")
    @classmethod
    def coerce_failed(cls, value: Any) -> Any:
        return _none_to_list(value)

    @field_validator("feedback", "final_answer", mode="before")
    @classmethod
    def coerce_text(cls, value: Any) -> Any:
        return _none_to_text(value)


class AgentRun(StrictAgentModel):
    run_id: str
    task_id: str
    status: Literal["approved", "rejected", "failed"]
    approved: bool
    score: float = Field(ge=0.0, le=1.0)
    final_answer: str
    plan: Plan | None = None
    worker_results: list[AgentResult] = Field(default_factory=list)
    review: ReviewResult | None = None
    attempts: int = 0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    error: str | None = None
    memory_used: list[str] = Field(default_factory=list)
    trace: list[dict[str, Any]] = Field(default_factory=list)


class RouterFeedback(StrictAgentModel):
    run_id: str
    task_id: str
    task: str
    tier: str
    approved: bool
    quality_score: float
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    source: str = "agent_run"

    @field_validator("tier")
    @classmethod
    def validate_tier(cls, value: str) -> str:
        if value not in {"small", "medium", "strong", "mixed"}:
            raise ValueError("feedback tier must be small, medium, strong, or mixed")
        return value
