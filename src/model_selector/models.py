"""Shared data types for tasks, candidates, cases, and decisions."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


TASK_TYPES = (
    "yes_no",
    "pick_one",
    "rank",
    "extraction",
    "summarization",
    "diagnosis",
    "writing",
    "code",
)

# General model classes. Short aliases map onto decision/small/frontier.
MODEL_CLASSES = ("code", "decision", "small", "mid", "frontier")
TIERS = MODEL_CLASSES
CLASS_ALIASES = {
    "code": "code",
    "decision": "decision",
    "small": "small",
    "mid": "mid",
    "frontier": "frontier",
    "llm": "frontier",
}


def normalize_class(name: str | None) -> str:
    if not name:
        return "small"
    return CLASS_ALIASES.get(str(name).strip().lower(), str(name).strip().lower())

GRADER_FOR_TASK = {
    "yes_no": "yes_no",
    "pick_one": "pick_one",
    "rank": "rank",
    "extraction": "extraction",
    "summarization": "llm_judge",
    "diagnosis": "llm_judge",
    "writing": "llm_judge",
    "code": "exact",
}


@dataclass
class Candidate:
    id: str
    tier: str
    model: str
    provider: str = "litellm"
    family: str = "unknown"
    reasoning_effort: str | None = None
    prompt_variant: str = "default"
    temperature: float | None = 0.0
    max_tokens: int | None = 512
    output_mode: str = "text"  # text | json | strict_schema
    provider_pin: str | None = None
    input_cost_per_mtok: float | None = None
    output_cost_per_mtok: float | None = None
    cost_per_request: float | None = None
    supports_decisions: bool = False
    # The request the person's own code sends, filled with one test case. See code_request.
    sent_as: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        if self.sent_as is None:
            data.pop("sent_as")
        return data

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Candidate":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        payload = {k: v for k, v in data.items() if k in known}
        if "tier" in payload:
            payload["tier"] = normalize_class(payload.get("tier"))
        return cls(**payload)


@dataclass
class TaskSpec:
    id: str
    name: str
    task_type: str
    description: str = ""
    question: str = ""
    choices: list[str] = field(default_factory=list)
    rubric: list[str] = field(default_factory=list)
    fields: list[str] = field(default_factory=list)
    quality_bar: float = 0.85
    confidence_threshold: float = 0.6
    fallback: str = ""  # a real model id from the user's candidates; never a tier name
    handover_to_human: bool = False
    code_eligible: bool = False
    suggested_tiers: list[str] = field(default_factory=list)
    volume: str = "medium"  # low | medium | high
    latency_budget_ms: float | None = None
    cost_sensitivity: str = "medium"  # low | medium | high
    structured_output: bool = False
    reasoning_depth: str = "medium"  # low | medium | high
    grader: str = ""
    prompt: str = ""
    call_sites: list[dict[str, Any]] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)
    custom: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.grader:
            self.grader = GRADER_FOR_TASK.get(self.task_type, "exact")
        # Fallbacks name a real model. "human" / "frontier" are not models.
        raw_fb = str(self.fallback or "").strip()
        if raw_fb.lower() in {"human", "frontier", "llm", "small", "mid", "decision", ""}:
            self.handover_to_human = True if raw_fb.lower() == "human" else self.handover_to_human
            self.fallback = ""
        self.suggested_tiers = [normalize_class(t) for t in self.suggested_tiers]
        if not self.suggested_tiers:
            self.suggested_tiers = default_tiers(self.task_type, self.code_eligible)
        if self.task_type in {"extraction", "pick_one", "yes_no", "rank"}:
            self.structured_output = True if self.structured_output or self.task_type != "yes_no" else self.structured_output
        if self.task_type == "diagnosis" and self.reasoning_depth == "medium":
            self.reasoning_depth = "high"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskSpec":
        known = {f.name for f in cls.__dataclass_fields__.values()}  # type: ignore[attr-defined]
        payload = {k: v for k, v in data.items() if k in known}
        return cls(**payload)


def default_tiers(task_type: str, code_eligible: bool) -> list[str]:
    if task_type == "code" or code_eligible:
        return ["code", "decision", "small", "mid", "frontier"]
    if task_type in {"yes_no", "pick_one", "rank"}:
        return ["decision", "small", "mid", "frontier"]
    if task_type in {"extraction", "summarization", "writing"}:
        return ["small", "mid", "frontier"]
    if task_type == "diagnosis":
        return ["small", "mid", "frontier"]
    return ["small", "mid", "frontier"]


@dataclass
class EvalCase:
    id: str
    task_id: str
    input: Any
    expected: Any
    source: str = "synthetic"  # real | synthetic | imported | example
    approved: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EvalCase":
        return cls(
            id=str(data.get("id") or data.get("case_id") or ""),
            task_id=str(data.get("task_id") or data.get("task") or ""),
            input=data.get("input"),
            expected=data.get("expected", data.get("output")),
            source=str(data.get("source") or "imported"),
            approved=bool(data.get("approved", True)),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass
class ModelOutput:
    text: str = ""
    parsed: Any = None
    probabilities: dict[str, float] = field(default_factory=dict)
    confidence: float | None = None
    latency_ms: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    cost_reported: bool = False
    reached_provider: bool = True
    raw: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CaseScore:
    case_id: str
    passed: bool
    score: float
    detail: dict[str, Any] = field(default_factory=dict)


@dataclass
class CandidateResult:
    candidate_id: str
    task_id: str
    quality: float
    pass_hat_k: float
    cost_usd: float
    latency_p50_ms: float
    latency_p95_ms: float
    n_cases: int
    n_repeats: int
    metrics: dict[str, Any] = field(default_factory=dict)
    pruned: bool = False
    prune_reason: str = ""
    synthetic_only: bool = False
    clears_bar: bool = False
    outputs: list[dict[str, Any]] = field(default_factory=list)
    n_errors: int = 0
    n_scored: int = 0
    error_rate: float = 0.0
    invalid: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TaskDecision:
    task_id: str
    task_type: str
    pick: dict[str, Any]
    fallback: dict[str, Any]
    why: str
    evidence: dict[str, Any]
    config_snippet: str = ""
    synthetic_only: bool = False
    code_recommended: bool = False
    suggestion_why: list[str] = field(default_factory=list)
    handover_to_human: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
