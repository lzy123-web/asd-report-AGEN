"""Pydantic v2 contracts for the 3-Tier Longitudinal Child Memory System (L1 Episodic, L2 Profile, L3 Intervention)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class EpisodicVisitRecord(BaseModel):
    """L1 Episodic Memory: immutable snapshot of a single clinical visit for one anonymized child."""

    visit_id: str
    child_uid: str
    visit_date: str  # ISO YYYY-MM-DD
    case_id: str
    completed_tasks: list[str]
    task_run_counts: dict[str, int] = Field(default_factory=dict)
    overall_reliability_grade: Literal["high", "moderate", "low"]
    overall_quality_score: float
    bad_channels: list[str] = Field(default_factory=list)
    duration_sec: float = 0.0
    verification_passed: bool | None = None
    dimension_z_scores: dict[str, float | None] = Field(default_factory=dict)
    dimension_cross_modal: dict[str, str] = Field(default_factory=dict)
    task_key_features: dict[str, dict[str, float | None]] = Field(default_factory=dict)
    task_qc_grades: dict[str, str] = Field(default_factory=dict)
    intra_session_patterns: dict[str, str] = Field(default_factory=dict)
    focus_dimensions: list[str] = Field(default_factory=list)
    rehab_recommendations_zh: list[str] = Field(default_factory=list)
    home_tips_zh: list[str] = Field(default_factory=list)


class ChildLongitudinalProfile(BaseModel):
    """L2 Structured Semantic Profile: deterministically derived from L1 episodic visits (zero LLM mutation)."""

    child_uid: str
    total_visits: int = 0
    first_visit_date: str | None = None
    latest_visit_date: str | None = None
    completed_task_history: dict[str, int] = Field(default_factory=dict)
    latest_valid_task_visit: dict[str, dict[str, Any]] = Field(default_factory=dict)
    dimension_trajectories: dict[str, list[dict[str, Any]]] = Field(default_factory=dict)
    recurring_cross_modal_patterns: list[str] = Field(default_factory=list)
    operational_notes_zh: list[str] = Field(default_factory=list)


class InterventionFollowUpItem(BaseModel):
    """L3 Intervention Working Memory: tracks prior recommendations for progressive non-repetitive follow-up."""

    source_visit_id: str
    source_visit_date: str
    target_dimensions: list[str] = Field(default_factory=list)
    rehab_recommendations_zh: list[str] = Field(default_factory=list)
    home_tips_zh: list[str] = Field(default_factory=list)
    status: Literal["pending_followup", "improved", "stable", "needs_adjustment"] = "pending_followup"


class MemoryEvidenceItem(BaseModel):
    """Strictly isolated historical evidence citation [M-01..M-K] with temporal freshness metadata."""

    memory_id: str  # e.g. "M-01"
    memory_type: Literal[
        "cross_visit_task_stitch",
        "cross_visit_rest_baseline",
        "longitudinal_delta",
        "qc_cross_check",
        "intervention_followup",
        "operational_prior",
    ]
    source_visit_id: str
    source_visit_date: str
    days_ago: int
    freshness_tier: Literal["fresh", "aging", "stale"]
    task: str
    dimension: str
    name_zh: str
    value: float | None = None
    prior_value: float | None = None
    current_value: float | None = None
    delta_value: float | None = None
    unit: str = ""
    change_status: str = ""
    summary_zh: str


class ChildMemoryContext(BaseModel):
    """Compact deterministic memory pack injected into EvidenceBundle['memory_context']."""

    schema_version: str = "1.0.0"
    child_uid: str
    current_visit_date: str
    prior_visit_count: int
    latest_prior_visit_date: str | None = None
    days_since_last_visit: int | None = None
    freshness_policy: dict[str, int] = Field(
        default_factory=lambda: {"fresh_max_days": 30, "aging_max_days": 180}
    )
    cross_visit_stitching: dict[str, Any] = Field(default_factory=dict)
    longitudinal_dimension_deltas: dict[str, Any] = Field(default_factory=dict)
    qc_cross_check_notes: list[str] = Field(default_factory=list)
    intervention_followup: dict[str, Any] = Field(default_factory=dict)
    operational_prep_hints: list[str] = Field(default_factory=list)
    memory_items: list[MemoryEvidenceItem] = Field(default_factory=list)
    memory_guardrails: list[str] = Field(default_factory=list)
