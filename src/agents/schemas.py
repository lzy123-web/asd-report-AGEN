"""Frozen Pydantic v2 data contracts shared across Phase 2 (Generation) and Phase 3 (Verification)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class DimensionScopeDirective(BaseModel):
    dimension_key: str
    dimension_name_zh: str
    status: Literal["active_high_conf", "active_moderate_conf", "active_low_conf", "abstained_inactive"]
    max_allowed_certainty: Literal["high", "moderate", "cautious_low", "forbid_evaluation"]
    qc_note: str


class QCScopeBrief(BaseModel):
    """Output of Agent 1 (QC & Scope Agent)."""

    case_id: str
    overall_reliability_grade: Literal["high", "moderate", "low"]
    overall_quality_score: float
    bad_channels: list[str] = Field(default_factory=list)
    active_dimension_directives: list[DimensionScopeDirective]
    inactive_dimensions: list[str] = Field(default_factory=list)
    abstained_features: list[str] = Field(default_factory=list)
    mandatory_guardrails: list[str] = Field(default_factory=list)
    qc_summary_zh: str


class DimensionAttribution(BaseModel):
    dimension_key: str
    dimension_name_zh: str
    display_index_0_100: float | None = None
    composite_performance_z: float | None = None
    cross_modal_status: str
    key_eeg_findings: list[str] = Field(default_factory=list)
    key_behavior_findings: list[str] = Field(default_factory=list)
    cross_modal_interpretation_zh: str
    cited_evidence_ids: list[str] = Field(default_factory=list)


class MultimodalAnalysisBrief(BaseModel):
    """Output of Agent 2 (Analysis Agent / Evidence Investigator)."""

    case_id: str
    overall_profile_summary_zh: str
    strengths_zh: list[str] = Field(default_factory=list)
    attention_needed_zh: list[str] = Field(default_factory=list)
    dimension_attributions: list[DimensionAttribution]
    rag_search_queries: list[str] = Field(default_factory=list)


class ToolCallTraceItem(BaseModel):
    """One deterministic read-only tool invocation performed inside the Agentic Evidence Investigator loop."""

    step: int
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    result_summary_zh: str = ""
    returned_ids: list[str] = Field(default_factory=list)
    top_relevance_score: float | None = None
    latency_ms: float = 0.0


class InvestigationTrace(BaseModel):
    """Full audit trace of the bounded Tool-Using Evidence Investigator loop."""

    case_id: str
    mode: Literal["agentic_tool_loop", "single_shot"] = "agentic_tool_loop"
    n_loop_steps: int = 0
    n_tool_calls: int = 0
    n_pubmed_searches: int = 0
    n_query_refinements: int = 0
    dimensions_inspected: list[str] = Field(default_factory=list)
    memory_queried: bool = False
    candidate_pubmed_pool_size: int = 0
    selected_pubmed_ref_ids: list[str] = Field(default_factory=list)
    selection_rationale_zh: str = ""
    tool_calls: list[ToolCallTraceItem] = Field(default_factory=list)


class InvestigatorSynthesisOutput(BaseModel):
    """Final structured synthesis produced after the Investigator exits its tool-calling loop."""

    analysis_brief: MultimodalAnalysisBrief
    selected_literature_ref_ids: list[str] = Field(default_factory=list)
    selected_home_ref_ids: list[str] = Field(default_factory=list)
    selection_rationale_zh: str = ""


class KnowledgeReference(BaseModel):
    ref_id: str  # e.g. "Ref-PMID_41380658" or "Ref-HOME_01"
    source_type: Literal["pubmed_literature", "home_guidance"]
    title: str
    citation_meta: str  # Journal, Year, DOI or Guidance Category
    relevant_dimensions: list[str] = Field(default_factory=list)
    key_evidence_summary: str
    relevance_score: float = 0.0


class RetrievedKnowledgePack(BaseModel):
    """Output of Agent 3 (Clinical RAG Agent)."""

    case_id: str
    queries_used: list[str] = Field(default_factory=list)
    literature_references: list[KnowledgeReference] = Field(default_factory=list)
    home_guidance_references: list[KnowledgeReference] = Field(default_factory=list)


class ProfessionalDimensionSection(BaseModel):
    dimension_key: str
    dimension_name_zh: str
    confidence_level: Literal["high", "moderate", "low"]
    cross_modal_status: str
    quantitative_summary_zh: str
    neuro_behavior_interpretation_zh: str
    cited_evidence_ids: list[str] = Field(default_factory=list)
    cited_ref_ids: list[str] = Field(default_factory=list)


class ProfessionalReportView(BaseModel):
    title: str
    executive_summary_zh: str
    signal_quality_and_scope_statement_zh: str
    dimension_sections: list[ProfessionalDimensionSection]
    cross_task_comparison_zh: str = ""
    intra_session_dynamics_zh: str = ""
    longitudinal_comparison_zh: str = ""
    inactive_or_abstained_disclosure_zh: str
    rehabilitation_recommendations_zh: list[str] = Field(default_factory=list)
    non_diagnostic_disclaimer_zh: str


class ParentReportView(BaseModel):
    title: str
    warm_overview_zh: str
    child_strengths_zh: list[str] = Field(default_factory=list)
    gentle_focus_areas_zh: list[str] = Field(default_factory=list)
    home_activity_tips_zh: list[str] = Field(default_factory=list)
    cited_ref_ids: list[str] = Field(default_factory=list)
    parent_friendly_note_zh: str


class DraftReport(BaseModel):
    """Frozen output contract of Agent 4 (Dual-View Writer Agent) -> Input to Phase 3 Verifier."""

    schema_version: str = "1.0.0"
    case_id: str
    completed_tasks: list[str]
    model_used: str
    revision_round: int = 0
    professional_view: ProfessionalReportView
    parent_view: ParentReportView
    all_cited_evidence_ids: list[str] = Field(default_factory=list)
    all_cited_ref_ids: list[str] = Field(default_factory=list)
    all_cited_memory_ids: list[str] = Field(default_factory=list)
    reference_bibliography: list[KnowledgeReference] = Field(default_factory=list)


# --- Frozen Phase 3 Trust Verifier Output Contract ---
class VerificationIssue(BaseModel):
    issue_id: str
    category: Literal[
        "numerical_mismatch",
        "direction_reversal",
        "fabricated_citation",
        "missing_citation",
        "clinical_safety_violation",
        "qc_overconfidence",
        "scope_violation",
        "cross_modal_inconsistency",
        "parent_pro_contradiction",
    ]
    severity: Literal["critical", "major", "minor"]
    location: str  # e.g. "professional_view.dimension_sections[1]"
    claim_text: str
    expected_from_evidence: str
    suggested_fix_zh: str


class FourDimTrustScore(BaseModel):
    numerical_faithfulness: float = Field(ge=0.0, le=1.0)
    citation_coverage: float = Field(ge=0.0, le=1.0)
    uncertainty_and_cross_modal_calibration: float = Field(ge=0.0, le=1.0)
    clinical_safety_compliance: float = Field(ge=0.0, le=1.0)
    overall_trust_score: float = Field(ge=0.0, le=1.0)


class VerificationResult(BaseModel):
    """Frozen output contract expected from Phase 3 (Trust Verifier / Critic Agent)."""

    schema_version: str = "1.0.0"
    case_id: str
    passed: bool
    trust_scores: FourDimTrustScore
    n_claims_checked: int
    n_claims_supported: int
    issues: list[VerificationIssue] = Field(default_factory=list)
    structured_critique_for_writer: str = ""
    verifier_metadata: dict[str, Any] = Field(default_factory=dict)
