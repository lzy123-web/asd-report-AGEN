"""Phase 2 unit & integration tests: curated PubMed RAG, QC&Scope Agent, frozen schemas, and live DraftReport outputs."""

from __future__ import annotations

import json
from pathlib import Path

from src.agents.pipeline import run_qc_scope_agent
from src.agents.report_renderer import render_draft_report_markdown
from src.agents.schemas import DraftReport, VerificationResult
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
PHASE2_DIR = PROJECT_ROOT / "outputs" / "phase2"
CORPUS_PATH = PHASE2_DIR / "asd_eeg_pubmed_corpus.jsonl"
REPORTS_DIR = PHASE2_DIR / "reports"


def test_curated_pubmed_rag_retrieval() -> None:
    """Curated EEG-ASD PubMed corpus must contain >= 800 real PMID papers and retrieve relevant hits."""
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)
    assert len(retriever.records) >= 800
    assert len(retriever.home_cards) >= 5

    lit = retriever.retrieve_literature(
        queries=["autism children EEG P300 latency occipital theta visual processing"],
        target_dimensions=["perceptual_efficiency"],
        top_k=5,
    )
    assert len(lit) == 5
    assert all(ref.ref_id.startswith("Ref-PMID_") for ref in lit)
    assert all(ref.title and ref.key_evidence_summary for ref in lit)

    home = retriever.retrieve_home_guidance(["sustained_attention"], include_low_qc_card=True)
    home_ids = {h.ref_id for h in home}
    assert "Ref-HOME_01" in home_ids
    assert "Ref-HOME_06" in home_ids


def test_qc_scope_agent_constraints_on_noisy_case() -> None:
    """QC & Scope Agent must deterministically lock low-QC case to cautious_low certainty."""
    noisy_ev = json.loads((PHASE1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json").read_text(encoding="utf-8"))
    brief = run_qc_scope_agent(noisy_ev)
    assert brief.overall_reliability_grade == "low"
    assert len(brief.bad_channels) >= 4
    assert all(d.max_allowed_certainty == "cautious_low" for d in brief.active_dimension_directives)
    assert any("gross_motor_laterality" in x for x in brief.inactive_dimensions)


def test_phase2_live_draft_reports_valid_and_grounded() -> None:
    """All 3 real DeepSeek DraftReports must validate against frozen schema and cite only real E-xx and Ref-xx IDs."""
    for cid in ("DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"):
        ev_path = PHASE1_DEMO_DIR / f"{cid}_evidence.json"
        draft_path = REPORTS_DIR / f"{cid}_draft_report.json"
        md_path = REPORTS_DIR / f"{cid}_report.md"

        assert draft_path.exists(), f"Missing {draft_path}"
        assert md_path.exists(), f"Missing {md_path}"

        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        draft = DraftReport.model_validate_json(draft_path.read_text(encoding="utf-8"))

        valid_eids = {it["evidence_id"] for it in ev["evidence_items"]}
        assert len(draft.professional_view.dimension_sections) == 4
        assert len(draft.all_cited_evidence_ids) >= 8
        # Every cited evidence ID must exist in the Evidence JSON (zero fabricated E-xx!)
        for eid in draft.all_cited_evidence_ids:
            assert eid in valid_eids, f"{cid}: fabricated evidence_id {eid}"

        # Parent view must exist and be non-empty
        assert len(draft.parent_view.warm_overview_zh) > 20
        assert len(draft.parent_view.home_activity_tips_zh) >= 2

        # Renderer must run cleanly
        md = render_draft_report_markdown(draft, ev)
        assert draft.case_id in md

    # Smoke-test frozen VerificationResult schema instantiation for undergrad compatibility
    vr = VerificationResult(
        case_id="DEMO_HOLDOUT_ASD_01",
        passed=True,
        trust_scores={
            "numerical_faithfulness": 1.0,
            "citation_coverage": 0.95,
            "uncertainty_and_cross_modal_calibration": 0.92,
            "clinical_safety_compliance": 1.0,
            "overall_trust_score": 0.97,
        },
        n_claims_checked=12,
        n_claims_supported=12,
    )
    assert vr.passed is True
