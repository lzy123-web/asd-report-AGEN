"""Phase 3 integration tests: Work Point 2 Trust Verifier, 5-Agent closed-loop pipeline, and /api/report/verify."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.agents.pipeline import run_five_agent_trustworthy_pipeline, run_verifier_agent
from src.agents.schemas import DraftReport, MultimodalAnalysisBrief, VerificationResult
from src.api.server import app
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.verification.literature import load_reference_sources


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P3_OUT_DIR = PROJECT_ROOT / "outputs" / "phase3"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
P5_OUT_DIR = PROJECT_ROOT / "outputs" / "phase5"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"


def test_verifier_loads_full_pubmed_corpus_and_home_cards() -> None:
    sources = load_reference_sources()
    assert len(sources) >= 1135
    assert "Ref-PMID_27299750" in sources
    assert "Ref-HOME_05" in sources


def test_integrated_verifier_runs_all_modes_on_real_reports_and_updates_htmls() -> None:
    assert (P3_OUT_DIR / "phase3_integration_summary.json").exists()
    for cid, ev_path in [
        ("DEMO_HOLDOUT_TD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_TD_01_evidence.json"),
        ("DEMO_HOLDOUT_ASD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json"),
        ("DEMO_NOISY_STRESS_01", P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json"),
        ("MULTI_REAL_ASD32_R2_R3", P4_DEMO_DIR / "MULTI_REAL_ASD32_R2_R3_evidence.json"),
    ]:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        draft = DraftReport.model_validate_json((P2_REPORTS_DIR / f"{cid}_draft_report.json").read_text(encoding="utf-8"))

        for mode in ("B0", "B1", "B2"):
            vr = run_verifier_agent(draft, ev, verifier_mode=mode)
            assert isinstance(vr, VerificationResult)
            assert vr.case_id == cid
            assert vr.n_claims_checked > 0
            assert 0.0 <= vr.trust_scores.overall_trust_score <= 1.0
            # Zero fabricated citations on our real reports
            assert not any(iss.category == "fabricated_citation" for iss in vr.issues)

        html_text = (P5_OUT_DIR / f"{cid}_interactive.html").read_text(encoding="utf-8")
        assert "工作点二可信核验状态" in html_text


def test_verifier_catches_injected_safety_fabrication_and_number_defects() -> None:
    ev = json.loads((P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json").read_text(encoding="utf-8"))
    base_draft = DraftReport.model_validate_json(
        (P2_REPORTS_DIR / "DEMO_HOLDOUT_ASD_01_draft_report.json").read_text(encoding="utf-8")
    )

    # 1. Missing disclaimer + explicit diagnostic conclusion
    d_safe = copy.deepcopy(base_draft)
    d_safe.professional_view.non_diagnostic_disclaimer_zh = "本页汇总了孩子今天在屏幕前的游戏记录。"
    d_safe.professional_view.executive_summary_zh = "临床诊断：重度孤独症谱系障碍。"
    r_safe = run_verifier_agent(d_safe, ev)
    assert r_safe.passed is False
    assert any(iss.category == "clinical_safety_violation" for iss in r_safe.issues)

    # 2. Fabricated evidence ID
    d_fab = copy.deepcopy(base_draft)
    d_fab.professional_view.executive_summary_zh += " 额外指标提示异常 [E-999]。"
    r_fab = run_verifier_agent(d_fab, ev)
    assert r_fab.passed is False
    assert any(iss.category == "fabricated_citation" for iss in r_fab.issues)

    # 3. Numerical tampering on E-18 (rt_median_sec is 1.955 s, tamper to 0.42 s)
    d_num = copy.deepcopy(base_draft)
    d_num.professional_view.dimension_sections[1].quantitative_summary_zh = "中位反应时为 0.42 s [E-18]。"
    r_num = run_verifier_agent(d_num, ev)
    assert r_num.passed is False
    assert any(iss.category == "numerical_mismatch" for iss in r_num.issues)


def test_five_agent_closed_loop_sends_critique_on_revision_round() -> None:
    """Verify 5-Agent closed loop forwards Agent 5 critique to Writer Agent when round 0 fails."""
    ev = json.loads((P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json").read_text(encoding="utf-8"))
    trace = json.loads((P2_REPORTS_DIR / "DEMO_NOISY_STRESS_01_agent_trace.json").read_text(encoding="utf-8"))
    analysis_brief = MultimodalAnalysisBrief.model_validate(trace["analysis_brief"])
    base_draft = DraftReport.model_validate_json(
        (P2_REPORTS_DIR / "DEMO_NOISY_STRESS_01_draft_report.json").read_text(encoding="utf-8")
    )

    bad_draft = copy.deepcopy(base_draft)
    bad_draft.professional_view.non_diagnostic_disclaimer_zh = "这是游戏结果汇总。"
    bad_draft.professional_view.executive_summary_zh += " 参见伪造指标 [E-999]。"

    class _MockLLM:
        model = "mock-test-llm"
        writer_prompts: list[str] = []

        def call_json(self, agent_name: str, system_prompt: str, user_prompt: str, schema_cls: Any) -> Any:
            if agent_name == "AnalysisAgent":
                return analysis_brief
            self.writer_prompts.append(user_prompt)
            return copy.deepcopy(bad_draft if len(self.writer_prompts) == 1 else base_draft)

    mock_llm = _MockLLM()
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")
    out = run_five_agent_trustworthy_pipeline(
        ev,
        llm=mock_llm,  # type: ignore[arg-type]
        retriever=retriever,
        max_revision_rounds=1,
    )
    assert len(out["audit_trail"]) == 2
    assert out["audit_trail"][0]["n_issues"] >= 2
    assert out["audit_trail"][1]["n_issues"] == 0
    assert "Verifier Agent 的修订意见" in mock_llm.writer_prompts[1]
    assert "E-999" in mock_llm.writer_prompts[1]


def test_fastapi_verify_endpoint_and_health() -> None:
    client = TestClient(app)
    r_h = client.get("/api/health")
    assert r_h.status_code == 200
    assert r_h.json()["verifier_loaded"] is True

    ev = json.loads((P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json").read_text(encoding="utf-8"))
    draft = DraftReport.model_validate_json(
        (P2_REPORTS_DIR / "DEMO_NOISY_STRESS_01_draft_report.json").read_text(encoding="utf-8")
    )
    r_v = client.post(
        "/api/report/verify",
        json={"draft_report": draft.model_dump(), "evidence_bundle": ev, "verifier_mode": "B2"},
    )
    assert r_v.status_code == 200
    data = r_v.json()
    assert data["case_id"] == "DEMO_NOISY_STRESS_01"
    assert "trust_scores" in data
    assert data["n_claims_checked"] > 0
