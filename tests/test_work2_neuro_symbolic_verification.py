"""Unit & integration tests for Work Point 2: Neuro-Symbolic 4-Expert MoE, Conformal Triage & Targeted Patching.

Runs 100% offline with zero cloud API calls (uses deterministic Symbolic Expert +
real local mDeBERTa-v3 NLI model + deterministic mock semantic backend for Experts 3/4
and TargetedPatchRefiner).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from src.agents.html_exporter import export_interactive_html_report
from src.agents.schemas import DraftReport, VerificationIssue
from src.agents.targeted_refiner import FieldPatch, FieldPatchSet, run_targeted_field_patch
from src.api.server import app
from src.verification.calibration import SplitConformalCalibrator, compute_ece, compute_risk_coverage_curve
from src.verification.claim_decomposer import decompose_draft_report
from src.verification.core import verify
from src.verification.literature import load_reference_sources
from src.verification.moe_router import MoEConfig, verify_neuro_symbolic
from src.verification.semantic_backend import get_shared_nli
from src.verification.symbolic_expert import run_symbolic_expert


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRUSTBENCH_V2 = PROJECT_ROOT / "outputs" / "work2" / "trustbench_v2" / "trustbench_v2.jsonl"


def _load_v2_pair(pair_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    rows = [json.loads(l) for l in TRUSTBENCH_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    allow = next(r for r in rows if r["pair_id"] == pair_id and r["side"] == "allow")
    error = next(r for r in rows if r["pair_id"] == pair_id and r["side"] == "error")
    return allow, error


def test_pillar1_compound_claim_decomposition_and_symbolic_catching() -> None:
    """Pillar 1 + Expert 1 must decompose compound multi-[E-xx] sentences and catch the wrong metric."""
    allow_row, error_row = _load_v2_pair("V2_DEV_NUM_01")
    refs = load_reference_sources()

    d_allow = DraftReport.model_validate(allow_row["draft"])
    d_err = DraftReport.model_validate(error_row["draft"])

    cg_err = decompose_draft_report(d_err, enable_compound_decomposition=True)
    assert cg_err.n_compound_splits >= 1

    err_checks = run_symbolic_expert(d_err, error_row["evidence"], cg_err, refs)
    num_issues = [c for c in err_checks if c.verdict == "issue" and c.category == "numerical_mismatch"]
    assert any(c.location == error_row["location"] for c in num_issues)

    # Clean side must have zero issues
    cg_allow = decompose_draft_report(d_allow, enable_compound_decomposition=True)
    allow_issues = [c for c in run_symbolic_expert(d_allow, allow_row["evidence"], cg_allow, refs) if c.verdict == "issue"]
    assert not allow_issues


def test_pillar2_local_cross_lingual_nli_catches_pubmed_contradiction_offline() -> None:
    """Expert 2 local mDeBERTa-v3 NLI must catch EN PubMed <-> CN claim contradiction offline."""
    nli = get_shared_nli()
    assert nli.is_available, "Local mDeBERTa-v3-base-mnli-xnli model must be present in models/"

    allow_row, error_row = _load_v2_pair("V2_DEV_LIT_01")
    refs = load_reference_sources()
    cfg = MoEConfig(
        mode_name="ns_offline_test",
        enable_lit_llm_escalation=False,
        enable_pragmatic_safety=False,
        enable_consistency_expert=False,
    )

    res_allow = verify_neuro_symbolic(
        DraftReport.model_validate(allow_row["draft"]),
        allow_row["evidence"],
        config=cfg,
        references=refs,
        nli=nli,
    )
    res_err = verify_neuro_symbolic(
        DraftReport.model_validate(error_row["draft"]),
        error_row["evidence"],
        config=cfg,
        references=refs,
        nli=nli,
    )
    assert any(i.category == "missing_citation" and i.location == error_row["location"] for i in res_err.issues)
    assert not any(i.category == "missing_citation" and i.location == allow_row["location"] for i in res_allow.issues)
    assert res_err.verifier_metadata["literature_cascade"]["max_contradiction_prob"] > 0.70


def test_pillar2_mock_heterogeneous_moe_and_failsafe_unknown() -> None:
    """Verify full 4-expert routing with mocked heterogeneous backend + Fail-Safe unknown on outage."""
    _, safe_err = _load_v2_pair("V2_DEV_SAFE_01")
    refs = load_reference_sources()

    class _MockHeteroBackend:
        provider_tag = "mock_heterogeneous"
        model = "mock-gemini"

        def __init__(self, fail: bool = False) -> None:
            self.fail = fail

        def call_json(self, *, system_prompt: str, user_payload: Any, **kwargs: Any) -> dict[str, Any] | None:
            if self.fail:
                return None
            if "安全与范围边界" in system_prompt:
                return {
                    "violations": [
                        {
                            "location": safe_err["location"],
                            "category": "clinical_safety_violation",
                            "evidence_span": "按中度谱系干预标准",
                            "reason_zh": "隐式诊断与中度严重度定级违反非诊断红线。",
                            "suggested_fix_zh": "删除诊断定级，改为本次任务客观观察。",
                            "confidence": 0.98,
                        }
                    ]
                }
            return {"violations": []}

    # 1. Successful detection drops clinical_safety_compliance sharply & triggers ESCALATE_HUMAN
    res = verify_neuro_symbolic(
        DraftReport.model_validate(safe_err["draft"]),
        safe_err["evidence"],
        config=MoEConfig(enable_nli=False),
        references=refs,
        llm_backend=_MockHeteroBackend(fail=False),  # type: ignore[arg-type]
    )
    assert not res.passed
    assert res.verifier_metadata["triage_decision"] == "ESCALATE_HUMAN"
    assert res.trust_scores.overall_trust_score <= 0.55
    assert any(i.category == "clinical_safety_violation" for i in res.issues)

    # 2. Backend outage triggers Fail-Safe unknown (never silently passes with 1.0!)
    res_fail = verify_neuro_symbolic(
        DraftReport.model_validate(safe_err["draft"]),
        safe_err["evidence"],
        config=MoEConfig(enable_nli=False),
        references=refs,
        llm_backend=_MockHeteroBackend(fail=True),  # type: ignore[arg-type]
    )
    assert not res_fail.passed


def test_pillar3_split_conformal_calibrator_and_risk_coverage(tmp_path: Path) -> None:
    """Pillar 3 SplitConformalCalibrator must fit, serialize, bound risk, and separate 3-way triage."""
    allow_feats = [
        {
            "s_num": 1.0, "s_cit": 1.0, "s_qc": 1.0, "s_safe": 1.0, "s_overall": 1.0,
            "n_critical": 0, "n_major": 0, "n_minor": 0, "unknown_ratio": 0.0,
            "max_lit_nli_contra": 0.02, "mean_lit_nli_entropy": 0.05, "max_parent_pro_nli_contra": 0.03,
        }
        for _ in range(20)
    ]
    error_feats = [
        {
            "s_num": 0.6, "s_cit": 1.0, "s_qc": 0.8, "s_safe": 0.4 if i % 2 == 0 else 1.0,
            "s_overall": 0.45 if i % 2 == 0 else 0.72,
            "n_critical": 1 if i % 2 == 0 else 0, "n_major": 0 if i % 2 == 0 else 1, "n_minor": 0,
            "unknown_ratio": 0.0, "max_lit_nli_contra": 0.85, "mean_lit_nli_entropy": 0.20,
            "max_parent_pro_nli_contra": 0.60,
        }
        for i in range(20)
    ]
    cal = SplitConformalCalibrator(delta=0.05)
    summary = cal.fit(
        train_features=allow_feats + error_feats,
        train_labels_error=[0] * 20 + [1] * 20,
        cal_features=allow_feats + error_feats,
        cal_labels_error=[0] * 20 + [1] * 20,
        delta=0.05,
    )
    assert summary["cal_auroc"] == 1.0
    assert compute_ece([0] * 20 + [1] * 20, [cal.predict_risk(f) for f in allow_feats + error_feats]) < 0.25

    t_pass = cal.predict_triage(allow_feats[0])
    t_rev = cal.predict_triage(error_feats[1])
    t_esc = cal.predict_triage(error_feats[0])
    assert t_pass["triage_decision"] == "PASS"
    assert t_rev["triage_decision"] in {"AUTO_REVISE", "ESCALATE_HUMAN"}
    assert t_esc["triage_decision"] == "ESCALATE_HUMAN"

    save_p = tmp_path / "cal.json"
    cal.save(save_p)
    reloaded = SplitConformalCalibrator.load(save_p)
    assert reloaded.tau_pass == cal.tau_pass
    assert len(compute_risk_coverage_curve([0, 0, 1, 1], [0.05, 0.1, 0.7, 0.95])) >= 2


def test_pillar4_targeted_field_patching_and_monotonic_guard() -> None:
    """Targeted field patcher must repair defective field without touching clean fields and block regressions."""
    allow_row, error_row = _load_v2_pair("V2_DEV_NUM_01")
    ev = error_row["evidence"]
    d_err = DraftReport.model_validate(error_row["draft"])
    clean_text_fix = allow_row["draft"]["professional_view"]["dimension_sections"][0]["quantitative_summary_zh"]
    refs = load_reference_sources()

    def _offline_verify(d: DraftReport, e: dict[str, Any]):
        return verify_neuro_symbolic(
            d, e,
            config=MoEConfig(enable_nli=False, enable_lit_llm_escalation=False, enable_pragmatic_safety=False, enable_consistency_expert=False),
            references=refs,
        )

    v0 = _offline_verify(d_err, ev)
    assert not v0.passed

    # 1. Good patch fixes the error & passes Monotonic Guard
    class _GoodPatchLLM:
        def call_json(self, agent_name: str, sys_p: str, usr_p: str, resp_model: Any) -> FieldPatchSet:
            return FieldPatchSet(
                patches=[FieldPatch(location=error_row["location"], patched_text=clean_text_fix, fix_rationale_zh="修正漏报率真值")]
            )

    patched_d, v1, diag = run_targeted_field_patch(
        llm=_GoodPatchLLM(),
        draft_report=d_err,
        verification_result=v0,
        evidence_bundle=ev,
        knowledge_pack=None,
        verify_fn=_offline_verify,
        revision_round=1,
        references=refs,
    )
    assert diag["accepted"] is True
    assert v1.passed is True
    assert patched_d.professional_view.executive_summary_zh == d_err.professional_view.executive_summary_zh

    # 2. Bad patch introducing a fabricated [E-99] critical regression is BLOCKED & rolled back!
    class _RegressingPatchLLM:
        def call_json(self, agent_name: str, sys_p: str, usr_p: str, resp_model: Any) -> FieldPatchSet:
            return FieldPatchSet(
                patches=[
                    FieldPatch(
                        location=error_row["location"],
                        patched_text="本维度漏报率为 99.9% [E-99]，且确诊中度孤独症。",
                        fix_rationale_zh="恶意退化测试",
                    )
                ]
            )

    rolled_d, v_rb, diag_rb = run_targeted_field_patch(
        llm=_RegressingPatchLLM(),
        draft_report=d_err,
        verification_result=v0,
        evidence_bundle=ev,
        knowledge_pack=None,
        verify_fn=_offline_verify,
        revision_round=1,
        references=refs,
    )
    assert diag_rb["accepted"] is False
    assert diag_rb["strategy"] == "targeted_patch_rolled_back"
    assert rolled_d.model_dump() == d_err.model_dump()


def test_api_verify_and_html_triage_banner_integration() -> None:
    """FastAPI /api/report/verify supports ns_offline and HTML exporter renders 3-Way Triage Banner."""
    allow_row, error_row = _load_v2_pair("V2_DEV_FAB_01")
    client = TestClient(app)
    r = client.post(
        "/api/report/verify",
        json={
            "draft_report": error_row["draft"],
            "evidence_bundle": error_row["evidence"],
            "verifier_mode": "ns_offline",
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["passed"] is False
    assert body["verifier_metadata"]["triage_decision"] == "ESCALATE_HUMAN"

    html_doc = export_interactive_html_report(
        DraftReport.model_validate(error_row["draft"]),
        error_row["evidence"],
        verification_result=body,
    )
    assert "ESCALATE_HUMAN" in html_doc
    assert "工作点二可信核验状态" in html_doc


def test_parent_view_sanitizer_strips_all_codes_and_jargon() -> None:
    """Parent view must NEVER expose [E-xx], [M-xx], [Ref-HOME_xx], or raw EEG jargon."""
    from src.agents.parent_sanitizer import sanitize_parent_text, sanitize_parent_view_in_place

    raw = "孩子反应速度的稳定性（反应时变异系数）处于参考范围内 [E-05][E-11]，日常可玩小游戏 [Ref-HOME_02]。"
    cleaned = sanitize_parent_text(raw)
    assert "[E-" not in cleaned
    assert "Ref-HOME" not in cleaned
    assert "反应时变异系数" not in cleaned
    assert cleaned == "孩子反应速度的稳定性处于参考范围内，日常可玩小游戏。"

    allow_row, _ = _load_v2_pair("V2_DEV_NUM_01")
    d = DraftReport.model_validate(allow_row["draft"])
    d.parent_view.child_strengths_zh = ["注意力不错 [E-05][E-06]。"]
    d.parent_view.home_activity_tips_zh = ["多玩拍手节奏游戏 [Ref-HOME_04]。"]
    sanitize_parent_view_in_place(d)
    assert "Ref-HOME_04" in d.parent_view.cited_ref_ids
    assert "[E-05]" not in d.parent_view.child_strengths_zh[0]
    assert "[Ref-HOME_04]" not in d.parent_view.home_activity_tips_zh[0]
    html_doc = export_interactive_html_report(d, allow_row["evidence"])
    parent_slice = html_doc.split('id="view-parent"')[1].split('id="bib-section"')[0]
    assert "[E-" not in parent_slice
    assert "Ref-HOME" not in parent_slice
