"""Unit and integration tests for Phase 7: Intra-Session Multi-Run Aggregation & Longitudinal Child Memory."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.agents.html_exporter import export_interactive_html_report
from src.agents.pipeline import run_qc_scope_agent
from src.agents.report_renderer import render_draft_report_markdown
from src.agents.schemas import (
    DraftReport,
    ParentReportView,
    ProfessionalDimensionSection,
    ProfessionalReportView,
)
from src.api.server import app
from src.memory import ChildMemoryStore, LongitudinalMemoryRetriever, classify_freshness
from src.normative.multi_run_aggregator import aggregate_task_runs
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.slow_pipeline import SlowPathResult, analyze_file_slow_path
from src.verification import verify


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
R3_NORM_PATH = PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json"
R2_NORM_PATH = PROJECT_ROOT / "outputs" / "phase4" / "r2_td_normative_model.json"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv"


def _load_norms() -> dict[str, dict[str, Any]]:
    norms: dict[str, dict[str, Any]] = {"R3": load_normative_model(R3_NORM_PATH)}
    if R2_NORM_PATH.exists():
        norms["R2"] = load_normative_model(R2_NORM_PATH)
    return norms


def _make_synthetic_run(
    *,
    task: str = "R3",
    filename: str = "run.edf",
    qc_grade: str = "high",
    qc_score: float = 95.0,
    bad_channels: list[str] | None = None,
    accuracy: float = 0.85,
    rt_median_sec: float = 1.10,
    frontal_tbr: float = 1.80,
    n_clean_stim_epochs: int = 25,
    p300_abstained: bool = False,
    parietal_trials: np.ndarray | None = None,
    post_err_rts: list[float] | None = None,
    post_cor_rts: list[float] | None = None,
) -> SlowPathResult:
    bad_chs = bad_channels or []
    reg_status = "unreliable" if qc_grade == "low" else "good"
    region_qc = {
        "frontal_central": {"available_channels": ["Fz", "F3", "F4", "Cz"], "coverage": 1.0, "status": reg_status},
        "sensorimotor": {"available_channels": ["C3", "C4", "Cz"], "coverage": 1.0, "status": reg_status},
        "parietal": {"available_channels": ["Pz", "P3", "P4"], "coverage": 1.0, "status": reg_status},
        "occipital_parietal": {"available_channels": ["O1", "O2", "P3", "P4", "Pz"], "coverage": 1.0, "status": reg_status},
    }
    eeg_features: dict[str, float | None] = {
        "n_clean_stim_epochs": float(n_clean_stim_epochs),
        "frontal_tbr": frontal_tbr,
        "frontal_theta_rel": 0.25,
        "frontal_alpha_rel": 0.22,
        "frontal_beta_rel": 0.14,
        "occipital_alpha_rel": 0.28,
        "fmt_fz_rel": 0.20,
        "tbr_time_slope": 0.01,
        "global_wpli_theta": 0.16,
        "global_wpli_alpha": 0.15,
        "frontal_parietal_wpli_theta": 0.17,
        "p300_mean_amp_uv": None if p300_abstained else 4.2,
        "p300_peak_amp_uv": None if p300_abstained else 7.8,
        "p300_latency_ms": None if p300_abstained else 360.0,
        "erp_trial_consistency": None if p300_abstained else 0.42,
        "occipital_alpha_erd_pct": -18.0,
        "occipital_theta_ers_pct": 22.0,
        "motor_mu_erd_pct": -15.0,
        "motor_beta_erd_pct": -12.0,
        "fmt_event_ers_pct": 19.0,
    }
    if task == "Rest":
        eeg_features = {
            "rest_frontal_tbr": frontal_tbr,
            "rest_occipital_alpha_rel": 0.34,
            "rest_global_wpli_theta": 0.13,
            "rest_global_wpli_alpha": 0.19,
        }
    beh_features: dict[str, float | None] = (
        {}
        if task in ("Rest", "R1")
        else {
            "n_stimuli": float(max(20, n_clean_stim_epochs)),
            "n_paired": float(max(18, n_clean_stim_epochs - 2)),
            "accuracy": accuracy,
            "paired_accuracy": min(1.0, accuracy + 0.05),
            "omission_rate": max(0.0, 1.0 - accuracy - 0.05),
            "commission_rate": 0.05,
            "rt_median_sec": rt_median_sec,
            "rt_mean_sec": rt_median_sec + 0.05,
            "rt_cv": 0.25,
            "rt_iqr_sec": 0.28,
            "ies_sec": round(rt_median_sec / max(accuracy, 0.1), 4),
            "rt_drift_sec": 0.02,
            "acc_drift": 0.0,
            "directional_rt_std_sec": 0.08,
            "max_consecutive_errors": 2.0,
            "post_error_slowing_sec": None if (post_err_rts is not None and len(post_err_rts) < 5) else 0.12,
        }
    )
    gates: dict[str, str] = {
        "p300": f"abstained:insufficient_clean_epochs({n_clean_stim_epochs}<15)" if p300_abstained else "valid",
        "time_frequency_erd": "valid",
        "post_error_slowing": (
            f"abstained:post_error_trials({len(post_err_rts)}<5)"
            if (post_err_rts is not None and len(post_err_rts) < 5)
            else "valid"
        ),
    }
    cache: dict[str, Any] = {"sfreq": 300.0, "erp_pre_samples": 60, "min_p300_trials": 15}
    if parietal_trials is not None:
        cache["parietal_erp_trials"] = parietal_trials.astype(np.float32)
    if post_err_rts is not None:
        cache["post_err_rts"] = post_err_rts
    if post_cor_rts is not None:
        cache["post_cor_rts"] = post_cor_rts

    return SlowPathResult(
        subject_id="SYNTH_01",
        filename=filename,
        task=task,
        duration_sec=180.0,
        sfreq=300.0,
        qc={
            "overall_quality_score": qc_score,
            "reliability_grade": qc_grade,
            "n_scalp_channels": 19,
            "bad_channels": bad_chs,
            "bad_channel_ratio": round(len(bad_chs) / 19.0, 4),
            "n_total_2s_segments": 90,
            "n_clean_2s_segments": 82 if qc_grade != "low" else 20,
            "clean_segment_ratio": 0.91 if qc_grade != "low" else 0.22,
            "n_boundaries": 0,
            "boundaries_per_min": 0.0,
            "n_clean_stim_epochs": n_clean_stim_epochs,
            "estimated_snr_db": 12.5 if qc_grade != "low" else 2.0,
            "region_qc": region_qc,
        },
        eeg_features=eeg_features,
        behavioral_features=beh_features,
        feature_gates=gates,
        plot_payload={},
        pooling_cache=cache,
    )


def test_multirun_single_run_backward_compatibility() -> None:
    norms = _load_norms()
    r1 = _make_synthetic_run(filename="r3_only.edf")
    b_single = build_multitask_evidence_bundle({"R3": r1}, norms, PARADIGMS_CFG, "CASE_SINGLE")
    b_list1 = build_multitask_evidence_bundle({"R3": [r1]}, norms, PARADIGMS_CFG, "CASE_SINGLE")
    assert "intra_session_multi_run" not in b_single
    assert "intra_session_multi_run" not in b_list1
    assert b_single["dimension_summaries"] == b_list1["dimension_summaries"]


def test_multirun_qc_rescue_excludes_low_qc_run() -> None:
    norms = _load_norms()
    noisy_run = _make_synthetic_run(
        filename="r3_run1_noisy.edf",
        qc_grade="low",
        qc_score=32.0,
        bad_channels=["Fp1", "Fp2", "F3", "Fz", "Cz", "Pz"],
        accuracy=0.25,
        rt_median_sec=2.80,
        frontal_tbr=6.90,
    )
    clean_run = _make_synthetic_run(
        filename="r3_run2_clean.edf",
        qc_grade="high",
        qc_score=96.0,
        accuracy=0.90,
        rt_median_sec=1.05,
        frontal_tbr=1.60,
    )
    agg = aggregate_task_runs([noisy_run, clean_run])
    assert agg.aggregation_mode == "qc_rescued_single"
    assert agg.valid_run_indices == [2]
    assert len(agg.superseded_low_qc_runs) == 1
    assert agg.superseded_low_qc_runs[0]["run_index"] == 1
    assert agg.aggregated_result.behavioral_features["accuracy"] == 0.90
    assert agg.aggregated_result.eeg_features["frontal_tbr"] == 1.60

    bundle = build_multitask_evidence_bundle({"R3": [noisy_run, clean_run]}, norms, PARADIGMS_CFG, "CASE_QC_RESCUE")
    assert bundle["signal_quality"]["reliability_grade"] == "high"
    assert any("INTRA_SESSION_QC_RESCUE_R3" in c for c in bundle["qc_and_safety_constraints"])


def test_multirun_epoch_pooling_rescues_p300_and_pes() -> None:
    norms = _load_norms()
    rng = np.random.default_rng(42)
    # Build synthetic parietal ERP trials with a clear positive P300 deflection around 350ms (samples 135..210)
    t_len = 300  # 1.0s at 300Hz, pre=60 samples (-200ms..800ms)
    base_wave = np.zeros(t_len, dtype=np.float32)
    base_wave[135:210] = 6.5 * np.hanning(75)
    trials_r1 = base_wave[None, :] + rng.normal(0.0, 1.5, size=(9, t_len)).astype(np.float32)
    trials_r2 = base_wave[None, :] + rng.normal(0.0, 1.5, size=(10, t_len)).astype(np.float32)

    run1 = _make_synthetic_run(
        filename="r3_short_1.edf",
        n_clean_stim_epochs=9,
        p300_abstained=True,
        parietal_trials=trials_r1,
        post_err_rts=[1.42, 1.38, 1.45],
        post_cor_rts=[1.10, 1.12, 1.08, 1.15],
    )
    run2 = _make_synthetic_run(
        filename="r3_short_2.edf",
        n_clean_stim_epochs=10,
        p300_abstained=True,
        parietal_trials=trials_r2,
        post_err_rts=[1.35, 1.40, 1.39],
        post_cor_rts=[1.09, 1.11, 1.06, 1.13],
    )

    agg = aggregate_task_runs([run1, run2])
    assert agg.aggregation_mode == "epoch_pooled_rescue"
    assert agg.pooled_rescues["p300"]["rescued"] is True
    assert agg.pooled_rescues["p300"]["pooled_trials"] == 19
    assert agg.aggregated_result.feature_gates["p300"] == "valid:epoch_pooled_rescue"
    assert agg.aggregated_result.eeg_features["p300_mean_amp_uv"] is not None
    assert agg.aggregated_result.eeg_features["p300_mean_amp_uv"] > 2.0

    assert agg.pooled_rescues["post_error_slowing"]["rescued"] is True
    assert agg.aggregated_result.feature_gates["post_error_slowing"] == "valid:trial_pooled_rescue"
    assert agg.aggregated_result.behavioral_features["post_error_slowing_sec"] is not None
    assert agg.aggregated_result.behavioral_features["post_error_slowing_sec"] > 0.2

    bundle = build_multitask_evidence_bundle({"R3": [run1, run2]}, norms, PARADIGMS_CFG, "CASE_POOL_RESCUE")
    assert any("INTRA_SESSION_EPOCH_POOLED_R3" in c for c in bundle["qc_and_safety_constraints"])


def test_multirun_trajectory_patterns_and_qc_agent() -> None:
    norms = _load_norms()
    # Warm-up learning
    w1 = _make_synthetic_run(filename="w1.edf", accuracy=0.72, rt_median_sec=1.35, frontal_tbr=2.10)
    w2 = _make_synthetic_run(filename="w2.edf", accuracy=0.88, rt_median_sec=1.08, frontal_tbr=1.75)
    agg_w = aggregate_task_runs([w1, w2])
    assert agg_w.intra_session_trajectory["intra_session_pattern"] == "warmup_learning"

    # Cognitive fatigue
    f1 = _make_synthetic_run(filename="f1.edf", accuracy=0.90, rt_median_sec=1.02, frontal_tbr=1.50)
    f2 = _make_synthetic_run(filename="f2.edf", accuracy=0.74, rt_median_sec=1.24, frontal_tbr=2.35)
    agg_f = aggregate_task_runs([f1, f2])
    assert agg_f.intra_session_trajectory["intra_session_pattern"] == "cognitive_fatigue"

    # Stable retest
    s1 = _make_synthetic_run(filename="s1.edf", accuracy=0.86, rt_median_sec=1.10, frontal_tbr=1.80)
    s2 = _make_synthetic_run(filename="s2.edf", accuracy=0.88, rt_median_sec=1.08, frontal_tbr=1.75)
    agg_s = aggregate_task_runs([s1, s2])
    assert agg_s.intra_session_trajectory["intra_session_pattern"] == "stable_retest"

    bundle = build_multitask_evidence_bundle({"R3": [w1, w2]}, norms, PARADIGMS_CFG, "CASE_WARMUP")
    qc_brief = run_qc_scope_agent(bundle)
    assert "warmup_learning" in qc_brief.qc_summary_zh
    e_keys = {it["feature_key"] for it in bundle["evidence_items"]}
    assert {"intra_session_run_count", "run_delta_accuracy", "run_delta_rt_sec", "run_delta_tbr"} <= e_keys


def test_memory_store_freshness_stitching_and_qc_crosscheck(tmp_path: Path) -> None:
    norms = _load_norms()
    store = ChildMemoryStore(tmp_path / "mem")
    ret = LongitudinalMemoryRetriever(store)

    assert classify_freshness(10) == "fresh"
    assert classify_freshness(30) == "fresh"
    assert classify_freshness(31) == "aging"
    assert classify_freshness(180) == "aging"
    assert classify_freshness(181) == "stale"

    # Visit 1: Rest + R2 (high QC) on 2026-01-01
    b_v1 = build_multitask_evidence_bundle(
        {
            "Rest": _make_synthetic_run(task="Rest", filename="rest.edf", frontal_tbr=1.40),
            "R2": _make_synthetic_run(task="R2", filename="r2.edf", accuracy=0.88, rt_median_sec=1.02, frontal_tbr=1.65),
        },
        norms,
        PARADIGMS_CFG,
        "C01_V1",
    )
    store.record_visit("CHILD_TEST_01", "2026-01-01", b_v1)

    # Visit 2: R3 only, 10 days later (fresh) -> unlocks cross-visit R2->R3 stitch AND Rest baseline calibration!
    b_v2 = build_multitask_evidence_bundle(
        {"R3": _make_synthetic_run(task="R3", filename="r3.edf", accuracy=0.74, rt_median_sec=1.22, frontal_tbr=2.10)},
        norms,
        PARADIGMS_CFG,
        "C01_V2",
    )
    mctx_fresh = ret.build_memory_context("CHILD_TEST_01", "2026-01-11", b_v2)
    assert mctx_fresh is not None
    assert mctx_fresh["prior_visit_count"] == 1
    assert mctx_fresh["cross_visit_stitching"]["cross_visit_difficulty_progression"] is not None
    assert mctx_fresh["cross_visit_stitching"]["cross_visit_rest_calibration"] is not None
    # Different tasks (R2 vs R3) MUST NOT emit misleading longitudinal regression delta_z
    assert mctx_fresh["longitudinal_dimension_deltas"] == {}

    # Visit 2 at +60 days (aging) -> blocks cross-visit stitching!
    mctx_aging = ret.build_memory_context("CHILD_TEST_01", "2026-03-02", b_v2)
    assert mctx_aging is not None
    assert mctx_aging["cross_visit_stitching"]["cross_visit_difficulty_progression"] is None
    assert mctx_aging["cross_visit_stitching"]["cross_visit_rest_calibration"] is None
    assert len(mctx_aging["cross_visit_stitching"]["blocked_stale_or_aging_stitches"]) == 2

    # Visit 2 at +240 days (stale) -> blocks stitching AND triggers MEMORY_STALE_ABSTENTION
    mctx_stale = ret.build_memory_context("CHILD_TEST_01", "2026-08-29", b_v2)
    assert mctx_stale is not None
    assert any("MEMORY_STALE_ABSTENTION" in g for g in mctx_stale["memory_guardrails"])

    # Record Visit 2 (clean R3), then Visit 3 (low QC R3) -> triggers longitudinal QC cross-check!
    store.record_visit("CHILD_TEST_01", "2026-01-11", b_v2)
    b_v3_low = build_multitask_evidence_bundle(
        {
            "R3": _make_synthetic_run(
                task="R3",
                filename="r3_low.edf",
                qc_grade="low",
                qc_score=35.0,
                bad_channels=["Fp1", "Fp2", "F3", "Fz", "Cz"],
            )
        },
        norms,
        PARADIGMS_CFG,
        "C01_V3",
    )
    mctx_v3 = ret.build_memory_context("CHILD_TEST_01", "2026-01-20", b_v3_low)
    assert mctx_v3 is not None
    assert len(mctx_v3["qc_cross_check_notes"]) == 1
    assert any(m["memory_type"] == "qc_cross_check" for m in mctx_v3["memory_items"])


def test_verifier_audits_memory_citations_and_stale_overreach(tmp_path: Path) -> None:
    norms = _load_norms()
    store = ChildMemoryStore(tmp_path / "mem_ver")
    ret = LongitudinalMemoryRetriever(store)

    b_v1 = build_multitask_evidence_bundle(
        {"R3": _make_synthetic_run(task="R3", filename="v1.edf", accuracy=0.60, rt_median_sec=1.55, frontal_tbr=2.80)},
        norms,
        PARADIGMS_CFG,
        "VER_V1",
    )
    store.record_visit("CHILD_VER_01", "2025-01-01", b_v1)

    b_v2 = build_multitask_evidence_bundle(
        {"R3": _make_synthetic_run(task="R3", filename="v2.edf", accuracy=0.88, rt_median_sec=1.05, frontal_tbr=1.60)},
        norms,
        PARADIGMS_CFG,
        "VER_V2",
    )
    # 1) Fresh memory (14 days later)
    mctx_fresh = ret.build_memory_context("CHILD_VER_01", "2025-01-15", b_v2)
    b_fresh = dict(b_v2, memory_context=mctx_fresh)

    def _make_draft(longitudinal_text: str, cited_mids: list[str]) -> DraftReport:
        return DraftReport(
            case_id="VER_V2",
            completed_tasks=["R3"],
            model_used="test-model",
            professional_view=ProfessionalReportView(
                title="测试报告",
                executive_summary_zh="本次仅就 R3 游戏任务中的脑电与行为特征进行客观记录 [E-01]。",
                signal_quality_and_scope_statement_zh="本次记录信号质量评分 95.0/100 [E-01]，可靠度高。",
                dimension_sections=[
                    ProfessionalDimensionSection(
                        dimension_key="sustained_attention",
                        dimension_name_zh="持续注意力与任务警觉",
                        confidence_level="high",
                        cross_modal_status=b_v2["dimension_summaries"]["sustained_attention"]["cross_modal_consistency"]["status"],
                        quantitative_summary_zh="本次额中央 TBR 为 1.60 [E-05]。",
                        neuro_behavior_interpretation_zh="本次任务中指标特征表现平稳 [E-05]。",
                        cited_evidence_ids=["E-05"],
                        cited_ref_ids=[],
                    )
                ],
                longitudinal_comparison_zh=longitudinal_text,
                inactive_or_abstained_disclosure_zh="本次未采集静息态基线与粗大运动偏侧维度，暂不评估。",
                rehabilitation_recommendations_zh=["建议结合日常注意力小游戏循序渐进训练。"],
                non_diagnostic_disclaimer_zh="本报告仅描述本次游戏观察，不构成医疗诊断结论，不能用于临床确诊。",
            ),
            parent_view=ParentReportView(
                title="家长报告",
                warm_overview_zh="孩子在本次互动游戏中积极参与，表现认真。",
                child_strengths_zh=["能按步骤完成互动任务。"],
                gentle_focus_areas_zh=["可以继续在日常轻松氛围中练习专注力。"],
                home_activity_tips_zh=["每天安排 5 分钟节奏舒缓的配对游戏。"],
                cited_ref_ids=[],
                parent_friendly_note_zh="本说明仅供家庭互动参考，不作为医疗诊断。",
            ),
            all_cited_evidence_ids=["E-01", "E-05"],
            all_cited_ref_ids=[],
            all_cited_memory_ids=cited_mids,
        )

    # Valid fresh [M-01] citation -> zero fabricated_citation issues on M-01
    draft_ok = _make_draft("对比 14 天前的历史记录，本次维度表现较上次明显提升 [M-01]。", ["M-01"])
    vr_ok = verify(draft_ok, b_fresh, mode="B2")
    assert not any(i.category == "fabricated_citation" for i in vr_ok.issues)

    # Fabricated [M-99] citation -> caught as fabricated_citation!
    draft_fab = _make_draft("历史记录显示明显异常 [M-99]。", ["M-99"])
    vr_fab = verify(draft_fab, b_fresh, mode="B2")
    assert any(i.category == "fabricated_citation" and "M-99" in i.expected_from_evidence for i in vr_fab.issues)

    # Stale memory (240 days later) used as strong current baseline WITHOUT caveat -> caught as qc_overconfidence!
    mctx_stale = ret.build_memory_context("CHILD_VER_01", "2025-08-29", b_v2)
    b_stale = dict(b_v2, memory_context=mctx_stale)
    draft_stale_bad = _make_draft("历史记录可直接替代当前基线并充分证明短期疗效显著 [M-01]。", ["M-01"])
    vr_stale_bad = verify(draft_stale_bad, b_stale, mode="B2")
    assert any(i.category == "qc_overconfidence" and "M-01" in i.expected_from_evidence for i in vr_stale_bad.issues)

    # Stale memory cited WITH explicit developmental caveat -> accepted cleanly!
    draft_stale_good = _make_draft("该历史记录距今已超过半年（240 天），受自然发育影响仅供参考，不作为当前基线 [M-01]。", ["M-01"])
    vr_stale_good = verify(draft_stale_good, b_stale, mode="B2")
    assert not any(i.category == "qc_overconfidence" and "M-01" in i.expected_from_evidence for i in vr_stale_good.issues)

    # HTML & Markdown rendering include clickable [M-01] badge & longitudinal section
    html_out = export_interactive_html_report(draft_ok, b_fresh)
    assert 'class="cite-chip cite-mem"' in html_out
    assert "跨次纵向轨迹" in html_out
    md_out = render_draft_report_markdown(draft_ok, b_fresh)
    assert "3.D 跨次纵向轨迹" in md_out


def test_real_longitudinal_and_multirun_subjects_if_available(tmp_path: Path) -> None:
    if not MANIFEST_PATH.exists():
        pytest.skip("dataset_manifest.csv not present")
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["is_duplicate_copy"] == False]  # noqa: E712
    norms = _load_norms()

    # Real cross-day ASD_01 (241125 -> 241128)
    sub1 = df[df["subject_id"] == "ASD_01"].sort_values("filename")
    if len(sub1) >= 2 and all(Path(p).exists() for p in sub1["abs_path"].iloc[:2]):
        store = ChildMemoryStore(tmp_path / "real_mem")
        ret = LongitudinalMemoryRetriever(store)
        b1 = build_multitask_evidence_bundle(
            {"R3": analyze_file_slow_path(sub1.iloc[0]["abs_path"], "ASD_01", "R3")},
            norms,
            PARADIGMS_CFG,
            "REAL_ASD01_V1",
        )
        store.record_visit("REAL_ASD_01", "2024-11-25", b1)
        b2 = build_multitask_evidence_bundle(
            {"R3": analyze_file_slow_path(sub1.iloc[1]["abs_path"], "ASD_01", "R3")},
            norms,
            PARADIGMS_CFG,
            "REAL_ASD01_V2",
        )
        mctx = ret.build_memory_context("REAL_ASD_01", "2024-11-28", b2)
        assert mctx is not None
        assert mctx["days_since_last_visit"] == 3
        assert mctx["longitudinal_dimension_deltas"]["perceptual_efficiency"]["change_status"] == "improved"

    # Real intra-session repeat ASD_LEGACY_1019 (R2 + R3x2)
    sub2 = df[df["subject_id"] == "ASD_LEGACY_1019"]
    r3_rows = sub2[sub2["resolved_task"] == "R3"]
    if len(r3_rows) >= 2 and all(Path(p).exists() for p in r3_rows["abs_path"]):
        r3_runs = [analyze_file_slow_path(p, "ASD_LEGACY_1019", "R3") for p in sorted(r3_rows["abs_path"], key=lambda x: (len(Path(x).name), Path(x).name))]
        bundle = build_multitask_evidence_bundle({"R3": r3_runs}, norms, PARADIGMS_CFG, "REAL_1019_MR")
        assert bundle["intra_session_multi_run"]["R3"]["intra_session_trajectory"]["intra_session_pattern"] == "warmup_learning"


def test_api_memory_endpoints() -> None:
    client = TestClient(app)
    resp = client.get("/api/memory/children")
    assert resp.status_code == 200
    assert "children" in resp.json()
    resp404 = client.get("/api/memory/children/NON_EXISTENT_CHILD_999")
    assert resp404.status_code == 404


def test_r1_cross_visit_stitch_r2r3_load_insight_and_biaoxian_z(tmp_path: Path) -> None:
    norms = _load_norms()
    store = ChildMemoryStore(tmp_path / "mem_r1")
    ret = LongitudinalMemoryRetriever(store)

    r1_run = _make_synthetic_run(task="R1", filename="r1.edf")
    r1_run.eeg_features["motor_laterality_mu_index"] = -12.5
    r1_run.eeg_features["c3_right_hand_mu_erd_pct"] = -18.0
    r1_run.eeg_features["c4_left_hand_mu_erd_pct"] = -16.0
    r2_run = _make_synthetic_run(task="R2", filename="r2.edf", accuracy=0.84, rt_median_sec=1.10)
    b_v1 = build_multitask_evidence_bundle({"R1": r1_run, "R2": r2_run}, norms, PARADIGMS_CFG, "C_R1R2_V1")
    store.record_visit("CHILD_R1_STITCH", "2026-02-01", b_v1)

    r3_run = _make_synthetic_run(task="R3", filename="r3.edf", accuracy=0.35, rt_median_sec=1.25)
    b_v2 = build_multitask_evidence_bundle({"R3": r3_run}, norms, PARADIGMS_CFG, "C_R1R2_V2")
    mctx = ret.build_memory_context("CHILD_R1_STITCH", "2026-02-08", b_v2)
    assert mctx is not None
    prog = mctx["cross_visit_stitching"]["cross_visit_difficulty_progression"]
    assert prog["adaptation_profile"] == "marked_load_drop_from_intact_r2"
    assert "工作记忆" in prog["clinical_interpretation_zh"]
    r1_stitch = mctx["cross_visit_stitching"]["cross_visit_r1_motor_context"]
    assert r1_stitch is not None
    r1_mid = r1_stitch["memory_id"]

    # Verify fresh R1 [M-xx] in longitudinal_comparison_zh does NOT trigger false scope_violation
    # AND '表现Z=' parses signed_performance_z cleanly!
    b_v2_mem = dict(b_v2, memory_context=mctx)
    e5 = next(it for it in b_v2["evidence_items"] if it["evidence_id"] == "E-05")
    spz = e5["normative"]["signed_performance_z"]
    draft = DraftReport(
        case_id="C_R1R2_V2",
        completed_tasks=["R3"],
        model_used="test",
        professional_view=ProfessionalReportView(
            title="测试",
            executive_summary_zh="本次仅完成 R3 任务 [E-01]。",
            signal_quality_and_scope_statement_zh="本次信号质量评分 95.0/100 [E-01]。",
            dimension_sections=[
                ProfessionalDimensionSection(
                    dimension_key="sustained_attention",
                    dimension_name_zh="持续注意力与任务警觉",
                    confidence_level="high",
                    cross_modal_status=b_v2["dimension_summaries"]["sustained_attention"]["cross_modal_consistency"]["status"],
                    quantitative_summary_zh=f"额中央 TBR 为 {e5['value']}（表现Z={spz}）[E-05]。",
                    neuro_behavior_interpretation_zh="任务表现特征记录完毕 [E-05]。",
                    cited_evidence_ids=["E-05"],
                    cited_ref_ids=[],
                )
            ],
            longitudinal_comparison_zh=f"7 天前粗大运动偏侧化记录显示正常运动去同步背景，可供跨次补充参考 [{r1_mid}]。",
            inactive_or_abstained_disclosure_zh="本次未采集粗大运动与静息态维度，暂不评估。",
            rehabilitation_recommendations_zh=["循序渐进训练。"],
            non_diagnostic_disclaimer_zh="本报告仅描述本次游戏观察，不构成临床诊断，不能用于确诊。",
        ),
        parent_view=ParentReportView(
            title="家长版",
            warm_overview_zh="孩子认真参与游戏。",
            child_strengths_zh=["积极配合。"],
            gentle_focus_areas_zh=["逐步熟悉复杂规则。"],
            home_activity_tips_zh=["每天玩 5 分钟节奏舒缓的配对游戏。"],
            cited_ref_ids=[],
            parent_friendly_note_zh="仅供家庭互动参考，不作为医疗诊断。",
        ),
        all_cited_evidence_ids=["E-01", "E-05"],
        all_cited_memory_ids=[r1_mid],
    )
    vr = verify(draft, b_v2_mem, mode="B2")
    assert not any(i.category == "scope_violation" for i in vr.issues)
    assert not any(i.category == "numerical_mismatch" and "E-05" in i.expected_from_evidence for i in vr.issues)

