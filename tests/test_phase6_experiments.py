"""Phase 6-A verification tests for thesis quantitative experiments, ablation tables, and 300 DPI figures."""

from __future__ import annotations

import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TABLES_DIR = PROJECT_ROOT / "outputs" / "phase6" / "tables"
FIGS_DIR = PROJECT_ROOT / "outputs" / "phase6" / "figures"


def test_exp1_holdout_validity_outputs_and_figures() -> None:
    s_path = TABLES_DIR / "exp1_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["r3_holdout_n_files"] == 20
    assert data["r2_holdout_n_files"] == 19
    dim_map = {d["dimension_key"]: d for d in data["r3_holdout_dimension_stats"]}
    assert dim_map["cognitive_motor_integration"]["auc"] >= 0.85
    assert dim_map["perceptual_efficiency"]["auc"] >= 0.75
    assert (FIGS_DIR / "fig1_holdout_dimension_validity.png").exists()
    assert (FIGS_DIR / "fig2_eeg_behavior_corr_heatmap.png").exists()


def test_exp2_realtime_latency_meets_budget() -> None:
    s_path = TABLES_DIR / "exp2_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["n_holdout_recordings"] == 20
    assert data["total_chunks_benchmarked"] >= 15000
    assert data["chunk_latency_p95_ms"] < 25.0
    assert data["pct_chunks_under_budget"] == 100.0
    assert (FIGS_DIR / "fig3_realtime_latency_benchmark.png").exists()


def test_exp3_rag_ablation_eliminates_noise_and_improves_relevance() -> None:
    s_path = TABLES_DIR / "exp3_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["n_eval_cases"] >= 25
    modes = {m["mode_key"]: m for m in data["modes"]}
    assert modes["tfidf_unfiltered"]["noise_rate_pct"] > 0.0
    assert modes["hybrid_rerank"]["noise_rate_pct"] == 0.0
    assert modes["hybrid_rerank"]["asd_title_precision_pct"] >= 95.0
    assert modes["hybrid_rerank"]["mean_ce_relevance"] > modes["tfidf_unfiltered"]["mean_ce_relevance"] + 0.15
    assert (FIGS_DIR / "fig4_rag_ablation_comparison.png").exists()


def test_exp4_stress_tests_and_baseline_comparison() -> None:
    s_path = TABLES_DIR / "exp4_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["trial_depletion_exact_match_rate"] == 100.0
    assert data["all_15_task_subsets_valid_rate"] == 100.0
    bvo = data["baseline_vs_ours_summary"]
    assert bvo["has_evidence_grounding"]["ours_pct"] == 100.0
    assert bvo["has_pubmed_grounding"]["ours_pct"] == 100.0
    assert bvo["honest_scope_abstention"]["ours_pct"] == 100.0
    assert bvo["clinical_safety_compliant"]["ours_pct"] == 100.0
    assert (FIGS_DIR / "fig5_stress_and_baseline_comparison.png").exists()


def test_exp1b_modality_ablation_proves_multimodal_gain() -> None:
    s_path = TABLES_DIR / "exp1b_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    r3_map = {r["dimension_key"]: r for r in data["r3_holdout_modality_ablation"]}
    # Multimodal fusion must beat behavior-only on global mean and cognitive-motor integration
    assert r3_map["global"]["multimodal_auc"] > r3_map["global"]["behavior_only_auc"]
    assert r3_map["cognitive_motor_integration"]["multimodal_auc"] >= 0.94
    assert r3_map["functional_coordination"]["eeg_only_auc"] > r3_map["functional_coordination"]["behavior_only_auc"]
    assert data["r3_top_single_eeg_marker"]["auc"] >= 0.80
    assert (FIGS_DIR / "fig1b_modality_ablation.png").exists()


def test_exp3b_independent_blind_rag_ir_evaluation() -> None:
    s_path = TABLES_DIR / "exp3b_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["n_cases"] == 10
    modes = {m["mode_key"]: m for m in data["modes"]}
    assert modes["tfidf_unfiltered"]["noise_rate_at_6_pct"] > 10.0
    assert modes["hybrid_no_rerank"]["noise_rate_at_6_pct"] == 0.0
    assert modes["hybrid_rerank"]["noise_rate_at_6_pct"] == 0.0
    assert modes["hybrid_no_rerank"]["ndcg_at_6"] > modes["tfidf_unfiltered"]["ndcg_at_6"] + 0.35
    assert modes["hybrid_rerank"]["ndcg_at_6"] > modes["tfidf_unfiltered"]["ndcg_at_6"] + 0.35
    assert (FIGS_DIR / "fig4b_rag_independent_ir_metrics.png").exists()


def test_exp4b_fair_4tier_generation_ablation_and_multitask_htmls() -> None:
    s_path = TABLES_DIR / "exp4b_summary.json"
    assert s_path.exists()
    data = json.loads(s_path.read_text(encoding="utf-8"))
    assert data["n_cases"] == 10
    sys_map = {s["system_key"]: s for s in data["systems"]}
    ours = sys_map["M3_Ours_4Agent_HybridRAG"]
    m1 = sys_map["M1_Strong_SingleLLM"]
    m2 = sys_map["M2_4Agent_LegacyTFIDF"]
    assert ours["evidence_grounding_pct"] == 100.0
    assert ours["clinical_safety_pct"] == 100.0
    assert ours["clean_pubmed_citation_pct"] > m2["clean_pubmed_citation_pct"]
    assert ours["judge_overall_5"] > m1["judge_overall_5"]
    assert (FIGS_DIR / "fig5b_fair_4tier_generation_ablation.png").exists()

    # Verify all 3 new official multi-task/single-task interactive HTML reports exist
    p5_dir = PROJECT_ROOT / "outputs" / "phase5"
    for cid in ("SINGLE_ASD_R1", "SINGLE_HOLDOUT_TD_R2", "MULTI_REST_PLUS_R3_CALIBRATED"):
        assert (p5_dir / f"{cid}_interactive.html").exists()
