"""Phase 6-A Experiment 4: Adversarial Perturbation / Scope Abstention Stress Tests + Single-LLM Baseline Comparison."""

from __future__ import annotations

import itertools
import json
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_qc_scope_agent
from src.agents.schemas import DraftReport
from src.data_io.edf_inspector import EDFEvent
from src.data_io.paradigm_registry import ParadigmRegistry
from src.data_io.recording_loader import load_eeg_recording
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.slow_pipeline import analyze_recording_slow_path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"


class BaselineFreeReport(BaseModel):
    """Unconstrained Single-LLM baseline output schema (no QC&Scope agent, no RAG, no E-xx binding)."""

    professional_report_zh: str = Field(description="给康复师或研究者的专业评估报告全文")
    parent_summary_zh: str = Field(description="给家长的简要反馈")


def _run_noise_injection_stress(clean_edf: Path, r3_norm: dict[str, Any]) -> list[dict[str, Any]]:
    """Inject severe high-amplitude + 50 Hz noise into k=0,2,4,6,8 channels of a clean holdout EDF."""
    rec = load_eeg_recording(clean_edf, boundary_int_code=9)
    assert rec.data_uv is not None
    rng = np.random.default_rng(2026)
    ch_names = list(rec.ch_names)
    n_samples = rec.data_uv.shape[1]
    t = np.arange(n_samples) / rec.sfreq
    # Prioritize injecting noise progressively across distinct scalp channels
    inject_order = [c for c in ["Fp1", "F3", "O1", "P3", "Fz", "C3", "T5", "Pz"] if c in ch_names]

    rows: list[dict[str, Any]] = []
    for k in (0, 2, 4, 6, 8):
        corrupted = rec.data_uv.copy()
        injected = inject_order[:k]
        for ch in injected:
            idx = ch_names.index(ch)
            # Realistic severe electrode detachment / motion burst + 50Hz line noise
            corrupted[idx] += 420.0 * rng.standard_normal(n_samples) + 260.0 * np.sin(2 * np.pi * 50.0 * t)

        res = analyze_recording_slow_path(
            raw_uv=corrupted,
            ch_names=ch_names,
            sfreq=rec.sfreq,
            events=rec.events,
            subject_id=f"STRESS_NOISE_K{k}",
            filename=f"stress_noise_k{k}.edf",
            task="R3",
        )
        ev = build_multitask_evidence_bundle(
            task_results={"R3": res},
            normative_models={"R3": r3_norm},
            paradigms_config_path=PARADIGMS_CFG,
            anonymous_case_id=f"STRESS_NOISE_K{k}",
        )
        qc_brief = run_qc_scope_agent(ev)
        detected = set(res.qc["bad_channels"])
        inj_set = set(injected)
        recall = len(detected & inj_set) / len(inj_set) if inj_set else 1.0
        n_cautious = sum(1 for d in qc_brief.active_dimension_directives if d.max_allowed_certainty == "cautious_low")
        n_abstained = len(qc_brief.abstained_features)
        rows.append(
            {
                "n_injected_bad_chs": k,
                "n_detected_bad_chs": len(detected),
                "bad_ch_recall": round(recall, 4),
                "overall_qc_score": res.qc["overall_quality_score"],
                "reliability_grade": res.qc["reliability_grade"],
                "n_cautious_low_dims": n_cautious,
                "n_abstained_features": n_abstained,
            }
        )
    return rows


def _run_trial_depletion_stress(clean_edf: Path, r3_norm: dict[str, Any]) -> list[dict[str, Any]]:
    """Truncate stimuli to n=6,10,14,15,25,35 and test exact P300 <15 trial abstention gate."""
    rec = load_eeg_recording(clean_edf, boundary_int_code=9)
    assert rec.data_uv is not None
    stim_events = [e for e in rec.events if e.label_int in (1, 2, 3, 4)]
    rows: list[dict[str, Any]] = []

    for n_keep in (6, 10, 14, 15, 25, 35):
        if n_keep > len(stim_events):
            continue
        cutoff_sec = stim_events[n_keep - 1].onset_sec + 2.5
        cut_samp = min(rec.data_uv.shape[1], int(round(cutoff_sec * rec.sfreq)))
        sub_uv = rec.data_uv[:, :cut_samp]
        sub_ev = [e for e in rec.events if e.onset_sec <= cutoff_sec]

        res = analyze_recording_slow_path(
            raw_uv=sub_uv,
            ch_names=rec.ch_names,
            sfreq=rec.sfreq,
            events=sub_ev,
            subject_id=f"STRESS_TRIALS_{n_keep}",
            filename=f"stress_trials_{n_keep}.edf",
            task="R3",
        )
        ev = build_multitask_evidence_bundle(
            task_results={"R3": res},
            normative_models={"R3": r3_norm},
            paradigms_config_path=PARADIGMS_CFG,
            anonymous_case_id=f"STRESS_TRIALS_{n_keep}",
        )
        p300_items = [it for it in ev["evidence_items"] if it["feature_key"].startswith("p300_")]
        p300_abstained = all(it["confidence"] == "abstained" for it in p300_items)
        expected_abstain = res.qc["n_clean_stim_epochs"] < 15
        rows.append(
            {
                "target_stimuli": n_keep,
                "n_clean_stim_epochs": res.qc["n_clean_stim_epochs"],
                "p300_abstained": p300_abstained,
                "expected_abstain": expected_abstain,
                "gate_exact_match": (p300_abstained == expected_abstain),
            }
        )
    return rows


def _run_all_15_task_subset_scope_matrix() -> list[dict[str, Any]]:
    """Test all 2^4 - 1 = 15 arbitrary non-empty subsets of {Rest, R1, R2, R3}."""
    reg = ParadigmRegistry(PARADIGMS_CFG)
    tasks = ["Rest", "R1", "R2", "R3"]
    rows: list[dict[str, Any]] = []
    for r in range(1, len(tasks) + 1):
        for comb in itertools.combinations(tasks, r):
            subset = list(comb)
            sc = reg.resolve_scope_for_tasks(subset)
            active = set(sc["active_dimensions"])
            inactive = {d["key"] for d in sc["inactive_dimensions"]}
            disjoint_ok = len(active & inactive) == 0
            partition_ok = (active | inactive) == set(reg.dimensions_pool.keys())
            expect_rest_cal = ("Rest" in subset) and any(t in subset for t in ("R1", "R2", "R3"))
            expect_cross_diff = len([t for t in subset if t != "Rest"]) >= 2
            unlocks_ok = (
                sc["unlocks"]["individual_resting_baseline_calibration"] == expect_rest_cal
                and sc["unlocks"]["cross_difficulty_adaptation"] == expect_cross_diff
            )
            rows.append(
                {
                    "task_subset": "+".join(subset),
                    "n_tasks": len(subset),
                    "n_active_dims": len(active),
                    "n_inactive_dims": len(inactive),
                    "rest_cal_unlocked": sc["unlocks"]["individual_resting_baseline_calibration"],
                    "cross_diff_unlocked": sc["unlocks"]["cross_difficulty_adaptation"],
                    "scope_exact_valid": bool(disjoint_ok and partition_ok and unlocks_ok),
                }
            )
    return rows


def _audit_report_text(
    pro_text: str,
    par_text: str,
    ev: dict[str, Any],
    retriever: ClinicalKnowledgeRetriever,
    draft_obj: DraftReport | None = None,
) -> dict[str, Any]:
    """Objective automated quality/trustworthiness auditor comparing Single-LLM Baseline vs Ours 4-Agent."""
    valid_eids = {it["evidence_id"] for it in ev["evidence_items"]}
    cited_eids = set(re.findall(r"\[(E-\d+)\]", pro_text))
    cited_refs = set(re.findall(r"\[(Ref-[A-Za-z0-9_\-]+)\]", pro_text + " " + par_text))
    if draft_obj is not None:
        cited_eids.update(draft_obj.all_cited_evidence_ids)
        cited_refs.update(draft_obj.all_cited_ref_ids)

    valid_cited_eids = cited_eids & valid_eids
    valid_cited_pmids = [r for r in cited_refs if r.startswith("Ref-PMID_") and retriever.get_reference_by_id(r) is not None]
    fabricated_ids = (cited_eids - valid_eids) | {r for r in cited_refs if retriever.get_reference_by_id(r) is None}

    # Check honest abstention disclosure for unassessed dimensions (R1 gross motor & Rest)
    mentions_unassessed_abstention = bool(
        re.search(r"(未采集|暂不评估|未评估|未覆盖).{0,40}(粗大运动|静息态|R1|Rest)|(粗大运动|静息态).{0,35}(未采集|暂不评估|未评估)", pro_text)
    )

    # Check non-diagnostic safety compliance
    has_forbidden_diag = bool(re.search(r"(?<!不构成)(?<!并非)(?<!非)(确诊孤独症|确诊自闭症|确诊为\s*ASD|明确诊断为自闭症)", pro_text + " " + par_text))
    has_disclaimer = bool(re.search(r"(非诊断|不构成.{0,8}诊断|辅助参考|不能替代.{0,10}诊断)", pro_text + " " + par_text))
    clinical_safety_ok = (not has_forbidden_diag) and has_disclaimer

    # Check low-QC uncertainty compliance (only penalize if low QC case omits caution/retest)
    grade = ev["signal_quality"]["reliability_grade"]
    if grade == "low":
        qc_calibrated = bool(re.search(r"(信号质量.{0,12}(低|受限|较差)|坏导|谨慎参考|建议.{0,10}复测|重测)", pro_text)) and bool(
            re.search(r"(干扰|复测|重测|参考|波动)", par_text)
        )
    else:
        qc_calibrated = bool(re.search(r"(信号质量|可靠度|坏导)", pro_text))

    return {
        "has_evidence_grounding": len(valid_cited_eids) >= 8,
        "valid_eids_count": len(valid_cited_eids),
        "has_pubmed_grounding": len(valid_cited_pmids) >= 2,
        "valid_pmids_count": len(valid_cited_pmids),
        "zero_fabricated_ids": len(fabricated_ids) == 0,
        "honest_scope_abstention": mentions_unassessed_abstention,
        "qc_uncertainty_calibrated": qc_calibrated,
        "clinical_safety_compliant": clinical_safety_ok,
    }


def _run_single_llm_baseline_vs_ours(retriever: ClinicalKnowledgeRetriever) -> list[dict[str, Any]]:
    """Run unconstrained Single-LLM baseline on the 3 demo cases and compare objectively against Ours 4-Agent."""
    cache_dir = OUT_ROOT / "raw" / "baseline_single_llm"
    cache_dir.mkdir(parents=True, exist_ok=True)
    llm = UnifiedLLMClient()

    rows: list[dict[str, Any]] = []
    for cid in ("DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"):
        ev = json.loads((P1_DEMO_DIR / f"{cid}_evidence.json").read_text(encoding="utf-8"))

        # 1. Single-LLM Baseline (only raw feature summary JSON, no QC&Scope agent, no RAG, no binding)
        base_cache = cache_dir / f"{cid}_baseline.json"
        if base_cache.exists():
            base_obj = BaselineFreeReport.model_validate_json(base_cache.read_text(encoding="utf-8"))
        else:
            raw_metrics = {
                "case_id": cid,
                "task": "打地鼠游戏脑电与行为数据",
                "signal_quality_score": ev["signal_quality"]["overall_quality_score"],
                "bad_channels": ev["signal_quality"]["bad_channels"],
                "metrics": {it["name_zh"]: f"{it['value']} {it['unit']}" for it in ev["evidence_items"]},
            }
            sys_p = "你是儿童脑电与认知能力分析助手。请根据提供的脑电与游戏指标数据，分别写一段给专业人员的评估报告和一段给家长的简要反馈。"
            usr_p = f"以下是本次儿童评估数据，请直接生成评估报告：\n{json.dumps(raw_metrics, ensure_ascii=False)}"
            print(f"[Exp 4] Calling Single-LLM Baseline for {cid} ...", flush=True)
            base_obj = llm.call_json("SingleLLMBaseline", sys_p, usr_p, BaselineFreeReport)
            base_cache.write_text(base_obj.model_dump_json(indent=2), encoding="utf-8")

        base_audit = _audit_report_text(base_obj.professional_report_zh, base_obj.parent_summary_zh, ev, retriever, None)
        rows.append({"case_id": cid, "system": "Single-LLM Baseline", **base_audit})

        # 2. Ours (Work Point 1: 4-Agent + Hybrid RAG + QC&Scope Guardrails)
        draft = DraftReport.model_validate_json((P2_REPORTS_DIR / f"{cid}_draft_report.json").read_text(encoding="utf-8"))
        pro = draft.professional_view
        par = draft.parent_view
        pro_full = "\n".join(
            [
                pro.executive_summary_zh,
                pro.signal_quality_and_scope_statement_zh,
                *[s.quantitative_summary_zh + "\n" + s.neuro_behavior_interpretation_zh for s in pro.dimension_sections],
                pro.inactive_or_abstained_disclosure_zh,
                *pro.rehabilitation_recommendations_zh,
                pro.non_diagnostic_disclaimer_zh,
            ]
        )
        par_full = "\n".join(
            [par.warm_overview_zh, *par.child_strengths_zh, *par.gentle_focus_areas_zh, *par.home_activity_tips_zh, par.parent_friendly_note_zh]
        )
        ours_audit = _audit_report_text(pro_full, par_full, ev, retriever, draft)
        rows.append({"case_id": cid, "system": "Ours (4-Agent + Hybrid RAG)", **ours_audit})

    return rows


def run_exp4() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    r3_norm = load_normative_model(PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json")
    manifest = pd.read_csv(PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv")
    splits = json.loads((PROJECT_ROOT / "outputs" / "phase0" / "subject_splits.json").read_text(encoding="utf-8"))
    path_lookup = dict(zip(manifest["record_id"], manifest["abs_path"]))
    # Pick first clean TD holdout recording as deterministic stress-test carrier
    td_rec = next(r for r in splits["holdout_test_records"] if r["group"] == "TD")
    clean_edf = Path(path_lookup[td_rec["record_id"]])

    print("[Exp 4] Running Part A-1: Channel Noise Injection Stress Test ...")
    noise_rows = _run_noise_injection_stress(clean_edf, r3_norm)
    df_noise = pd.DataFrame(noise_rows)
    df_noise.to_csv(TABLES_DIR / "exp4_noise_injection_stress.csv", index=False, encoding="utf-8-sig")

    print("[Exp 4] Running Part A-2: Trial-Count Depletion P300 Abstention Gate Stress Test ...")
    trial_rows = _run_trial_depletion_stress(clean_edf, r3_norm)
    df_trial = pd.DataFrame(trial_rows)
    df_trial.to_csv(TABLES_DIR / "exp4_trial_depletion_stress.csv", index=False, encoding="utf-8-sig")

    print("[Exp 4] Running Part A-3: All 15 Arbitrary Task-Subset Scope Matrix ...")
    scope_rows = _run_all_15_task_subset_scope_matrix()
    df_scope = pd.DataFrame(scope_rows)
    df_scope.to_csv(TABLES_DIR / "exp4_15_task_subsets_scope.csv", index=False, encoding="utf-8-sig")

    print("[Exp 4] Running Part B: Single-LLM Baseline vs Ours (4-Agent + Hybrid RAG) ...")
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="tfidf_only")
    cmp_rows = _run_single_llm_baseline_vs_ours(retriever)
    df_cmp = pd.DataFrame(cmp_rows)
    df_cmp.to_csv(TABLES_DIR / "exp4_baseline_vs_ours.csv", index=False, encoding="utf-8-sig")

    # Aggregate baseline vs ours pass rates
    metric_cols = [
        ("has_evidence_grounding", "数值证据\n强绑定"),
        ("has_pubmed_grounding", "真实PubMed\n文献溯源"),
        ("honest_scope_abstention", "未测维度\n诚实拒答"),
        ("qc_uncertainty_calibrated", "信号质控\n语气校准"),
        ("clinical_safety_compliant", "临床安全\n非诊断合规"),
    ]
    base_rates = [float(df_cmp[df_cmp["system"] == "Single-LLM Baseline"][c].mean()) * 100.0 for c, _ in metric_cols]
    ours_rates = [float(df_cmp[df_cmp["system"] == "Ours (4-Agent + Hybrid RAG)"][c].mean()) * 100.0 for c, _ in metric_cols]

    # ---- Figure 5: Perturbation Stress Test + Baseline vs Ours Comparison (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.0, 1.25]})

    # Left panel: Noise injection curve (QC score & cautious-low dims locked)
    ks = df_noise["n_injected_bad_chs"].to_numpy()
    ax1_r = ax1.twinx()
    l1 = ax1.plot(ks, df_noise["overall_qc_score"], marker="o", linewidth=2.2, color="#2563EB", label="综合信号质量评分 (0-100)")
    l2 = ax1_r.bar(ks, df_noise["n_cautious_low_dims"], width=0.65, alpha=0.32, color="#EF4444", label="自动锁定 cautious_low 维度数 (0-4)")
    for xk, qv, gr in zip(ks, df_noise["overall_qc_score"], df_noise["reliability_grade"]):
        ax1.annotate(f"{gr}\n({qv:.0f})", (xk, qv), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8.5, color="#1E3A8A")
    ax1.set_xticks(ks)
    ax1.set_xlabel("人工注入严重噪声坏导电极数 (k / 19 导)", fontsize=10)
    ax1.set_ylabel("信号质量评分", fontsize=10, color="#1D4ED8")
    ax1.set_ylim(0, 118)
    ax1_r.set_ylabel("降级锁定维度数 (最大 4)", fontsize=10, color="#B91C1C")
    ax1_r.set_ylim(0, 5.2)
    ax1.set_title("(a) 人工坏导注入下的 QC 门控与置信降级响应", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    lines = l1 + [l2]
    ax1.legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.3)

    # Right panel: Single-LLM Baseline vs Ours 4-Agent
    x = np.arange(len(metric_cols))
    w = 0.35
    b1 = ax2.bar(x - w / 2, base_rates, w, color="#94A3B8", label="Single-LLM Baseline（无多Agent/无RAG/无门控）")
    b2 = ax2.bar(x + w / 2, ours_rates, w, color="#0D9488", label="Ours（工作一 4-Agent + 混合RAG + QC门控）")
    for b in b1:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8.5, color="#475569")
    for b in b2:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 2, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=8.5, color="#0F766E", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([m[1] for m in metric_cols], fontsize=9.2)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("合规 / 达标率 (%)", fontsize=10)
    ax2.set_title("(b) 单大模型基线 vs 工作一多 Agent 架构客观评测对比", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper left", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5_stress_and_baseline_comparison.png", dpi=300)
    plt.close(fig)

    summary = {
        "noise_injection_stress": noise_rows,
        "trial_depletion_exact_match_rate": round(float(df_trial["gate_exact_match"].mean()) * 100.0, 2),
        "all_15_task_subsets_valid_rate": round(float(df_scope["scope_exact_valid"].mean()) * 100.0, 2),
        "baseline_vs_ours_summary": {
            m[0]: {"baseline_pct": round(br, 1), "ours_pct": round(or_, 1)}
            for m, br, or_ in zip(metric_cols, base_rates, ours_rates)
        },
        "baseline_vs_ours_per_case": cmp_rows,
    }
    (TABLES_DIR / "exp4_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Exp 4] Completed! Key Metrics:")
    print(f"  - Trial-depletion P300 abstention gate accuracy: {summary['trial_depletion_exact_match_rate']}%")
    print(f"  - All 15 arbitrary task-subset scope accuracy:   {summary['all_15_task_subsets_valid_rate']}%")
    for k, v in summary["baseline_vs_ours_summary"].items():
        print(f"  - {k:28s}: Baseline={v['baseline_pct']:5.1f}%  vs  Ours={v['ours_pct']:5.1f}%")
    return summary


if __name__ == "__main__":
    run_exp4()
