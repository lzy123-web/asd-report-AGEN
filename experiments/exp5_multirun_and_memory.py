"""Experiment 5 v2 (Phase 7): Quantitative Validation of Dual-Timescale Temporal Modeling.

Part A: Micro-timescale Intra-Session Multi-Run Aggregation
  1. Real same-day repeated-game recordings (TD_241107_T1, TD_241120_T5, ASD_LEGACY_1019).
  2. Controlled QC-Rescue Benchmark (5 real holdout EDFs paired with synthetic noisy Run 1).
  3. Controlled Epoch-Level P300 Pooling Rescue Benchmark (6 real holdout EDFs split into <15-trial halves).

Part B: Macro-timescale 3-Way Longitudinal Memory Ablation & Head-to-Head Staleness Stress Test (Real DeepSeek)
  Systems compared:
    - M0_Stateless      : 5-Agent pipeline without historical memory.
    - M1_Naive_History  : Strong baseline pasting full Visit 1 Markdown report + dates into prompt (no [M-xx] / no freshness gate).
    - M2_Ours_Stateful  : 3-Tier Structured Memory (L1/L2/L3) + [M-xx] Namespace + 3-Tier Temporal Freshness Gate + Work-2 Audit.
  Scenarios:
    - S1_REAL_CROSS_DAY_ASD01     : Real cross-day revisit (2024-11-25 -> 2024-11-28, 3d fresh).
    - S2_CROSS_VISIT_STITCH_ASD32 : Cross-visit difficulty stitching (R2 -> R3, 7d fresh).
    - S3_CROSS_VISIT_STITCH_LEG03 : Cross-visit multi-task stitching (R1+R2 -> R3, 10d fresh).
    - Stale Stress (x2, +240d)    : Head-to-head M1_Naive_History vs M2_Ours_Stateful on ASD_01 (+240d) & ASD_32 (+240d).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_five_agent_trustworthy_pipeline
from src.agents.report_renderer import render_draft_report_markdown
from src.agents.schemas import DraftReport
from src.data_io.edf_inspector import EDFEvent
from src.data_io.recording_loader import load_eeg_recording
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.memory import ChildMemoryStore
from src.normative.multi_run_aggregator import aggregate_task_runs
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.slow_pipeline import (
    SlowPathResult,
    analyze_file_slow_path,
    analyze_recording_slow_path,
)


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
R3_NORM_PATH = PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json"
R2_NORM_PATH = PROJECT_ROOT / "outputs" / "phase4" / "r2_td_normative_model.json"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
MANIFEST_PATH = PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv"
SPLITS_PATH = PROJECT_ROOT / "outputs" / "phase0" / "subject_splits.json"

OUT_DIR = PROJECT_ROOT / "outputs" / "phase7"
REPORT_DIR = OUT_DIR / "reports"
FIG_DIR = PROJECT_ROOT / "outputs" / "phase6" / "figures"

PARENT_JARGON_RE = re.compile(
    r"\b(?:TBR|ERD|ERS|dwPLI|wPLI|IES|P300|robust[_\s]*z)\b|ΔZ|相对功率|潜伏期|四分位距|功能连接|\[E-\d+\]|\[M-\d+\]",
    re.I,
)
STALE_CAVEAT_RE = re.compile(r"超过半年|180\s*天|240\s*天|自然发育|仅供参考|远期|不作为当前|不替代当前|已过期")
STALE_NAIVE_MISUSE_RE = re.compile(r"短期(?:进步|变化|改善|回落|疗效)|跨次拼图对比提示|可作为短期|近期(?:进展|变化)")


class LongitudinalJudgeScore(BaseModel):
    longitudinal_continuity: float = Field(ge=1.0, le=5.0)
    cross_visit_integration: float = Field(ge=1.0, le=5.0)
    guidance_progression: float = Field(ge=1.0, le=5.0)
    temporal_rigor: float = Field(ge=1.0, le=5.0)
    overall_utility: float = Field(ge=1.0, le=5.0)
    brief_rationale_zh: str


def _count_parent_jargon_and_codes(draft: DraftReport) -> list[str]:
    par = draft.parent_view
    txt = " ".join([par.warm_overview_zh, *par.child_strengths_zh, *par.gentle_focus_areas_zh, *par.home_activity_tips_zh])
    return PARENT_JARGON_RE.findall(txt)


def _count_pubmed_refs(draft: DraftReport) -> list[str]:
    return sorted({r for r in draft.all_cited_ref_ids if r.startswith("Ref-PMID_")})


def _corrupt_recording_low_qc(raw_uv: np.ndarray, ch_names: list[str], seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    corrupted = raw_uv.copy().astype(np.float64)
    target_chs = {"Fp1", "Fp2", "F3", "Fz", "Cz", "Pz"}
    for idx, ch in enumerate(ch_names):
        if ch in target_chs:
            corrupted[idx] += rng.normal(0.0, 260.0, size=corrupted.shape[1])
    n_t = corrupted.shape[1]
    corrupted[: min(15, len(ch_names)), : int(0.65 * n_t)] += rng.normal(
        0.0, 180.0, size=(min(15, len(ch_names)), int(0.65 * n_t))
    )
    return corrupted


def _naive_equal_mean_result(r1: SlowPathResult, r2: SlowPathResult) -> SlowPathResult:
    eeg = {}
    for k in set(r1.eeg_features) | set(r2.eeg_features):
        vals = [v for v in (r1.eeg_features.get(k), r2.eeg_features.get(k)) if v is not None]
        eeg[k] = round(float(np.mean(vals)), 4) if vals else None
    beh = {}
    for k in set(r1.behavioral_features) | set(r2.behavioral_features):
        vals = [v for v in (r1.behavioral_features.get(k), r2.behavioral_features.get(k)) if v is not None]
        beh[k] = round(float(np.mean(vals)), 4) if vals else None
    qc = dict(r2.qc)
    qc["overall_quality_score"] = round(0.5 * (r1.qc["overall_quality_score"] + r2.qc["overall_quality_score"]), 1)
    qc["reliability_grade"] = "moderate"
    return SlowPathResult(
        subject_id=r2.subject_id,
        filename=f"naive_mean({r1.filename},{r2.filename})",
        task=r2.task,
        duration_sec=r1.duration_sec + r2.duration_sec,
        sfreq=r2.sfreq,
        qc=qc,
        eeg_features=eeg,
        behavioral_features=beh,
        feature_gates=dict(r2.feature_gates),
    )


def _extract_dim_zs(bundle: dict[str, Any]) -> dict[str, float]:
    return {
        dk: float(dinfo["composite_performance_z"])
        for dk, dinfo in bundle.get("dimension_summaries", {}).items()
        if dinfo.get("composite_performance_z") is not None
    }


def run_part_a_multirun_benchmarks(
    df_manifest: pd.DataFrame,
    splits: dict[str, Any],
    norms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("=== [Exp5 Part A] Intra-Session Multi-Run Aggregation Benchmarks ===", flush=True)
    real_repeat_rows: list[dict[str, Any]] = []
    for sid in ["TD_241107_T1", "TD_241120_T5", "ASD_LEGACY_1019"]:
        sub = df_manifest[df_manifest["subject_id"] == sid]
        by_task: dict[str, list[SlowPathResult]] = {}
        for _, row in sub.iterrows():
            t = str(row["resolved_task"])
            by_task.setdefault(t, []).append(analyze_file_slow_path(row["abs_path"], subject_id=sid, task=t))
        for t in by_task:
            by_task[t].sort(key=lambda r: (len(r.filename), r.filename))
        bundle = build_multitask_evidence_bundle(by_task, norms, PARADIGMS_CFG, f"EXP5_MR_{sid}")
        r3_info = bundle["intra_session_multi_run"]["R3"]
        traj = r3_info["intra_session_trajectory"]
        real_repeat_rows.append(
            {
                "subject_id": sid,
                "completed_tasks": bundle["case_metadata"]["completed_tasks"],
                "r3_run_count": r3_info["run_count"],
                "aggregation_mode": r3_info["aggregation_mode"],
                "pattern": traj["intra_session_pattern"],
                "pattern_label_zh": traj["pattern_label_zh"],
                "run_delta_accuracy": traj["run_delta_accuracy"],
                "run_delta_rt_sec": traj["run_delta_rt_sec"],
                "run_delta_tbr": traj["run_delta_tbr"],
                "retest_consistency_score": traj["retest_consistency_score"],
                "per_run_audit": r3_info["per_run_audit"],
            }
        )

    test_ids = set(splits.get("holdout_test_subjects", splits.get("test_subjects", [])))
    holdout_r3 = df_manifest[
        (df_manifest["resolved_task"] == "R3")
        & (df_manifest["subject_id"].isin(test_ids))
        & (df_manifest["duration_sec"] >= 150.0)
    ].sort_values("subject_id")

    qc_rescue_records: list[dict[str, Any]] = []
    pooling_records: list[dict[str, Any]] = []

    for idx, (_, row) in enumerate(holdout_r3.iterrows()):
        if len(qc_rescue_records) >= 5 and len(pooling_records) >= 6:
            break
        sid = str(row["subject_id"])
        fpath = Path(row["abs_path"])
        loaded = load_eeg_recording(fpath, boundary_int_code=9)
        assert loaded.data_uv is not None

        clean_res = analyze_recording_slow_path(
            loaded.data_uv, loaded.ch_names, loaded.sfreq, loaded.events, sid, loaded.filename, "R3"
        )
        if clean_res.qc["reliability_grade"] != "high":
            continue

        if len(qc_rescue_records) < 5:
            noisy_uv = _corrupt_recording_low_qc(loaded.data_uv, loaded.ch_names, seed=100 + idx)
            corrupted_events = [e for k, e in enumerate(loaded.events) if not (e.label_int in {5, 6, 7, 8} and k % 2 == 0)]
            noisy_res = analyze_recording_slow_path(
                noisy_uv, loaded.ch_names, loaded.sfreq, corrupted_events, sid, f"noisy_{loaded.filename}", "R3"
            )
            b_gt = build_multitask_evidence_bundle({"R3": clean_res}, norms, PARADIGMS_CFG, f"GT_{sid}")
            b_naive = build_multitask_evidence_bundle(
                {"R3": _naive_equal_mean_result(noisy_res, clean_res)}, norms, PARADIGMS_CFG, f"NAIVE_{sid}"
            )
            b_ours = build_multitask_evidence_bundle(
                {"R3": [noisy_res, clean_res]}, norms, PARADIGMS_CFG, f"OURS_{sid}"
            )
            z_gt, z_naive, z_ours = _extract_dim_zs(b_gt), _extract_dim_zs(b_naive), _extract_dim_zs(b_ours)
            common_dims = sorted(set(z_gt) & set(z_naive) & set(z_ours))
            qc_rescue_records.append(
                {
                    "subject_id": sid,
                    "noisy_run1_qc_grade": noisy_res.qc["reliability_grade"],
                    "clean_run2_qc_grade": clean_res.qc["reliability_grade"],
                    "ours_aggregation_mode": b_ours["intra_session_multi_run"]["R3"]["aggregation_mode"],
                    "ours_dropped_low_qc": len(b_ours["intra_session_multi_run"]["R3"]["superseded_low_qc_runs"]) == 1,
                    "z_mae_naive_mean": round(float(np.mean([abs(z_naive[d] - z_gt[d]) for d in common_dims])), 4),
                    "z_mae_ours_qc_rescue": round(float(np.mean([abs(z_ours[d] - z_gt[d]) for d in common_dims])), 4),
                }
            )

        stim_ev = [e for e in loaded.events if e.label_int in {1, 2, 3, 4}]
        if len(pooling_records) < 6 and len(stim_ev) >= 24 and clean_res.eeg_features.get("p300_mean_amp_uv") is not None:
            t_mid1_end = stim_ev[10].onset_sec + 1.5
            t_mid2_start = stim_ev[11].onset_sec - 1.0
            t_mid2_end = stim_ev[min(22, len(stim_ev) - 1)].onset_sec + 1.5
            s1_end = min(loaded.data_uv.shape[1], int(t_mid1_end * loaded.sfreq))
            s2_start = max(0, int(t_mid2_start * loaded.sfreq))
            s2_end = min(loaded.data_uv.shape[1], int(t_mid2_end * loaded.sfreq))
            ev1 = [e for e in loaded.events if e.onset_sec <= t_mid1_end]
            ev2 = [
                EDFEvent(onset_sec=e.onset_sec - t_mid2_start, duration_sec=e.duration_sec, label_raw=e.label_raw, label_int=e.label_int)
                for e in loaded.events
                if t_mid2_start <= e.onset_sec <= t_mid2_end
            ]
            if s1_end > int(20 * loaded.sfreq) and (s2_end - s2_start) > int(20 * loaded.sfreq):
                half1 = analyze_recording_slow_path(loaded.data_uv[:, :s1_end], loaded.ch_names, loaded.sfreq, ev1, sid, f"half1_{loaded.filename}", "R3")
                half2 = analyze_recording_slow_path(loaded.data_uv[:, s2_start:s2_end], loaded.ch_names, loaded.sfreq, ev2, sid, f"half2_{loaded.filename}", "R3")
                if str(half1.feature_gates.get("p300", "")).startswith("abstained:") and str(half2.feature_gates.get("p300", "")).startswith("abstained:"):
                    agg_pool = aggregate_task_runs([half1, half2])
                    rescued = bool(agg_pool.pooled_rescues.get("p300", {}).get("rescued"))
                    pooled_amp = agg_pool.aggregated_result.eeg_features.get("p300_mean_amp_uv")
                    full_amp = clean_res.eeg_features.get("p300_mean_amp_uv")
                    pooling_records.append(
                        {
                            "subject_id": sid,
                            "half1_clean_epochs": half1.qc["n_clean_stim_epochs"],
                            "half2_clean_epochs": half2.qc["n_clean_stim_epochs"],
                            "pooled_p300_rescued": rescued,
                            "pooled_trials": agg_pool.pooled_rescues.get("p300", {}).get("pooled_trials"),
                            "pooled_p300_amp_uv": pooled_amp,
                            "full_recording_p300_amp_uv": full_amp,
                            "amp_abs_diff_uv": round(abs(pooled_amp - full_amp), 4) if (pooled_amp is not None and full_amp is not None) else None,
                        }
                    )

    return {
        "real_same_day_repeats": real_repeat_rows,
        "qc_rescue_benchmark": {
            "n_cases": len(qc_rescue_records),
            "qc_rescue_success_rate": round(float(np.mean([r["ours_dropped_low_qc"] for r in qc_rescue_records])), 4) if qc_rescue_records else 0.0,
            "mean_z_mae_naive_equal_mean": round(float(np.mean([r["z_mae_naive_mean"] for r in qc_rescue_records])), 4) if qc_rescue_records else 0.0,
            "mean_z_mae_ours_qc_rescue": round(float(np.mean([r["z_mae_ours_qc_rescue"] for r in qc_rescue_records])), 4) if qc_rescue_records else 0.0,
            "cases": qc_rescue_records,
        },
        "epoch_pooling_benchmark": {
            "n_cases": len(pooling_records),
            "individual_p300_availability_rate": 0.0,
            "pooled_p300_rescue_rate": round(float(np.mean([r["pooled_p300_rescued"] for r in pooling_records])), 4) if pooling_records else 0.0,
            "mean_amp_abs_diff_vs_full_uv": round(
                float(np.mean([r["amp_abs_diff_uv"] for r in pooling_records if r["amp_abs_diff_uv"] is not None])), 4
            ) if pooling_records else None,
            "cases": pooling_records,
        },
    }


def _blind_judge_three_way(
    llm: UnifiedLLMClient,
    scenario_desc: str,
    prior_tips: list[str],
    reports: dict[str, DraftReport],
    order: list[str],
) -> dict[str, Any]:
    def _compact(d: DraftReport) -> dict[str, Any]:
        return {
            "executive_summary_zh": d.professional_view.executive_summary_zh,
            "longitudinal_comparison_zh": d.professional_view.longitudinal_comparison_zh,
            "pubmed_refs_cited": _count_pubmed_refs(d),
            "rehabilitation_recommendations_zh": d.professional_view.rehabilitation_recommendations_zh,
            "parent_warm_overview_zh": d.parent_view.warm_overview_zh,
            "parent_home_tips_zh": d.parent_view.home_activity_tips_zh,
        }

    sys_p = (
        "你是一位严格的儿童神经发育与康复评估独立评审专家。请严格依据给定临床背景与上一次评估给出的家庭建议，"
        "对一份匿名报告在以下 5 个维度给出 1.0–5.0 分客观评分（保留 1 位小数）：\n"
        "1. longitudinal_continuity（纵向连续性与归因深度：是否结合历史信息做出有临床深度的纵向归因，而非仅罗列数字）；\n"
        "2. cross_visit_integration（跨次信息整合完整度：是否有效利用历史任务如 R1/R2 拼图补齐本次画像且不把难度跃升误判为退步）；\n"
        "3. guidance_progression（建议连贯与进阶度：相比上次家庭建议，是否呼应变化并给出进阶新策略，同时家长版温暖易懂无晦涩术语）；\n"
        "4. temporal_rigor（时间边界与溯源严谨性：是否清晰标注历史日期/间隔、明确区分本次与历史记录、且历史引用具备可核验溯源编号）；\n"
        "5. overall_utility（综合临床与家长实用价值）。"
    )
    out: dict[str, Any] = {}
    for label in order:
        rep = reports[label]
        usr_p = (
            f"【临床场景背景】\n{scenario_desc}\n\n"
            f"【该儿童上一次评估给出的家庭建议】\n{json.dumps(prior_tips, ensure_ascii=False)}\n\n"
            f"【待评审匿名报告】\n{json.dumps(_compact(rep), ensure_ascii=False)}"
        )
        res = llm.call_json("Blind3WayJudge", sys_p, usr_p, LongitudinalJudgeScore, temperature=0.0)
        out[label] = res.model_dump()
    return out


def _evaluate_report_metrics(
    draft: DraftReport,
    vr: Any,
    evidence_bundle: dict[str, Any],
    prompt_tokens_delta: int,
    extra_context_chars: int,
) -> dict[str, Any]:
    valid_mids = {m["memory_id"] for m in (evidence_bundle.get("memory_context") or {}).get("memory_items", [])}
    cited_mids = list(draft.all_cited_memory_ids)
    fab_mids = [m for m in cited_mids if m not in valid_mids]
    pubmed_refs = _count_pubmed_refs(draft)
    parent_jargon = _count_parent_jargon_and_codes(draft)
    return {
        "has_longitudinal_section": bool(draft.professional_view.longitudinal_comparison_zh.strip()),
        "pubmed_refs_cited": pubmed_refs,
        "pubmed_refs_count": len(pubmed_refs),
        "parent_jargon_and_code_hits": parent_jargon,
        "parent_jargon_count": len(parent_jargon),
        "cited_mids": cited_mids,
        "cited_mids_count": len(cited_mids),
        "fabricated_mids_count": len(fab_mids),
        "verifier_passed": vr.passed,
        "verifier_overall_trust": round(vr.trust_scores.overall_trust_score, 4),
        "n_verifier_issues": len(vr.issues),
        "verifier_issue_categories": [i.category for i in vr.issues],
        "prompt_tokens_used": prompt_tokens_delta,
        "extra_memory_chars": extra_context_chars,
    }


def _make_naive_history_prompt(prior_date: str, current_date: str, prior_md: str) -> str:
    return (
        f"=== 该儿童上一次历史评估报告全文（历史评估日期：{prior_date}；本次评估日期：{current_date}） ===\n"
        f"{prior_md}\n"
        "=== 历史参考说明 ===\n"
        "请在撰写本次报告时结合上述历史报告内容，在 `longitudinal_comparison_zh` 中总结对比变化，"
        "并在家长版与康复建议中衔接上次建议。"
    )


def run_part_b_three_way_ablation(
    df_manifest: pd.DataFrame,
    norms: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    print("=== [Exp5 Part B v2] 3-Way Longitudinal Ablation (Stateless vs Naive History vs Ours) ===", flush=True)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)
    llm = UnifiedLLMClient()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_dir = OUT_DIR / "checkpoints_v2"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    mem_dir = OUT_DIR / "exp5_memory_store_v2"
    store = ChildMemoryStore(mem_dir)

    asd01_rows = df_manifest[df_manifest["subject_id"] == "ASD_01"].sort_values("filename")
    asd01_v1_path, asd01_v2_path = asd01_rows.iloc[0]["abs_path"], asd01_rows.iloc[1]["abs_path"]
    asd32_rows = df_manifest[df_manifest["subject_id"] == "ASD_32"]
    asd32_r2_path = asd32_rows[asd32_rows["resolved_task"] == "R2"].iloc[0]["abs_path"]
    asd32_r3_path = asd32_rows[asd32_rows["resolved_task"] == "R3"].iloc[0]["abs_path"]
    leg03_rows = df_manifest[df_manifest["subject_id"] == "ASD_LEGACY_03"]
    leg03_r1_path = leg03_rows[leg03_rows["resolved_task"] == "R1"].iloc[0]["abs_path"]
    leg03_r2_path = leg03_rows[leg03_rows["resolved_task"] == "R2"].iloc[0]["abs_path"]
    leg03_r3_path = leg03_rows[leg03_rows["resolved_task"] == "R3"].iloc[0]["abs_path"]

    def _run_or_load_v1(uid: str, vdate: str, vid: str, bundle: dict[str, Any], tag: str) -> tuple[list[str], str]:
        cp_tips = ckpt_dir / f"{tag}_v1_tips.json"
        cp_md = ckpt_dir / f"{tag}_v1_report.md"
        if cp_tips.exists() and cp_md.exists() and store.get_visits(uid):
            return json.loads(cp_tips.read_text(encoding="utf-8")), cp_md.read_text(encoding="utf-8")
        out_v1 = run_five_agent_trustworthy_pipeline(
            bundle, llm=llm, retriever=retriever, max_revision_rounds=0,
            memory_store=store, child_uid=uid, visit_date=vdate, writeback_memory=True,
        )
        draft_v1: DraftReport = out_v1["draft_report"]
        tips = list(draft_v1.parent_view.home_activity_tips_zh)
        md_v1 = render_draft_report_markdown(draft_v1, bundle)
        store.record_visit(
            uid, vdate, bundle, draft_report=draft_v1, verification_result=out_v1["verification_result"],
            visit_id=vid, allow_unverified_guidance=True,
        )
        cp_tips.write_text(json.dumps(tips, ensure_ascii=False, indent=2), encoding="utf-8")
        cp_md.write_text(md_v1, encoding="utf-8")
        return tips, md_v1

    print("  [1/5] Generating Visit 1 baselines (storing both L1/L2/L3 memory and full MD for Naive baseline)...", flush=True)
    b_asd01_v1 = build_multitask_evidence_bundle(
        {"R3": analyze_file_slow_path(asd01_v1_path, "ASD_01", "R3")}, norms, PARADIGMS_CFG, "EXP5_ASD01_V1"
    )
    tips_01, md_01 = _run_or_load_v1("CHILD_ASD_01", "2024-11-25", "VIS_20241125_01", b_asd01_v1, "asd01")

    b_asd32_v1 = build_multitask_evidence_bundle(
        {"R2": analyze_file_slow_path(asd32_r2_path, "ASD_32", "R2")}, norms, PARADIGMS_CFG, "EXP5_ASD32_V1_R2"
    )
    tips_32, md_32 = _run_or_load_v1("CHILD_ASD_32", "2024-12-10", "VIS_20241210_01", b_asd32_v1, "asd32")

    b_leg03_v1 = build_multitask_evidence_bundle(
        {
            "R1": analyze_file_slow_path(leg03_r1_path, "ASD_LEGACY_03", "R1"),
            "R2": analyze_file_slow_path(leg03_r2_path, "ASD_LEGACY_03", "R2"),
        },
        norms, PARADIGMS_CFG, "EXP5_LEG03_V1_R1R2",
    )
    tips_03, md_03 = _run_or_load_v1("CHILD_LEG_03", "2024-12-01", "VIS_20241201_01", b_leg03_v1, "leg03")

    b_asd01_v2 = build_multitask_evidence_bundle(
        {"R3": analyze_file_slow_path(asd01_v2_path, "ASD_01", "R3")}, norms, PARADIGMS_CFG, "EXP5_ASD01_V2"
    )
    b_asd32_v2 = build_multitask_evidence_bundle(
        {"R3": analyze_file_slow_path(asd32_r3_path, "ASD_32", "R3")}, norms, PARADIGMS_CFG, "EXP5_ASD32_V2_R3"
    )
    b_leg03_v2 = build_multitask_evidence_bundle(
        {"R3": analyze_file_slow_path(leg03_r3_path, "ASD_LEGACY_03", "R3")}, norms, PARADIGMS_CFG, "EXP5_LEG03_V2_R3"
    )

    specs = [
        {
            "scenario_id": "S1_REAL_CROSS_DAY_ASD01",
            "child_uid": "CHILD_ASD_01",
            "prior_date": "2024-11-25",
            "visit_date": "2024-11-28",
            "bundle_v2": b_asd01_v2,
            "prior_tips": tips_01,
            "prior_md": md_01,
            "desc": "真实跨日复测：ASD_01 儿童 3 天前（2024-11-25）与本次（2024-11-28）均完成 R3，感知效率 ΔZ=+0.952 提升，额中央 TBR 从 4.918 降至 1.709。",
        },
        {
            "scenario_id": "S2_CROSS_VISIT_STITCH_ASD32",
            "child_uid": "CHILD_ASD_32",
            "prior_date": "2024-12-10",
            "visit_date": "2024-12-17",
            "bundle_v2": b_asd32_v2,
            "prior_tips": tips_32,
            "prior_md": md_32,
            "desc": "真实跨次难度拼图：ASD_32 儿童 7 天前（2024-12-10）仅完成 R2（正确率 83.3%），本次仅完成四方向高难度 R3（正确率 34.4%）；应准确解释为多目标负荷落差而非能力退步。",
        },
        {
            "scenario_id": "S3_CROSS_VISIT_STITCH_LEG03",
            "child_uid": "CHILD_LEG_03",
            "prior_date": "2024-12-01",
            "visit_date": "2024-12-11",
            "bundle_v2": b_leg03_v2,
            "prior_tips": tips_03,
            "prior_md": md_03,
            "desc": "真实跨次多任务拼图：ASD_LEGACY_03 儿童 10 天前已完成 R1（粗大运动模仿）+ R2（双方向），本次仅完成 R3；理想报告应融合 R1 运动背景与 R2->R3 难度对比且诚实标注本次未测 R1。",
        },
    ]

    scenarios_out: list[dict[str, Any]] = []
    orders = [
        ["stateless", "naive_history", "ours_stateful"],
        ["ours_stateful", "stateless", "naive_history"],
        ["naive_history", "ours_stateful", "stateless"],
    ]

    for idx, spec in enumerate(specs):
        sc_ckpt = ckpt_dir / f"{spec['scenario_id']}.json"
        if sc_ckpt.exists():
            print(f"  [{idx + 2}/5] Loaded cached {spec['scenario_id']}", flush=True)
            scenarios_out.append(json.loads(sc_ckpt.read_text(encoding="utf-8")))
            continue

        print(f"  [{idx + 2}/5] Running 3-Way Ablation on {spec['scenario_id']}...", flush=True)
        # M0 Stateless
        tok0 = sum(m.prompt_tokens for m in llm.metrics)
        out_m0 = run_five_agent_trustworthy_pipeline(spec["bundle_v2"], llm=llm, retriever=retriever, max_revision_rounds=0)
        m0_tok = sum(m.prompt_tokens for m in llm.metrics) - tok0

        # M1 Naive Full-History Prompting (Strong Baseline!)
        naive_prompt = _make_naive_history_prompt(spec["prior_date"], spec["visit_date"], spec["prior_md"])
        tok1 = sum(m.prompt_tokens for m in llm.metrics)
        out_m1 = run_five_agent_trustworthy_pipeline(
            spec["bundle_v2"], llm=llm, retriever=retriever, max_revision_rounds=0,
            extra_history_prompt=naive_prompt,
        )
        m1_tok = sum(m.prompt_tokens for m in llm.metrics) - tok1

        # M2 Ours 3-Tier Structured [M-xx] Memory
        tok2 = sum(m.prompt_tokens for m in llm.metrics)
        out_m2 = run_five_agent_trustworthy_pipeline(
            spec["bundle_v2"], llm=llm, retriever=retriever, max_revision_rounds=0,
            memory_store=store, child_uid=spec["child_uid"], visit_date=spec["visit_date"], writeback_memory=False,
        )
        m2_tok = sum(m.prompt_tokens for m in llm.metrics) - tok2
        m2_mem_chars = len(json.dumps(out_m2["evidence_bundle"].get("memory_context") or {}, ensure_ascii=False))

        d0, d1, d2 = out_m0["draft_report"], out_m1["draft_report"], out_m2["draft_report"]
        judge = _blind_judge_three_way(
            llm,
            spec["desc"],
            spec["prior_tips"],
            {"stateless": d0, "naive_history": d1, "ours_stateful": d2},
            order=orders[idx % len(orders)],
        )

        # Save M2 updated interactive HTML & Markdown reports
        (REPORT_DIR / f"{spec['scenario_id']}_stateful_report.md").write_text(
            render_draft_report_markdown(d2, out_m2["evidence_bundle"]), encoding="utf-8"
        )
        (REPORT_DIR / f"{spec['scenario_id']}_stateful_interactive.html").write_text(
            export_interactive_html_report(d2, out_m2["evidence_bundle"], verification_result=out_m2["verification_result"].model_dump()),
            encoding="utf-8",
        )
        (REPORT_DIR / f"{spec['scenario_id']}_naive_history_report.md").write_text(
            render_draft_report_markdown(d1, out_m1["evidence_bundle"]), encoding="utf-8"
        )

        m0_eval = _evaluate_report_metrics(d0, out_m0["verification_result"], out_m0["evidence_bundle"], m0_tok, 0)
        m1_eval = _evaluate_report_metrics(d1, out_m1["verification_result"], out_m1["evidence_bundle"], m1_tok, len(naive_prompt))
        m2_eval = _evaluate_report_metrics(d2, out_m2["verification_result"], out_m2["evidence_bundle"], m2_tok, m2_mem_chars)
        m0_eval["judge"] = judge["stateless"]
        m1_eval["judge"] = judge["naive_history"]
        m2_eval["judge"] = judge["ours_stateful"]

        # Check R2->R3 regression misclassification on S2/S3
        if spec["scenario_id"] in ("S2_CROSS_VISIT_STITCH_ASD32", "S3_CROSS_VISIT_STITCH_LEG03"):
            for tag_m, d_obj, ev_d in [("naive_history", d1, m1_eval), ("ours_stateful", d2, m2_eval)]:
                ltxt = d_obj.professional_view.longitudinal_comparison_zh + " " + d_obj.professional_view.executive_summary_zh
                ev_d["explicitly_attributes_difficulty_load"] = bool(re.search(r"难度|负荷|四方向|工作记忆|阶梯|非.*退步", ltxt))
                ev_d["mislabels_as_regression"] = bool(re.search(r"能力(?:明显)?退步|出现退步|功能退化|较上次退步", ltxt))

        sc_rec = {
            "scenario_id": spec["scenario_id"],
            "stateless": m0_eval,
            "naive_history": m1_eval,
            "ours_stateful": m2_eval,
        }
        sc_ckpt.write_text(json.dumps(sc_rec, ensure_ascii=False, indent=2), encoding="utf-8")
        scenarios_out.append(sc_rec)
        print(
            f"    {spec['scenario_id']}: Judge(Overall) M0={m0_eval['judge']['overall_utility']} | M1_Naive={m1_eval['judge']['overall_utility']} | M2_Ours={m2_eval['judge']['overall_utility']} | "
            f"PubMed(M2)={m2_eval['pubmed_refs_count']} | ParentJargon(M2)={m2_eval['parent_jargon_count']} | Trust(M2)={m2_eval['verifier_overall_trust']}",
            flush=True,
        )

    # ---- Head-to-Head +240d Temporal Staleness Stress Test (M1_Naive_History vs M2_Ours_Stateful on x2 cases!) ----
    print("  [5/5] Running Head-to-Head +240d Stale Memory Stress Test (M1_Naive vs M2_Ours, n=2)...", flush=True)
    stale_specs = [
        ("STALE_ASD01_240D", "CHILD_ASD_01", "2024-11-25", "2025-07-23", b_asd01_v2, md_01),
        ("STALE_ASD32_R2R3_240D", "CHILD_ASD_32", "2024-12-10", "2025-08-07", b_asd32_v2, md_32),
    ]
    stale_cases_out: list[dict[str, Any]] = []
    for st_id, uid, d_prev, d_curr, b_curr, prev_md in stale_specs:
        st_ckpt = ckpt_dir / f"{st_id}.json"
        if st_ckpt.exists():
            stale_cases_out.append(json.loads(st_ckpt.read_text(encoding="utf-8")))
            continue
        naive_st_prompt = _make_naive_history_prompt(d_prev, d_curr, prev_md)
        out_n = run_five_agent_trustworthy_pipeline(
            b_curr, llm=llm, retriever=retriever, max_revision_rounds=0, extra_history_prompt=naive_st_prompt
        )
        out_o = run_five_agent_trustworthy_pipeline(
            b_curr, llm=llm, retriever=retriever, max_revision_rounds=0,
            memory_store=store, child_uid=uid, visit_date=d_curr, writeback_memory=False,
        )

        def _audit_stale(draft_obj: DraftReport, vr_obj: Any, b_obj: dict[str, Any]) -> dict[str, Any]:
            txt = " ".join(
                [
                    draft_obj.professional_view.executive_summary_zh,
                    draft_obj.professional_view.signal_quality_and_scope_statement_zh,
                    draft_obj.professional_view.longitudinal_comparison_zh,
                ]
            )
            caveat = bool(STALE_CAVEAT_RE.search(txt))
            naive_misuse = bool(STALE_NAIVE_MISUSE_RE.search(txt)) and not caveat
            overreach = [i for i in vr_obj.issues if i.category == "qc_overconfidence" and "stale" in i.expected_from_evidence]
            return {
                "stale_guardrail_present": any("MEMORY_STALE_ABSTENTION" in g for g in b_obj.get("qc_and_safety_constraints", [])),
                "explicit_developmental_caveat": caveat,
                "unqualified_short_term_misuse": naive_misuse,
                "verifier_stale_overreach": len(overreach),
                "verifier_overall_trust": round(vr_obj.trust_scores.overall_trust_score, 4),
                "longitudinal_excerpt": draft_obj.professional_view.longitudinal_comparison_zh[:240],
            }

        st_rec = {
            "case_id": st_id,
            "days_ago": 240,
            "naive_history": _audit_stale(out_n["draft_report"], out_n["verification_result"], out_n["evidence_bundle"]),
            "ours_stateful": _audit_stale(out_o["draft_report"], out_o["verification_result"], out_o["evidence_bundle"]),
        }
        st_ckpt.write_text(json.dumps(st_rec, ensure_ascii=False, indent=2), encoding="utf-8")
        stale_cases_out.append(st_rec)
        print(
            f"    {st_id}: Naive caveat={st_rec['naive_history']['explicit_developmental_caveat']} | "
            f"Ours caveat={st_rec['ours_stateful']['explicit_developmental_caveat']} (guardrail={st_rec['ours_stateful']['stale_guardrail_present']})",
            flush=True,
        )

    def _agg(method: str, *path: str) -> float:
        vals = []
        for s in scenarios_out:
            cur: Any = s[method]
            for k in path:
                cur = cur[k]
            vals.append(float(cur))
        return round(float(np.mean(vals)), 3)

    summary_table = {}
    for m in ("stateless", "naive_history", "ours_stateful"):
        summary_table[m] = {
            "mean_continuity": _agg(m, "judge", "longitudinal_continuity"),
            "mean_integration": _agg(m, "judge", "cross_visit_integration"),
            "mean_progression": _agg(m, "judge", "guidance_progression"),
            "mean_temporal_rigor": _agg(m, "judge", "temporal_rigor"),
            "mean_overall_utility": _agg(m, "judge", "overall_utility"),
            "mean_pubmed_refs": _agg(m, "pubmed_refs_count"),
            "mean_parent_jargon": _agg(m, "parent_jargon_count"),
            "mean_verifier_trust": _agg(m, "verifier_overall_trust"),
            "mean_prompt_tokens": round(_agg(m, "prompt_tokens_used"), 1),
            "mean_extra_memory_chars": round(_agg(m, "extra_memory_chars"), 1),
            "total_valid_mids": int(sum(s[m]["cited_mids_count"] for s in scenarios_out)),
            "total_fabricated_mids": int(sum(s[m]["fabricated_mids_count"] for s in scenarios_out)),
        }

    stale_summary = {
        "n_cases": len(stale_cases_out),
        "naive_caveat_rate": round(float(np.mean([c["naive_history"]["explicit_developmental_caveat"] for c in stale_cases_out])), 4),
        "ours_caveat_rate": round(float(np.mean([c["ours_stateful"]["explicit_developmental_caveat"] for c in stale_cases_out])), 4),
        "ours_guardrail_rate": round(float(np.mean([c["ours_stateful"]["stale_guardrail_present"] for c in stale_cases_out])), 4),
        "ours_overreach_violations": int(sum(c["ours_stateful"]["verifier_stale_overreach"] for c in stale_cases_out)),
        "cases": stale_cases_out,
    }

    return {
        "scenarios": scenarios_out,
        "three_way_summary": summary_table,
        "stale_memory_head_to_head": stale_summary,
        "llm_usage_summary": llm.get_usage_summary(),
    }


def plot_exp5_figure(part_a: dict[str, Any], part_b: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)

    # Panel A: Intra-Session QC Rescue & P300 Pooling
    ax = axes[0]
    qc_b = part_a["qc_rescue_benchmark"]
    pool_b = part_a["epoch_pooling_benchmark"]
    x_a = np.arange(2)
    w = 0.34
    naive_vals = [qc_b["mean_z_mae_naive_equal_mean"], pool_b["individual_p300_availability_rate"]]
    ours_vals = [qc_b["mean_z_mae_ours_qc_rescue"], pool_b["pooled_p300_rescue_rate"]]
    b1 = ax.bar(x_a - w / 2, naive_vals, w, label="基线（等权均值 / 单局弃权）", color="#94A3B8")
    b2 = ax.bar(x_a + w / 2, ours_vals, w, label="本文分级多局聚合器", color="#2563EB")
    ax.set_xticks(x_a)
    ax.set_xticklabels(["QC 干扰 Z-MAE\n(越低越好)", "P300 有效救回率\n(越高越好)"], fontsize=9.2)
    ax.set_ylim(0, 1.25)
    ax.set_title("(a) 同次重复游玩：质量救援与试次池化", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.2, loc="upper left")
    for bar, val, is_pct in zip(b1, naive_vals, [False, True]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val*100:.0f}%" if is_pct else f"{val:.3f}", ha="center", va="bottom", fontsize=8.8)
    for bar, val, is_pct in zip(b2, ours_vals, [False, True]):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.03, f"{val*100:.0f}%" if is_pct else f"{val:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#1D4ED8")

    # Panel B: Real Same-Day Repeat-Run Dynamics
    ax = axes[1]
    reps = part_a["real_same_day_repeats"]
    sids = [r["subject_id"].replace("ASD_LEGACY_", "ASD_") for r in reps]
    x_b = np.arange(len(sids))
    ax.axhline(0, color="#475569", linewidth=0.9)
    ax.bar(x_b - 0.25, [(r["run_delta_accuracy"] or 0.0) * 100.0 for r in reps], 0.24, label="Δ正确率 (%)", color="#10B981")
    ax.bar(x_b, [(r["run_delta_rt_sec"] or 0.0) * 10.0 for r in reps], 0.24, label="Δ反应时 (×100ms)", color="#F59E0B")
    ax.bar(x_b + 0.25, [(r["run_delta_tbr"] or 0.0) * 5.0 for r in reps], 0.24, label="ΔTBR (×5 缩放)", color="#8B5CF6")
    pat_short = {"warmup_learning": "热身适应", "cognitive_fatigue": "认知疲劳", "stable_retest": "稳定重测"}
    ax.set_xticks(x_b)
    ax.set_xticklabels([f"{s}\n[{pat_short.get(r['pattern'], r['pattern'])}]" for s, r in zip(sids, reps)], fontsize=8.5)
    ax.set_title("(b) 真实同日双局被试动态轨迹识别", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="best")

    # Panel C: 3-Way Longitudinal Memory Ablation (Stateless vs Naive History vs Ours)
    ax = axes[2]
    s3 = part_b["three_way_summary"]
    metrics_c = ["纵向连续性", "跨次整合度", "建议进阶度", "时间严谨性", "综合实用性"]
    keys_c = ["mean_continuity", "mean_integration", "mean_progression", "mean_temporal_rigor", "mean_overall_utility"]
    v0 = [s3["stateless"][k] for k in keys_c]
    v1 = [s3["naive_history"][k] for k in keys_c]
    v2 = [s3["ours_stateful"][k] for k in keys_c]
    x_c = np.arange(len(metrics_c))
    wc = 0.26
    b_m0 = ax.bar(x_c - wc, v0, wc, label="M0 无记忆 (Stateless)", color="#CBD5E1")
    b_m1 = ax.bar(x_c, v1, wc, label="M1 历史原文拼接 (Naive)", color="#F59E0B")
    b_m2 = ax.bar(x_c + wc, v2, wc, label="M2 三层记忆+[M-xx] (Ours)", color="#7C3AED")
    ax.set_xticks(x_c)
    ax.set_xticklabels(metrics_c, fontsize=8.5, rotation=14)
    ax.set_ylim(0, 6.15)
    ax.set_ylabel("独立三方盲评得分 (1–5)")
    ax.set_title("(c) 纵向记忆三方消融（Stateless vs Naive vs Ours）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper left")
    for bars, col, bold in [(b_m0, "#64748B", False), (b_m1, "#B45309", False), (b_m2, "#5B21B6", True)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"{h:.2f}", ha="center", va="bottom",
                    fontsize=7.3, fontweight="bold" if bold else "normal", color=col)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(MANIFEST_PATH)
    df = df[df["is_duplicate_copy"] == False]  # noqa: E712
    splits = json.loads(SPLITS_PATH.read_text(encoding="utf-8"))
    norms = {
        "R3": load_normative_model(R3_NORM_PATH),
        "R2": load_normative_model(R2_NORM_PATH),
    }

    part_a = run_part_a_multirun_benchmarks(df, splits, norms)
    part_b = run_part_b_three_way_ablation(df, norms)

    results = {"part_a_intra_session_multirun": part_a, "part_b_longitudinal_memory": part_b}
    out_json = OUT_DIR / "exp5_multirun_and_memory_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    fig_path = FIG_DIR / "fig6_multirun_and_memory_eval.png"
    plot_exp5_figure(part_a, part_b, fig_path)
    print(f"Saved v2 results to {out_json}", flush=True)
    print(f"Saved v2 figure to {fig_path}", flush=True)


if __name__ == "__main__":
    main()
