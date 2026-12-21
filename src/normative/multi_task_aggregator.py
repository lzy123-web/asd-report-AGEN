"""Dynamic Multi-Task Session Aggregator supporting ANY arbitrary subset of Rest / R1 / R2 / R3."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from src.data_io.paradigm_registry import ParadigmRegistry
from src.normative.evidence_builder import _compute_cross_modal_status, _resolve_item_confidence
from src.normative.feature_catalog import FEATURE_CATALOG
from src.normative.multi_run_aggregator import MultiRunAggregationResult, aggregate_task_runs
from src.normative.normative_model import score_feature_against_normative
from src.signal_processing.slow_pipeline import SlowPathResult


TASK_ORDER = ["Rest", "R1", "R2", "R3"]
GRADE_RANK = {"high": 2, "moderate": 1, "low": 0}
RANK_TO_GRADE = {2: "high", 1: "moderate", 0: "low"}


def build_multitask_evidence_bundle(
    task_results: dict[str, SlowPathResult | list[SlowPathResult]],
    normative_models: dict[str, dict[str, Any]],
    paradigms_config_path: str | Path,
    anonymous_case_id: str,
    realtime_telemetry: dict[str, Any] | None = None,
    memory_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Fuse arbitrary subset (and optional repeated runs) of completed tasks into a unified Evidence JSON."""
    if not task_results:
        raise ValueError("task_results must contain at least one completed task.")

    # Step 0: Micro-timescale intra-session multi-run aggregation per task
    run_aggs: dict[str, MultiRunAggregationResult] = {}
    normalized_results: dict[str, SlowPathResult] = {}
    for tkey, raw_entry in task_results.items():
        agg = aggregate_task_runs(raw_entry)
        run_aggs[tkey] = agg
        normalized_results[tkey] = agg.aggregated_result

    task_results_single = normalized_results

    registry = ParadigmRegistry(paradigms_config_path)
    completed_tasks = [t for t in TASK_ORDER if t in task_results_single] + [
        t for t in task_results_single.keys() if t not in TASK_ORDER
    ]
    scope = registry.resolve_scope_for_tasks(completed_tasks)
    active_dims: list[str] = scope["active_dimensions"]
    dim_pool = registry.dimensions_pool

    # Primary task preference: highest complexity task present (R3 > R2 > R1 > Rest)
    primary_task = next((t for t in ("R3", "R2", "R1", "Rest") if t in task_results_single), completed_tasks[0])
    total_duration = round(sum(r.duration_sec for r in task_results_single.values()), 2)
    sfreq = task_results_single[primary_task].sfreq

    # Aggregate global QC conservatively (lowest grade across tasks + per-task breakdown)
    min_grade_rank = min(GRADE_RANK.get(r.qc["reliability_grade"], 0) for r in task_results_single.values())
    overall_grade = RANK_TO_GRADE[min_grade_rank]
    mean_qc_score = round(float(np.mean([r.qc["overall_quality_score"] for r in task_results_single.values()])), 1)
    union_bad_chs = sorted({c for r in task_results_single.values() for c in r.qc.get("bad_channels", [])})

    combined_qc = {
        "overall_quality_score": mean_qc_score,
        "reliability_grade": overall_grade,
        "bad_channels": union_bad_chs,
        "bad_channel_ratio": round(float(np.mean([r.qc["bad_channel_ratio"] for r in task_results_single.values()])), 4),
        "clean_segment_ratio": round(float(np.mean([r.qc["clean_segment_ratio"] for r in task_results_single.values()])), 4),
        "n_clean_stim_epochs": int(sum(r.qc.get("n_clean_stim_epochs", 0) for r in task_results_single.values())),
        "region_qc": task_results_single[primary_task].qc["region_qc"],
        "per_task_qc": {t: r.qc for t, r in task_results_single.items()},
    }

    evidence_items: list[dict[str, Any]] = []
    ev_counter = 1

    # Global QC items (E-01..E-04)
    for qk, qname, qval, qunit in [
        ("overall_quality_score", "整体脑电信号质量评分", combined_qc["overall_quality_score"], "score_0_100"),
        ("bad_channel_ratio", "平均坏导电极比例", combined_qc["bad_channel_ratio"], "ratio"),
        ("clean_segment_ratio", "平均无伪迹有效时段比例", combined_qc["clean_segment_ratio"], "ratio"),
        ("n_clean_stim_epochs", "累计有效刺激锁时试次数", float(combined_qc["n_clean_stim_epochs"]), "trials"),
    ]:
        evidence_items.append(
            {
                "evidence_id": f"E-{ev_counter:02d}",
                "task": "ALL",
                "dimension": "signal_quality",
                "modality": "qc",
                "feature_key": qk,
                "name_zh": qname,
                "value": qval,
                "unit": qunit,
                "confidence": "high",
                "confidence_reason": "deterministic_qc_metric",
                "normative": {"available": False, "status": "qc_metric"},
            }
        )
        ev_counter += 1

    dim_eeg_zs: dict[str, list[float]] = {d: [] for d in active_dims}
    dim_beh_zs: dict[str, list[float]] = {d: [] for d in active_dims}
    dim_eids: dict[str, list[str]] = {d: [] for d in active_dims}
    qc_constraints: list[str] = []

    # Per-task evidence emission (each task scored strictly against its OWN task normative model!)
    for tname in completed_tasks:
        res = task_results_single[tname]
        prof = registry.get(tname)
        t_norm = normative_models.get(tname)
        t_all_vals = {**res.eeg_features, **res.behavioral_features}
        t_grade = res.qc["reliability_grade"]
        t_reg_qc = res.qc["region_qc"]

        if t_grade == "low":
            qc_constraints.append(
                f"TASK_{tname}_LOW_QC: 任务 {tname} 信号可靠度偏低（坏导: {res.qc['bad_channels']}），禁止对该任务 EEG 指标下强确定性结论。"
            )
        if t_norm is None and tname in ("R1", "Rest"):
            qc_constraints.append(
                f"TASK_{tname}_NO_TD_NORM: 当前课题组数据集暂无独立 {tname} TD 常模库，{tname} 指标以生理学绝对参考与方向性解释呈现，严禁编造 {tname} TD Z 分数。"
            )

        for spec in FEATURE_CATALOG:
            if spec.dimension not in prof.active_dimensions:
                continue
            if spec.modality == "behavior" and not prof.has_behavioral_response:
                continue
            val = t_all_vals.get(spec.key)
            gate_status = res.feature_gates.get(spec.gate_key) if spec.gate_key else None
            if val is None and not (gate_status and gate_status.startswith("abstained:")):
                continue

            conf, conf_reason = _resolve_item_confidence(
                overall_qc_grade=t_grade,
                modality=spec.modality,
                required_region=spec.required_region,
                region_qc=t_reg_qc,
                gate_status=gate_status,
            )
            if conf == "abstained":
                norm_score = {"available": False, "robust_z": None, "signed_performance_z": None, "percentile_est": None, "status": "abstained"}
            elif t_norm is not None:
                norm_score = score_feature_against_normative(spec.key, val, t_norm)
            else:
                norm_score = {"available": False, "robust_z": None, "signed_performance_z": None, "percentile_est": None, "status": "absolute_physiological_only"}

            eid = f"E-{ev_counter:02d}"
            ev_counter += 1
            prefix_label = f"[{tname}] " if len(completed_tasks) > 1 else ""
            evidence_items.append(
                {
                    "evidence_id": eid,
                    "task": tname,
                    "dimension": spec.dimension,
                    "modality": spec.modality,
                    "feature_key": spec.key,
                    "name_zh": f"{prefix_label}{spec.name_zh}",
                    "value": val,
                    "unit": spec.unit,
                    "direction": spec.direction,
                    "confidence": conf,
                    "confidence_reason": conf_reason,
                    "normative": norm_score,
                }
            )
            dim_eids[spec.dimension].append(eid)

            pz = norm_score.get("signed_performance_z")
            if pz is not None and conf in ("high", "moderate"):
                if spec.modality == "eeg":
                    dim_eeg_zs[spec.dimension].append(float(pz))
                elif spec.modality == "behavior":
                    dim_beh_zs[spec.dimension].append(float(pz))

    # --- Cross-Task Incremental Unlocks ---
    cross_task_analysis: dict[str, Any] = {
        "unlocks": scope["unlocks"],
        "resting_baseline_calibration": None,
        "difficulty_progression": None,
    }

    # Unlock 1: Individual Resting-Baseline Calibration (Rest + active task)
    if scope["unlocks"]["individual_resting_baseline_calibration"]:
        rest_res = task_results_single["Rest"]
        task_res = task_results_single[primary_task]
        cal: dict[str, Any] = {"reference_rest_task": "Rest", "target_task": primary_task, "deltas": {}}
        pairs = [
            ("delta_tbr_task_minus_rest", "frontal_tbr", "rest_frontal_tbr", "任务态减静息态额中央 TBR 变化量"),
            ("delta_occ_alpha_task_minus_rest", "occipital_alpha_rel", "rest_occipital_alpha_rel", "任务态减静息态枕顶 Alpha 变化量"),
            ("delta_wpli_theta_task_minus_rest", "global_wpli_theta", "rest_global_wpli_theta", "任务态减静息态全脑 Theta 连接变化量"),
        ]
        for dkey, tk, rk, label_zh in pairs:
            tv = task_res.eeg_features.get(tk)
            rv = rest_res.eeg_features.get(rk)
            if tv is not None and rv is not None:
                delta_v = round(float(tv - rv), 5)
                eid = f"E-{ev_counter:02d}"
                ev_counter += 1
                cal["deltas"][dkey] = {"evidence_id": eid, "value": delta_v, "task_val": tv, "rest_val": rv}
                evidence_items.append(
                    {
                        "evidence_id": eid,
                        "task": f"{primary_task}-Rest",
                        "dimension": "sustained_attention",
                        "modality": "eeg",
                        "feature_key": dkey,
                        "name_zh": label_zh,
                        "value": delta_v,
                        "unit": "delta",
                        "direction": "neutral_two_sided",
                        "confidence": "high" if overall_grade == "high" else overall_grade,
                        "confidence_reason": "individual_rest_baseline_calibrated",
                        "normative": {"available": False, "status": "within_subject_calibration"},
                    }
                )
        cross_task_analysis["resting_baseline_calibration"] = cal

    # Unlock 2: Cross-Difficulty Adaptation (e.g., R2 -> R3 or R1 -> R2 -> R3)
    if scope["unlocks"]["cross_difficulty_adaptation"]:
        prog: dict[str, Any] = {"tasks_compared": [t for t in completed_tasks if t != "Rest"], "metrics": {}}
        if "R2" in task_results_single and "R3" in task_results_single:
            r2, r3 = task_results_single["R2"], task_results_single["R3"]
            comp_defs = [
                ("delta_accuracy_r3_minus_r2", r3.behavioral_features.get("accuracy"), r2.behavioral_features.get("accuracy"), "正确率跨难度变化 (R3 - R2)", "ratio"),
                ("delta_rt_r3_minus_r2", r3.behavioral_features.get("rt_median_sec"), r2.behavioral_features.get("rt_median_sec"), "中位反应时跨难度变化 (R3 - R2)", "s"),
                ("delta_ies_r3_minus_r2", r3.behavioral_features.get("ies_sec"), r2.behavioral_features.get("ies_sec"), "逆效率分数跨难度变化 (R3 - R2)", "s"),
                ("delta_tbr_r3_minus_r2", r3.eeg_features.get("frontal_tbr"), r2.eeg_features.get("frontal_tbr"), "额中央 TBR 跨难度变化 (R3 - R2)", "ratio"),
            ]
            for mkey, v3, v2, label_zh, unit in comp_defs:
                if v3 is not None and v2 is not None:
                    dv = round(float(v3 - v2), 4)
                    eid = f"E-{ev_counter:02d}"
                    ev_counter += 1
                    prog["metrics"][mkey] = {"evidence_id": eid, "r2_val": v2, "r3_val": v3, "delta_r3_minus_r2": dv}
                    evidence_items.append(
                        {
                            "evidence_id": eid,
                            "task": "R3-R2",
                            "dimension": "cognitive_motor_integration",
                            "modality": "behavior" if "tbr" not in mkey else "eeg",
                            "feature_key": mkey,
                            "name_zh": label_zh,
                            "value": dv,
                            "unit": unit,
                            "direction": "neutral_two_sided",
                            "confidence": "high",
                            "confidence_reason": "within_subject_difficulty_progression",
                            "normative": {"available": False, "status": "within_subject_progression"},
                        }
                    )
            d_acc = prog["metrics"].get("delta_accuracy_r3_minus_r2", {}).get("delta_r3_minus_r2")
            if d_acc is not None:
                prog["adaptation_profile"] = (
                    "resilient" if d_acc >= -0.08 else ("mild_load_drop" if d_acc >= -0.20 else "marked_load_drop")
                )
        cross_task_analysis["difficulty_progression"] = prog

    # --- Micro-Timescale Intra-Session Multi-Run Evidence & Audit ---
    intra_session_multi_run: dict[str, Any] = {}
    for tname in completed_tasks:
        agg = run_aggs[tname]
        if agg.run_count <= 1:
            continue
        summary_d = agg.to_summary_dict()
        traj = agg.intra_session_trajectory
        t_grade = task_results_single[tname].qc["reliability_grade"]

        # Emit run count [E-xx]
        eid_cnt = f"E-{ev_counter:02d}"
        ev_counter += 1
        evidence_items.append(
            {
                "evidence_id": eid_cnt,
                "task": tname,
                "dimension": "signal_quality",
                "modality": "qc",
                "feature_key": "intra_session_run_count",
                "name_zh": f"[{tname}] 同次评估重复游玩局数",
                "value": float(agg.run_count),
                "unit": "runs",
                "direction": "neutral_two_sided",
                "confidence": "high",
                "confidence_reason": f"intra_session_aggregation:{agg.aggregation_mode}",
                "normative": {"available": False, "status": "within_session_trajectory"},
            }
        )
        traj_eids: dict[str, str] = {"intra_session_run_count": eid_cnt}

        # Emit within-session trajectory delta [E-xx] items when >= 2 valid runs were compared
        traj_specs = [
            ("run_delta_accuracy", "cognitive_motor_integration", "behavior", f"[{tname}] 同次多局正确率变化 (末局-首局)", "ratio"),
            ("run_delta_rt_sec", "perceptual_efficiency", "behavior", f"[{tname}] 同次多局中位反应时变化 (末局-首局)", "s"),
            ("run_delta_tbr", "sustained_attention", "eeg", f"[{tname}] 同次多局额中央 TBR 变化 (末局-首局)", "ratio"),
        ]
        for fkey, dim_k, mod_k, label_zh, unit_k in traj_specs:
            val_d = traj.get(fkey)
            if val_d is None or dim_k not in active_dims:
                continue
            eid_d = f"E-{ev_counter:02d}"
            ev_counter += 1
            traj_eids[fkey] = eid_d
            evidence_items.append(
                {
                    "evidence_id": eid_d,
                    "task": tname,
                    "dimension": dim_k,
                    "modality": mod_k,
                    "feature_key": fkey,
                    "name_zh": label_zh,
                    "value": val_d,
                    "unit": unit_k,
                    "direction": "neutral_two_sided",
                    "confidence": "high" if mod_k == "behavior" else t_grade,
                    "confidence_reason": f"within_session_trajectory:{traj.get('intra_session_pattern')}",
                    "normative": {"available": False, "status": "within_session_trajectory"},
                }
            )
            dim_eids[dim_k].append(eid_d)

        summary_d["trajectory_evidence_ids"] = traj_eids
        intra_session_multi_run[tname] = summary_d

        if agg.superseded_low_qc_runs:
            dropped_idx = [r["run_index"] for r in agg.superseded_low_qc_runs]
            qc_constraints.append(
                f"INTRA_SESSION_QC_RESCUE_{tname}: 任务 {tname} 同次共游玩 {agg.run_count} 局，其中第 {dropped_idx} 局因信号质量偏低已被质量门控剔除，主常模评分仅基于有效局 {agg.valid_run_indices}。"
            )
        if agg.pooled_rescues:
            rescued_names = ", ".join(sorted(agg.pooled_rescues.keys()))
            qc_constraints.append(
                f"INTRA_SESSION_EPOCH_POOLED_{tname}: 任务 {tname} 经跨局干净试次池化成功救回指标（{rescued_names}），报告中应如实注明基于多局合并试次。"
            )
        if traj.get("n_valid_runs_compared", 0) >= 2:
            qc_constraints.append(
                f"INTRA_SESSION_PATTERN_{tname}: 任务 {tname} 同次多局模式判定为 {traj['intra_session_pattern']}（{traj['pattern_label_zh']}），请结合局间变化证据 {list(traj_eids.values())} 客观解读热身适应或认知疲劳。"
            )

    # Build per-dimension summaries
    dimension_summaries: dict[str, Any] = {}
    for d in active_dims:
        if d == "signal_quality":
            continue
        cm = _compute_cross_modal_status(dim_eeg_zs[d], dim_beh_zs[d])
        all_zs = dim_eeg_zs[d] + dim_beh_zs[d]
        composite_z = round(float(np.mean(all_zs)), 3) if all_zs else None
        display_score = (
            round(float(np.clip(75.0 + 12.5 * composite_z, 15.0, 98.0)), 1)
            if composite_z is not None
            else None
        )
        dimension_summaries[d] = {
            "name_zh": dim_pool[d]["name_zh"],
            "name_en": dim_pool[d]["name_en"],
            "source_tasks": scope["dimension_source_tasks"].get(d, []),
            "composite_performance_z": composite_z,
            "display_index_0_100": display_score,
            "cross_modal_consistency": cm,
            "evidence_ids": dim_eids[d],
        }

    # Global scope & clinical safety guardrails
    if scope["inactive_dimensions"]:
        inact_names = [d["name_zh"] for d in scope["inactive_dimensions"]]
        qc_constraints.append(
            f"SCOPE_ABSTENTION: 本次仅完成任务 {completed_tasks}，以下未覆盖维度严禁评估：{inact_names}。"
        )
    if memory_context and memory_context.get("memory_guardrails"):
        qc_constraints.extend(memory_context["memory_guardrails"])
    qc_constraints.append(
        "CLINICAL_SAFETY: 本报告仅反映本次游戏任务下的认知-运动与脑电特征参考，严禁出现“确诊 ASD / 孤独症 / 诊断结论”等医疗诊断表述。"
    )

    bundle: dict[str, Any] = {
        "schema_version": "1.0.0",
        "case_metadata": {
            "anonymous_case_id": anonymous_case_id,
            "completed_tasks": completed_tasks,
            "primary_task": primary_task,
            "task_name_zh": " + ".join(registry.get(t).name_zh for t in completed_tasks),
            "duration_sec": total_duration,
            "sfreq_hz": sfreq,
            "normative_models_used": {
                t: {"version": m.get("version"), "n_td_recordings": m.get("n_td_recordings")}
                for t, m in normative_models.items()
                if t in completed_tasks
            },
        },
        "scope": {
            "active_dimensions": active_dims,
            "inactive_dimensions": scope["inactive_dimensions"],
        },
        "signal_quality": combined_qc,
        "realtime_telemetry": realtime_telemetry or {},
        "dimension_summaries": dimension_summaries,
        "cross_task_analysis": cross_task_analysis,
        "evidence_items": evidence_items,
        "qc_and_safety_constraints": qc_constraints,
    }
    if intra_session_multi_run:
        bundle["case_metadata"]["task_run_counts"] = {t: run_aggs[t].run_count for t in completed_tasks}
        bundle["intra_session_multi_run"] = intra_session_multi_run
    if memory_context:
        bundle["memory_context"] = memory_context
    return bundle


def save_multitask_bundle(bundle: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
