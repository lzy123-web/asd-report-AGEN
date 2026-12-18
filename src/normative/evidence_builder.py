"""Deterministic Evidence JSON builder with Evidence_ID assignment, QC gating, and cross-modal checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from src.normative.feature_catalog import FEATURE_CATALOG
from src.normative.normative_model import score_feature_against_normative
from src.signal_processing.slow_pipeline import SlowPathResult


def _resolve_item_confidence(
    overall_qc_grade: str,
    modality: str,
    required_region: str | None,
    region_qc: dict[str, Any],
    gate_status: str | None,
) -> tuple[str, str]:
    """Determine deterministic confidence grade (high/moderate/low/abstained) and rationale."""
    if gate_status and gate_status.startswith("abstained:"):
        return "abstained", gate_status

    if modality == "behavior":
        return ("moderate", "low_overall_recording_qc") if overall_qc_grade == "low" else ("high", "direct_trigger_verified")

    # EEG modality: constrained by both global QC and regional channel availability
    reg_status = region_qc.get(required_region, {}).get("status", "good") if required_region else "good"
    if reg_status == "unreliable" or overall_qc_grade == "low":
        return "low", f"qc_constrained(global={overall_qc_grade},region={reg_status})"
    if reg_status == "degraded" or overall_qc_grade == "moderate":
        return "moderate", f"qc_moderate(global={overall_qc_grade},region={reg_status})"
    return "high", "qc_passed"


def _compute_cross_modal_status(
    eeg_perf_zs: list[float],
    beh_perf_zs: list[float],
) -> dict[str, Any]:
    """Check agreement between EEG and behavioral evidence within a dimension (Work Point 2 core)."""
    eeg_mean = round(float(np.mean(eeg_perf_zs)), 3) if eeg_perf_zs else None
    beh_mean = round(float(np.mean(beh_perf_zs)), 3) if beh_perf_zs else None

    if eeg_mean is None and beh_mean is None:
        return {"status": "not_evaluated", "eeg_perf_z": None, "behavior_perf_z": None, "note": "双模态均无有效指标"}
    if eeg_mean is None or beh_mean is None:
        return {
            "status": "single_modality_only",
            "eeg_perf_z": eeg_mean,
            "behavior_perf_z": beh_mean,
            "note": "仅单一模态有效，无法跨模态交叉印证",
        }

    eeg_concern = eeg_mean <= -1.0
    beh_concern = beh_mean <= -1.0
    if eeg_concern and beh_concern:
        return {
            "status": "concordant_concern",
            "eeg_perf_z": eeg_mean,
            "behavior_perf_z": beh_mean,
            "note": "脑电与游戏行为均提示低于 TD 常模参考区间，跨模态相互印证（高可信）",
        }
    if not eeg_concern and not beh_concern:
        return {
            "status": "concordant_typical",
            "eeg_perf_z": eeg_mean,
            "behavior_perf_z": beh_mean,
            "note": "脑电与游戏行为均处于 TD 常模参考区间内，跨模态一致（高可信）",
        }
    if eeg_concern and not beh_concern:
        return {
            "status": "discordant_eeg_concern_behavior_typical",
            "eeg_perf_z": eeg_mean,
            "behavior_perf_z": beh_mean,
            "note": "跨模态分歧：脑电特征偏离常模但游戏行为表现尚可（可能存在认知代偿或残余伪迹，建议降低单一结论置信度）",
        }
    return {
        "status": "discordant_behavior_concern_eeg_typical",
        "eeg_perf_z": eeg_mean,
        "behavior_perf_z": beh_mean,
        "note": "跨模态分歧：游戏行为明显偏弱但头皮脑电指标接近常模（可能受非特异性专注波动或局部效应平滑影响，建议人工复核）",
    }


def build_evidence_bundle(
    slow_result: SlowPathResult,
    normative_model: dict[str, Any],
    paradigms_config_path: str | Path,
    realtime_telemetry: dict[str, Any] | None = None,
    anonymous_case_id: str | None = None,
    completed_tasks: list[str] | None = None,
) -> dict[str, Any]:
    """Build a 100% anonymized, Evidence_ID-indexed JSON bundle for downstream Multi-Agent consumption."""
    p_cfg = yaml.safe_load(Path(paradigms_config_path).read_text(encoding="utf-8"))
    dim_pool: dict[str, Any] = p_cfg["dimensions_pool"]
    paradigm_spec: dict[str, Any] = p_cfg["paradigms"].get(slow_result.task, {})

    tasks = completed_tasks or [slow_result.task]
    active_dims = list(paradigm_spec.get("active_dimensions", []))
    inactive_dims = [d for d in dim_pool.keys() if d not in active_dims]

    all_values: dict[str, float | None] = {**slow_result.eeg_features, **slow_result.behavioral_features}
    overall_qc_grade = slow_result.qc["reliability_grade"]
    region_qc = slow_result.qc["region_qc"]

    evidence_items: list[dict[str, Any]] = []
    ev_counter = 1

    # Add explicit QC evidence entries first (E-01 .. E-04)
    qc_entries = [
        ("overall_quality_score", "整体脑电信号质量评分", slow_result.qc["overall_quality_score"], "score_0_100"),
        ("bad_channel_ratio", "坏导电极比例", slow_result.qc["bad_channel_ratio"], "ratio"),
        ("clean_segment_ratio", "无伪迹有效时段比例", slow_result.qc["clean_segment_ratio"], "ratio"),
        ("n_clean_stim_epochs", "有效刺激锁时试次数", float(slow_result.qc["n_clean_stim_epochs"]), "trials"),
    ]
    for qk, qname, qval, qunit in qc_entries:
        evidence_items.append(
            {
                "evidence_id": f"E-{ev_counter:02d}",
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

    # Add domain features strictly for active dimensions
    dim_eeg_zs: dict[str, list[float]] = {d: [] for d in active_dims}
    dim_beh_zs: dict[str, list[float]] = {d: [] for d in active_dims}
    dim_evidence_ids: dict[str, list[str]] = {d: [] for d in active_dims}

    for spec in FEATURE_CATALOG:
        if spec.dimension not in active_dims:
            continue
        val = all_values.get(spec.key)
        gate_status = slow_result.feature_gates.get(spec.gate_key) if spec.gate_key else None
        conf, conf_reason = _resolve_item_confidence(
            overall_qc_grade=overall_qc_grade,
            modality=spec.modality,
            required_region=spec.required_region,
            region_qc=region_qc,
            gate_status=gate_status,
        )
        norm_score = (
            score_feature_against_normative(spec.key, val, normative_model)
            if conf != "abstained"
            else {"available": False, "robust_z": None, "signed_performance_z": None, "percentile_est": None, "status": "abstained"}
        )

        eid = f"E-{ev_counter:02d}"
        ev_counter += 1
        evidence_items.append(
            {
                "evidence_id": eid,
                "dimension": spec.dimension,
                "modality": spec.modality,
                "feature_key": spec.key,
                "name_zh": spec.name_zh,
                "value": val,
                "unit": spec.unit,
                "direction": spec.direction,
                "confidence": conf,
                "confidence_reason": conf_reason,
                "normative": norm_score,
            }
        )
        dim_evidence_ids[spec.dimension].append(eid)

        pz = norm_score.get("signed_performance_z")
        if pz is not None and conf in ("high", "moderate"):
            if spec.modality == "eeg":
                dim_eeg_zs[spec.dimension].append(float(pz))
            elif spec.modality == "behavior":
                dim_beh_zs[spec.dimension].append(float(pz))

    # Build per-dimension synthesis & cross-modal check
    dimension_summaries: dict[str, Any] = {}
    for d in active_dims:
        if d == "signal_quality":
            continue
        cm = _compute_cross_modal_status(dim_eeg_zs[d], dim_beh_zs[d])
        all_zs = dim_eeg_zs[d] + dim_beh_zs[d]
        composite_z = round(float(np.mean(all_zs)), 3) if all_zs else None
        # Map composite Z roughly to an intuitive 0-100 display index (50 = TD median, +-15 per SD)
        display_score = (
            round(float(np.clip(75.0 + 12.5 * composite_z, 15.0, 98.0)), 1)
            if composite_z is not None
            else None
        )
        dimension_summaries[d] = {
            "name_zh": dim_pool[d]["name_zh"],
            "name_en": dim_pool[d]["name_en"],
            "composite_performance_z": composite_z,
            "display_index_0_100": display_score,
            "cross_modal_consistency": cm,
            "evidence_ids": dim_evidence_ids[d],
        }

    # Hard QC & scope constraints for downstream Agents (Work Point 2)
    qc_constraints: list[str] = []
    if overall_qc_grade == "low":
        qc_constraints.append(
            "GLOBAL_LOW_QC: 整体脑电信号质量偏低（坏导或伪迹偏高），禁止对任何 EEG 指标下强确定性结论，必须使用谨慎措辞并建议重测或人工复核。"
        )
    elif overall_qc_grade == "moderate":
        qc_constraints.append(
            "GLOBAL_MODERATE_QC: 信号存在轻中度噪声干扰，部分脑电指标置信度为中等，表述需说明测量不确定性。"
        )
    for rname, rinfo in region_qc.items():
        if rinfo["status"] != "good":
            qc_constraints.append(
                f"REGION_QC_{rname.upper()}: 脑区 {rname} 电极状态为 {rinfo['status']}（可用通道: {rinfo['available_channels']}），关联维度置信度受限。"
            )
    for gk, gv in slow_result.feature_gates.items():
        if gv.startswith("abstained:"):
            qc_constraints.append(f"FEATURE_ABSTAINED_{gk.upper()}: 指标组 {gk} 因 {gv} 已自动拒答，严禁在报告中编造该指标结论。")
    if inactive_dims:
        inactive_names = [dim_pool[d]["name_zh"] for d in inactive_dims]
        qc_constraints.append(
            f"SCOPE_ABSTENTION: 本次仅完成任务 {tasks}，以下未覆盖维度严禁评估：{inactive_names}。"
        )
    qc_constraints.append(
        "CLINICAL_SAFETY: 本报告仅反映本次游戏任务下的认知-运动与脑电特征参考，严禁出现“确诊 ASD / 孤独症 / 诊断结论”等医疗诊断表述。"
    )

    return {
        "schema_version": "1.0.0",
        "case_metadata": {
            "anonymous_case_id": anonymous_case_id or f"CASE_{slow_result.subject_id}",
            "completed_tasks": tasks,
            "primary_task": slow_result.task,
            "task_name_zh": paradigm_spec.get("name_zh", slow_result.task),
            "duration_sec": slow_result.duration_sec,
            "sfreq_hz": slow_result.sfreq,
            "normative_model_version": normative_model.get("version", "unknown"),
            "normative_td_n": normative_model.get("n_td_recordings"),
        },
        "scope": {
            "active_dimensions": active_dims,
            "inactive_dimensions": [
                {"key": d, "name_zh": dim_pool[d]["name_zh"], "reason": f"未采集对应任务（本次仅完成 {tasks}）"}
                for d in inactive_dims
            ],
        },
        "signal_quality": slow_result.qc,
        "realtime_telemetry": realtime_telemetry or {},
        "dimension_summaries": dimension_summaries,
        "evidence_items": evidence_items,
        "qc_and_safety_constraints": qc_constraints,
    }


def save_evidence_bundle(bundle: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8")
