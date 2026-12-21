"""Intra-session multi-run aggregator handling repeated plays of the same game within one visit.

Three deterministic clinical regimes:
1. QC Rescue (Quality-Gated Selection): excludes `low` QC runs from normative scoring whenever
   at least one `high`/`moderate` QC run exists, retaining the dropped run in audit logs.
2. Clean-Epoch Trial Pooling Rescue: when individual valid runs abstain P300 (<15 clean epochs)
   or post-error slowing (<5 post-error trials), pools raw clean parietal ERP trials / behavioral
   post-error RTs across valid runs to rescue statistical power without approximation.
3. Quality-Weighted Consensus + Within-Session Trajectory: computes quality*trial-weighted
   consensus features, records the Peak Run, and deterministically classifies within-session
   dynamics (`warmup_learning`, `cognitive_fatigue`, `stable_retest`, `high_variability`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from src.signal_processing.slow_pipeline import (
    SlowPathResult,
    compute_p300_from_parietal_trials,
)


GRADE_RANK = {"high": 2, "moderate": 1, "low": 0}
RANK_TO_GRADE = {2: "high", 1: "moderate", 0: "low"}
SUM_BEHAVIOR_KEYS = {"n_stimuli", "n_paired"}
SUM_EEG_KEYS = {"n_clean_stim_epochs"}
MAX_BEHAVIOR_KEYS = {"max_consecutive_errors"}

PATTERN_LABELS_ZH = {
    "warmup_learning": "热身适应型（后局表现较首局明显提升）",
    "cognitive_fatigue": "认知疲劳型（后局注意力或反应效率回落）",
    "stable_retest": "稳定一致型（同日多局重测信度较高）",
    "high_variability": "状态波动型（局间脑电与行为表现起伏较大）",
    "single_valid_run": "单有效局（其余局因低质量被质量门控剔除）",
}


@dataclass
class MultiRunAggregationResult:
    """Structured output of intra-session same-task multi-run aggregation."""

    task: str
    aggregated_result: SlowPathResult
    run_count: int
    valid_run_indices: list[int]
    superseded_low_qc_runs: list[dict[str, Any]] = field(default_factory=list)
    aggregation_mode: str = "single_run"
    pooled_rescues: dict[str, Any] = field(default_factory=dict)
    peak_run_summary: dict[str, Any] = field(default_factory=dict)
    intra_session_trajectory: dict[str, Any] = field(default_factory=dict)
    per_run_audit: list[dict[str, Any]] = field(default_factory=list)

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "task": self.task,
            "run_count": self.run_count,
            "valid_run_indices": self.valid_run_indices,
            "superseded_low_qc_runs": self.superseded_low_qc_runs,
            "aggregation_mode": self.aggregation_mode,
            "pooled_rescues": self.pooled_rescues,
            "peak_run_summary": self.peak_run_summary,
            "intra_session_trajectory": self.intra_session_trajectory,
            "per_run_audit": self.per_run_audit,
        }


def _safe_float(val: Any) -> float | None:
    if isinstance(val, (int, float)) and not isinstance(val, bool) and np.isfinite(val):
        return float(val)
    return None


def _run_weight(run: SlowPathResult) -> float:
    q = max(1.0, float(run.qc.get("overall_quality_score", 50.0)))
    n_stim = _safe_float(run.behavioral_features.get("n_stimuli"))
    n_ep = float(run.qc.get("n_clean_stim_epochs", 0) or 0)
    n_seg = float(run.qc.get("n_clean_2s_segments", 0) or 0)
    trial_scale = max(5.0, n_stim if n_stim is not None and n_stim > 0 else max(n_ep, n_seg))
    return q * trial_scale


def _audit_entry(run_idx_1based: int, run: SlowPathResult, status: str) -> dict[str, Any]:
    return {
        "run_index": run_idx_1based,
        "filename": run.filename,
        "duration_sec": round(float(run.duration_sec), 2),
        "reliability_grade": run.qc.get("reliability_grade"),
        "overall_quality_score": run.qc.get("overall_quality_score"),
        "bad_channels": list(run.qc.get("bad_channels", [])),
        "n_clean_stim_epochs": int(run.qc.get("n_clean_stim_epochs", 0) or 0),
        "n_stimuli": _safe_float(run.behavioral_features.get("n_stimuli")),
        "accuracy": _safe_float(run.behavioral_features.get("accuracy")),
        "rt_median_sec": _safe_float(run.behavioral_features.get("rt_median_sec")),
        "frontal_tbr": _safe_float(run.eeg_features.get("frontal_tbr")),
        "inclusion_status": status,
    }


def _merge_region_qc(runs: list[SlowPathResult]) -> dict[str, dict[str, Any]]:
    status_rank = {"good": 2, "degraded": 1, "unreliable": 0}
    rank_to_status = {2: "good", 1: "degraded", 0: "unreliable"}
    all_regions: set[str] = set()
    for r in runs:
        all_regions.update((r.qc.get("region_qc") or {}).keys())
    merged: dict[str, dict[str, Any]] = {}
    for reg in sorted(all_regions):
        entries = [r.qc["region_qc"][reg] for r in runs if reg in (r.qc.get("region_qc") or {})]
        if not entries:
            continue
        best_rank = max(status_rank.get(e.get("status", "unreliable"), 0) for e in entries)
        best_cov = max(float(e.get("coverage", 0.0)) for e in entries)
        avail_union = sorted({ch for e in entries for ch in e.get("available_channels", [])})
        merged[reg] = {
            "available_channels": avail_union,
            "coverage": round(best_cov, 3),
            "status": rank_to_status[best_rank],
        }
    return merged


def _compute_peak_run(valid_pairs: list[tuple[int, SlowPathResult]]) -> dict[str, Any]:
    """Identify the best-performing run (prioritizing accuracy when available, else quality score)."""
    def _score(item: tuple[int, SlowPathResult]) -> tuple[float, float, float]:
        _, r = item
        acc = _safe_float(r.behavioral_features.get("accuracy"))
        rt = _safe_float(r.behavioral_features.get("rt_median_sec"))
        qc = float(r.qc.get("overall_quality_score", 0.0))
        if acc is not None:
            return (1.0, acc, -(rt or 9.9) + qc * 1e-4)
        return (0.0, qc, float(r.qc.get("n_clean_stim_epochs", 0) or 0))

    best_idx, best_run = max(valid_pairs, key=_score)
    return {
        "peak_run_index": best_idx,
        "filename": best_run.filename,
        "overall_quality_score": best_run.qc.get("overall_quality_score"),
        "accuracy": _safe_float(best_run.behavioral_features.get("accuracy")),
        "rt_median_sec": _safe_float(best_run.behavioral_features.get("rt_median_sec")),
        "frontal_tbr": _safe_float(best_run.eeg_features.get("frontal_tbr")),
    }


def _classify_intra_session_trajectory(
    valid_pairs: list[tuple[int, SlowPathResult]],
) -> dict[str, Any]:
    """Deterministically quantify first-to-last valid run changes and classify clinical pattern."""
    if len(valid_pairs) < 2:
        return {
            "n_valid_runs_compared": len(valid_pairs),
            "intra_session_pattern": "single_valid_run",
            "pattern_label_zh": PATTERN_LABELS_ZH["single_valid_run"],
            "pattern_rationale_zh": "仅保留 1 局有效高质量记录，其余局因信号质量受限已被质量门控剔除。",
            "run_delta_accuracy": None,
            "run_delta_rt_sec": None,
            "run_delta_tbr": None,
            "run_delta_quality_score": None,
            "retest_consistency_score": None,
        }

    first_idx, first_run = valid_pairs[0]
    last_idx, last_run = valid_pairs[-1]

    acc1, acc2 = _safe_float(first_run.behavioral_features.get("accuracy")), _safe_float(last_run.behavioral_features.get("accuracy"))
    rt1, rt2 = _safe_float(first_run.behavioral_features.get("rt_median_sec")), _safe_float(last_run.behavioral_features.get("rt_median_sec"))
    tbr1, tbr2 = _safe_float(first_run.eeg_features.get("frontal_tbr")), _safe_float(last_run.eeg_features.get("frontal_tbr"))
    qc1, qc2 = _safe_float(first_run.qc.get("overall_quality_score")), _safe_float(last_run.qc.get("overall_quality_score"))

    d_acc = round(acc2 - acc1, 4) if (acc1 is not None and acc2 is not None) else None
    d_rt = round(rt2 - rt1, 4) if (rt1 is not None and rt2 is not None) else None
    d_tbr = round(tbr2 - tbr1, 4) if (tbr1 is not None and tbr2 is not None) else None
    d_qc = round(qc2 - qc1, 2) if (qc1 is not None and qc2 is not None) else None

    # Normalized retest consistency score in [0, 1] across all available core metrics
    penalties: list[float] = []
    if d_acc is not None:
        penalties.append(min(1.0, abs(d_acc) / 0.25))
    if d_rt is not None:
        penalties.append(min(1.0, abs(d_rt) / 0.35))
    if d_tbr is not None:
        penalties.append(min(1.0, abs(d_tbr) / 1.50))
    consistency = round(float(1.0 - np.mean(penalties)), 3) if penalties else None

    # Deterministic clinical classification rules
    beh_improved = (d_acc is not None and d_acc >= 0.06) or (
        d_rt is not None and d_rt <= -0.08 and (d_acc is None or d_acc >= -0.02)
    )
    beh_declined = (d_acc is not None and d_acc <= -0.06) or (
        d_rt is not None and d_rt >= 0.10 and (d_acc is None or d_acc <= 0.02)
    )
    eeg_fatigue_drift = (d_tbr is not None and d_tbr >= 0.45) or (d_qc is not None and d_qc <= -12.0)

    is_stable = (
        (d_acc is None or abs(d_acc) < 0.06)
        and (d_rt is None or abs(d_rt) < 0.08)
        and (d_tbr is None or abs(d_tbr) < 0.35)
        and (d_qc is None or abs(d_qc) < 12.0)
    )

    if beh_improved and not eeg_fatigue_drift:
        pattern = "warmup_learning"
    elif (beh_declined or eeg_fatigue_drift) and not beh_improved:
        pattern = "cognitive_fatigue"
    elif is_stable:
        pattern = "stable_retest"
    else:
        pattern = "high_variability"

    header = f"比较同次评估内第 {first_idx} 局与第 {last_idx} 局有效记录："
    parts: list[str] = []
    if d_acc is not None:
        parts.append(f"正确率由 {acc1:.1%} 变为 {acc2:.1%}（Δ={d_acc:+.3f}）")
    if d_rt is not None:
        parts.append(f"中位反应时由 {rt1:.3f}s 变为 {rt2:.3f}s（Δ={d_rt:+.3f}s）")
    if d_tbr is not None:
        parts.append(f"额中央 TBR 由 {tbr1:.3f} 变为 {tbr2:.3f}（Δ={d_tbr:+.3f}）")
    if d_qc is not None and abs(d_qc) >= 5.0:
        parts.append(f"信号质量分由 {qc1:.1f} 变为 {qc2:.1f}（Δ={d_qc:+.1f}）")
    if consistency is not None:
        parts.append(f"重测一致性指数={consistency:.3f}")
    rationale = header + ("；".join(parts) if parts else "核心指标完整对比完成") + "。"

    return {
        "n_valid_runs_compared": len(valid_pairs),
        "first_valid_run_index": first_idx,
        "last_valid_run_index": last_idx,
        "first_run_snapshot": {"accuracy": acc1, "rt_median_sec": rt1, "frontal_tbr": tbr1, "qc_score": qc1},
        "last_run_snapshot": {"accuracy": acc2, "rt_median_sec": rt2, "frontal_tbr": tbr2, "qc_score": qc2},
        "run_delta_accuracy": d_acc,
        "run_delta_rt_sec": d_rt,
        "run_delta_tbr": d_tbr,
        "run_delta_quality_score": d_qc,
        "retest_consistency_score": consistency,
        "intra_session_pattern": pattern,
        "pattern_label_zh": PATTERN_LABELS_ZH[pattern],
        "pattern_rationale_zh": rationale,
    }


def _try_pool_p300_across_runs(
    valid_runs: list[SlowPathResult],
) -> tuple[dict[str, float | None], str | None, dict[str, Any], dict[str, Any]]:
    """Attempt exact epoch-level P300 pooling across valid runs when individual runs abstained."""
    individual_abstained = any(
        str(r.feature_gates.get("p300", "")).startswith("abstained:") for r in valid_runs
    )
    if not individual_abstained:
        return {}, None, {}, {"rescued": False, "reason": "individual_runs_already_valid"}

    trial_arrays: list[np.ndarray] = []
    per_run_counts: list[int] = []
    pre_samples_set: set[int] = set()
    sfreq_set: set[float] = set()
    min_trials_req = 15

    for r in valid_runs:
        cache = r.pooling_cache or {}
        arr = cache.get("parietal_erp_trials")
        if isinstance(arr, np.ndarray) and arr.ndim == 2 and arr.shape[0] > 0:
            trial_arrays.append(arr.astype(np.float64))
            per_run_counts.append(int(arr.shape[0]))
            pre_samples_set.add(int(cache.get("erp_pre_samples", int(round(0.2 * r.sfreq)))))
            sfreq_set.add(round(float(cache.get("sfreq", r.sfreq)), 3))
            min_trials_req = min(min_trials_req, int(cache.get("min_p300_trials", 15)))
        else:
            per_run_counts.append(0)

    if len(trial_arrays) < 2:
        return {}, None, {}, {"rescued": False, "reason": "fewer_than_2_runs_with_cached_epochs"}

    n_times_set = {a.shape[1] for a in trial_arrays}
    if len(n_times_set) != 1 or len(pre_samples_set) != 1 or len(sfreq_set) != 1:
        return {}, None, {}, {"rescued": False, "reason": "incompatible_epoch_shapes_or_sfreq"}

    pooled = np.concatenate(trial_arrays, axis=0)
    total_trials = int(pooled.shape[0])
    if total_trials < min_trials_req:
        return {}, None, {}, {
            "rescued": False,
            "reason": f"pooled_trials_still_below_threshold({total_trials}<{min_trials_req})",
            "per_run_trials": per_run_counts,
            "pooled_trials": total_trials,
        }

    p300_feats, p300_gate, p300_plot = compute_p300_from_parietal_trials(
        par_trials=pooled,
        sfreq=next(iter(sfreq_set)),
        pre_samples=next(iter(pre_samples_set)),
        min_p300_trials=min_trials_req,
    )
    if p300_gate == "valid":
        meta = {
            "rescued": True,
            "per_run_trials": per_run_counts,
            "pooled_trials": total_trials,
            "min_required_trials": min_trials_req,
        }
        return p300_feats, "valid:epoch_pooled_rescue", p300_plot, meta
    return {}, None, {}, {"rescued": False, "reason": p300_gate}


def _try_pool_pes_across_runs(
    valid_runs: list[SlowPathResult],
    min_errors_for_pes: int = 5,
) -> tuple[float | None, str | None, dict[str, Any]]:
    """Pool post-error and post-correct RTs across valid runs to rescue abstained PES."""
    individual_abstained = any(
        str(r.feature_gates.get("post_error_slowing", "")).startswith("abstained:") for r in valid_runs
    )
    if not individual_abstained:
        return None, None, {"rescued": False, "reason": "individual_runs_already_valid"}

    pooled_err: list[float] = []
    pooled_cor: list[float] = []
    per_run_err_counts: list[int] = []
    for r in valid_runs:
        cache = r.pooling_cache or {}
        errs = [float(x) for x in cache.get("post_err_rts", [])]
        cors = [float(x) for x in cache.get("post_cor_rts", [])]
        pooled_err.extend(errs)
        pooled_cor.extend(cors)
        per_run_err_counts.append(len(errs))

    if len(pooled_err) >= min_errors_for_pes and len(pooled_cor) >= 5:
        pes_val = round(float(np.median(pooled_err) - np.median(pooled_cor)), 4)
        return (
            pes_val,
            "valid:trial_pooled_rescue",
            {
                "rescued": True,
                "per_run_post_error_trials": per_run_err_counts,
                "pooled_post_error_trials": len(pooled_err),
                "pooled_post_correct_trials": len(pooled_cor),
            },
        )
    return None, None, {
        "rescued": False,
        "per_run_post_error_trials": per_run_err_counts,
        "pooled_post_error_trials": len(pooled_err),
    }


def aggregate_task_runs(
    runs: SlowPathResult | list[SlowPathResult],
) -> MultiRunAggregationResult:
    """Aggregate 1 or multiple runs of the SAME game within a single clinical visit."""
    if isinstance(runs, SlowPathResult):
        run_list = [runs]
    else:
        run_list = list(runs)
    if not run_list:
        raise ValueError("runs must contain at least one SlowPathResult.")

    task = run_list[0].task
    if len(run_list) == 1:
        r0 = run_list[0]
        return MultiRunAggregationResult(
            task=task,
            aggregated_result=r0,
            run_count=1,
            valid_run_indices=[1],
            aggregation_mode="single_run",
            per_run_audit=[_audit_entry(1, r0, "included_primary")],
        )

    # --- Regime 1: QC Rescue (separate high/moderate vs low QC runs) ---
    valid_pairs: list[tuple[int, SlowPathResult]] = []
    low_pairs: list[tuple[int, SlowPathResult]] = []
    for idx, r in enumerate(run_list, start=1):
        if r.qc.get("reliability_grade") in ("high", "moderate"):
            valid_pairs.append((idx, r))
        else:
            low_pairs.append((idx, r))

    superseded: list[dict[str, Any]] = []
    per_run_audit: list[dict[str, Any]] = []

    if valid_pairs:
        active_pairs = valid_pairs
        for idx, r in enumerate(run_list, start=1):
            if any(i == idx for i, _ in valid_pairs):
                per_run_audit.append(_audit_entry(idx, r, "included_valid"))
            else:
                entry = _audit_entry(idx, r, "superseded_low_qc")
                per_run_audit.append(entry)
                superseded.append(entry)
    else:
        # All runs are low QC: retain all as best-effort with low reliability preserved
        active_pairs = [(idx, r) for idx, r in enumerate(run_list, start=1)]
        for idx, r in active_pairs:
            per_run_audit.append(_audit_entry(idx, r, "included_all_low_qc"))

    active_runs = [r for _, r in active_pairs]
    valid_indices = [idx for idx, _ in active_pairs]
    peak_summary = _compute_peak_run(active_pairs)
    trajectory = _classify_intra_session_trajectory(active_pairs)

    # Fast path when QC rescue leaves exactly 1 valid run
    if len(active_runs) == 1:
        winner = active_runs[0]
        return MultiRunAggregationResult(
            task=task,
            aggregated_result=winner,
            run_count=len(run_list),
            valid_run_indices=valid_indices,
            superseded_low_qc_runs=superseded,
            aggregation_mode="qc_rescued_single",
            pooled_rescues={},
            peak_run_summary=peak_summary,
            intra_session_trajectory=trajectory,
            per_run_audit=per_run_audit,
        )

    # --- Regime 3A: Quality-weighted consensus across active runs ---
    weights = np.array([_run_weight(r) for r in active_runs], dtype=np.float64)

    def _aggregate_feature_dict(
        dicts: list[dict[str, float | None]],
        sum_keys: set[str],
        max_keys: set[str],
    ) -> dict[str, float | None]:
        all_keys: list[str] = []
        for d in dicts:
            for k in d.keys():
                if k not in all_keys:
                    all_keys.append(k)
        out: dict[str, float | None] = {}
        for k in all_keys:
            vals_and_w = [(float(d[k]), float(weights[i])) for i, d in enumerate(dicts) if _safe_float(d.get(k)) is not None]
            if not vals_and_w:
                out[k] = None
                continue
            vals = [v for v, _ in vals_and_w]
            ws = [w for _, w in vals_and_w]
            if k in sum_keys:
                out[k] = round(float(sum(vals)), 4)
            elif k in max_keys:
                out[k] = round(float(max(vals)), 4)
            else:
                out[k] = round(float(np.average(vals, weights=ws)), 4)
        return out

    agg_eeg = _aggregate_feature_dict([r.eeg_features for r in active_runs], SUM_EEG_KEYS, set())
    agg_beh = _aggregate_feature_dict([r.behavioral_features for r in active_runs], SUM_BEHAVIOR_KEYS, MAX_BEHAVIOR_KEYS)

    # Merge feature gates conservatively (valid if any active run valid, else first abstained reason)
    all_gate_keys = sorted({k for r in active_runs for k in r.feature_gates.keys()})
    agg_gates: dict[str, str] = {}
    for gk in all_gate_keys:
        gvals = [r.feature_gates[gk] for r in active_runs if gk in r.feature_gates]
        valid_g = [g for g in gvals if g.startswith("valid")]
        agg_gates[gk] = valid_g[0] if valid_g else gvals[0]

    # --- Regime 2: Epoch-Level Trial Pooling Rescue (P300 & PES) ---
    pooled_rescues: dict[str, Any] = {}
    best_run_for_plot = max(active_runs, key=lambda r: float(r.qc.get("overall_quality_score", 0.0)))
    agg_plot = dict(best_run_for_plot.plot_payload)

    p300_feats, p300_gate, p300_plot, p300_meta = _try_pool_p300_across_runs(active_runs)
    if p300_meta.get("rescued"):
        agg_eeg.update(p300_feats)
        assert p300_gate is not None
        agg_gates["p300"] = p300_gate
        agg_plot.update(p300_plot)
        pooled_rescues["p300"] = p300_meta

    pes_val, pes_gate, pes_meta = _try_pool_pes_across_runs(active_runs)
    if pes_meta.get("rescued"):
        agg_beh["post_error_slowing_sec"] = pes_val
        assert pes_gate is not None
        agg_gates["post_error_slowing"] = pes_gate
        pooled_rescues["post_error_slowing"] = pes_meta

    # Aggregate QC summary across active runs
    if valid_pairs:
        min_rank = min(GRADE_RANK.get(r.qc.get("reliability_grade", "low"), 0) for r in active_runs)
        agg_grade = RANK_TO_GRADE[min_rank]
    else:
        agg_grade = "low"

    agg_qc_score = round(float(np.average([float(r.qc.get("overall_quality_score", 0.0)) for r in active_runs], weights=weights)), 1)
    agg_bad_ratio = round(float(np.average([float(r.qc.get("bad_channel_ratio", 0.0)) for r in active_runs], weights=weights)), 4)
    agg_clean_ratio = round(float(np.average([float(r.qc.get("clean_segment_ratio", 0.0)) for r in active_runs], weights=weights)), 4)
    # Channels bad in ALL active runs remain bad; single-run transient bad channels are rescued by other runs
    common_bad = sorted(set.intersection(*(set(r.qc.get("bad_channels", [])) for r in active_runs)))
    total_clean_epochs = int(sum(int(r.qc.get("n_clean_stim_epochs", 0) or 0) for r in active_runs))
    snrs = [_safe_float(r.qc.get("estimated_snr_db")) for r in active_runs]
    valid_snrs = [s for s in snrs if s is not None]

    agg_qc = {
        "overall_quality_score": agg_qc_score,
        "reliability_grade": agg_grade,
        "n_scalp_channels": active_runs[0].qc.get("n_scalp_channels", 19),
        "bad_channels": common_bad,
        "bad_channel_ratio": agg_bad_ratio,
        "n_total_2s_segments": int(sum(int(r.qc.get("n_total_2s_segments", 0) or 0) for r in active_runs)),
        "n_clean_2s_segments": int(sum(int(r.qc.get("n_clean_2s_segments", 0) or 0) for r in active_runs)),
        "clean_segment_ratio": agg_clean_ratio,
        "n_boundaries": int(sum(int(r.qc.get("n_boundaries", 0) or 0) for r in active_runs)),
        "boundaries_per_min": round(float(np.mean([float(r.qc.get("boundaries_per_min", 0.0)) for r in active_runs])), 2),
        "n_clean_stim_epochs": total_clean_epochs,
        "estimated_snr_db": round(float(np.mean(valid_snrs)), 2) if valid_snrs else None,
        "region_qc": _merge_region_qc(active_runs),
    }

    if not valid_pairs:
        agg_mode = "all_low_qc_best_effort"
    elif pooled_rescues:
        agg_mode = "epoch_pooled_rescue"
    else:
        agg_mode = "quality_weighted_consensus"

    agg_result = SlowPathResult(
        subject_id=active_runs[0].subject_id,
        filename="+".join(r.filename for r in active_runs),
        task=task,
        duration_sec=round(sum(float(r.duration_sec) for r in active_runs), 2),
        sfreq=active_runs[0].sfreq,
        qc=agg_qc,
        eeg_features=agg_eeg,
        behavioral_features=agg_beh,
        feature_gates=agg_gates,
        plot_payload=agg_plot,
    )

    return MultiRunAggregationResult(
        task=task,
        aggregated_result=agg_result,
        run_count=len(run_list),
        valid_run_indices=valid_indices,
        superseded_low_qc_runs=superseded,
        aggregation_mode=agg_mode,
        pooled_rescues=pooled_rescues,
        peak_run_summary=peak_summary,
        intra_session_trajectory=trajectory,
        per_run_audit=per_run_audit,
    )
