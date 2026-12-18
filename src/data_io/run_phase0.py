"""Reproducible Phase 0 pipeline: manifest, event-pairing validation, spectral audit, and subject split."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

import mne
import numpy as np
import pandas as pd
from scipy.signal import welch
from scipy.stats import mannwhitneyu

from src.data_io.event_validator import validate_edf_behavior
from src.data_io.manifest import build_manifest
from src.data_io.splitter import create_subject_level_split, save_split_json


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "configs" / "project.yaml"
OUT_DIR = PROJECT_ROOT / "outputs" / "phase0"


def _spectral_band_profile(edf_path: Path) -> dict[str, float]:
    raw = mne.io.read_raw_edf(str(edf_path), preload=True, verbose="ERROR")
    eeg_picks = [c for c in raw.ch_names if c not in {"Status", "EDF Annotations"}]
    data_uv = raw.get_data(picks=eeg_picks) * 1e6
    sfreq = float(raw.info["sfreq"])
    freqs, psd = welch(data_uv, fs=sfreq, nperseg=int(sfreq * 2), axis=1)
    med_psd = np.median(psd, axis=0)
    bands = [(0, 1), (1, 4), (4, 8), (8, 13), (13, 30), (30, 45), (45, 55), (55, 80), (80, 120)]
    return {
        f"{lo}-{hi}Hz": round(float(np.sum(med_psd[(freqs >= lo) & (freqs < hi)])), 4)
        for lo, hi in bands
    }


def _compare_raw_vs_task_sample() -> dict[str, Any]:
    raw_sample = Path(r"D:\Profession\data\raw\R3-TD\R3\241028-T1-R3.edf")
    task_sample = Path(r"D:\Profession\data\任务态数据\TD-处理完成\TD-R3-已完成\241028-T1-R3.edf")
    asd_sample = Path(r"D:\Profession\data\raw\R3-ASD\R3\241125-ASD1-R3.edf")
    res: dict[str, Any] = {}
    if raw_sample.exists() and task_sample.exists():
        r1 = mne.io.read_raw_edf(str(raw_sample), preload=True, verbose="ERROR")
        r2 = mne.io.read_raw_edf(str(task_sample), preload=True, verbose="ERROR")
        ch = [c for c in r1.ch_names if c not in {"Status", "EDF Annotations"}]
        d1 = r1.get_data(picks=ch) * 1e6
        d2 = r2.get_data(picks=ch) * 1e6
        n = min(d1.shape[1], d2.shape[1])
        res["raw_vs_task_241028_T1_max_abs_diff_uv"] = round(float(np.max(np.abs(d1[:, :n] - d2[:, :n]))), 6)
        res["raw_vs_task_241028_T1_same_length"] = bool(d1.shape[1] == d2.shape[1])
        res["raw_R3_TD_sample_band_power_uv2"] = _spectral_band_profile(raw_sample)
    if asd_sample.exists():
        res["raw_R3_ASD_sample_band_power_uv2"] = _spectral_band_profile(asd_sample)
    return res


def run_phase0() -> dict[str, Any]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Build unified manifest & stats reconciliation
    manifest_df, reconciliation = build_manifest(CONFIG_PATH, compute_signal_stats_for_raw=True)
    manifest_df.to_csv(OUT_DIR / "dataset_manifest.csv", index=False, encoding="utf-8-sig")
    (OUT_DIR / "stats_reconciliation.json").write_text(
        json.dumps(reconciliation, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 2. Validate event pairing & behavior across all annotated EDF records
    target_df = manifest_df[
        (manifest_df["format"] == "edf")
        & (manifest_df["has_annotations"] == True)  # noqa: E712
        & (manifest_df["resolved_task"].isin(["R3", "R2", "R1"]))
        & (~manifest_df["is_duplicate_copy"])
    ]

    beh_rows: list[dict[str, Any]] = []
    pair_agg: dict[str, Counter[str]] = {
        "R3_TD_raw": Counter(),
        "R3_ASD_raw": Counter(),
        "R3_ASD_legacy": Counter(),
        "R2_all": Counter(),
    }

    for _, row in target_df.iterrows():
        summary = validate_edf_behavior(row["abs_path"], row["resolved_task"])
        beh_rows.append(
            {
                "record_id": row["record_id"],
                "bucket": row["bucket"],
                "group": row["group"],
                "subject_id": row["subject_id"],
                "filename": row["filename"],
                "task": row["resolved_task"],
                "n_stimuli": summary.n_stimuli,
                "n_responses": summary.n_responses,
                "n_boundaries": summary.n_boundaries,
                "n_paired": summary.n_paired,
                "n_correct": summary.n_correct,
                "n_commission": summary.n_commission_error,
                "n_omission": summary.n_omission_error,
                "n_premature": summary.n_premature,
                "n_orphan_responses": summary.n_orphan_responses,
                "n_boundary_between_pair": summary.n_boundary_between_pair,
                "accuracy": summary.accuracy,
                "paired_accuracy": summary.paired_accuracy,
                "omission_rate": summary.omission_rate,
                "commission_rate": summary.commission_rate,
                "rt_median_sec": summary.rt_median_sec,
                "rt_mean_sec": summary.rt_mean_sec,
                "rt_std_sec": summary.rt_std_sec,
                "rt_cv": summary.rt_cv,
                "rt_iqr_sec": summary.rt_iqr_sec,
                "ies_sec": summary.ies_sec,
                "rt_drift_sec": summary.rt_drift_sec,
                "acc_drift": summary.acc_drift,
                "median_isi_sec": summary.median_isi_sec,
                "pair_matrix_json": json.dumps(summary.pair_matrix, ensure_ascii=False),
            }
        )
        if row["resolved_task"] == "R3":
            if row["bucket"] == "raw/R3-TD":
                pair_agg["R3_TD_raw"].update(summary.pair_matrix)
            elif row["bucket"] == "raw/R3-ASD":
                pair_agg["R3_ASD_raw"].update(summary.pair_matrix)
            else:
                pair_agg["R3_ASD_legacy"].update(summary.pair_matrix)
        elif row["resolved_task"] == "R2":
            pair_agg["R2_all"].update(summary.pair_matrix)

    beh_df = pd.DataFrame(beh_rows)
    beh_df.to_csv(OUT_DIR / "behavior_validation.csv", index=False, encoding="utf-8-sig")

    # 3. Group comparison (Mann-Whitney U) on raw R3 TD vs ASD behavioral metrics
    raw_r3 = beh_df[beh_df["bucket"].isin(["raw/R3-TD", "raw/R3-ASD"]) & (beh_df["task"] == "R3")]
    group_stats: dict[str, Any] = {}
    metrics = [
        "n_stimuli",
        "accuracy",
        "paired_accuracy",
        "omission_rate",
        "commission_rate",
        "rt_median_sec",
        "rt_cv",
        "ies_sec",
        "rt_drift_sec",
        "median_isi_sec",
    ]
    for m in metrics:
        td_vals = raw_r3[raw_r3["group"] == "TD"][m].dropna().to_numpy()
        asd_vals = raw_r3[raw_r3["group"] == "ASD"][m].dropna().to_numpy()
        p_val = None
        if len(td_vals) >= 3 and len(asd_vals) >= 3:
            _, p = mannwhitneyu(td_vals, asd_vals, alternative="two-sided")
            p_val = round(float(p), 6)
        group_stats[m] = {
            "TD_n": int(len(td_vals)),
            "TD_median": round(float(np.median(td_vals)), 4) if len(td_vals) else None,
            "TD_iqr": round(float(np.percentile(td_vals, 75) - np.percentile(td_vals, 25)), 4) if len(td_vals) else None,
            "ASD_n": int(len(asd_vals)),
            "ASD_median": round(float(np.median(asd_vals)), 4) if len(asd_vals) else None,
            "ASD_iqr": round(float(np.percentile(asd_vals, 75) - np.percentile(asd_vals, 25)), 4) if len(asd_vals) else None,
            "mannwhitney_p": p_val,
        }

    # 4. Spectral raw-vs-task diagnostic
    spectral_audit = _compare_raw_vs_task_sample()

    # 5. Subject-level leak-free split for primary R3 benchmark
    split_obj = create_subject_level_split(
        manifest_df=manifest_df,
        behavior_df=beh_df,
        buckets=("raw/R3-TD", "raw/R3-ASD"),
        resolved_task="R3",
        test_ratio=0.30,
        min_stimuli=15,
        seed=42,
    )
    save_split_json(split_obj, OUT_DIR / "subject_splits.json")

    summary_payload = {
        "manifest_total_rows": int(len(manifest_df)),
        "bucket_counts": manifest_df.groupby(["bucket", "group", "resolved_task"]).size().reset_index(name="count").to_dict(orient="records"),
        "task_name_mismatches": manifest_df[manifest_df["task_name_mismatch"]][
            ["bucket", "filename", "filename_task", "label_inferred_task", "label_counts_json"]
        ].to_dict(orient="records"),
        "pair_matrices": {k: dict(sorted(v.items())) for k, v in pair_agg.items()},
        "r3_raw_behavior_group_comparison": group_stats,
        "spectral_audit": spectral_audit,
        "split_summary": split_obj["summary_by_group"],
        "split_excluded_count": len(split_obj["excluded_records"]),
        "split_excluded_records": split_obj["excluded_records"],
    }
    (OUT_DIR / "phase0_summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary_payload


if __name__ == "__main__":
    out = run_phase0()
    print(json.dumps(out, ensure_ascii=False, indent=2))
