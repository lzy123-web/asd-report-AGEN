"""Phase 4 runner: leak-free R2 TD normative model, R1 laterality audit, and multi-task free-combination demos."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.normative.multi_task_aggregator import build_multitask_evidence_bundle, save_multitask_bundle
from src.normative.normative_model import (
    fit_td_normative_model,
    load_normative_model,
    save_normative_model,
    screen_features_on_train,
)
from src.signal_processing.slow_pipeline import analyze_file_slow_path, analyze_recording_slow_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
PHASE1_DIR = PROJECT_ROOT / "outputs" / "phase1"
PHASE4_DIR = PROJECT_ROOT / "outputs" / "phase4"

TD_R2_DIR = Path(r"D:\Profession\data\任务态数据\TD-处理完成\TD-R2-已完成")
ASD_R2_DIR = Path(r"D:\Profession\data\任务态数据\TD-处理完成\ASD-R2-已完成")
ASD_R1_DIR = Path(r"D:\Profession\data\任务态数据\数据处理（已完成部分ASD）- 标签矫正")


def _parse_r2_set_subject_id(filename: str, group: str) -> tuple[str, bool]:
    stem = Path(filename).stem
    is_bad = "bad" in stem.lower()
    # Extract inner parenthetical ID if present (e.g. sub1(1125T1) -> ASD_R2_1125T1)
    m_inner = re.search(r"\(([^)]+)\)", stem)
    if m_inner:
        tok = re.sub(r"bad.*", "", m_inner.group(1), flags=re.IGNORECASE).strip()
        if tok:
            return f"{group}_R2_{tok.upper()}", is_bad
    return f"{group}_R2_{stem.upper()}", is_bad


def _run_r2_normative_pipeline() -> tuple[dict[str, Any], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for grp, folder in [("TD", TD_R2_DIR), ("ASD", ASD_R2_DIR)]:
        for set_path in sorted(folder.glob("*.set")):
            subj_id, is_bad_name = _parse_r2_set_subject_id(set_path.name, grp)
            try:
                res = analyze_file_slow_path(set_path, subject_id=subj_id, task="R2")
                row: dict[str, Any] = {
                    "group": grp,
                    "subject_id": subj_id,
                    "filename": set_path.name,
                    "abs_path": str(set_path),
                    "is_bad_name": is_bad_name,
                    "qc_score": res.qc["overall_quality_score"],
                    "qc_grade": res.qc["reliability_grade"],
                    "n_clean_epochs": res.qc["n_clean_stim_epochs"],
                }
                row.update(res.eeg_features)
                row.update(res.behavioral_features)
                rows.append(row)
            except Exception as exc:
                rows.append(
                    {
                        "group": grp,
                        "subject_id": subj_id,
                        "filename": set_path.name,
                        "abs_path": str(set_path),
                        "is_bad_name": True,
                        "error": str(exc),
                        "n_clean_epochs": 0,
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(PHASE4_DIR / "r2_all_features.csv", index=False, encoding="utf-8-sig")

    eligible = df[(~df["is_bad_name"]) & (df["n_clean_epochs"] >= 6)].copy()
    rng = np.random.default_rng(42)
    train_subjs: list[str] = []
    test_subjs: list[str] = []
    split_summary: dict[str, Any] = {}

    for grp in ("TD", "ASD"):
        sub = eligible[eligible["group"] == grp]
        u = sorted(sub["subject_id"].unique().tolist())
        sh = list(u)
        rng.shuffle(sh)
        n_test = max(1, int(round(len(sh) * 0.30))) if len(sh) >= 3 else 0
        t_test = sorted(sh[:n_test])
        t_train = sorted(sh[n_test:])
        train_subjs.extend(t_train)
        test_subjs.extend(t_test)
        split_summary[grp] = {
            "eligible_subjects": len(u),
            "train_subjects": len(t_train),
            "test_subjects": len(t_test),
            "train_files": int(sub["subject_id"].isin(t_train).sum()),
            "test_files": int(sub["subject_id"].isin(t_test).sum()),
        }

    assert set(train_subjs).isdisjoint(set(test_subjs))
    train_df = eligible[eligible["subject_id"].isin(train_subjs)].copy()
    test_df = eligible[eligible["subject_id"].isin(test_subjs)].copy()

    # Screen features strictly on R2 training split
    screening_df, corr_df = screen_features_on_train(train_df)
    screening_df.to_csv(PHASE4_DIR / "r2_train_feature_screening.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(PHASE4_DIR / "r2_train_eeg_behavior_corr.csv", index=False, encoding="utf-8-sig")

    # Fit frozen R2 TD normative model strictly on training TD R2 recordings
    train_td = train_df[train_df["group"] == "TD"].copy()
    r2_norm = fit_td_normative_model(train_td, task="R2", version="1.0.0")
    save_normative_model(r2_norm, PHASE4_DIR / "r2_td_normative_model.json")

    r2_split_obj = {
        "split_name": "R2_subject_split",
        "seed": 42,
        "summary_by_group": split_summary,
        "train_subjects": sorted(train_subjs),
        "test_subjects": sorted(test_subjs),
        "holdout_td_sample": test_df[test_df["group"] == "TD"].iloc[0]["abs_path"] if len(test_df[test_df["group"] == "TD"]) else None,
    }
    (PHASE4_DIR / "r2_subject_splits.json").write_text(
        json.dumps(r2_split_obj, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    sig_r2 = screening_df[screening_df["mannwhitney_p"].notna()].sort_values("mannwhitney_p")
    meta = {
        "r2_total_scanned": int(len(df)),
        "r2_eligible": int(len(eligible)),
        "r2_split_summary": split_summary,
        "r2_normative_features_fitted": len(r2_norm["features"]),
        "r2_top_group_differences": sig_r2.head(8)[
            ["feature", "modality", "td_median", "asd_median", "mannwhitney_p", "univariate_auc"]
        ].to_dict(orient="records"),
        "holdout_td_sample": r2_split_obj["holdout_td_sample"],
    }
    return r2_norm, meta


def _audit_r1_laterality() -> dict[str, Any]:
    """Verify R1 bilateral motor cortex laterality extraction across real R1 EDF recordings."""
    valid_count = 0
    total_r1 = 0
    lat_mus: list[float] = []
    for p in sorted(ASD_R1_DIR.glob("*.edf")):
        # Quick check via label count from manifest or direct analyze on known R1 stems
        if any(tok in p.stem.upper() for tok in ("R2", "R3", "F2", "F3")):
            continue
        res = analyze_file_slow_path(p, subject_id=f"ASD_R1_{p.stem}", task="R1")
        if res.behavioral_features.get("n_stimuli", 0) >= 10:
            total_r1 += 1
            if res.feature_gates.get("r1_laterality") == "valid" and res.eeg_features.get("motor_laterality_mu_index") is not None:
                valid_count += 1
                lat_mus.append(float(res.eeg_features["motor_laterality_mu_index"]))  # type: ignore[arg-type]
    return {
        "r1_recordings_checked": total_r1,
        "r1_laterality_valid_count": valid_count,
        "r1_laterality_mu_median": round(float(np.median(lat_mus)), 3) if lat_mus else None,
    }


def run_phase4() -> dict[str, Any]:
    PHASE4_DIR.mkdir(parents=True, exist_ok=True)
    demos_dir = PHASE4_DIR / "multitask_demos"
    demos_dir.mkdir(parents=True, exist_ok=True)

    r3_norm = load_normative_model(PHASE1_DIR / "r3_td_normative_model.json")
    r2_norm, r2_meta = _run_r2_normative_pipeline()
    r1_audit = _audit_r1_laterality()

    norm_models = {"R3": r3_norm, "R2": r2_norm}
    demo_summaries: list[dict[str, Any]] = []

    # Demo 1: REAL 2-game child ASD_32 (R2 + R3)
    asd32_r2 = analyze_file_slow_path(Path(r"D:\Profession\data\raw\R3-ASD\R3\241217-ASD32-R2.edf"), "ASD_32", "R2")
    asd32_r3 = analyze_file_slow_path(Path(r"D:\Profession\data\raw\R3-ASD\R3\241217-ASD32-R3.edf"), "ASD_32", "R3")
    b_asd32 = build_multitask_evidence_bundle(
        {"R2": asd32_r2, "R3": asd32_r3}, norm_models, PARADIGMS_CFG, "MULTI_REAL_ASD32_R2_R3"
    )
    save_multitask_bundle(b_asd32, demos_dir / "MULTI_REAL_ASD32_R2_R3_evidence.json")
    demo_summaries.append(
        {
            "case_id": "MULTI_REAL_ASD32_R2_R3",
            "tasks": b_asd32["case_metadata"]["completed_tasks"],
            "active_dims": b_asd32["scope"]["active_dimensions"],
            "inactive_dims": [d["key"] for d in b_asd32["scope"]["inactive_dimensions"]],
            "difficulty_progression": b_asd32["cross_task_analysis"]["difficulty_progression"],
        }
    )

    # Demo 2: REAL 3-game child 03 (R1 + R2 + R3)
    c03_r1 = analyze_file_slow_path(ASD_R1_DIR / "03_f0.edf", "ASD_LEGACY_03", "R1")
    c03_r2 = analyze_file_slow_path(ASD_R1_DIR / "03_f2.edf", "ASD_LEGACY_03", "R2")
    c03_r3 = analyze_file_slow_path(ASD_R1_DIR / "03_f3.edf", "ASD_LEGACY_03", "R3")
    b_c03 = build_multitask_evidence_bundle(
        {"R1": c03_r1, "R2": c03_r2, "R3": c03_r3}, norm_models, PARADIGMS_CFG, "MULTI_REAL_03_R1_R2_R3"
    )
    save_multitask_bundle(b_c03, demos_dir / "MULTI_REAL_03_R1_R2_R3_evidence.json")
    demo_summaries.append(
        {
            "case_id": "MULTI_REAL_03_R1_R2_R3",
            "tasks": b_c03["case_metadata"]["completed_tasks"],
            "active_dims": b_c03["scope"]["active_dimensions"],
            "inactive_dims": [d["key"] for d in b_c03["scope"]["inactive_dimensions"]],
            "difficulty_progression": b_c03["cross_task_analysis"]["difficulty_progression"],
        }
    )

    # Demo 3: Single-task R2 holdout TD child
    if r2_meta["holdout_td_sample"]:
        r2_td = analyze_file_slow_path(Path(r2_meta["holdout_td_sample"]), "TD_R2_HOLDOUT", "R2")
        b_r2 = build_multitask_evidence_bundle({"R2": r2_td}, norm_models, PARADIGMS_CFG, "SINGLE_HOLDOUT_TD_R2")
        save_multitask_bundle(b_r2, demos_dir / "SINGLE_HOLDOUT_TD_R2_evidence.json")
        demo_summaries.append(
            {
                "case_id": "SINGLE_HOLDOUT_TD_R2",
                "tasks": b_r2["case_metadata"]["completed_tasks"],
                "active_dims": b_r2["scope"]["active_dimensions"],
                "inactive_dims": [d["key"] for d in b_r2["scope"]["inactive_dimensions"]],
            }
        )

    # Demo 4: Single-task R1 ASD child (003.edf)
    r1_asd = analyze_file_slow_path(ASD_R1_DIR / "003.edf", "ASD_LEGACY_003", "R1")
    b_r1 = build_multitask_evidence_bundle({"R1": r1_asd}, norm_models, PARADIGMS_CFG, "SINGLE_ASD_R1")
    save_multitask_bundle(b_r1, demos_dir / "SINGLE_ASD_R1_evidence.json")
    demo_summaries.append(
        {
            "case_id": "SINGLE_ASD_R1",
            "tasks": b_r1["case_metadata"]["completed_tasks"],
            "active_dims": b_r1["scope"]["active_dimensions"],
            "inactive_dims": [d["key"] for d in b_r1["scope"]["inactive_dimensions"]],
            "r1_laterality_gate": r1_asd.feature_gates.get("r1_laterality"),
        }
    )

    # Demo 5: Simulated Rest + Real R3 individual resting-baseline calibration demo
    rng = np.random.default_rng(2026)
    sfreq = 300.0
    t_arr = np.arange(int(60 * sfreq)) / sfreq
    ch21 = ["P3","C3","F3","Fz","F4","C4","P4","Cz","A1","Fp1","Fp2","T3","T5","O1","O2","F7","F8","A2","T6","T4","Pz"]
    rest_uv = (
        18.0 * np.sin(2 * np.pi * 10.0 * t_arr)[None, :]
        + 10.0 * np.sin(2 * np.pi * 6.0 * t_arr)[None, :]
        + rng.normal(0, 4.0, size=(len(ch21), len(t_arr)))
    )
    rest_res = analyze_recording_slow_path(rest_uv, ch21, sfreq, [], "ASD_07", "synthetic_rest_60s.edf", "Rest")
    r3_asd7 = analyze_file_slow_path(Path(r"D:\Profession\data\raw\R3-ASD\R3\241129-ASD7-R3.edf"), "ASD_07", "R3")
    b_rest_r3 = build_multitask_evidence_bundle(
        {"Rest": rest_res, "R3": r3_asd7}, norm_models, PARADIGMS_CFG, "MULTI_REST_PLUS_R3_CALIBRATED"
    )
    save_multitask_bundle(b_rest_r3, demos_dir / "MULTI_REST_PLUS_R3_CALIBRATED_evidence.json")
    demo_summaries.append(
        {
            "case_id": "MULTI_REST_PLUS_R3_CALIBRATED",
            "tasks": b_rest_r3["case_metadata"]["completed_tasks"],
            "active_dims": b_rest_r3["scope"]["active_dimensions"],
            "inactive_dims": [d["key"] for d in b_rest_r3["scope"]["inactive_dimensions"]],
            "resting_baseline_calibration": b_rest_r3["cross_task_analysis"]["resting_baseline_calibration"],
        }
    )

    summary = {
        "r2_normative_summary": r2_meta,
        "r1_laterality_audit": r1_audit,
        "multitask_demos": demo_summaries,
    }
    (PHASE4_DIR / "phase4_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase4()
    print(json.dumps(out, ensure_ascii=False, indent=2))
