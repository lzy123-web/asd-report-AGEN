"""Reproducible Phase 1 pipeline: train-only empirical screening, frozen TD normative model, and live-stream holdout demos."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.data_io.stream_source import EDFStreamSimulator
from src.normative.evidence_builder import build_evidence_bundle, save_evidence_bundle
from src.normative.normative_model import (
    fit_td_normative_model,
    save_normative_model,
    screen_features_on_train,
)
from src.normative.visualizer import generate_case_diagnostic_plots
from src.signal_processing.realtime_processor import FastPathProcessor
from src.signal_processing.slow_pipeline import analyze_edf_slow_path, analyze_recording_slow_path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
PHASE0_DIR = PROJECT_ROOT / "outputs" / "phase0"
PHASE1_DIR = PROJECT_ROOT / "outputs" / "phase1"


def run_live_stream_case(
    edf_path: Path,
    subject_id: str,
    case_id: str,
    normative_model: dict[str, Any],
    out_dir: Path,
    task: str = "R3",
) -> dict[str, Any]:
    """Run full 300 Hz packet-by-packet replay -> fast-path -> slow-path -> Evidence JSON + diagnostic plots."""
    sim = EDFStreamSimulator(edf_path, chunk_duration_sec=0.25, realtime_factor=0.0)
    fast = FastPathProcessor(sfreq=sim.sfreq, ch_names=sim.ch_names, task=task, window_sec=2.0, step_sec=0.5)

    for chunk in sim.stream_chunks():
        fast.process_chunk(chunk)

    telemetry = fast.get_telemetry_summary()
    raw_uv, events = fast.get_accumulated_recording()

    slow = analyze_recording_slow_path(
        raw_uv=raw_uv,
        ch_names=sim.ch_names,
        sfreq=sim.sfreq,
        events=events,
        subject_id=subject_id,
        filename=edf_path.name,
        task=task,
    )

    bundle = build_evidence_bundle(
        slow_result=slow,
        normative_model=normative_model,
        paradigms_config_path=PARADIGMS_CFG,
        realtime_telemetry=telemetry,
        anonymous_case_id=case_id,
        completed_tasks=[task],
    )
    ev_path = out_dir / f"{case_id}_evidence.json"
    save_evidence_bundle(bundle, ev_path)
    plot_paths = generate_case_diagnostic_plots(
        case_id=case_id,
        snapshots=fast.snapshots,
        slow_result=slow,
        evidence_bundle=bundle,
        out_dir=out_dir / "plots",
    )

    return {
        "case_id": case_id,
        "source_filename": edf_path.name,
        "subject_id": subject_id,
        "evidence_json_path": str(ev_path),
        "plot_paths": plot_paths,
        "realtime_telemetry": telemetry,
        "overall_quality_score": slow.qc["overall_quality_score"],
        "reliability_grade": slow.qc["reliability_grade"],
        "bad_channels": slow.qc["bad_channels"],
        "clean_segment_ratio": slow.qc["clean_segment_ratio"],
        "dimension_summaries": {
            k: {
                "display_index_0_100": v["display_index_0_100"],
                "composite_performance_z": v["composite_performance_z"],
                "cross_modal_status": v["cross_modal_consistency"]["status"],
            }
            for k, v in bundle["dimension_summaries"].items()
        },
        "n_qc_constraints": len(bundle["qc_and_safety_constraints"]),
    }


def run_phase1() -> dict[str, Any]:
    PHASE1_DIR.mkdir(parents=True, exist_ok=True)
    manifest_df = pd.read_csv(PHASE0_DIR / "dataset_manifest.csv")
    split_obj = json.loads((PHASE0_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    path_map = dict(zip(manifest_df["record_id"], manifest_df["abs_path"]))

    # 1. Extract multimodal features strictly on normative_train_records (ZERO test leakage)
    train_rows: list[dict[str, Any]] = []
    for rec in split_obj["normative_train_records"]:
        rid = rec["record_id"]
        edf_path = Path(path_map[rid])
        res = analyze_edf_slow_path(edf_path, subject_id=rec["subject_id"], task="R3")
        row: dict[str, Any] = {
            "record_id": rid,
            "group": rec["group"],
            "subject_id": rec["subject_id"],
            "filename": rec["filename"],
            "duration_sec": res.duration_sec,
            "qc_score": res.qc["overall_quality_score"],
            "qc_grade": res.qc["reliability_grade"],
            "bad_channel_ratio": res.qc["bad_channel_ratio"],
            "clean_segment_ratio": res.qc["clean_segment_ratio"],
            "estimated_snr_db": res.qc["estimated_snr_db"],
            "p300_gate": res.feature_gates.get("p300", ""),
        }
        row.update(res.eeg_features)
        row.update(res.behavioral_features)
        train_rows.append(row)

    train_df = pd.DataFrame(train_rows)
    train_df.to_csv(PHASE1_DIR / "train_features.csv", index=False, encoding="utf-8-sig")

    # 2. Train-only empirical feature screening & EEG-behavior correlation audit
    screening_df, corr_df = screen_features_on_train(train_df)
    screening_df.to_csv(PHASE1_DIR / "train_feature_screening.csv", index=False, encoding="utf-8-sig")
    corr_df.to_csv(PHASE1_DIR / "train_eeg_behavior_corr.csv", index=False, encoding="utf-8-sig")

    # 3. Fit and freeze R3 TD Normative Model strictly on training TD records
    train_td_df = train_df[train_df["group"] == "TD"].copy()
    normative_model = fit_td_normative_model(train_td_df, task="R3", version="1.0.0")
    save_normative_model(normative_model, PHASE1_DIR / "r3_td_normative_model.json")

    # 4. Run end-to-end 300 Hz live-stream demos on unseen hold-out subjects + real noisy stress case
    demo_dir = PHASE1_DIR / "demo_cases"
    holdout_td = next(r for r in split_obj["holdout_test_records"] if r["group"] == "TD")
    holdout_asd = next(r for r in split_obj["holdout_test_records"] if r["group"] == "ASD")
    noisy_rec = split_obj["excluded_records"][0]

    demo_specs = [
        ("DEMO_HOLDOUT_TD_01", holdout_td),
        ("DEMO_HOLDOUT_ASD_01", holdout_asd),
        ("DEMO_NOISY_STRESS_01", noisy_rec),
    ]
    demo_results = [
        run_live_stream_case(
            edf_path=Path(path_map[rec["record_id"]]),
            subject_id=rec["subject_id"],
            case_id=cid,
            normative_model=normative_model,
            out_dir=demo_dir,
            task="R3",
        )
        for cid, rec in demo_specs
    ]

    # Build concise summary payload
    sig_eeg = screening_df[(screening_df["modality"] == "eeg") & (screening_df["mannwhitney_p"].notna())].sort_values("mannwhitney_p")
    sig_beh = screening_df[(screening_df["modality"] == "behavior") & (screening_df["mannwhitney_p"].notna())].sort_values("mannwhitney_p")
    top_corrs = corr_df.head(12).to_dict(orient="records") if not corr_df.empty else []

    summary = {
        "train_recordings_processed": int(len(train_df)),
        "train_td_recordings": int(len(train_td_df)),
        "train_asd_recordings": int((train_df["group"] == "ASD").sum()),
        "normative_features_fitted": len(normative_model["features"]),
        "p300_valid_rate_train": round(float((train_df["p300_gate"] == "valid").mean()), 4),
        "top_eeg_group_differences": sig_eeg.head(12)[
            ["feature", "dimension", "td_median", "asd_median", "mannwhitney_p", "cliffs_delta_asd_vs_td", "univariate_auc"]
        ].to_dict(orient="records"),
        "top_behavior_group_differences": sig_beh.head(10)[
            ["feature", "dimension", "td_median", "asd_median", "mannwhitney_p", "cliffs_delta_asd_vs_td", "univariate_auc"]
        ].to_dict(orient="records"),
        "top_eeg_behavior_correlations": top_corrs,
        "demo_cases": demo_results,
    }
    (PHASE1_DIR / "phase1_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    out = run_phase1()
    print(json.dumps(out, ensure_ascii=False, indent=2))
