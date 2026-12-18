"""Phase 1 unit & integration tests: debiased wPLI, causal streaming, frozen TD normative model, and Evidence JSON."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from src.data_io.edf_inspector import EDFEvent
from src.data_io.stream_source import StreamChunk
from src.signal_processing.connectivity import compute_debiased_wpli_matrix
from src.signal_processing.realtime_processor import FastPathProcessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE0_DIR = PROJECT_ROOT / "outputs" / "phase0"
PHASE1_DIR = PROJECT_ROOT / "outputs" / "phase1"


def test_debiased_wpli_volume_conduction_immunity() -> None:
    """Zero-lag linear mixtures (volume conduction) must yield dwPLI ~ 0; true pi/2 phase-lagged signals yield high dwPLI."""
    rng = np.random.default_rng(123)
    sfreq = 300.0
    n_epochs, n_times = 40, 600
    t = np.arange(n_times) / sfreq

    epochs = np.zeros((n_epochs, 3, n_times), dtype=np.float64)
    # Multi-frequency signal spanning 8-13 Hz so every bin in the Alpha band carries phase-coupled energy
    freqs_in_band = [8.5, 9.5, 10.0, 10.5, 11.5, 12.5]
    for k in range(n_epochs):
        sig0 = np.zeros(n_times, dtype=np.float64)
        sig2 = np.zeros(n_times, dtype=np.float64)
        for f in freqs_in_band:
            phase = rng.uniform(0, 2 * np.pi)
            sig0 += np.sin(2 * np.pi * f * t + phase)
            sig2 += np.sin(2 * np.pi * f * t + phase + np.pi / 2.0)
        # Ch 0: source; Ch 1: pure zero-lag volume-conducted copy; Ch 2: true pi/2 phase-lagged coupled signal
        epochs[k, 0] = sig0 + 0.05 * rng.normal(size=n_times)
        epochs[k, 1] = 0.8 * sig0 + 0.05 * rng.normal(size=n_times)
        epochs[k, 2] = sig2 + 0.05 * rng.normal(size=n_times)

    mat = compute_debiased_wpli_matrix(epochs, sfreq=sfreq, fmin=8.0, fmax=13.0)
    assert mat[0, 1] < 0.10, f"Expected near-zero dwPLI for volume conduction, got {mat[0, 1]}"
    assert mat[0, 2] > 0.85, f"Expected high dwPLI for pi/2 lagged coupling, got {mat[0, 2]}"


def test_fast_path_causal_streaming_and_behavior() -> None:
    """FastPathProcessor must emit snapshots smoothly, stay far below real-time chunk budget, and track live accuracy."""
    sfreq = 300.0
    ch_names = ["Fz", "F3", "F4", "Cz", "O1", "O2", "P3", "P4", "Pz"]
    proc = FastPathProcessor(sfreq=sfreq, ch_names=ch_names, task="R3", window_sec=2.0, step_sec=0.5)

    rng = np.random.default_rng(7)
    chunk_samples = 75  # 0.25s
    n_chunks = 24  # 6.0s total
    t_all = np.arange(chunk_samples * n_chunks) / sfreq
    # Clean synthetic 10 Hz + 20 Hz physiological EEG (~20 uV)
    sig = 15.0 * np.sin(2 * np.pi * 10.0 * t_all)[None, :] + 8.0 * np.sin(2 * np.pi * 20.0 * t_all)[None, :]
    sig = sig + rng.normal(0, 3.0, size=(len(ch_names), len(t_all)))

    events_by_chunk = {
        4: [EDFEvent(1.0, 0.0, "1", 1)],
        8: [EDFEvent(2.1, 0.0, "5", 5)],  # correct (RT=1.1s)
        16: [EDFEvent(4.0, 0.0, "2", 2)],
        20: [EDFEvent(5.1, 0.0, "7", 7)],  # commission error
    }

    for idx in range(n_chunks):
        s0, s1 = idx * chunk_samples, (idx + 1) * chunk_samples
        ch = StreamChunk(
            chunk_idx=idx,
            start_sample=s0,
            end_sample=s1,
            start_time_sec=s0 / sfreq,
            end_time_sec=s1 / sfreq,
            sfreq=sfreq,
            ch_names=ch_names,
            data_uv=sig[:, s0:s1],
            events=events_by_chunk.get(idx, []),
            is_final=(idx == n_chunks - 1),
        )
        proc.process_chunk(ch)

    tel = proc.get_telemetry_summary()
    assert tel["n_snapshots_emitted"] >= 8
    assert tel["chunk_latency_p95_ms"] < 100.0  # well under 250 ms real-time packet budget
    assert proc.snapshots[-1].trials_seen == 2
    assert proc.snapshots[-1].trials_correct == 1
    assert proc.snapshots[-1].live_accuracy == 0.5


def test_phase1_outputs_and_zero_leakage_normative() -> None:
    """Verify frozen TD normative model uses strictly training TD records and all demo Evidence JSONs & plots exist."""
    split_obj = json.loads((PHASE0_DIR / "subject_splits.json").read_text(encoding="utf-8"))
    norm_model = json.loads((PHASE1_DIR / "r3_td_normative_model.json").read_text(encoding="utf-8"))

    expected_td_files = split_obj["summary_by_group"]["TD"]["train_files"]
    expected_td_subjs = split_obj["summary_by_group"]["TD"]["train_subjects"]
    assert norm_model["n_td_recordings"] == expected_td_files
    assert norm_model["n_td_subjects"] == expected_td_subjs
    assert len(norm_model["features"]) >= 25

    demo_dir = PHASE1_DIR / "demo_cases"
    for cid in ("DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"):
        ev_path = demo_dir / f"{cid}_evidence.json"
        assert ev_path.exists(), f"Missing {ev_path}"
        bundle = json.loads(ev_path.read_text(encoding="utf-8"))

        # Check unique Evidence_IDs
        eids = [it["evidence_id"] for it in bundle["evidence_items"]]
        assert len(eids) == len(set(eids)) and len(eids) >= 20

        # Check scope-aware abstention lists non-R3 dimensions as inactive
        inactive_keys = {d["key"] for d in bundle["scope"]["inactive_dimensions"]}
        assert "gross_motor_laterality" in inactive_keys
        assert "resting_baseline" in inactive_keys

        # Verify all 4 diagnostic PNG plots exist
        for suffix in ("realtime_attention", "parietal_erp", "band_topomaps", "normative_zscore"):
            plot_path = demo_dir / "plots" / f"{cid}_{suffix}.png"
            assert plot_path.exists() and plot_path.stat().st_size > 1000

    # Verify natural noisy stress case triggered QC constraints & non-high reliability
    noisy_bundle = json.loads((demo_dir / "DEMO_NOISY_STRESS_01_evidence.json").read_text(encoding="utf-8"))
    assert noisy_bundle["signal_quality"]["reliability_grade"] in ("low", "moderate")
    assert any("QC" in c for c in noisy_bundle["qc_and_safety_constraints"])
