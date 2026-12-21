"""Slow-path deterministic multimodal EEG + behavioral extractor supporting Rest, R1, R2 (EDF & epoched .set), and R3."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import butter, filtfilt, hilbert, iirnotch, sosfiltfilt, welch

from src.data_io.edf_inspector import EDFEvent, NON_EEG_NAMES
from src.data_io.event_validator import BehavioralSummary, TrialRecord, validate_paired_task_events
from src.data_io.recording_loader import LoadedRecording, load_eeg_recording
from src.signal_processing.connectivity import compute_regional_wpli_features


REFERENCE_CHS = {"A1", "A2"}
REGIONS = {
    "frontal_central": ["Fz", "F3", "F4", "Cz"],
    "sensorimotor": ["C3", "C4", "Cz"],
    "parietal": ["Pz", "P3", "P4"],
    "occipital_parietal": ["O1", "O2", "P3", "P4", "Pz"],
}

BANDS = {
    "delta": (1.0, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 13.0),
    "beta": (13.0, 30.0),
    "low_gamma": (30.0, 40.0),
}


@dataclass
class SlowPathResult:
    """Complete deterministic output from the slow-path multimodal pipeline."""

    subject_id: str
    filename: str
    task: str
    duration_sec: float
    sfreq: float
    qc: dict[str, Any]
    eeg_features: dict[str, float | None]
    behavioral_features: dict[str, float | None]
    feature_gates: dict[str, str]
    plot_payload: dict[str, Any] = field(default_factory=dict)
    pooling_cache: dict[str, Any] = field(default_factory=dict)


def _zero_phase_preprocess(data_uv: np.ndarray, sfreq: float, axis: int = -1) -> np.ndarray:
    """Zero-phase 1-40 Hz bandpass + 50 Hz notch filtering."""
    sos_bp = butter(4, [1.0 / (0.5 * sfreq), 40.0 / (0.5 * sfreq)], btype="bandpass", output="sos")
    x = sosfiltfilt(sos_bp, data_uv, axis=axis)
    b_n, a_n = iirnotch(50.0, 30.0, fs=sfreq)
    x = filtfilt(b_n, a_n, x, axis=axis)
    return x


def _detect_bad_channels(scalp_uv: np.ndarray, scalp_names: list[str]) -> tuple[list[str], list[int]]:
    """Detect flat, extreme-amplitude, or statistical-outlier scalp channels. Accepts 2D (ch, t) or 3D (ep, ch, t)."""
    if scalp_uv.ndim == 3:
        flat_2d = np.transpose(scalp_uv, (1, 0, 2)).reshape(scalp_uv.shape[1], -1)
    else:
        flat_2d = scalp_uv

    ch_stds = np.std(flat_2d, axis=1)
    ch_p99 = np.percentile(np.abs(flat_2d), 99, axis=1)
    med_std = float(np.median(ch_stds)) if len(ch_stds) else 10.0

    bad_names: list[str] = []
    good_indices: list[int] = []
    for i, name in enumerate(scalp_names):
        is_flat = ch_stds[i] < 0.5
        is_extreme = ch_p99[i] > 250.0 or ch_stds[i] > 120.0
        is_outlier = (med_std > 2.0) and (ch_stds[i] > 4.0 * med_std and ch_p99[i] > 120.0)
        if is_flat or is_extreme or is_outlier:
            bad_names.append(name)
        else:
            good_indices.append(i)
    return bad_names, good_indices


def _build_region_qc(good_names: list[str]) -> dict[str, dict[str, Any]]:
    region_qc: dict[str, dict[str, Any]] = {}
    for rname, rchs in REGIONS.items():
        avail = [c for c in rchs if c in good_names]
        cov = len(avail) / len(rchs)
        status = "good" if cov >= 0.75 else ("degraded" if cov >= 0.5 else "unreliable")
        region_qc[rname] = {"available_channels": avail, "coverage": round(cov, 3), "status": status}
    return region_qc


def _compute_band_power_per_channel(clean_epochs: np.ndarray, sfreq: float) -> dict[str, np.ndarray]:
    nperseg = min(clean_epochs.shape[2], int(sfreq * 2))
    freqs, psd = welch(clean_epochs, fs=sfreq, nperseg=nperseg, axis=2)
    mean_psd = np.median(psd, axis=0)
    total_mask = (freqs >= 1.0) & (freqs <= 40.0)
    total_pow = np.sum(mean_psd[:, total_mask], axis=1) + 1e-12

    out: dict[str, np.ndarray] = {}
    for bname, (fmin, fmax) in BANDS.items():
        m = (freqs >= fmin) & (freqs < fmax)
        out[bname] = np.sum(mean_psd[:, m], axis=1) / total_pow
    fmt_m = (freqs >= 4.0) & (freqs <= 7.0)
    out["fmt_4_7"] = np.sum(mean_psd[:, fmt_m], axis=1) / total_pow
    return out


def _compute_tbr_time_slope(
    clean_epochs: np.ndarray,
    epoch_times_sec: np.ndarray,
    fc_indices: list[int],
    sfreq: float,
) -> float | None:
    if clean_epochs.shape[0] < 12 or not fc_indices:
        return None
    nperseg = min(clean_epochs.shape[2], int(sfreq * 2))
    freqs, psd = welch(clean_epochs[:, fc_indices, :], fs=sfreq, nperseg=nperseg, axis=2)
    th_m = (freqs >= 4.0) & (freqs < 8.0)
    be_m = (freqs >= 13.0) & (freqs <= 30.0)
    th = np.sum(psd[:, :, th_m], axis=2)
    be = np.sum(psd[:, :, be_m], axis=2) + 1e-12
    ep_tbr = np.median(th / be, axis=1)
    t_min = epoch_times_sec / 60.0
    if np.std(t_min) < 1e-6:
        return None
    slope = float(np.polyfit(t_min, ep_tbr, 1)[0])
    return round(slope, 5)


def _compute_band_envelope_power(data_uv: np.ndarray, sfreq: float, fmin: float, fmax: float, axis: int = -1) -> np.ndarray:
    sos = butter(4, [fmin / (0.5 * sfreq), fmax / (0.5 * sfreq)], btype="bandpass", output="sos")
    band_sig = sosfiltfilt(sos, data_uv, axis=axis)
    analytic = hilbert(band_sig, axis=axis)
    return np.abs(analytic) ** 2


def compute_p300_from_parietal_trials(
    par_trials: np.ndarray,
    sfreq: float,
    pre_samples: int,
    min_p300_trials: int = 15,
) -> tuple[dict[str, float | None], str, dict[str, Any]]:
    """Compute P300 amplitude/latency and leave-one-out trial consistency from 2D parietal trials (n_trials, n_times)."""
    n_clean = int(par_trials.shape[0]) if par_trials.ndim == 2 else 0
    feats: dict[str, float | None] = {
        "p300_mean_amp_uv": None,
        "p300_peak_amp_uv": None,
        "p300_latency_ms": None,
        "erp_trial_consistency": None,
    }
    plot_data: dict[str, Any] = {"n_clean_stim_epochs": n_clean}

    if n_clean < min_p300_trials or par_trials.ndim != 2 or par_trials.shape[1] == 0:
        reason = f"insufficient_clean_epochs({n_clean}<{min_p300_trials})"
        return feats, f"abstained:{reason}", plot_data

    grand_erp = np.mean(par_trials, axis=0)
    times_ms = (np.arange(grand_erp.shape[0]) - pre_samples) / sfreq * 1000.0

    win_mean = (times_ms >= 250.0) & (times_ms <= 500.0)
    win_peak = (times_ms >= 250.0) & (times_ms <= 550.0)

    p300_mean = float(np.mean(grand_erp[win_mean]))
    p300_peak = float(np.max(grand_erp[win_peak]))

    seg_pos = np.maximum(grand_erp[win_peak], 0.0)
    t_peak_win = times_ms[win_peak]
    if float(np.sum(seg_pos)) > 1e-6:
        cum = np.cumsum(seg_pos)
        half_idx = min(int(np.searchsorted(cum, 0.5 * cum[-1])), len(t_peak_win) - 1)
        p300_lat = float(t_peak_win[half_idx])
    else:
        p300_lat = float(t_peak_win[int(np.argmax(grand_erp[win_peak]))])

    cons_m = (times_ms >= 100.0) & (times_ms <= 600.0)
    corrs: list[float] = []
    tot_sum = np.sum(par_trials[:, cons_m], axis=0)
    for i in range(n_clean):
        tr = par_trials[i, cons_m]
        loo = (tot_sum - tr) / (n_clean - 1)
        if np.std(tr) > 1e-9 and np.std(loo) > 1e-9:
            corrs.append(float(np.corrcoef(tr, loo)[0, 1]))

    feats["p300_mean_amp_uv"] = round(p300_mean, 4)
    feats["p300_peak_amp_uv"] = round(p300_peak, 4)
    feats["p300_latency_ms"] = round(p300_lat, 2)
    feats["erp_trial_consistency"] = round(float(np.mean(corrs)), 4) if corrs else None

    plot_data["erp_times_ms"] = np.round(times_ms, 2).tolist()
    plot_data["parietal_erp_uv"] = np.round(grand_erp, 4).tolist()
    plot_data["parietal_erp_sem_uv"] = np.round(np.std(par_trials, axis=0, ddof=1) / np.sqrt(n_clean), 4).tolist()
    return feats, "valid", plot_data


def _compute_p300_from_epochs(
    erp_arr: np.ndarray,
    parietal_idx: list[int],
    sfreq: float,
    pre_samples: int,
    min_p300_trials: int = 15,
) -> tuple[dict[str, float | None], str, dict[str, Any]]:
    """Shared P300 + trial consistency extractor for both continuous-cut and pre-epoched recordings."""
    n_clean = erp_arr.shape[0]
    if not parietal_idx:
        feats: dict[str, float | None] = {
            "p300_mean_amp_uv": None,
            "p300_peak_amp_uv": None,
            "p300_latency_ms": None,
            "erp_trial_consistency": None,
        }
        return feats, "abstained:no_good_parietal_channels", {"n_clean_stim_epochs": n_clean}

    par_trials = np.mean(erp_arr[:, parietal_idx, :], axis=1) if n_clean > 0 else np.empty((0, erp_arr.shape[2]))
    return compute_p300_from_parietal_trials(
        par_trials=par_trials,
        sfreq=sfreq,
        pre_samples=pre_samples,
        min_p300_trials=min_p300_trials,
    )


def _extract_r1_bilateral_laterality(
    env_alpha: np.ndarray,
    env_beta: np.ndarray,
    good_ch_names: list[str],
    events: list[EDFEvent],
    sfreq: float,
    boundary_labels: set[int],
    min_per_hand: int = 5,
) -> tuple[dict[str, float | None], str]:
    """Compute C3 vs C4 contralateral-minus-ipsilateral Mu/Beta ERD for R1 left/right hand imitation."""
    out: dict[str, float | None] = {
        "c3_right_hand_mu_erd_pct": None,
        "c4_left_hand_mu_erd_pct": None,
        "motor_laterality_mu_index": None,
        "motor_laterality_beta_index": None,
    }
    if "C3" not in good_ch_names or "C4" not in good_ch_names:
        return out, "abstained:missing_C3_or_C4_channel"

    i_c3 = good_ch_names.index("C3")
    i_c4 = good_ch_names.index("C4")
    n_samples = env_alpha.shape[1]
    pre_s = int(round(0.4 * sfreq))
    post_s = int(round(1.5 * sfreq))
    bl_slice = slice(0, pre_s)
    act_slice = slice(pre_s + int(0.3 * sfreq), pre_s + int(1.5 * sfreq))
    boundary_onsets = np.array([e.onset_sec for e in events if e.label_int in boundary_labels], dtype=float)

    def _collect(lbl_target: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        a_eps, b_eps = [], []
        for ev in events:
            if ev.label_int != lbl_target:
                continue
            c_idx = int(round(ev.onset_sec * sfreq))
            if c_idx - pre_s < 0 or c_idx + post_s > n_samples:
                continue
            if len(boundary_onsets) > 0 and np.any((boundary_onsets >= ev.onset_sec - 0.2) & (boundary_onsets <= ev.onset_sec + 1.0)):
                continue
            a_eps.append(env_alpha[[i_c3, i_c4], c_idx - pre_s : c_idx + post_s])
            b_eps.append(env_beta[[i_c3, i_c4], c_idx - pre_s : c_idx + post_s])
        return a_eps, b_eps

    left_a, left_b = _collect(1)   # Left hand -> contralateral C4 (idx 1), ipsilateral C3 (idx 0)
    right_a, right_b = _collect(2)  # Right hand -> contralateral C3 (idx 0), ipsilateral C4 (idx 1)

    if len(left_a) < min_per_hand or len(right_a) < min_per_hand:
        return out, f"abstained:insufficient_hand_trials(L={len(left_a)},R={len(right_a)}<{min_per_hand})"

    def _erd_ch(eps: list[np.ndarray], ch_local_idx: int) -> float:
        arr = np.stack(eps, axis=0)[:, ch_local_idx, :]
        base_p = float(np.median(np.mean(arr[:, bl_slice], axis=1)))
        act_p = float(np.median(np.mean(arr[:, act_slice], axis=1)))
        return 100.0 * (act_p - base_p) / max(base_p, 1e-12)

    # Mu (8-13 Hz)
    c4_left_mu = _erd_ch(left_a, 1)
    c3_left_mu = _erd_ch(left_a, 0)
    c3_right_mu = _erd_ch(right_a, 0)
    c4_right_mu = _erd_ch(right_a, 1)
    lat_mu = 0.5 * ((c4_left_mu - c3_left_mu) + (c3_right_mu - c4_right_mu))

    # Beta (13-30 Hz)
    c4_left_be = _erd_ch(left_b, 1)
    c3_left_be = _erd_ch(left_b, 0)
    c3_right_be = _erd_ch(right_b, 0)
    c4_right_be = _erd_ch(right_b, 1)
    lat_beta = 0.5 * ((c4_left_be - c3_left_be) + (c3_right_be - c4_right_be))

    out["c3_right_hand_mu_erd_pct"] = round(c3_right_mu, 3)
    out["c4_left_hand_mu_erd_pct"] = round(c4_left_mu, 3)
    out["motor_laterality_mu_index"] = round(lat_mu, 3)
    out["motor_laterality_beta_index"] = round(lat_beta, 3)
    return out, "valid"


def _extract_erp_and_erd(
    car_uv: np.ndarray,
    good_ch_names: list[str],
    events: list[EDFEvent],
    sfreq: float,
    stim_labels: set[int],
    boundary_labels: set[int],
    task: str = "R3",
    min_p300_trials: int = 15,
) -> tuple[dict[str, float | None], dict[str, str], dict[str, Any]]:
    ch_to_idx = {c: i for i, c in enumerate(good_ch_names)}
    parietal_idx = [ch_to_idx[c] for c in REGIONS["parietal"] if c in ch_to_idx]
    occ_par_idx = [ch_to_idx[c] for c in REGIONS["occipital_parietal"] if c in ch_to_idx]
    motor_idx = [ch_to_idx[c] for c in REGIONS["sensorimotor"] if c in ch_to_idx]
    fmt_idx = [ch_to_idx[c] for c in ["Fz", "F3", "F4", "Cz"] if c in ch_to_idx]

    stim_onsets = [e.onset_sec for e in events if e.label_int in stim_labels]
    boundary_onsets = np.array([e.onset_sec for e in events if e.label_int in boundary_labels], dtype=float)

    n_samples = car_uv.shape[1]
    pre_s = int(round(0.4 * sfreq))
    post_s = int(round(1.2 * sfreq))
    erp_pre_s = int(round(0.2 * sfreq))
    erp_post_s = int(round(0.8 * sfreq))

    env_theta = _compute_band_envelope_power(car_uv, sfreq, 4.0, 8.0)
    env_alpha = _compute_band_envelope_power(car_uv, sfreq, 8.0, 13.0)
    env_beta = _compute_band_envelope_power(car_uv, sfreq, 13.0, 30.0)

    erp_epochs: list[np.ndarray] = []
    tf_theta_epochs: list[np.ndarray] = []
    tf_alpha_epochs: list[np.ndarray] = []
    tf_beta_epochs: list[np.ndarray] = []

    for onset in stim_onsets:
        c_idx = int(round(onset * sfreq))
        if c_idx - pre_s < 0 or c_idx + post_s > n_samples:
            continue
        if len(boundary_onsets) > 0 and np.any((boundary_onsets >= onset - 0.2) & (boundary_onsets <= onset + 0.8)):
            continue
        seg_erp = car_uv[:, c_idx - erp_pre_s : c_idx + erp_post_s]
        if float(np.percentile(np.abs(seg_erp), 99.5)) > 150.0:
            continue

        bl = np.mean(seg_erp[:, :erp_pre_s], axis=1, keepdims=True)
        erp_epochs.append(seg_erp - bl)

        tf_theta_epochs.append(env_theta[:, c_idx - pre_s : c_idx + post_s])
        tf_alpha_epochs.append(env_alpha[:, c_idx - pre_s : c_idx + post_s])
        tf_beta_epochs.append(env_beta[:, c_idx - pre_s : c_idx + post_s])

    n_clean_stim = len(erp_epochs)
    erp_arr = np.stack(erp_epochs, axis=0) if erp_epochs else np.empty((0, len(good_ch_names), erp_pre_s + erp_post_s))
    p300_feats, p300_gate, plot_data = _compute_p300_from_epochs(
        erp_arr=erp_arr,
        parietal_idx=parietal_idx,
        sfreq=sfreq,
        pre_samples=erp_pre_s,
        min_p300_trials=min_p300_trials,
    )
    if n_clean_stim > 0 and parietal_idx:
        plot_data["_pooling_parietal_erp_trials"] = np.mean(erp_arr[:, parietal_idx, :], axis=1).astype(np.float32)
        plot_data["_pooling_erp_pre_samples"] = erp_pre_s
        plot_data["_pooling_min_p300_trials"] = min_p300_trials

    feats: dict[str, float | None] = {
        "n_clean_stim_epochs": float(n_clean_stim),
        **p300_feats,
        "occipital_alpha_erd_pct": None,
        "occipital_theta_ers_pct": None,
        "motor_mu_erd_pct": None,
        "motor_beta_erd_pct": None,
        "fmt_event_ers_pct": None,
    }
    gates: dict[str, str] = {"p300": p300_gate}

    if n_clean_stim >= 8:
        bl_slice = slice(0, pre_s)
        vis_slice = slice(pre_s + int(0.2 * sfreq), pre_s + int(0.8 * sfreq))
        mot_slice = slice(pre_s + int(0.2 * sfreq), pre_s + int(1.2 * sfreq))

        def _erd_pct(ep_list: list[np.ndarray], ch_idx: list[int], act_slice: slice) -> float | None:
            if not ch_idx:
                return None
            arr = np.stack(ep_list, axis=0)[:, ch_idx, :]
            base_p = np.median(np.mean(arr[:, :, bl_slice], axis=2))
            act_p = np.median(np.mean(arr[:, :, act_slice], axis=2))
            if base_p <= 1e-12:
                return None
            return round(float(100.0 * (act_p - base_p) / base_p), 3)

        feats["occipital_alpha_erd_pct"] = _erd_pct(tf_alpha_epochs, occ_par_idx, vis_slice)
        feats["occipital_theta_ers_pct"] = _erd_pct(tf_theta_epochs, occ_par_idx, vis_slice)
        feats["motor_mu_erd_pct"] = _erd_pct(tf_alpha_epochs, motor_idx, mot_slice)
        feats["motor_beta_erd_pct"] = _erd_pct(tf_beta_epochs, motor_idx, mot_slice)
        feats["fmt_event_ers_pct"] = _erd_pct(tf_theta_epochs, fmt_idx, vis_slice)
        gates["time_frequency_erd"] = "valid"
    else:
        gates["time_frequency_erd"] = f"abstained:insufficient_clean_epochs({n_clean_stim}<8)"

    if task == "R1":
        r1_feats, r1_gate = _extract_r1_bilateral_laterality(
            env_alpha=env_alpha,
            env_beta=env_beta,
            good_ch_names=good_ch_names,
            events=events,
            sfreq=sfreq,
            boundary_labels=boundary_labels,
        )
        feats.update(r1_feats)
        gates["r1_laterality"] = r1_gate

    return feats, gates, plot_data


def _extra_behavioral_metrics(trials: list[TrialRecord], min_errors_for_pes: int = 5) -> tuple[dict[str, float | None], dict[str, str]]:
    gates: dict[str, str] = {}
    by_dir: dict[int, list[float]] = {}
    for t in trials:
        if t.rt_sec is not None and t.outcome in ("correct", "commission_error"):
            by_dir.setdefault(t.stim_label, []).append(t.rt_sec)

    dir_medians = [float(np.median(v)) for v in by_dir.values() if len(v) >= 2]
    dir_rt_std = round(float(np.std(dir_medians, ddof=1)), 4) if len(dir_medians) >= 2 else None

    max_streak = 0
    cur_streak = 0
    for t in trials:
        if t.outcome in ("commission_error", "omission_error"):
            cur_streak += 1
            max_streak = max(max_streak, cur_streak)
        else:
            cur_streak = 0

    post_err_rts: list[float] = []
    post_cor_rts: list[float] = []
    for i in range(1, len(trials)):
        prev_t, cur_t = trials[i - 1], trials[i]
        if cur_t.rt_sec is None or cur_t.outcome != "correct":
            continue
        if prev_t.outcome in ("commission_error", "omission_error"):
            post_err_rts.append(cur_t.rt_sec)
        elif prev_t.outcome == "correct":
            post_cor_rts.append(cur_t.rt_sec)

    pes: float | None = None
    if len(post_err_rts) >= min_errors_for_pes and len(post_cor_rts) >= 5:
        pes = round(float(np.median(post_err_rts) - np.median(post_cor_rts)), 4)
        gates["post_error_slowing"] = "valid"
    else:
        gates["post_error_slowing"] = f"abstained:post_error_trials({len(post_err_rts)}<{min_errors_for_pes})"

    return (
        {
            "directional_rt_std_sec": dir_rt_std,
            "max_consecutive_errors": float(max_streak),
            "post_error_slowing_sec": pes,
        },
        gates,
    )


def analyze_recording_slow_path(
    raw_uv: np.ndarray,
    ch_names: list[str],
    sfreq: float,
    events: list[EDFEvent],
    subject_id: str,
    filename: str,
    task: str = "R3",
) -> SlowPathResult:
    """Run full deterministic slow-path EEG + behavioral extraction for continuous Rest / R1 / R2 / R3."""
    duration_sec = raw_uv.shape[1] / sfreq if sfreq > 0 else 0.0

    scalp_idx = [i for i, c in enumerate(ch_names) if c not in REFERENCE_CHS and c not in NON_EEG_NAMES]
    scalp_names = [ch_names[i] for i in scalp_idx]
    scalp_raw = raw_uv[scalp_idx, :].astype(np.float64)

    filt_uv = _zero_phase_preprocess(scalp_raw, sfreq, axis=1)
    bad_channels, good_idx = _detect_bad_channels(filt_uv, scalp_names)
    good_names = [scalp_names[i] for i in good_idx]
    bad_ratio = len(bad_channels) / max(1, len(scalp_names))

    if len(good_idx) >= 4:
        good_uv = filt_uv[good_idx, :]
        car_uv = good_uv - np.mean(good_uv, axis=0, keepdims=True)
    else:
        car_uv = filt_uv[good_idx, :] if good_idx else filt_uv

    region_qc = _build_region_qc(good_names)

    win_s = int(round(2.0 * sfreq))
    n_win = car_uv.shape[1] // win_s
    clean_ep_list: list[np.ndarray] = []
    clean_times: list[float] = []
    for w in range(n_win):
        seg = car_uv[:, w * win_s : (w + 1) * win_s]
        if seg.shape[0] > 0 and float(np.percentile(np.abs(seg), 99.5)) <= 160.0:
            clean_ep_list.append(seg)
            clean_times.append((w + 0.5) * 2.0)

    clean_seg_ratio = len(clean_ep_list) / max(1, n_win)
    clean_epochs = np.stack(clean_ep_list, axis=0) if clean_ep_list else np.empty((0, len(good_names), win_s))

    est_snr_db: float | None = None
    band_rel_per_ch: dict[str, dict[str, float]] = {}
    ch_to_idx = {c: i for i, c in enumerate(good_names)}

    eeg_features: dict[str, float | None] = {
        "frontal_tbr": None,
        "frontal_theta_rel": None,
        "frontal_alpha_rel": None,
        "frontal_beta_rel": None,
        "occipital_alpha_rel": None,
        "fmt_fz_rel": None,
        "tbr_time_slope": None,
    }

    if clean_epochs.shape[0] >= 4 and len(good_names) >= 4:
        bpow = _compute_band_power_per_channel(clean_epochs, sfreq)
        for bname, arr in bpow.items():
            band_rel_per_ch[bname] = {good_names[i]: round(float(arr[i]), 5) for i in range(len(good_names))}

        fc_idx = [ch_to_idx[c] for c in REGIONS["frontal_central"] if c in ch_to_idx]
        op_idx = [ch_to_idx[c] for c in REGIONS["occipital_parietal"] if c in ch_to_idx]

        if fc_idx:
            th = float(np.median(bpow["theta"][fc_idx]))
            al = float(np.median(bpow["alpha"][fc_idx]))
            be = float(np.median(bpow["beta"][fc_idx]))
            eeg_features["frontal_theta_rel"] = round(th, 5)
            eeg_features["frontal_alpha_rel"] = round(al, 5)
            eeg_features["frontal_beta_rel"] = round(be, 5)
            eeg_features["frontal_tbr"] = round(th / (be + 1e-12), 4)
            eeg_features["tbr_time_slope"] = _compute_tbr_time_slope(
                clean_epochs, np.array(clean_times, dtype=float), fc_idx, sfreq
            )
        if op_idx:
            eeg_features["occipital_alpha_rel"] = round(float(np.median(bpow["alpha"][op_idx])), 5)
        if "Fz" in ch_to_idx:
            eeg_features["fmt_fz_rel"] = round(float(bpow["fmt_4_7"][ch_to_idx["Fz"]]), 5)
        elif fc_idx:
            eeg_features["fmt_fz_rel"] = round(float(np.median(bpow["fmt_4_7"][fc_idx])), 5)

        freqs, psd_all = welch(clean_epochs, fs=sfreq, nperseg=min(win_s, int(sfreq * 2)), axis=2)
        mp = np.median(psd_all, axis=(0, 1))
        sig_p = float(np.mean(mp[(freqs >= 4.0) & (freqs <= 30.0)]))
        noi_p = float(np.mean(mp[(freqs >= 35.0) & (freqs <= 40.0)])) + 1e-12
        est_snr_db = round(float(10.0 * np.log10(sig_p / noi_p)), 2)

    wpli_feats = compute_regional_wpli_features(clean_epochs, good_names, sfreq)
    eeg_features.update(wpli_feats)

    # Rest paradigm: no stimulus events or behavioral responses
    if task == "Rest":
        eeg_features.update(
            {
                "rest_frontal_tbr": eeg_features["frontal_tbr"],
                "rest_occipital_alpha_rel": eeg_features["occipital_alpha_rel"],
                "rest_frontal_theta_rel": eeg_features["frontal_theta_rel"],
                "rest_frontal_beta_rel": eeg_features["frontal_beta_rel"],
                "rest_frontoparietal_wpli_alpha": eeg_features["frontoparietal_wpli_alpha"],
                "rest_global_wpli_theta": eeg_features["global_wpli_theta"],
            }
        )
        qc_score = round(max(0.0, min(100.0, 100.0 * (0.50 * (1.0 - bad_ratio) + 0.50 * clean_seg_ratio))), 1)
        qc_grade = "low" if (bad_ratio >= 0.25 or clean_seg_ratio < 0.40 or duration_sec < 30.0) else (
            "moderate" if (bad_ratio >= 0.10 or clean_seg_ratio < 0.70) else "high"
        )
        qc_summary = {
            "overall_quality_score": qc_score,
            "reliability_grade": qc_grade,
            "n_scalp_channels": len(scalp_names),
            "bad_channels": bad_channels,
            "bad_channel_ratio": round(bad_ratio, 4),
            "n_total_2s_segments": n_win,
            "n_clean_2s_segments": len(clean_ep_list),
            "clean_segment_ratio": round(clean_seg_ratio, 4),
            "n_boundaries": 0,
            "boundaries_per_min": 0.0,
            "n_clean_stim_epochs": 0,
            "estimated_snr_db": est_snr_db,
            "region_qc": region_qc,
        }
        return SlowPathResult(
            subject_id=subject_id,
            filename=filename,
            task="Rest",
            duration_sec=round(duration_sec, 2),
            sfreq=sfreq,
            qc=qc_summary,
            eeg_features=eeg_features,
            behavioral_features={},
            feature_gates={},
            plot_payload={"band_rel_per_channel": band_rel_per_ch, "good_channels": good_names},
        )

    # Active task paradigms: R1 / R2 / R3
    if task == "R3":
        stim_labels, resp_labels, correct_map, boundary_labels = {1, 2, 3, 4}, {5, 6, 7, 8}, {1: 5, 2: 6, 3: 7, 4: 8}, {9}
    elif task == "R2":
        stim_labels, resp_labels, correct_map, boundary_labels = {1, 2}, {3, 4}, {1: 3, 2: 4}, {5}
    else:  # R1
        stim_labels, resp_labels, correct_map, boundary_labels = {1, 2}, set(), {}, {3}

    erp_feats, erp_gates, erp_plot = _extract_erp_and_erd(
        car_uv=car_uv,
        good_ch_names=good_names,
        events=events,
        sfreq=sfreq,
        stim_labels=stim_labels,
        boundary_labels=boundary_labels,
        task=task,
    )
    eeg_features.update(erp_feats)

    beh: BehavioralSummary = validate_paired_task_events(
        events=events,
        filename=filename,
        task=task,
        stim_labels=stim_labels,
        resp_labels=resp_labels,
        correct_map=correct_map,
        boundary_labels=boundary_labels,
    )
    extra_beh, extra_gates = _extra_behavioral_metrics(beh.trials) if resp_labels else ({}, {})

    behavioral_features: dict[str, float | None] = (
        {
            "n_stimuli": float(beh.n_stimuli),
            "n_paired": float(beh.n_paired),
            "accuracy": beh.accuracy,
            "paired_accuracy": beh.paired_accuracy,
            "omission_rate": beh.omission_rate,
            "commission_rate": beh.commission_rate,
            "rt_median_sec": beh.rt_median_sec,
            "rt_mean_sec": beh.rt_mean_sec,
            "rt_cv": beh.rt_cv,
            "rt_iqr_sec": beh.rt_iqr_sec,
            "ies_sec": beh.ies_sec,
            "rt_drift_sec": beh.rt_drift_sec,
            "acc_drift": beh.acc_drift,
            **extra_beh,
        }
        if resp_labels
        else {"n_stimuli": float(beh.n_stimuli)}
    )

    boundary_per_min = beh.n_boundaries / max(duration_sec / 60.0, 0.1)
    min_stim_gate = 10 if task in ("R1", "R2") else 10
    qc_score = 100.0 * (0.45 * (1.0 - bad_ratio) + 0.40 * clean_seg_ratio + 0.15 * min(1.0, (beh.n_stimuli / 25.0)))
    qc_score = round(max(0.0, min(100.0, qc_score)), 1)

    if bad_ratio >= 0.25 or clean_seg_ratio < 0.40 or beh.n_stimuli < min_stim_gate:
        qc_grade = "low"
    elif bad_ratio >= 0.10 or clean_seg_ratio < 0.70 or beh.n_stimuli < 15:
        qc_grade = "moderate"
    else:
        qc_grade = "high"

    qc_summary = {
        "overall_quality_score": qc_score,
        "reliability_grade": qc_grade,
        "n_scalp_channels": len(scalp_names),
        "bad_channels": bad_channels,
        "bad_channel_ratio": round(bad_ratio, 4),
        "n_total_2s_segments": n_win,
        "n_clean_2s_segments": len(clean_ep_list),
        "clean_segment_ratio": round(clean_seg_ratio, 4),
        "n_boundaries": beh.n_boundaries,
        "boundaries_per_min": round(boundary_per_min, 2),
        "n_clean_stim_epochs": int(erp_feats["n_clean_stim_epochs"] or 0),
        "estimated_snr_db": est_snr_db,
        "region_qc": region_qc,
    }

    erp_pooling_cache: dict[str, Any] = {}
    for pk in ("_pooling_parietal_erp_trials", "_pooling_erp_pre_samples", "_pooling_min_p300_trials"):
        if pk in erp_plot:
            erp_pooling_cache[pk.replace("_pooling_", "")] = erp_plot.pop(pk)
    if resp_labels:
        post_err_rts_cache: list[float] = []
        post_cor_rts_cache: list[float] = []
        for idx_t in range(1, len(beh.trials)):
            prev_t, cur_t = beh.trials[idx_t - 1], beh.trials[idx_t]
            if cur_t.rt_sec is None or cur_t.outcome != "correct":
                continue
            if prev_t.outcome in ("commission_error", "omission_error"):
                post_err_rts_cache.append(float(cur_t.rt_sec))
            elif prev_t.outcome == "correct":
                post_cor_rts_cache.append(float(cur_t.rt_sec))
        erp_pooling_cache["post_err_rts"] = post_err_rts_cache
        erp_pooling_cache["post_cor_rts"] = post_cor_rts_cache
        erp_pooling_cache["sfreq"] = sfreq

    return SlowPathResult(
        subject_id=subject_id,
        filename=filename,
        task=task,
        duration_sec=round(duration_sec, 2),
        sfreq=sfreq,
        qc=qc_summary,
        eeg_features=eeg_features,
        behavioral_features=behavioral_features,
        feature_gates={**erp_gates, **extra_gates},
        plot_payload={"band_rel_per_channel": band_rel_per_ch, "good_channels": good_names, **erp_plot},
        pooling_cache=erp_pooling_cache,
    )


def analyze_epoched_r2_recording(
    loaded: LoadedRecording,
    subject_id: str,
    task: str = "R2",
) -> SlowPathResult:
    """Deterministic slow-path extractor for pre-epoched EEGLAB .set files (e.g., TD-R2 / ASD-R2 [-0.2, 1.2]s)."""
    assert loaded.epochs_uv is not None and loaded.epoch_tmin_sec is not None
    sfreq = loaded.sfreq
    ch_names = loaded.ch_names

    scalp_idx = [i for i, c in enumerate(ch_names) if c not in REFERENCE_CHS and c not in NON_EEG_NAMES]
    scalp_names = [ch_names[i] for i in scalp_idx]
    ep_raw = loaded.epochs_uv[:, scalp_idx, :].astype(np.float64)

    # Zero-phase filter along time axis (safe when n_times >= 120; R2 epochs have 420 samples)
    filt_ep = _zero_phase_preprocess(ep_raw, sfreq, axis=2) if ep_raw.shape[2] >= 120 else ep_raw.copy()
    bad_channels, good_idx = _detect_bad_channels(filt_ep, scalp_names)
    good_names = [scalp_names[i] for i in good_idx]
    bad_ratio = len(bad_channels) / max(1, len(scalp_names))

    if len(good_idx) >= 4:
        good_ep = filt_ep[:, good_idx, :]
        car_ep = good_ep - np.mean(good_ep, axis=1, keepdims=True)
    else:
        car_ep = filt_ep[:, good_idx, :] if good_idx else filt_ep

    region_qc = _build_region_qc(good_names)

    # Filter out severe artifact epochs (> 160 uV)
    clean_mask = [float(np.percentile(np.abs(car_ep[k]), 99.5)) <= 160.0 for k in range(car_ep.shape[0])]
    clean_ep = car_ep[clean_mask] if any(clean_mask) else np.empty((0, len(good_names), car_ep.shape[2]))
    clean_ratio = float(np.mean(clean_mask)) if clean_mask else 0.0
    n_clean = int(clean_ep.shape[0])

    ch_to_idx = {c: i for i, c in enumerate(good_names)}
    parietal_idx = [ch_to_idx[c] for c in REGIONS["parietal"] if c in ch_to_idx]
    occ_par_idx = [ch_to_idx[c] for c in REGIONS["occipital_parietal"] if c in ch_to_idx]
    motor_idx = [ch_to_idx[c] for c in REGIONS["sensorimotor"] if c in ch_to_idx]
    fc_idx = [ch_to_idx[c] for c in REGIONS["frontal_central"] if c in ch_to_idx]

    eeg_features: dict[str, float | None] = {
        "n_clean_stim_epochs": float(n_clean),
        "frontal_tbr": None,
        "frontal_theta_rel": None,
        "frontal_alpha_rel": None,
        "frontal_beta_rel": None,
        "occipital_alpha_rel": None,
        "fmt_fz_rel": None,
        "tbr_time_slope": None,
        "occipital_alpha_erd_pct": None,
        "occipital_theta_ers_pct": None,
        "motor_mu_erd_pct": None,
        "motor_beta_erd_pct": None,
        "fmt_event_ers_pct": None,
    }
    band_rel_per_ch: dict[str, dict[str, float]] = {}
    est_snr_db: float | None = None

    if n_clean >= 4 and len(good_names) >= 4:
        bpow = _compute_band_power_per_channel(clean_ep, sfreq)
        for bname, arr in bpow.items():
            band_rel_per_ch[bname] = {good_names[i]: round(float(arr[i]), 5) for i in range(len(good_names))}
        if fc_idx:
            th = float(np.median(bpow["theta"][fc_idx]))
            al = float(np.median(bpow["alpha"][fc_idx]))
            be = float(np.median(bpow["beta"][fc_idx]))
            eeg_features["frontal_theta_rel"] = round(th, 5)
            eeg_features["frontal_alpha_rel"] = round(al, 5)
            eeg_features["frontal_beta_rel"] = round(be, 5)
            eeg_features["frontal_tbr"] = round(th / (be + 1e-12), 4)
        if op_idx := occ_par_idx:
            eeg_features["occipital_alpha_rel"] = round(float(np.median(bpow["alpha"][op_idx])), 5)
        if "Fz" in ch_to_idx:
            eeg_features["fmt_fz_rel"] = round(float(bpow["fmt_4_7"][ch_to_idx["Fz"]]), 5)
        elif fc_idx:
            eeg_features["fmt_fz_rel"] = round(float(np.median(bpow["fmt_4_7"][fc_idx])), 5)

        freqs, psd_all = welch(clean_ep, fs=sfreq, nperseg=min(clean_ep.shape[2], int(sfreq)), axis=2)
        mp = np.median(psd_all, axis=(0, 1))
        sig_p = float(np.mean(mp[(freqs >= 4.0) & (freqs <= 30.0)]))
        noi_p = float(np.mean(mp[(freqs >= 35.0) & (freqs <= 40.0)])) + 1e-12
        est_snr_db = round(float(10.0 * np.log10(sig_p / noi_p)), 2)

    eeg_features.update(compute_regional_wpli_features(clean_ep, good_names, sfreq))

    # Baseline-corrected ERP (tmin=-0.2s -> pre_samples=60)
    pre_s = max(1, int(round(-loaded.epoch_tmin_sec * sfreq)))
    bl_corrected = clean_ep - np.mean(clean_ep[:, :, :pre_s], axis=2, keepdims=True) if n_clean > 0 else clean_ep
    p300_feats, p300_gate, erp_plot = _compute_p300_from_epochs(
        erp_arr=bl_corrected,
        parietal_idx=parietal_idx,
        sfreq=sfreq,
        pre_samples=pre_s,
        min_p300_trials=10,  # R2 pre-epoched recordings often have 10-20 clean trials
    )
    eeg_features.update(p300_feats)
    gates: dict[str, str] = {"p300": p300_gate}

    # Event-related band power change using [-0.2, 0.0]s baseline vs [0.2, 0.8]s / [0.2, 1.1]s
    if n_clean >= 6 and clean_ep.shape[2] >= pre_s + int(0.8 * sfreq):
        env_th = _compute_band_envelope_power(clean_ep, sfreq, 4.0, 8.0, axis=2)
        env_al = _compute_band_envelope_power(clean_ep, sfreq, 8.0, 13.0, axis=2)
        env_be = _compute_band_envelope_power(clean_ep, sfreq, 13.0, 30.0, axis=2)
        bl_sl = slice(0, pre_s)
        vis_sl = slice(pre_s + int(0.2 * sfreq), min(clean_ep.shape[2], pre_s + int(0.8 * sfreq)))
        mot_sl = slice(pre_s + int(0.2 * sfreq), min(clean_ep.shape[2], pre_s + int(1.1 * sfreq)))

        def _ep_erd(env: np.ndarray, idxs: list[int], act_sl: slice) -> float | None:
            if not idxs:
                return None
            sub = env[:, idxs, :]
            b_p = float(np.median(np.mean(sub[:, :, bl_sl], axis=2)))
            a_p = float(np.median(np.mean(sub[:, :, act_sl], axis=2)))
            return round(100.0 * (a_p - b_p) / max(b_p, 1e-12), 3)

        eeg_features["occipital_alpha_erd_pct"] = _ep_erd(env_al, occ_par_idx, vis_sl)
        eeg_features["occipital_theta_ers_pct"] = _ep_erd(env_th, occ_par_idx, vis_sl)
        eeg_features["motor_mu_erd_pct"] = _ep_erd(env_al, motor_idx, mot_sl)
        eeg_features["motor_beta_erd_pct"] = _ep_erd(env_be, motor_idx, mot_sl)
        eeg_features["fmt_event_ers_pct"] = _ep_erd(env_th, fc_idx, vis_sl)
        gates["time_frequency_erd"] = "valid"
    else:
        gates["time_frequency_erd"] = f"abstained:insufficient_clean_epochs({n_clean}<6)"

    # Parse R2 epoch labels ('1/3', '2/4' = correct; '1/4', '2/3' = commission; '1'/'2' = no response in 1.2s window)
    n_tot = len(loaded.epoch_event_labels)
    n_cor = sum(1 for lb in loaded.epoch_event_labels if lb in ("1/3", "2/4"))
    n_com = sum(1 for lb in loaded.epoch_event_labels if lb in ("1/4", "2/3"))
    n_noresp = sum(1 for lb in loaded.epoch_event_labels if lb in ("1", "2"))
    n_paired = n_cor + n_com

    behavioral_features: dict[str, float | None] = {
        "n_stimuli": float(n_tot),
        "n_paired": float(n_paired),
        "accuracy": round(n_cor / n_tot, 4) if n_tot > 0 else None,
        "paired_accuracy": round(n_cor / n_paired, 4) if n_paired > 0 else None,
        "omission_rate": round(n_noresp / n_tot, 4) if n_tot > 0 else None,
        "commission_rate": round(n_com / n_tot, 4) if n_tot > 0 else None,
    }

    qc_score = round(
        max(0.0, min(100.0, 100.0 * (0.45 * (1.0 - bad_ratio) + 0.35 * clean_ratio + 0.20 * min(1.0, n_clean / 15.0)))),
        1,
    )
    qc_grade = "low" if (bad_ratio >= 0.25 or clean_ratio < 0.50 or n_clean < 6) else (
        "moderate" if (bad_ratio >= 0.10 or n_clean < 12) else "high"
    )
    qc_summary = {
        "overall_quality_score": qc_score,
        "reliability_grade": qc_grade,
        "n_scalp_channels": len(scalp_names),
        "bad_channels": bad_channels,
        "bad_channel_ratio": round(bad_ratio, 4),
        "n_total_2s_segments": n_tot,
        "n_clean_2s_segments": n_clean,
        "clean_segment_ratio": round(clean_ratio, 4),
        "n_boundaries": 0,
        "boundaries_per_min": 0.0,
        "n_clean_stim_epochs": n_clean,
        "estimated_snr_db": est_snr_db,
        "region_qc": region_qc,
    }

    ep_pooling_cache: dict[str, Any] = {"sfreq": sfreq, "erp_pre_samples": pre_s, "min_p300_trials": 10}
    if n_clean > 0 and parietal_idx:
        ep_pooling_cache["parietal_erp_trials"] = np.mean(bl_corrected[:, parietal_idx, :], axis=1).astype(np.float32)

    return SlowPathResult(
        subject_id=subject_id,
        filename=loaded.filename,
        task=task,
        duration_sec=loaded.duration_sec,
        sfreq=sfreq,
        qc=qc_summary,
        eeg_features=eeg_features,
        behavioral_features=behavioral_features,
        feature_gates=gates,
        plot_payload={"band_rel_per_channel": band_rel_per_ch, "good_channels": good_names, **erp_plot},
        pooling_cache=ep_pooling_cache,
    )


def analyze_file_slow_path(file_path: str | Path, subject_id: str, task: str = "R3") -> SlowPathResult:
    """Unified entry point analyzing any .edf or .set file (continuous or epoched) for Rest/R1/R2/R3."""
    bnd_code = {"R3": 9, "R2": 5, "R1": 3}.get(task)
    loaded = load_eeg_recording(file_path, boundary_int_code=bnd_code)
    if loaded.is_epoched:
        return analyze_epoched_r2_recording(loaded, subject_id=subject_id, task=task)
    assert loaded.data_uv is not None
    return analyze_recording_slow_path(
        raw_uv=loaded.data_uv,
        ch_names=loaded.ch_names,
        sfreq=loaded.sfreq,
        events=loaded.events,
        subject_id=subject_id,
        filename=loaded.filename,
        task=task,
    )


def analyze_edf_slow_path(edf_path: str | Path, subject_id: str, task: str = "R3") -> SlowPathResult:
    """Backward-compatible wrapper around analyze_file_slow_path."""
    return analyze_file_slow_path(edf_path, subject_id=subject_id, task=task)
