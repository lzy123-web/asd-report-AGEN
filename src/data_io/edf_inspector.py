"""Fast EDF/EDF+ header, annotation, and signal-level diagnostic inspector."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mne
import numpy as np
from scipy.signal import butter, filtfilt, welch


NON_EEG_NAMES = {"Status", "EDF Annotations"}


@dataclass
class EDFEvent:
    onset_sec: float
    duration_sec: float
    label_raw: str
    label_int: int | None


@dataclass
class EDFInspectionResult:
    path: str
    n_channels: int
    eeg_channels: list[str]
    has_status: bool
    has_annotations_channel: bool
    sfreq: float
    duration_sec: float
    n_samples: int
    meas_date: str | None
    events: list[EDFEvent] = field(default_factory=list)
    label_counts: dict[str, int] = field(default_factory=dict)
    n_events_total: int = 0
    # Optional signal diagnostics (populated when compute_signal_stats=True)
    median_abs_uv: float | None = None
    p99_abs_uv: float | None = None
    dc_offset_median_uv: float | None = None
    power_50hz_ratio: float | None = None
    power_lowfreq_ratio: float | None = None
    high_amp_channel_count: int | None = None
    flat_channel_count: int | None = None
    error: str | None = None


def _parse_int_label(desc: str) -> int | None:
    s = desc.strip()
    if s.isdigit():
        return int(s)
    # Handle forms like "1.0" or "Stim 1" conservatively: only exact numeric strings
    try:
        val = float(s)
        if val.is_integer():
            return int(val)
    except ValueError:
        pass
    return None


def inspect_edf(path: str | Path, compute_signal_stats: bool = False) -> EDFInspectionResult:
    """Inspect an EDF/EDF+ file using MNE without modifying the file."""
    p = Path(path)
    try:
        raw = mne.io.read_raw_edf(str(p), preload=compute_signal_stats, verbose="ERROR")
    except Exception as exc:  # pragma: no cover - defensive
        return EDFInspectionResult(
            path=str(p),
            n_channels=0,
            eeg_channels=[],
            has_status=False,
            has_annotations_channel=False,
            sfreq=0.0,
            duration_sec=0.0,
            n_samples=0,
            meas_date=None,
            error=str(exc),
        )

    ch_names = list(raw.ch_names)
    eeg_channels = [c for c in ch_names if c not in NON_EEG_NAMES]
    has_status = "Status" in ch_names
    sfreq = float(raw.info["sfreq"])
    n_samples = int(raw.n_times)
    duration_sec = n_samples / sfreq if sfreq > 0 else 0.0
    meas_date = str(raw.info["meas_date"]) if raw.info.get("meas_date") is not None else None

    events: list[EDFEvent] = []
    counts: Counter[str] = Counter()
    for onset, dur, desc in zip(
        raw.annotations.onset, raw.annotations.duration, raw.annotations.description
    ):
        desc_str = str(desc).strip()
        lbl_int = _parse_int_label(desc_str)
        key = str(lbl_int) if lbl_int is not None else desc_str
        counts[key] += 1
        events.append(
            EDFEvent(
                onset_sec=float(onset),
                duration_sec=float(dur),
                label_raw=desc_str,
                label_int=lbl_int,
            )
        )

    # Sort events chronologically for reliable sequence validation
    events.sort(key=lambda e: e.onset_sec)

    res = EDFInspectionResult(
        path=str(p),
        n_channels=len(ch_names),
        eeg_channels=eeg_channels,
        has_status=has_status,
        has_annotations_channel=len(events) > 0,
        sfreq=sfreq,
        duration_sec=duration_sec,
        n_samples=n_samples,
        meas_date=meas_date,
        events=events,
        label_counts=dict(sorted(counts.items(), key=lambda kv: (not kv[0].isdigit(), int(kv[0]) if kv[0].isdigit() else 0, kv[0]))),
        n_events_total=len(events),
    )

    if compute_signal_stats and eeg_channels and n_samples > int(sfreq * 2):
        # MNE stores EDF signals in Volts; convert to microvolts (uV)
        data_uv = raw.get_data(picks=eeg_channels) * 1e6
        ch_means = np.mean(data_uv, axis=1)
        ch_stds = np.std(data_uv, axis=1)
        centered = data_uv - ch_means[:, None]
        abs_centered = np.abs(centered)

        # Evaluate high-amplitude artifacts AFTER 1 Hz high-pass so slow electrode drift
        # does not falsely flag valid EEG recordings as bad channels.
        b, a = butter(4, 1.0 / (0.5 * sfreq), btype="high")
        hp_uv = filtfilt(b, a, centered, axis=1)
        abs_hp = np.abs(hp_uv)

        res.dc_offset_median_uv = float(np.median(np.abs(ch_means)))
        res.median_abs_uv = float(np.median(abs_hp))
        res.p99_abs_uv = float(np.percentile(abs_hp, 99))
        res.high_amp_channel_count = int(np.sum(np.percentile(abs_hp, 99, axis=1) > 250.0))
        res.flat_channel_count = int(np.sum(ch_stds < 0.5))

        # Welch PSD on up to first 60s for fast preprocessing/50Hz check
        seg = centered[:, : int(min(n_samples, sfreq * 60))]
        nperseg = min(int(sfreq * 2), seg.shape[1])
        freqs, psd = welch(seg, fs=sfreq, nperseg=nperseg, axis=1)
        total_mask = (freqs >= 0.5) & (freqs <= 70.0)
        line_mask = (freqs >= 48.0) & (freqs <= 52.0)
        low_mask = freqs < 1.0
        total_pow = np.sum(psd[:, total_mask], axis=1) + 1e-12
        line_pow = np.sum(psd[:, line_mask], axis=1)
        low_pow = np.sum(psd[:, low_mask], axis=1)
        res.power_50hz_ratio = float(np.median(line_pow / total_pow))
        res.power_lowfreq_ratio = float(np.median(low_pow / (total_pow + low_pow)))

    return res


def infer_task_from_labels(label_counts: dict[str, int]) -> str:
    """Infer task type solely from observed integer annotation labels."""
    int_labels = sorted(int(k) for k in label_counts if k.isdigit())
    if not int_labels:
        return "no_annotations"
    max_lbl = max(int_labels)
    if max_lbl >= 8:
        return "R3"
    if max_lbl in (4, 5):
        return "R2"
    if max_lbl in (2, 3):
        return "R1"
    return "unknown"
