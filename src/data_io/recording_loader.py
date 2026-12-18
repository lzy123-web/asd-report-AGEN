"""Unified multi-format EEG loader supporting continuous EDF/EDF+/SET and epoched EEGLAB .set/.fdt."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import mne
import numpy as np

from src.data_io.edf_inspector import EDFEvent, NON_EEG_NAMES, _parse_int_label


@dataclass
class LoadedRecording:
    path: str
    filename: str
    format: str  # "edf", "eeglab_raw", or "eeglab_epochs"
    sfreq: float
    ch_names: list[str]
    is_epoched: bool
    duration_sec: float
    # Populated for continuous recordings: shape (n_channels, n_samples) in uV
    data_uv: np.ndarray | None = None
    events: list[EDFEvent] = field(default_factory=list)
    # Populated for pre-epoched EEGLAB .set recordings: shape (n_epochs, n_channels, n_times) in uV
    epochs_uv: np.ndarray | None = None
    epoch_tmin_sec: float | None = None
    epoch_event_labels: list[str] = field(default_factory=list)


def _extract_annotations_as_events(
    raw: mne.io.BaseRaw,
    boundary_int_code: int | None = None,
) -> list[EDFEvent]:
    events: list[EDFEvent] = []
    for onset, dur, desc in zip(raw.annotations.onset, raw.annotations.duration, raw.annotations.description):
        d = str(desc).strip()
        lbl_int = _parse_int_label(d)
        if lbl_int is None and d.lower() == "boundary" and boundary_int_code is not None:
            lbl_int = boundary_int_code
        events.append(EDFEvent(float(onset), float(dur), d, lbl_int))
    events.sort(key=lambda e: e.onset_sec)
    return events


def _scale_to_uv(arr: np.ndarray) -> np.ndarray:
    """Ensure signal array is in microvolts (MNE uses Volts by default)."""
    med_abs = float(np.median(np.abs(arr))) if arr.size else 0.0
    return (arr * 1e6 if med_abs < 0.05 else arr.copy()).astype(np.float64)


def load_eeg_recording(
    file_path: str | Path,
    boundary_int_code: int | None = None,
) -> LoadedRecording:
    """Load EDF/EDF+ or EEGLAB .set (continuous or epoched) into standardized uV arrays."""
    p = Path(file_path)
    ext = p.suffix.lower()

    if ext == ".edf":
        raw = mne.io.read_raw_edf(str(p), preload=True, verbose="ERROR")
        sfreq = float(raw.info["sfreq"])
        ch_names = [c for c in raw.ch_names if c not in NON_EEG_NAMES]
        data_uv = _scale_to_uv(raw.get_data(picks=ch_names))
        events = _extract_annotations_as_events(raw, boundary_int_code=boundary_int_code)
        return LoadedRecording(
            path=str(p),
            filename=p.name,
            format="edf",
            sfreq=sfreq,
            ch_names=ch_names,
            is_epoched=False,
            duration_sec=round(data_uv.shape[1] / sfreq, 2) if sfreq > 0 else 0.0,
            data_uv=data_uv,
            events=events,
        )

    if ext == ".set":
        # Try continuous EEGLAB first; fall back seamlessly to epoched EEGLAB .set
        try:
            raw = mne.io.read_raw_eeglab(str(p), preload=True, verbose="ERROR")
            sfreq = float(raw.info["sfreq"])
            ch_names = [c for c in raw.ch_names if c not in NON_EEG_NAMES]
            data_uv = _scale_to_uv(raw.get_data(picks=ch_names))
            events = _extract_annotations_as_events(raw, boundary_int_code=boundary_int_code)
            return LoadedRecording(
                path=str(p),
                filename=p.name,
                format="eeglab_raw",
                sfreq=sfreq,
                ch_names=ch_names,
                is_epoched=False,
                duration_sec=round(data_uv.shape[1] / sfreq, 2) if sfreq > 0 else 0.0,
                data_uv=data_uv,
                events=events,
            )
        except TypeError:
            ep = mne.io.read_epochs_eeglab(str(p), verbose="ERROR")
            sfreq = float(ep.info["sfreq"])
            ch_names = [c for c in ep.ch_names if c not in NON_EEG_NAMES]
            picks = [ep.ch_names.index(c) for c in ch_names]
            epochs_uv = _scale_to_uv(ep.get_data(copy=False)[:, picks, :])
            inv_id = {v: k for k, v in ep.event_id.items()}
            labels = [inv_id.get(int(code), str(code)) for code in ep.events[:, 2]]
            total_dur = epochs_uv.shape[0] * epochs_uv.shape[2] / sfreq if sfreq > 0 else 0.0
            return LoadedRecording(
                path=str(p),
                filename=p.name,
                format="eeglab_epochs",
                sfreq=sfreq,
                ch_names=ch_names,
                is_epoched=True,
                duration_sec=round(total_dur, 2),
                epochs_uv=epochs_uv,
                epoch_tmin_sec=float(ep.tmin),
                epoch_event_labels=labels,
            )

    raise ValueError(f"Unsupported EEG file format '{ext}' for {p.name}. Expected .edf or .set.")
