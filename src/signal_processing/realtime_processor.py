"""Fast-path real-time EEG processor: causal filtering, sliding-window QC, and live attention curve."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import butter, iirnotch, sosfilt, sosfilt_zi, tf2sos, welch

from src.data_io.edf_inspector import EDFEvent
from src.data_io.stream_source import StreamChunk


FRONTAL_CENTRAL_CHS = ("Fz", "F3", "F4", "Cz")
OCCIPITAL_PARIETAL_CHS = ("O1", "O2", "P3", "P4", "Pz")


@dataclass
class RealtimeSnapshot:
    """Real-time state emitted every step window while the child is playing."""

    timestamp_sec: float
    processing_latency_ms: float
    signal_quality_score: float  # 0..100
    bad_channels_now: list[str]
    artifact_window: bool
    frontal_tbr: float | None
    occipital_alpha_rel: float | None
    attention_index: float | None  # 0..100 normalized live engagement proxy
    trials_seen: int
    trials_correct: int
    live_accuracy: float | None
    last_rt_sec: float | None
    recent_events: list[dict[str, Any]] = field(default_factory=list)


class FastPathProcessor:
    """Causal chunk-by-chunk EEG processor suitable for live acquisition and 300 Hz replay."""

    def __init__(
        self,
        sfreq: float,
        ch_names: list[str],
        task: str = "R3",
        window_sec: float = 2.0,
        step_sec: float = 0.5,
        artifact_threshold_uv: float = 200.0,
    ) -> None:
        self.sfreq = float(sfreq)
        self.ch_names = list(ch_names)
        self.n_channels = len(self.ch_names)
        self.task = task
        self.window_samples = int(round(window_sec * self.sfreq))
        self.step_samples = max(1, int(round(step_sec * self.sfreq)))
        self.artifact_threshold_uv = float(artifact_threshold_uv)

        # Causal SOS IIR filters: 1-40 Hz bandpass + 50 Hz notch
        self._bp_sos = butter(4, [1.0 / (0.5 * self.sfreq), 40.0 / (0.5 * self.sfreq)], btype="bandpass", output="sos")
        b_notch, a_notch = iirnotch(50.0, 30.0, fs=self.sfreq)
        self._notch_sos = tf2sos(b_notch, a_notch)

        self._bp_zi: np.ndarray | None = None
        self._notch_zi: np.ndarray | None = None

        # Sliding ring buffer of causally filtered EEG
        self._ring = np.zeros((self.n_channels, self.window_samples), dtype=np.float64)
        self._samples_received = 0
        self._samples_since_emit = 0

        # Channel index helpers
        self._fc_idx = [i for i, c in enumerate(self.ch_names) if c in FRONTAL_CENTRAL_CHS]
        self._op_idx = [i for i, c in enumerate(self.ch_names) if c in OCCIPITAL_PARIETAL_CHS]

        # Live behavioral tracker
        if task == "R3":
            self._stim_labels = {1, 2, 3, 4}
            self._resp_labels = {5, 6, 7, 8}
            self._correct_map = {1: 5, 2: 6, 3: 7, 4: 8}
        elif task == "R2":
            self._stim_labels = {1, 2}
            self._resp_labels = {3, 4}
            self._correct_map = {1: 3, 2: 4}
        else:
            self._stim_labels = {1, 2}
            self._resp_labels = set()
            self._correct_map = {}

        self._open_stim: EDFEvent | None = None
        self._trials_seen = 0
        self._trials_correct = 0
        self._last_rt_sec: float | None = None

        # Accumulators for post-game slow-path handoff and telemetry
        self._raw_chunks: list[np.ndarray] = []
        self._all_events: list[EDFEvent] = []
        self.snapshots: list[RealtimeSnapshot] = []
        self.chunk_latencies_ms: list[float] = []

    def _init_filter_states(self, first_sample: np.ndarray) -> None:
        bp_zi_1d = sosfilt_zi(self._bp_sos)  # (n_sections, 2)
        notch_zi_1d = sosfilt_zi(self._notch_sos)
        self._bp_zi = np.einsum("ij,k->kij", bp_zi_1d, first_sample)
        self._notch_zi = np.zeros((self.n_channels, notch_zi_1d.shape[0], 2), dtype=np.float64)

    def _causal_filter_chunk(self, data_uv: np.ndarray) -> np.ndarray:
        if self._bp_zi is None or self._notch_zi is None:
            self._init_filter_states(data_uv[:, 0])
        assert self._bp_zi is not None and self._notch_zi is not None

        out = np.empty_like(data_uv, dtype=np.float64)
        for ch in range(self.n_channels):
            y, self._bp_zi[ch] = sosfilt(self._bp_sos, data_uv[ch], zi=self._bp_zi[ch])
            y, self._notch_zi[ch] = sosfilt(self._notch_sos, y, zi=self._notch_zi[ch])
            out[ch] = y
        return out

    def _update_behavior_events(self, events: list[EDFEvent]) -> list[dict[str, Any]]:
        recent: list[dict[str, Any]] = []
        for ev in events:
            self._all_events.append(ev)
            lbl = ev.label_int
            recent.append({"onset_sec": round(ev.onset_sec, 3), "label": lbl if lbl is not None else ev.label_raw})
            if lbl is None:
                continue
            if lbl in self._stim_labels:
                if self._open_stim is not None:
                    self._trials_seen += 1  # previous unanswered -> omission
                self._open_stim = ev
            elif lbl in self._resp_labels and self._open_stim is not None:
                rt = ev.onset_sec - self._open_stim.onset_sec
                if 0.15 <= rt <= 4.5:
                    self._trials_seen += 1
                    if self._correct_map.get(self._open_stim.label_int or -1) == lbl:
                        self._trials_correct += 1
                    self._last_rt_sec = round(rt, 3)
                    self._open_stim = None
                elif rt > 4.5:
                    self._trials_seen += 1
                    self._open_stim = None
        return recent

    def process_chunk(self, chunk: StreamChunk) -> RealtimeSnapshot | None:
        """Process one incoming EEG packet causally and emit a snapshot when step threshold is reached."""
        t_start = time.perf_counter()

        self._raw_chunks.append(chunk.data_uv)
        recent_events = self._update_behavior_events(chunk.events)
        filtered = self._causal_filter_chunk(chunk.data_uv)

        n_new = filtered.shape[1]
        if n_new >= self.window_samples:
            self._ring[:] = filtered[:, -self.window_samples :]
        else:
            self._ring = np.roll(self._ring, -n_new, axis=1)
            self._ring[:, -n_new:] = filtered

        self._samples_received += n_new
        self._samples_since_emit += n_new

        snapshot: RealtimeSnapshot | None = None
        if self._samples_received >= self.window_samples and (
            self._samples_since_emit >= self.step_samples or chunk.is_final
        ):
            self._samples_since_emit = 0
            snapshot = self._compute_window_snapshot(chunk.end_time_sec, t_start, recent_events)
            self.snapshots.append(snapshot)

        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        self.chunk_latencies_ms.append(elapsed_ms)
        return snapshot

    def _compute_window_snapshot(
        self,
        timestamp_sec: float,
        t_start: float,
        recent_events: list[dict[str, Any]],
    ) -> RealtimeSnapshot:
        win = self._ring
        ch_p99 = np.percentile(np.abs(win), 99, axis=1)
        ch_std = np.std(win, axis=1)
        bad_mask = (ch_p99 > self.artifact_threshold_uv) | (ch_std < 0.5)
        bad_chs = [self.ch_names[i] for i, is_bad in enumerate(bad_mask) if is_bad]
        bad_frac = float(np.mean(bad_mask))
        artifact_win = bad_frac > 0.25

        # Live quality score (0..100)
        quality_score = round(max(0.0, min(100.0, 100.0 * (1.0 - bad_frac * 1.4))), 1)

        frontal_tbr: float | None = None
        occ_alpha_rel: float | None = None
        attn_index: float | None = None

        good_fc = [i for i in self._fc_idx if not bad_mask[i]]
        good_op = [i for i in self._op_idx if not bad_mask[i]]

        if good_fc or good_op:
            nperseg = min(int(self.sfreq * 2), win.shape[1])
            freqs, psd = welch(win, fs=self.sfreq, nperseg=nperseg, axis=1)
            total_m = (freqs >= 1.0) & (freqs <= 40.0)
            theta_m = (freqs >= 4.0) & (freqs < 8.0)
            alpha_m = (freqs >= 8.0) & (freqs < 13.0)
            beta_m = (freqs >= 13.0) & (freqs <= 30.0)

            if good_fc:
                th = np.sum(psd[good_fc][:, theta_m], axis=1)
                be = np.sum(psd[good_fc][:, beta_m], axis=1) + 1e-12
                frontal_tbr = round(float(np.median(th / be)), 4)

            if good_op:
                al = np.sum(psd[good_op][:, alpha_m], axis=1)
                tot = np.sum(psd[good_op][:, total_m], axis=1) + 1e-12
                occ_alpha_rel = round(float(np.median(al / tot)), 4)

            # Bounded interpretable live engagement proxy (higher when TBR & occipital idling alpha are lower)
            if frontal_tbr is not None:
                log_tbr = float(np.log1p(max(0.0, frontal_tbr)))
                score_tbr = max(0.0, min(100.0, 100.0 - 38.0 * log_tbr))
                if occ_alpha_rel is not None:
                    score_alpha = max(0.0, min(100.0, 100.0 * (1.0 - 1.5 * occ_alpha_rel)))
                    attn_index = round(0.65 * score_tbr + 0.35 * score_alpha, 1)
                else:
                    attn_index = round(score_tbr, 1)

        live_acc = round(self._trials_correct / self._trials_seen, 4) if self._trials_seen > 0 else None
        latency_ms = round((time.perf_counter() - t_start) * 1000.0, 3)

        return RealtimeSnapshot(
            timestamp_sec=round(timestamp_sec, 2),
            processing_latency_ms=latency_ms,
            signal_quality_score=quality_score,
            bad_channels_now=bad_chs,
            artifact_window=artifact_win,
            frontal_tbr=frontal_tbr,
            occipital_alpha_rel=occ_alpha_rel,
            attention_index=attn_index,
            trials_seen=self._trials_seen,
            trials_correct=self._trials_correct,
            live_accuracy=live_acc,
            last_rt_sec=self._last_rt_sec,
            recent_events=recent_events,
        )

    def get_accumulated_recording(self) -> tuple[np.ndarray, list[EDFEvent]]:
        """Return full accumulated raw EEG array (uV) and events for post-game slow-path analysis."""
        full_uv = np.concatenate(self._raw_chunks, axis=1) if self._raw_chunks else np.empty((self.n_channels, 0))
        return full_uv, list(self._all_events)

    def get_telemetry_summary(self) -> dict[str, Any]:
        lat = np.array(self.chunk_latencies_ms, dtype=float) if self.chunk_latencies_ms else np.array([0.0])
        qual = np.array([s.signal_quality_score for s in self.snapshots], dtype=float) if self.snapshots else np.array([0.0])
        return {
            "n_chunks_processed": len(self.chunk_latencies_ms),
            "n_snapshots_emitted": len(self.snapshots),
            "chunk_latency_median_ms": round(float(np.median(lat)), 3),
            "chunk_latency_p95_ms": round(float(np.percentile(lat, 95)), 3),
            "chunk_latency_max_ms": round(float(np.max(lat)), 3),
            "mean_live_quality_score": round(float(np.mean(qual)), 2),
            "artifact_window_ratio": round(
                float(np.mean([s.artifact_window for s in self.snapshots])) if self.snapshots else 0.0, 4
            ),
        }
