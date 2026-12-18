"""Real-time and simulated EEG streaming sources (unified interface for live hardware and EDF replay)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import mne
import numpy as np

from src.data_io.edf_inspector import EDFEvent, NON_EEG_NAMES, _parse_int_label


@dataclass
class StreamChunk:
    """One chunk of multichannel EEG data plus any trigger events arriving within this chunk."""

    chunk_idx: int
    start_sample: int
    end_sample: int
    start_time_sec: float
    end_time_sec: float
    sfreq: float
    ch_names: list[str]
    data_uv: np.ndarray  # shape: (n_channels, n_samples) in microvolts
    events: list[EDFEvent] = field(default_factory=list)
    is_final: bool = False


class EEGStreamSource(ABC):
    """Abstract streaming interface decoupled from hardware (EDF simulator / Neuracle / LSL)."""

    @property
    @abstractmethod
    def sfreq(self) -> float: ...

    @property
    @abstractmethod
    def ch_names(self) -> list[str]: ...

    @abstractmethod
    def stream_chunks(self) -> Iterator[StreamChunk]: ...


class EDFStreamSimulator(EEGStreamSource):
    """Replays an EDF/EDF+ recording packet-by-packet at 300 Hz to emulate live game acquisition."""

    def __init__(
        self,
        edf_path: str | Path,
        chunk_duration_sec: float = 0.25,
        realtime_factor: float = 0.0,
    ) -> None:
        self.edf_path = Path(edf_path)
        self.chunk_duration_sec = float(chunk_duration_sec)
        self.realtime_factor = float(realtime_factor)

        raw = mne.io.read_raw_edf(str(self.edf_path), preload=True, verbose="ERROR")
        self._sfreq = float(raw.info["sfreq"])
        self._ch_names = [c for c in raw.ch_names if c not in NON_EEG_NAMES]
        self._data_uv = raw.get_data(picks=self._ch_names) * 1e6
        self._n_samples = int(self._data_uv.shape[1])

        events: list[EDFEvent] = []
        for onset, dur, desc in zip(
            raw.annotations.onset, raw.annotations.duration, raw.annotations.description
        ):
            desc_str = str(desc).strip()
            events.append(
                EDFEvent(
                    onset_sec=float(onset),
                    duration_sec=float(dur),
                    label_raw=desc_str,
                    label_int=_parse_int_label(desc_str),
                )
            )
        events.sort(key=lambda e: e.onset_sec)
        self._events = events

    @property
    def sfreq(self) -> float:
        return self._sfreq

    @property
    def ch_names(self) -> list[str]:
        return list(self._ch_names)

    @property
    def total_duration_sec(self) -> float:
        return self._n_samples / self._sfreq if self._sfreq > 0 else 0.0

    def stream_chunks(self) -> Iterator[StreamChunk]:
        chunk_samples = max(1, int(round(self.chunk_duration_sec * self._sfreq)))
        ev_ptr = 0
        n_ev = len(self._events)
        chunk_idx = 0

        for start in range(0, self._n_samples, chunk_samples):
            end = min(start + chunk_samples, self._n_samples)
            t0 = start / self._sfreq
            t1 = end / self._sfreq
            is_final = end >= self._n_samples

            chunk_events: list[EDFEvent] = []
            while ev_ptr < n_ev:
                ev = self._events[ev_ptr]
                if ev.onset_sec < t1 or (is_final and ev.onset_sec <= t1 + 1e-6):
                    chunk_events.append(ev)
                    ev_ptr += 1
                else:
                    break

            if self.realtime_factor > 0.0:
                time.sleep((t1 - t0) * self.realtime_factor)

            yield StreamChunk(
                chunk_idx=chunk_idx,
                start_sample=start,
                end_sample=end,
                start_time_sec=t0,
                end_time_sec=t1,
                sfreq=self._sfreq,
                ch_names=self.ch_names,
                data_uv=self._data_uv[:, start:end].copy(),
                events=chunk_events,
                is_final=is_final,
            )
            chunk_idx += 1


class LiveHardwareStreamAdapter(EEGStreamSource):
    """Placeholder interface for Phase 4+ Neuracle / LSL live hardware streaming integration."""

    def __init__(self, device_name: str = "Neuracle", sfreq: float = 300.0, ch_names: list[str] | None = None) -> None:
        self.device_name = device_name
        self._sfreq = sfreq
        self._ch_names = ch_names or []

    @property
    def sfreq(self) -> float:
        return self._sfreq

    @property
    def ch_names(self) -> list[str]:
        return list(self._ch_names)

    def stream_chunks(self) -> Iterator[StreamChunk]:  # pragma: no cover - hardware hook
        raise NotImplementedError(
            f"Live hardware adapter ({self.device_name}) requires connected amplifier/LSL stream."
        )
