"""Empirical event annotation & behavioral pairing validator for R3 / R2 / R1 EDF files."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.data_io.edf_inspector import EDFEvent, inspect_edf


@dataclass
class TrialRecord:
    trial_idx: int
    stim_label: int
    stim_onset_sec: float
    resp_label: int | None
    resp_onset_sec: float | None
    rt_sec: float | None
    outcome: str  # "correct", "commission_error", "omission_error", "premature"
    boundary_between: bool = False


@dataclass
class BehavioralSummary:
    filename: str
    task: str
    n_stimuli: int
    n_responses: int
    n_boundaries: int
    n_paired: int
    n_correct: int
    n_commission_error: int
    n_omission_error: int
    n_premature: int
    n_orphan_responses: int
    n_boundary_between_pair: int
    accuracy: float | None
    paired_accuracy: float | None
    omission_rate: float | None
    commission_rate: float | None
    rt_median_sec: float | None
    rt_mean_sec: float | None
    rt_std_sec: float | None
    rt_cv: float | None
    rt_iqr_sec: float | None
    ies_sec: float | None
    rt_drift_sec: float | None
    acc_drift: float | None
    median_isi_sec: float | None
    pair_matrix: dict[str, int] = field(default_factory=dict)
    trials: list[TrialRecord] = field(default_factory=list)


def validate_paired_task_events(
    events: list[EDFEvent],
    filename: str,
    task: str,
    stim_labels: set[int],
    resp_labels: set[int],
    correct_map: dict[int, int],
    boundary_labels: set[int],
    rt_min_sec: float = 0.15,
    rt_max_sec: float = 4.5,
) -> BehavioralSummary:
    """Pair stimulus events with subsequent response events and compute behavioral metrics."""
    int_events = [e for e in events if e.label_int is not None]
    stim_events = [e for e in int_events if e.label_int in stim_labels]
    resp_events = [e for e in int_events if e.label_int in resp_labels]
    boundary_events = [e for e in int_events if e.label_int in boundary_labels]

    trials: list[TrialRecord] = []
    pair_counter: Counter[str] = Counter()
    used_resp_indices: set[int] = set()
    n_boundary_between = 0

    # Walk chronological events: maintain current open stimulus
    current_stim: EDFEvent | None = None
    saw_boundary_since_stim = False
    trial_idx = 0

    # Index responses by position in int_events to count orphans accurately
    for idx, ev in enumerate(int_events):
        lbl = ev.label_int
        assert lbl is not None

        if lbl in boundary_labels:
            if current_stim is not None:
                saw_boundary_since_stim = True
            continue

        if lbl in stim_labels:
            # Close any previous unanswered stimulus as omission
            if current_stim is not None:
                trials.append(
                    TrialRecord(
                        trial_idx=trial_idx,
                        stim_label=current_stim.label_int,  # type: ignore[arg-type]
                        stim_onset_sec=current_stim.onset_sec,
                        resp_label=None,
                        resp_onset_sec=None,
                        rt_sec=None,
                        outcome="omission_error",
                        boundary_between=saw_boundary_since_stim,
                    )
                )
                trial_idx += 1
            current_stim = ev
            saw_boundary_since_stim = False
            continue

        if lbl in resp_labels:
            if current_stim is None:
                # Response without an open stimulus -> orphan
                continue

            rt = ev.onset_sec - current_stim.onset_sec
            if rt > rt_max_sec:
                # Too late to belong to current stimulus -> close stimulus as omission, leave response orphan
                trials.append(
                    TrialRecord(
                        trial_idx=trial_idx,
                        stim_label=current_stim.label_int,  # type: ignore[arg-type]
                        stim_onset_sec=current_stim.onset_sec,
                        resp_label=None,
                        resp_onset_sec=None,
                        rt_sec=None,
                        outcome="omission_error",
                        boundary_between=saw_boundary_since_stim,
                    )
                )
                trial_idx += 1
                current_stim = None
                saw_boundary_since_stim = False
                continue

            used_resp_indices.add(idx)
            s_lbl = current_stim.label_int
            assert s_lbl is not None
            pair_counter[f"{s_lbl}->{lbl}"] += 1
            if saw_boundary_since_stim:
                n_boundary_between += 1

            if rt < rt_min_sec:
                outcome = "premature"
            elif correct_map.get(s_lbl) == lbl:
                outcome = "correct"
            else:
                outcome = "commission_error"

            trials.append(
                TrialRecord(
                    trial_idx=trial_idx,
                    stim_label=s_lbl,
                    stim_onset_sec=current_stim.onset_sec,
                    resp_label=lbl,
                    resp_onset_sec=ev.onset_sec,
                    rt_sec=rt,
                    outcome=outcome,
                    boundary_between=saw_boundary_since_stim,
                )
            )
            trial_idx += 1
            current_stim = None
            saw_boundary_since_stim = False

    # Close trailing open stimulus
    if current_stim is not None:
        trials.append(
            TrialRecord(
                trial_idx=trial_idx,
                stim_label=current_stim.label_int,  # type: ignore[arg-type]
                stim_onset_sec=current_stim.onset_sec,
                resp_label=None,
                resp_onset_sec=None,
                rt_sec=None,
                outcome="omission_error",
                boundary_between=saw_boundary_since_stim,
            )
        )

    resp_positions = {i for i, e in enumerate(int_events) if e.label_int in resp_labels}
    n_orphan = len(resp_positions - used_resp_indices)

    n_stim = len(stim_events)
    n_correct = sum(1 for t in trials if t.outcome == "correct")
    n_comm = sum(1 for t in trials if t.outcome == "commission_error")
    n_omit = sum(1 for t in trials if t.outcome == "omission_error")
    n_prem = sum(1 for t in trials if t.outcome == "premature")
    n_paired = n_correct + n_comm + n_prem

    valid_rts = [t.rt_sec for t in trials if t.rt_sec is not None and t.outcome in ("correct", "commission_error")]
    correct_rts = [t.rt_sec for t in trials if t.rt_sec is not None and t.outcome == "correct"]
    rt_arr = np.array(correct_rts if len(correct_rts) >= 3 else valid_rts, dtype=float)

    rt_median = float(np.median(rt_arr)) if len(rt_arr) > 0 else None
    rt_mean = float(np.mean(rt_arr)) if len(rt_arr) > 0 else None
    rt_std = float(np.std(rt_arr, ddof=1)) if len(rt_arr) >= 2 else None
    rt_cv = float(rt_std / rt_mean) if (rt_std is not None and rt_mean and rt_mean > 0) else None
    rt_iqr = float(np.percentile(rt_arr, 75) - np.percentile(rt_arr, 25)) if len(rt_arr) >= 4 else None

    accuracy = (n_correct / n_stim) if n_stim > 0 else None
    paired_accuracy = (n_correct / (n_correct + n_comm)) if (n_correct + n_comm) > 0 else None
    omission_rate = (n_omit / n_stim) if n_stim > 0 else None
    commission_rate = (n_comm / n_stim) if n_stim > 0 else None
    ies = (rt_median / accuracy) if (rt_median is not None and accuracy and accuracy > 0.05) else None

    # Half-session drift (first half vs second half of trials)
    rt_drift: float | None = None
    acc_drift: float | None = None
    if len(trials) >= 8:
        mid = len(trials) // 2
        h1, h2 = trials[:mid], trials[mid:]
        h1_rts = [t.rt_sec for t in h1 if t.rt_sec is not None and t.outcome in ("correct", "commission_error")]
        h2_rts = [t.rt_sec for t in h2 if t.rt_sec is not None and t.outcome in ("correct", "commission_error")]
        if len(h1_rts) >= 2 and len(h2_rts) >= 2:
            rt_drift = float(np.median(h2_rts) - np.median(h1_rts))
        h1_acc = sum(1 for t in h1 if t.outcome == "correct") / len(h1)
        h2_acc = sum(1 for t in h2 if t.outcome == "correct") / len(h2)
        acc_drift = float(h2_acc - h1_acc)

    # Inter-stimulus interval median
    stim_onsets = np.array([e.onset_sec for e in stim_events], dtype=float)
    median_isi = float(np.median(np.diff(stim_onsets))) if len(stim_onsets) >= 2 else None

    return BehavioralSummary(
        filename=filename,
        task=task,
        n_stimuli=n_stim,
        n_responses=len(resp_events),
        n_boundaries=len(boundary_events),
        n_paired=n_paired,
        n_correct=n_correct,
        n_commission_error=n_comm,
        n_omission_error=n_omit,
        n_premature=n_prem,
        n_orphan_responses=n_orphan,
        n_boundary_between_pair=n_boundary_between,
        accuracy=round(accuracy, 4) if accuracy is not None else None,
        paired_accuracy=round(paired_accuracy, 4) if paired_accuracy is not None else None,
        omission_rate=round(omission_rate, 4) if omission_rate is not None else None,
        commission_rate=round(commission_rate, 4) if commission_rate is not None else None,
        rt_median_sec=round(rt_median, 4) if rt_median is not None else None,
        rt_mean_sec=round(rt_mean, 4) if rt_mean is not None else None,
        rt_std_sec=round(rt_std, 4) if rt_std is not None else None,
        rt_cv=round(rt_cv, 4) if rt_cv is not None else None,
        rt_iqr_sec=round(rt_iqr, 4) if rt_iqr is not None else None,
        ies_sec=round(ies, 4) if ies is not None else None,
        rt_drift_sec=round(rt_drift, 4) if rt_drift is not None else None,
        acc_drift=round(acc_drift, 4) if acc_drift is not None else None,
        median_isi_sec=round(median_isi, 3) if median_isi is not None else None,
        pair_matrix=dict(sorted(pair_counter.items())),
        trials=trials,
    )


def validate_edf_behavior(edf_path: str | Path, task: str) -> BehavioralSummary:
    """Load annotations from an EDF file and run task-specific event validation."""
    insp = inspect_edf(edf_path, compute_signal_stats=False)
    fname = Path(edf_path).name
    if task == "R3":
        return validate_paired_task_events(
            events=insp.events,
            filename=fname,
            task="R3",
            stim_labels={1, 2, 3, 4},
            resp_labels={5, 6, 7, 8},
            correct_map={1: 5, 2: 6, 3: 7, 4: 8},
            boundary_labels={9},
        )
    if task == "R2":
        return validate_paired_task_events(
            events=insp.events,
            filename=fname,
            task="R2",
            stim_labels={1, 2},
            resp_labels={3, 4},
            correct_map={1: 3, 2: 4},
            boundary_labels={5},
        )
    # R1 or non-response task: only count stimuli and ISIs
    return validate_paired_task_events(
        events=insp.events,
        filename=fname,
        task=task,
        stim_labels={1, 2},
        resp_labels=set(),
        correct_map={},
        boundary_labels={3},
    )
