"""Subject-level leak-free dataset splitter for Normative Reference vs Hold-out Test sets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


def create_subject_level_split(
    manifest_df: pd.DataFrame,
    behavior_df: pd.DataFrame | None = None,
    buckets: tuple[str, ...] = ("raw/R3-TD", "raw/R3-ASD"),
    resolved_task: str = "R3",
    test_ratio: float = 0.30,
    min_stimuli: int = 15,
    seed: int = 42,
) -> dict[str, Any]:
    """Create a reproducible, stratified, subject-level train/test split with zero subject leakage."""
    sub = manifest_df[
        manifest_df["bucket"].isin(buckets)
        & (manifest_df["resolved_task"] == resolved_task)
        & (~manifest_df["is_duplicate_copy"])
    ].copy()

    if behavior_df is not None and not behavior_df.empty:
        sub = sub.merge(
            behavior_df[["record_id", "n_stimuli", "n_paired", "accuracy", "omission_rate", "rt_median_sec"]],
            on="record_id",
            how="left",
        )
        sub["meets_trial_gate"] = sub["n_stimuli"].fillna(0) >= min_stimuli
    else:
        sub["meets_trial_gate"] = True

    sub["eligible_for_benchmark"] = sub["usable_basic"] & sub["meets_trial_gate"]

    eligible = sub[sub["eligible_for_benchmark"]].copy()
    excluded = sub[~sub["eligible_for_benchmark"]].copy()

    rng = np.random.default_rng(seed)
    train_subjects: list[str] = []
    test_subjects: list[str] = []
    group_counts: dict[str, dict[str, int]] = {}

    for grp in sorted(eligible["group"].unique()):
        grp_df = eligible[eligible["group"] == grp]
        # Sort subjects deterministically before seeded shuffle
        unique_subjs = sorted(grp_df["subject_id"].unique().tolist())
        shuffled = list(unique_subjs)
        rng.shuffle(shuffled)

        n_total = len(shuffled)
        n_test = max(1, int(round(n_total * test_ratio))) if n_total >= 3 else 0
        grp_test = sorted(shuffled[:n_test])
        grp_train = sorted(shuffled[n_test:])

        train_subjects.extend(grp_train)
        test_subjects.extend(grp_test)
        group_counts[grp] = {
            "total_subjects": n_total,
            "train_subjects": len(grp_train),
            "test_subjects": len(grp_test),
            "train_files": int(grp_df["subject_id"].isin(grp_train).sum()),
            "test_files": int(grp_df["subject_id"].isin(grp_test).sum()),
        }

    # Strict leak-free invariant
    assert set(train_subjects).isdisjoint(set(test_subjects)), "Subject leakage detected!"

    train_records = eligible[eligible["subject_id"].isin(train_subjects)][
        ["record_id", "bucket", "group", "subject_id", "filename", "duration_sec"]
    ].to_dict(orient="records")
    test_records = eligible[eligible["subject_id"].isin(test_subjects)][
        ["record_id", "bucket", "group", "subject_id", "filename", "duration_sec"]
    ].to_dict(orient="records")
    excluded_records = excluded[
        ["record_id", "bucket", "group", "subject_id", "filename", "duration_sec", "quality_flags"]
    ].to_dict(orient="records")

    return {
        "split_name": f"{resolved_task}_primary_subject_split",
        "seed": seed,
        "test_ratio_target": test_ratio,
        "min_stimuli_gate": min_stimuli,
        "buckets": list(buckets),
        "resolved_task": resolved_task,
        "summary_by_group": group_counts,
        "normative_train_subjects": sorted(train_subjects),
        "holdout_test_subjects": sorted(test_subjects),
        "normative_train_records": train_records,
        "holdout_test_records": test_records,
        "excluded_records": excluded_records,
    }


def save_split_json(split_obj: dict[str, Any], out_path: str | Path) -> None:
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(split_obj, ensure_ascii=False, indent=2), encoding="utf-8")
