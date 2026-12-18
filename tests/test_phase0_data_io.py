"""Phase 0 unit & integration tests for data governance, event pairing, and leak-free splits."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data_io.edf_inspector import EDFEvent
from src.data_io.event_validator import validate_paired_task_events
from src.data_io.manifest import parse_filename_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PHASE0_DIR = PROJECT_ROOT / "outputs" / "phase0"


def test_filename_subject_id_normalization() -> None:
    # Same ASD subject across different dates must share subject_id
    m1 = parse_filename_metadata("241125-ASD1-R3.edf", "raw/R3-ASD")
    m2 = parse_filename_metadata("241128-ASD1-R3.edf", "raw/R3-ASD")
    assert m1["subject_id"] == m2["subject_id"] == "ASD_01"

    # Same TD subject on same date with repeat suffix must share subject_id
    t1 = parse_filename_metadata("241107-T1-R3_.edf", "raw/R3-TD")
    t2 = parse_filename_metadata("241107-T1-R3-2_.edf", "raw/R3-TD")
    assert t1["subject_id"] == t2["subject_id"] == "TD_241107_T1"

    # TD subjects on different dates must remain distinct
    t3 = parse_filename_metadata("241028-T1-R3.edf", "raw/R3-TD")
    t4 = parse_filename_metadata("241030-T1-R3.edf", "raw/R3-TD")
    assert t3["subject_id"] != t4["subject_id"]


def test_event_pairing_synthetic_r3() -> None:
    events = [
        # Trial 0: correct 1 -> 5 (RT=1.0s)
        EDFEvent(10.0, 0.0, "1", 1),
        EDFEvent(11.0, 0.0, "5", 5),
        # Boundary between trials
        EDFEvent(13.0, 0.0, "9", 9),
        # Trial 1: commission error 2 -> 7 (RT=1.5s)
        EDFEvent(15.0, 0.0, "2", 2),
        EDFEvent(16.5, 0.0, "7", 7),
        # Trial 2: omission (stimulus 3 with no response before next stimulus)
        EDFEvent(20.0, 0.0, "3", 3),
        # Trial 3: premature response 4 -> 8 (RT=0.05s)
        EDFEvent(25.0, 0.0, "4", 4),
        EDFEvent(25.05, 0.0, "8", 8),
        # Orphan response with no stimulus
        EDFEvent(28.0, 0.0, "6", 6),
    ]
    res = validate_paired_task_events(
        events=events,
        filename="synthetic.edf",
        task="R3",
        stim_labels={1, 2, 3, 4},
        resp_labels={5, 6, 7, 8},
        correct_map={1: 5, 2: 6, 3: 7, 4: 8},
        boundary_labels={9},
    )
    assert res.n_stimuli == 4
    assert res.n_correct == 1
    assert res.n_commission_error == 1
    assert res.n_omission_error == 1
    assert res.n_premature == 1
    assert res.n_orphan_responses == 1
    assert res.accuracy == 0.25
    assert res.omission_rate == 0.25
    assert res.commission_rate == 0.25
    assert res.rt_median_sec == 1.25  # median of valid RTs [1.0, 1.5] when correct_rts < 3
    assert res.pair_matrix == {"1->5": 1, "2->7": 1, "4->8": 1}


def test_phase0_outputs_exist_and_leak_free() -> None:
    manifest_path = PHASE0_DIR / "dataset_manifest.csv"
    beh_path = PHASE0_DIR / "behavior_validation.csv"
    rec_path = PHASE0_DIR / "stats_reconciliation.json"
    split_path = PHASE0_DIR / "subject_splits.json"

    for p in (manifest_path, beh_path, rec_path, split_path):
        assert p.exists(), f"Missing Phase 0 output: {p}"

    df = pd.read_csv(manifest_path)
    # Verify filename-vs-label mismatch caught for 241128-ASD4-R1.edf
    row_asd4 = df[df["filename"] == "241128-ASD4-R1.edf"]
    assert len(row_asd4) == 1
    assert bool(row_asd4.iloc[0]["task_name_mismatch"]) is True
    assert row_asd4.iloc[0]["resolved_task"] == "R3"

    # Verify stats reconciliation fixed ASD25 typo and detected 10 missing TD files
    rec = json.loads(rec_path.read_text(encoding="utf-8"))
    assert rec["raw/R3-ASD"]["corrected_typos"].get("24120-ASD25-R3.edf") == "241205-ASD25-R3.edf"
    assert len(rec["raw/R3-TD"]["missing_on_disk"]) == 10

    # Verify strict zero subject leakage in train/test split
    split = json.loads(split_path.read_text(encoding="utf-8"))
    train_subjs = set(split["normative_train_subjects"])
    test_subjs = set(split["holdout_test_subjects"])
    assert len(train_subjs) > 0 and len(test_subjs) > 0
    assert train_subjs.isdisjoint(test_subjs), "Subject leakage between train and test!"
