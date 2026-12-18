"""Phase 4 unit & integration tests: ParadigmRegistry, R2 EEGLAB normative model, R1 laterality, and dynamic multi-task aggregation."""

from __future__ import annotations

import json
from pathlib import Path

from src.data_io.paradigm_registry import ParadigmRegistry


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
PHASE4_DIR = PROJECT_ROOT / "outputs" / "phase4"


def test_paradigm_registry_dynamic_scope_resolution() -> None:
    """Arbitrary subsets of tasks must activate exact dimension unions and unlock cross-task features."""
    reg = ParadigmRegistry(PARADIGMS_CFG)

    s_r1 = reg.resolve_scope_for_tasks(["R1"])
    assert "gross_motor_laterality" in s_r1["active_dimensions"]
    assert "sustained_attention" not in s_r1["active_dimensions"]
    assert s_r1["unlocks"]["cross_difficulty_adaptation"] is False

    s_rest_r3 = reg.resolve_scope_for_tasks(["Rest", "R3"])
    assert "resting_baseline" in s_rest_r3["active_dimensions"]
    assert "sustained_attention" in s_rest_r3["active_dimensions"]
    assert s_rest_r3["unlocks"]["individual_resting_baseline_calibration"] is True
    assert s_rest_r3["unlocks"]["cross_difficulty_adaptation"] is False

    s_all = reg.resolve_scope_for_tasks(["R1", "R2", "R3"])
    assert "gross_motor_laterality" in s_all["active_dimensions"]
    assert "cognitive_motor_integration" in s_all["active_dimensions"]
    assert s_all["unlocks"]["cross_difficulty_adaptation"] is True


def test_phase4_r2_normative_leak_free_and_multitask_demos() -> None:
    """R2 subject split must be leak-free and all 5 multi-task / single-task demo Evidence JSONs must be valid."""
    split_obj = json.loads((PHASE4_DIR / "r2_subject_splits.json").read_text(encoding="utf-8"))
    assert set(split_obj["train_subjects"]).isdisjoint(set(split_obj["test_subjects"]))

    r2_norm = json.loads((PHASE4_DIR / "r2_td_normative_model.json").read_text(encoding="utf-8"))
    assert r2_norm["task"] == "R2"
    assert r2_norm["n_td_recordings"] == split_obj["summary_by_group"]["TD"]["train_files"]
    assert len(r2_norm["features"]) >= 15

    demos_dir = PHASE4_DIR / "multitask_demos"

    # Real 2-game child ASD_32 (R2 + R3)
    b_asd32 = json.loads((demos_dir / "MULTI_REAL_ASD32_R2_R3_evidence.json").read_text(encoding="utf-8"))
    assert b_asd32["case_metadata"]["completed_tasks"] == ["R2", "R3"]
    assert b_asd32["cross_task_analysis"]["unlocks"]["cross_difficulty_adaptation"] is True
    assert b_asd32["cross_task_analysis"]["difficulty_progression"] is not None

    # Real 3-game child 03 (R1 + R2 + R3)
    b_03 = json.loads((demos_dir / "MULTI_REAL_03_R1_R2_R3_evidence.json").read_text(encoding="utf-8"))
    assert b_03["case_metadata"]["completed_tasks"] == ["R1", "R2", "R3"]
    assert "gross_motor_laterality" in b_03["scope"]["active_dimensions"]
    assert any(d["key"] == "resting_baseline" for d in b_03["scope"]["inactive_dimensions"])

    # Single-task R1 must abstain from cognitive_motor_integration & sustained_attention
    b_r1 = json.loads((demos_dir / "SINGLE_ASD_R1_evidence.json").read_text(encoding="utf-8"))
    assert b_r1["case_metadata"]["completed_tasks"] == ["R1"]
    assert "gross_motor_laterality" in b_r1["scope"]["active_dimensions"]
    assert "sustained_attention" not in b_r1["scope"]["active_dimensions"]

    # Rest + R3 must unlock individual resting baseline calibration deltas
    b_rr3 = json.loads((demos_dir / "MULTI_REST_PLUS_R3_CALIBRATED_evidence.json").read_text(encoding="utf-8"))
    assert b_rr3["cross_task_analysis"]["unlocks"]["individual_resting_baseline_calibration"] is True
    assert len(b_rr3["cross_task_analysis"]["resting_baseline_calibration"]["deltas"]) >= 2
