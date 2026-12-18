"""Standalone CLI to replay any EDF file at 300 Hz and produce an anonymized Evidence JSON + 4 diagnostic plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.normative.normative_model import load_normative_model
from src.normative.run_phase1 import PROJECT_ROOT, run_live_stream_case


def main() -> None:
    parser = argparse.ArgumentParser(description="Simulate 300 Hz real-time EEG game stream and build Evidence JSON.")
    parser.add_argument("--edf", required=True, help="Path to any 21-channel EDF/EDF+ recording.")
    parser.add_argument("--case-id", default="NEW_CHILD_01", help="Anonymous case identifier.")
    parser.add_argument("--subject-id", default="ANON_SUBJ", help="Anonymous subject identifier.")
    parser.add_argument("--task", default="R3", choices=["R3", "R2", "R1"], help="Task paradigm name.")
    parser.add_argument(
        "--normative-model",
        default=str(PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json"),
        help="Path to frozen TD normative model JSON.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "outputs" / "phase1" / "cli_runs"),
        help="Directory to write Evidence JSON and diagnostic PNG plots.",
    )
    args = parser.parse_args()

    model = load_normative_model(args.normative_model)
    summary = run_live_stream_case(
        edf_path=Path(args.edf),
        subject_id=args.subject_id,
        case_id=args.case_id,
        normative_model=model,
        out_dir=Path(args.out_dir),
        task=args.task,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
