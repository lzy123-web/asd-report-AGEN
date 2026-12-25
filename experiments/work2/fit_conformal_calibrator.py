"""Fit Split-Conformal Risk Calibrator strictly on ASD-TrustBench v2 `dev` (train) + `cal` (calibration).

Never touches `test` split! Outputs `outputs/work2/conformal_calibrator.json` and
calibration diagnostics (`outputs/work2/eval_results/calibration_fit_summary.json`).
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.verification.calibration import SplitConformalCalibrator, compute_risk_coverage_curve

RESULTS_DIR = PROJECT_ROOT / "outputs" / "work2" / "eval_results"
CALIBRATOR_OUT = PROJECT_ROOT / "outputs" / "work2" / "conformal_calibrator.json"


def _extract_xy(eval_json_path: Path, method: str = "neuro_symbolic") -> tuple[list[dict], list[int]]:
    data = json.loads(eval_json_path.read_text(encoding="utf-8"))
    rows = data[method]["rows"]
    feats = [r["calibration_features"] for r in rows]
    labels = [1 if r["side"] == "error" else 0 for r in rows]
    return feats, labels


def main() -> None:
    dev_path = RESULTS_DIR / "trustbench_v2_dev_dev_v2.json"
    cal_path = RESULTS_DIR / "trustbench_v2_cal_cal_v2.json"

    tr_x, tr_y = _extract_xy(dev_path)
    cal_x, cal_y = _extract_xy(cal_path)

    calibrator = SplitConformalCalibrator(delta=0.05)
    summary = calibrator.fit(
        train_features=tr_x,
        train_labels_error=tr_y,
        cal_features=cal_x,
        cal_labels_error=cal_y,
        delta=0.05,
    )
    calibrator.save(CALIBRATOR_OUT)

    cal_risks = [calibrator.predict_risk(f) for f in cal_x]
    rc_curve = compute_risk_coverage_curve(cal_y, cal_risks)

    out = {"fit_summary": summary, "cal_risk_coverage_curve": rc_curve}
    (RESULTS_DIR / "calibration_fit_summary.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("Split-Conformal Calibrator fitted & saved to:", CALIBRATOR_OUT)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
