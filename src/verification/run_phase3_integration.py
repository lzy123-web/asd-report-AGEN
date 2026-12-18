"""Phase 3 integration runner: execute integrated Work Point 2 Trust Verifier across all 4 real reports & update HTMLs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.html_exporter import export_interactive_html_report
from src.agents.schemas import DraftReport
from src.verification import verify


P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P3_OUT_DIR = PROJECT_ROOT / "outputs" / "phase3"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
P5_OUT_DIR = PROJECT_ROOT / "outputs" / "phase5"


def main() -> None:
    P3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    P5_OUT_DIR.mkdir(parents=True, exist_ok=True)

    targets = [
        ("DEMO_HOLDOUT_TD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_TD_01_evidence.json", True),
        ("DEMO_HOLDOUT_ASD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json", True),
        ("DEMO_NOISY_STRESS_01", P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json", True),
        ("MULTI_REAL_ASD32_R2_R3", P4_DEMO_DIR / "MULTI_REAL_ASD32_R2_R3_evidence.json", False),
    ]

    summary_rows: list[dict[str, Any]] = []
    for cid, ev_path, has_plots in targets:
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        draft = DraftReport.model_validate_json((P2_REPORTS_DIR / f"{cid}_draft_report.json").read_text(encoding="utf-8"))

        per_mode: dict[str, Any] = {}
        b2_result_dict: dict[str, Any] | None = None
        for mode in ("B0", "B1", "B2"):
            t0 = time.perf_counter()
            vr = verify(draft, ev, mode=mode)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            d = vr.model_dump()
            per_mode[mode] = {
                "passed": vr.passed,
                "latency_ms": ms,
                "n_claims_checked": vr.n_claims_checked,
                "n_claims_supported": vr.n_claims_supported,
                "n_issues": len(vr.issues),
                "issue_categories": [iss.category for iss in vr.issues],
                "trust_scores": vr.trust_scores.model_dump(),
            }
            if mode == "B2":
                b2_result_dict = d
                (P3_OUT_DIR / f"{cid}_verification.json").write_text(
                    json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8"
                )

        # Re-export interactive HTML with live B2 VerificationResult trust banner
        plots = None
        if has_plots:
            pdir = P1_DEMO_DIR / "plots"
            plots = {
                "realtime_attention": str(pdir / f"{cid}_realtime_attention.png"),
                "normative_zscore": str(pdir / f"{cid}_normative_zscore.png"),
                "parietal_erp": str(pdir / f"{cid}_parietal_erp.png"),
                "band_topomaps": str(pdir / f"{cid}_band_topomaps.png"),
            }
        html_doc = export_interactive_html_report(
            draft=draft,
            evidence_bundle=ev,
            plot_paths=plots,
            verification_result=b2_result_dict,
        )
        (P5_OUT_DIR / f"{cid}_interactive.html").write_text(html_doc, encoding="utf-8")

        summary_rows.append(
            {
                "case_id": cid,
                "completed_tasks": ev["case_metadata"]["completed_tasks"],
                "reliability_grade": ev["signal_quality"]["reliability_grade"],
                "modes": per_mode,
            }
        )
        b2 = per_mode["B2"]
        print(
            f"[Phase 3 Integration] {cid:24s} | B2 overall={b2['trust_scores']['overall_trust_score']:.3f} "
            f"| checked={b2['n_claims_checked']} supported={b2['n_claims_supported']} "
            f"| issues={b2['n_issues']} ({b2['issue_categories']}) | {b2['latency_ms']} ms"
        )

    out_summary = {
        "verifier_version": "v0.1-offline-L1-integrated",
        "source_delivery_package": r"D:\Profession\AAA_bishe\ASD_R3_报告可信核验_交付包\trust-verifier",
        "collaborator_offline_benchmark_snapshot": {
            "automated_unit_tests_passed": 53,
            "holdout_pairs": 18,
            "error_reports_released": "13/18",
            "allow_reports_false_blocked": "3/18",
            "diagnostic_error_missed": "5/6",
            "micro_f1_b2": 0.333,
            "status_note": "v0.1 offline rule prototype integrated; v0.2 planned to extend cloud.py into L2 multi-expert semantic verifier.",
        },
        "live_system_reports": summary_rows,
    }
    (P3_OUT_DIR / "phase3_integration_summary.json").write_text(
        json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Saved integration summary to {P3_OUT_DIR / 'phase3_integration_summary.json'}")


if __name__ == "__main__":
    main()
