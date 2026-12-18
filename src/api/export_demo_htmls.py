"""Export standalone interactive HTML reports for all cached Phase 2 real DeepSeek reports."""

from __future__ import annotations

import json
from pathlib import Path

from src.agents.html_exporter import export_interactive_html_report
from src.agents.schemas import DraftReport


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    p1_dir = root / "outputs" / "phase1" / "demo_cases"
    p2_dir = root / "outputs" / "phase2" / "reports"
    out_dir = root / "outputs" / "phase5"
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: list[str] = []
    for dr_path in sorted(p2_dir.glob("*_draft_report.json")):
        cid = dr_path.name.replace("_draft_report.json", "")
        ev_path = p1_dir / f"{cid}_evidence.json"
        if not ev_path.exists():
            continue
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        draft = DraftReport.model_validate_json(dr_path.read_text(encoding="utf-8"))
        plot_dir = p1_dir / "plots"
        plots = {
            "realtime_attention": str(plot_dir / f"{cid}_realtime_attention.png"),
            "normative_zscore": str(plot_dir / f"{cid}_normative_zscore.png"),
            "parietal_erp": str(plot_dir / f"{cid}_parietal_erp.png"),
            "band_topomaps": str(plot_dir / f"{cid}_band_topomaps.png"),
        }
        html_doc = export_interactive_html_report(draft=draft, evidence_bundle=ev, plot_paths=plots)
        out_path = out_dir / f"{cid}_interactive.html"
        out_path.write_text(html_doc, encoding="utf-8")
        exported.append(f"{out_path.name} ({out_path.stat().st_size // 1024} KB)")

    print("Exported interactive HTML reports:")
    for item in exported:
        print(f" - {item}")


if __name__ == "__main__":
    main()
