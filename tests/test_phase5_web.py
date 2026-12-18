"""Phase 5 tests: interactive HTML exporter, FastAPI service endpoints, and Streamlit workbench helpers."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.agents.html_exporter import export_interactive_html_report
from src.agents.schemas import DraftReport
from src.api.server import app
from web.app import (
    discover_demo_cases,
    make_dimension_radar_figure,
    run_lightweight_citation_and_scope_precheck,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORT_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"


def _load_asd_demo() -> tuple[DraftReport, dict, dict[str, str]]:
    ev_path = P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json"
    dr_path = P2_REPORT_DIR / "DEMO_HOLDOUT_ASD_01_draft_report.json"
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    draft = DraftReport.model_validate_json(dr_path.read_text(encoding="utf-8"))
    plot_dir = P1_DEMO_DIR / "plots"
    plots = {
        "realtime_attention": str(plot_dir / "DEMO_HOLDOUT_ASD_01_realtime_attention.png"),
        "normative_zscore": str(plot_dir / "DEMO_HOLDOUT_ASD_01_normative_zscore.png"),
        "parietal_erp": str(plot_dir / "DEMO_HOLDOUT_ASD_01_parietal_erp.png"),
        "band_topomaps": str(plot_dir / "DEMO_HOLDOUT_ASD_01_band_topomaps.png"),
    }
    return draft, ev, plots


def test_interactive_html_exporter_embeds_plots_citations_and_trust_banner() -> None:
    draft, ev, plots = _load_asd_demo()
    mock_ver = {
        "passed": True,
        "trust_scores": {
            "numerical_faithfulness": 0.98,
            "citation_coverage": 0.95,
            "uncertainty_and_cross_modal_calibration": 1.0,
            "clinical_safety_compliance": 1.0,
            "overall_trust_score": 0.982,
        },
    }
    html_str = export_interactive_html_report(
        draft=draft,
        evidence_bundle=ev,
        plot_paths=plots,
        verification_result=mock_ver,
    )
    assert "<!DOCTYPE html>" in html_str
    assert "data:image/png;base64," in html_str
    assert 'data-cite="E-' in html_str
    assert 'data-cite="Ref-' in html_str
    assert "工作点二可信核验状态" in html_str
    assert "98.2%" in html_str
    assert "@media print" in html_str


def test_fastapi_endpoints_health_paradigms_scope_demos_export() -> None:
    client = TestClient(app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    hdata = r_health.json()
    assert hdata["status"] == "ok"
    assert "R3" in hdata["normative_models_loaded"]
    assert "R2" in hdata["normative_models_loaded"]
    assert hdata["pubmed_corpus_size"] >= 1000

    r_par = client.get("/api/paradigms")
    assert r_par.status_code == 200
    assert set(r_par.json()["paradigms"].keys()) == {"Rest", "R1", "R2", "R3"}

    r_scope = client.post("/api/scope/preview", json=["R2", "R3"])
    assert r_scope.status_code == 200
    sdata = r_scope.json()
    assert sdata["unlocks"]["cross_difficulty_adaptation"] is True
    assert sdata["unlocks"]["individual_resting_baseline_calibration"] is False

    r_demos = client.get("/api/demos")
    assert r_demos.status_code == 200
    demo_ids = {d["case_id"] for d in r_demos.json()["demos"]}
    assert "DEMO_HOLDOUT_ASD_01" in demo_ids
    assert "MULTI_REAL_ASD32_R2_R3" in demo_ids

    draft, ev, _ = _load_asd_demo()
    r_exp = client.post(
        "/api/export/html",
        json={"draft_report": draft.model_dump(), "evidence_bundle": ev},
    )
    assert r_exp.status_code == 200
    assert "text/html" in r_exp.headers["content-type"]
    assert "DEMO_HOLDOUT_ASD_01" in r_exp.text


def test_streamlit_workbench_helpers() -> None:
    cases = discover_demo_cases()
    assert len(cases) >= 8
    draft, ev, _ = _load_asd_demo()

    pre = run_lightweight_citation_and_scope_precheck(draft, ev)
    assert pre["passed"] is True
    assert pre["fabricated_eids"] == []
    assert pre["fabricated_refs"] == []
    assert pre["out_of_scope_dims"] == []
    assert pre["valid_evidence_cited_count"] > 0

    fig = make_dimension_radar_figure(ev)
    assert fig is not None
    import matplotlib.pyplot as plt
    plt.close(fig)
