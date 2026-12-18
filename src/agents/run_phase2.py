"""Phase 2 runner: run 4-Agent DeepSeek pipeline on the 3 unseen Phase 1 demo cases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_four_agent_generation_pipeline
from src.agents.report_renderer import render_draft_report_markdown, save_markdown_report
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PHASE1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
PHASE2_DIR = PROJECT_ROOT / "outputs" / "phase2"
CORPUS_PATH = PHASE2_DIR / "asd_eeg_pubmed_corpus.jsonl"
REPORTS_DIR = PHASE2_DIR / "reports"


def run_phase2_demos(skip_existing: bool = True) -> dict[str, Any]:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)

    case_ids = ["DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"]
    results_summary: list[dict[str, Any]] = []

    for cid in case_ids:
        ev_path = PHASE1_DEMO_DIR / f"{cid}_evidence.json"
        evidence_bundle = json.loads(ev_path.read_text(encoding="utf-8"))
        draft_path = REPORTS_DIR / f"{cid}_draft_report.json"
        trace_path = REPORTS_DIR / f"{cid}_agent_trace.json"
        md_path = REPORTS_DIR / f"{cid}_report.md"

        if skip_existing and draft_path.exists() and md_path.exists():
            from src.agents.schemas import DraftReport

            draft = DraftReport.model_validate_json(draft_path.read_text(encoding="utf-8"))
            usage = json.loads(trace_path.read_text(encoding="utf-8")).get("usage", {}) if trace_path.exists() else {}
            results_summary.append(
                {
                    "case_id": cid,
                    "skipped_cached": True,
                    "reliability_grade": evidence_bundle["signal_quality"]["reliability_grade"],
                    "draft_json": str(draft_path),
                    "report_md": str(md_path),
                    "n_pro_sections": len(draft.professional_view.dimension_sections),
                    "n_cited_evidence_ids": len(draft.all_cited_evidence_ids),
                    "n_cited_ref_ids": len(draft.all_cited_ref_ids),
                    "cited_ref_ids": draft.all_cited_ref_ids,
                    "usage": usage,
                }
            )
            continue

        llm = UnifiedLLMClient()
        out = run_four_agent_generation_pipeline(evidence_bundle, llm=llm, retriever=retriever)
        draft = out["draft_report"]

        draft_path.write_text(draft.model_dump_json(indent=2), encoding="utf-8")

        trace_payload = {
            "case_id": cid,
            "usage": llm.get_usage_summary(),
            "qc_scope_brief": out["qc_scope_brief"].model_dump(),
            "analysis_brief": out["analysis_brief"].model_dump(),
            "knowledge_pack": out["knowledge_pack"].model_dump(),
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        md_text = render_draft_report_markdown(
            draft=draft,
            evidence_bundle=evidence_bundle,
            plot_dir_rel="../../phase1/demo_cases/plots",
        )
        save_markdown_report(md_text, md_path)

        results_summary.append(
            {
                "case_id": cid,
                "skipped_cached": False,
                "reliability_grade": evidence_bundle["signal_quality"]["reliability_grade"],
                "draft_json": str(draft_path),
                "report_md": str(md_path),
                "n_pro_sections": len(draft.professional_view.dimension_sections),
                "n_cited_evidence_ids": len(draft.all_cited_evidence_ids),
                "n_cited_ref_ids": len(draft.all_cited_ref_ids),
                "cited_ref_ids": draft.all_cited_ref_ids,
                "usage": llm.get_usage_summary(),
            }
        )

    payload = {
        "pubmed_corpus_size": len(retriever.records),
        "home_guidance_cards": len(retriever.home_cards),
        "cases": results_summary,
    }
    (PHASE2_DIR / "phase2_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


if __name__ == "__main__":
    summary = run_phase2_demos()
    print(json.dumps(summary, ensure_ascii=False, indent=2))
