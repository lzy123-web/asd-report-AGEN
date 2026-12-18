"""Stage 1 runner: refresh 3 R3 demo reports + generate 1 real Multi-Task (R2+R3) report using upgraded Hybrid RAG."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_four_agent_generation_pipeline
from src.agents.report_renderer import render_draft_report_markdown, save_markdown_report
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


PHASE1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
PHASE2_DIR = PROJECT_ROOT / "outputs" / "phase2"
PHASE4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
PHASE5_DIR = PROJECT_ROOT / "outputs" / "phase5"
CORPUS_PATH = PHASE2_DIR / "asd_eeg_pubmed_corpus.jsonl"
REPORTS_DIR = PHASE2_DIR / "reports"


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    PHASE5_DIR.mkdir(parents=True, exist_ok=True)
    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="hybrid_rerank")

    targets: list[tuple[str, Path, dict[str, str]]] = []
    for cid in ("DEMO_HOLDOUT_TD_01", "DEMO_HOLDOUT_ASD_01", "DEMO_NOISY_STRESS_01"):
        pdir = PHASE1_DEMO_DIR / "plots"
        plots = {
            "realtime_attention": str(pdir / f"{cid}_realtime_attention.png"),
            "normative_zscore": str(pdir / f"{cid}_normative_zscore.png"),
            "parietal_erp": str(pdir / f"{cid}_parietal_erp.png"),
            "band_topomaps": str(pdir / f"{cid}_band_topomaps.png"),
        }
        targets.append((cid, PHASE1_DEMO_DIR / f"{cid}_evidence.json", plots))

    # Add real multi-task R2+R3 child demo
    targets.append(
        ("MULTI_REAL_ASD32_R2_R3", PHASE4_DEMO_DIR / "MULTI_REAL_ASD32_R2_R3_evidence.json", {})
    )

    summary_rows: list[dict[str, Any]] = []
    for cid, ev_path, plots in targets:
        print(f"\n[Stage 1] Generating Hybrid-RAG 4-Agent report for {cid} ...", flush=True)
        ev = json.loads(ev_path.read_text(encoding="utf-8"))
        llm = UnifiedLLMClient()
        out = run_four_agent_generation_pipeline(ev, llm=llm, retriever=retriever)
        draft = out["draft_report"]

        draft_path = REPORTS_DIR / f"{cid}_draft_report.json"
        trace_path = REPORTS_DIR / f"{cid}_agent_trace.json"
        md_path = REPORTS_DIR / f"{cid}_report.md"

        draft_path.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
        trace_payload = {
            "case_id": cid,
            "rag_mode": "hybrid_rerank",
            "usage": llm.get_usage_summary(),
            "qc_scope_brief": out["qc_scope_brief"].model_dump(),
            "analysis_brief": out["analysis_brief"].model_dump(),
            "knowledge_pack": out["knowledge_pack"].model_dump(),
        }
        trace_path.write_text(json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8")

        md_text = render_draft_report_markdown(
            draft=draft,
            evidence_bundle=ev,
            plot_dir_rel="../../phase1/demo_cases/plots" if plots else None,
        )
        save_markdown_report(md_text, md_path)

        html_doc = export_interactive_html_report(draft=draft, evidence_bundle=ev, plot_paths=plots or None)
        html_path = PHASE5_DIR / f"{cid}_interactive.html"
        html_path.write_text(html_doc, encoding="utf-8")

        usage = llm.get_usage_summary()
        lit_ids = [r.ref_id for r in out["knowledge_pack"].literature_references]
        row = {
            "case_id": cid,
            "completed_tasks": ev["case_metadata"]["completed_tasks"],
            "reliability_grade": ev["signal_quality"]["reliability_grade"],
            "rag_mode": "hybrid_rerank",
            "retrieved_lit_ids": lit_ids,
            "n_cited_evidence_ids": len(draft.all_cited_evidence_ids),
            "n_cited_ref_ids": len(draft.all_cited_ref_ids),
            "has_cross_task_section": bool(draft.professional_view.cross_task_comparison_zh.strip()),
            "usage": usage,
            "html_path": str(html_path),
        }
        summary_rows.append(row)
        print(
            f"   -> Done in {usage['total_latency_sec']}s | tokens={usage['total_tokens']} | "
            f"E-cited={row['n_cited_evidence_ids']} | Ref-cited={row['n_cited_ref_ids']} | lit={lit_ids}",
            flush=True,
        )

    payload = {
        "pubmed_corpus_size": len(retriever.records),
        "home_guidance_cards": len(retriever.home_cards),
        "rag_mode": "hybrid_rerank",
        "cases": summary_rows,
    }
    (PHASE2_DIR / "phase2_summary.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n[Stage 1] All 4 reports & interactive HTMLs refreshed successfully!", flush=True)


if __name__ == "__main__":
    main()
