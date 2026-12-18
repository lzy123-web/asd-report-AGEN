"""Before/after ablation evaluation comparing tfidf_only vs hybrid_no_rerank vs hybrid_rerank."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever, classify_clinical_noise


def _audit_hits(refs: list[Any], active_dims: list[str], retriever: ClinicalKnowledgeRetriever) -> dict[str, Any]:
    sleep_hits = 0
    epilepsy_hits = 0
    offtarget_hits = 0
    asd_in_title = 0
    covered_dims: set[str] = set()
    active_set = set(active_dims) - {"signal_quality"}

    titles = []
    for r in refs:
        raw = retriever.get_reference_by_id(r.ref_id) or {}
        t = r.title
        titles.append({"ref_id": r.ref_id, "score": r.relevance_score, "title": t, "dims": r.relevant_dimensions})
        is_ex, _, reasons = classify_clinical_noise(raw, "")
        if "sleep_title" in reasons or "sleep_body" in reasons:
            sleep_hits += 1
        if "epilepsy_title" in reasons or "epilepsy_body" in reasons:
            epilepsy_hits += 1
        if "offtarget_disease_title" in reasons or "animal_model_title" in reasons:
            offtarget_hits += 1
        if re.search(r"\b(autis\w*|asd)\b", t, re.IGNORECASE):
            asd_in_title += 1
        covered_dims.update(active_set.intersection(r.relevant_dimensions))

    return {
        "n_returned": len(refs),
        "sleep_noise_hits": sleep_hits,
        "epilepsy_noise_hits": epilepsy_hits,
        "offtarget_or_animal_hits": offtarget_hits,
        "asd_in_title_ratio": round(asd_in_title / max(1, len(refs)), 3),
        "active_dim_coverage": f"{len(covered_dims)}/{len(active_set)}",
        "active_dim_coverage_ratio": round(len(covered_dims) / max(1, len(active_set)), 3),
        "hits": titles,
    }


def main() -> None:
    corpus_path = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
    p2_dir = PROJECT_ROOT / "outputs" / "phase2" / "reports"
    retriever = ClinicalKnowledgeRetriever(corpus_path, default_mode="hybrid_rerank")

    # Build evaluation benchmark: 3 real Phase 2 cases + R1 (gross_motor_laterality) + Rest (resting_baseline)
    cases: list[dict[str, Any]] = []
    for cid in ["DEMO_NOISY_STRESS_01", "DEMO_HOLDOUT_ASD_01", "DEMO_HOLDOUT_TD_01"]:
        trace = json.loads((p2_dir / f"{cid}_agent_trace.json").read_text(encoding="utf-8"))
        queries = trace["knowledge_pack"]["queries_used"]
        active_dims = [d["dimension_key"] for d in trace["qc_scope_brief"]["active_dimension_directives"]]
        cases.append({"case_id": cid, "queries": queries, "active_dims": active_dims})

    cases.append(
        {
            "case_id": "SYNTH_R1_GROSS_MOTOR",
            "queries": [
                "autism children motor imitation hand action mu rhythm suppression C3 C4",
                "ASD sensorimotor hemispheric laterality asymmetry beta ERD praxis",
            ],
            "active_dims": ["gross_motor_laterality"],
        }
    )
    cases.append(
        {
            "case_id": "SYNTH_REST_BASELINE",
            "queries": [
                "autism children resting-state EEG power spectral alpha peak theta beta baseline",
                "ASD eyes open resting EEG spontaneous functional connectivity network",
            ],
            "active_dims": ["resting_baseline", "functional_coordination"],
        }
    )

    configs = [
        ("baseline_tfidf_unfiltered", "tfidf_only", False),
        ("tfidf_filtered", "tfidf_only", True),
        ("hybrid_no_rerank", "hybrid_no_rerank", True),
        ("hybrid_rerank", "hybrid_rerank", True),
    ]

    report: dict[str, Any] = {"device": retriever.device, "cases": {}}
    for c in cases:
        cid = c["case_id"]
        report["cases"][cid] = {"queries": c["queries"], "active_dims": c["active_dims"], "modes": {}}
        print(f"\n=== Case: {cid} ===")
        for label, mode, filt in configs:
            t0 = time.perf_counter()
            refs, diag = retriever.retrieve_literature_with_diagnostics(
                queries=c["queries"],
                target_dimensions=c["active_dims"],
                top_k=6,
                mode=mode,  # type: ignore[arg-type]
                filter_clinical_noise=filt,
            )
            ms = round((time.perf_counter() - t0) * 1000.0, 1)
            audit = _audit_hits(refs, c["active_dims"], retriever)
            audit["latency_ms"] = ms
            audit["n_excluded_noise"] = diag.get("n_excluded_noise", 0)
            report["cases"][cid]["modes"][label] = audit
            print(
                f"  [{label:26s}] {ms:6.1f}ms | sleep={audit['sleep_noise_hits']} epi={audit['epilepsy_noise_hits']} "
                f"off={audit['offtarget_or_animal_hits']} | ASD_title={audit['asd_in_title_ratio']:.2f} | dim_cov={audit['active_dim_coverage']}"
            )
            if cid == "DEMO_NOISY_STRESS_01" and label in ("baseline_tfidf_unfiltered", "hybrid_rerank"):
                for rank, h in enumerate(audit["hits"], 1):
                    print(f"      #{rank} [{h['ref_id']}] ({h['score']:.4f}) {h['title']}")

    out_json = PROJECT_ROOT / "outputs" / "phase2" / "rag_upgrade_ablation.json"
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results to {out_json}")


if __name__ == "__main__":
    main()
