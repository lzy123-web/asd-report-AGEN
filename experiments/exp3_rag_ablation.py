"""Phase 6-A Experiment 3: Full Clinical Hybrid RAG Ablation Benchmark across 28 Holdout & Multi-Task Cases."""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.knowledge_base.pubmed_rag import (
    ClinicalKnowledgeRetriever,
    _doc_text_for_neural,
    classify_clinical_noise,
)

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"
RAW_EV_DIR = OUT_ROOT / "raw" / "r3_holdout_evidence"


def _synthesize_clinical_queries_from_evidence(ev: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Deterministically generate individualized PubMed queries mirroring Agent 2 from an Evidence JSON."""
    active_dims = [d for d in ev["scope"]["active_dimensions"] if d != "signal_quality"]
    items = ev.get("evidence_items", [])
    queries: list[str] = []

    if "sustained_attention" in active_dims:
        queries.append("autism children EEG theta beta ratio sustained attention omission reaction time variability")
    if "perceptual_efficiency" in active_dims:
        queries.append("ASD children P300 amplitude latency ERP occipital alpha visual processing speed")
    if "cognitive_motor_integration" in active_dims:
        queries.append("autism spectrum disorder motor control mu beta ERD frontal midline theta executive accuracy")
    if "functional_coordination" in active_dims:
        queries.append("autism EEG functional connectivity wPLI frontoparietal network synchronization variability")
    if "gross_motor_laterality" in active_dims:
        queries.append("autism children motor imitation hand action mu rhythm suppression C3 C4 laterality")
    if "resting_baseline" in active_dims:
        queries.append("autism children resting-state EEG power spectral alpha peak theta beta baseline")

    # Add finding-specific query for the most deviant non-abstained feature
    worst_item = None
    worst_z = 0.0
    for it in items:
        pz = it.get("normative", {}).get("signed_performance_z")
        if pz is not None and float(pz) < worst_z:
            worst_z = float(pz)
            worst_item = it
    if worst_item is not None:
        fk = worst_item["feature_key"].replace("_", " ")
        queries.append(f"autism children EEG behavioral {fk} cognitive game task")

    return queries[:6], active_dims


def run_exp3() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    corpus_path = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
    p2_dir = PROJECT_ROOT / "outputs" / "phase2" / "reports"
    p4_dir = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"

    retriever = ClinicalKnowledgeRetriever(corpus_path, default_mode="hybrid_rerank")
    # Warm up dense + reranker once so latency reflects steady-state online retrieval
    _ = retriever.retrieve_literature(["autism children EEG P300"], target_dimensions=["perceptual_efficiency"], top_k=3)

    # Assemble 28 clinical evaluation cases:
    #   - 3 real Agent-2 LLM query sets
    #   - 20 unseen R3 holdout evidence bundles (from Exp 1)
    #   - 5 Phase 4 multi-task / single-task evidence bundles (R1, R2, Rest+R3, R2+R3, R1+R2+R3)
    eval_cases: list[dict[str, Any]] = []
    for cid in ("DEMO_NOISY_STRESS_01", "DEMO_HOLDOUT_ASD_01", "DEMO_HOLDOUT_TD_01"):
        tp = p2_dir / f"{cid}_agent_trace.json"
        if tp.exists():
            trace = json.loads(tp.read_text(encoding="utf-8"))
            eval_cases.append(
                {
                    "case_id": cid,
                    "source": "agent2_llm_queries",
                    "queries": trace["knowledge_pack"]["queries_used"],
                    "active_dims": [d["dimension_key"] for d in trace["qc_scope_brief"]["active_dimension_directives"]],
                }
            )

    for ev_p in sorted(RAW_EV_DIR.glob("*_evidence.json")):
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
        qs, dims = _synthesize_clinical_queries_from_evidence(ev)
        eval_cases.append(
            {
                "case_id": ev["case_metadata"]["anonymous_case_id"],
                "source": "r3_holdout_evidence",
                "queries": qs,
                "active_dims": dims,
            }
        )

    for ev_p in sorted(p4_dir.glob("*_evidence.json")):
        ev = json.loads(ev_p.read_text(encoding="utf-8"))
        qs, dims = _synthesize_clinical_queries_from_evidence(ev)
        eval_cases.append(
            {
                "case_id": ev["case_metadata"]["anonymous_case_id"],
                "source": "phase4_multitask",
                "queries": qs,
                "active_dims": dims,
            }
        )

    configs = [
        ("tfidf_unfiltered", "TF-IDF (旧版基线)", "tfidf_only", False),
        ("tfidf_filtered", "TF-IDF + 噪声过滤", "tfidf_only", True),
        ("hybrid_no_rerank", "BM25+BGE+RRF (无精排)", "hybrid_no_rerank", True),
        ("hybrid_rerank", "BM25+BGE+RRF+精排 (Ours)", "hybrid_rerank", True),
    ]

    print(f"[Exp 3] Running 4-mode RAG ablation across {len(eval_cases)} clinical cases on device={retriever.device} ...")
    per_case_rows: list[dict[str, Any]] = []

    for c in eval_cases:
        cid = c["case_id"]
        qs = c["queries"]
        dims = c["active_dims"]
        dim_set = set(dims) - {"signal_quality"}

        for key, label_zh, mode, filt in configs:
            t0 = time.perf_counter()
            refs, _ = retriever.retrieve_literature_with_diagnostics(
                queries=qs,
                target_dimensions=dims,
                top_k=6,
                mode=mode,  # type: ignore[arg-type]
                filter_clinical_noise=filt,
            )
            lat_ms = (time.perf_counter() - t0) * 1000.0

            # Independent semantic relevance audit via Cross-Encoder (uniformly applied across all 4 modes!)
            ce_pairs = []
            doc_slots = []
            for r_idx, r in enumerate(refs):
                raw = retriever.get_reference_by_id(r.ref_id) or {}
                dtxt = _doc_text_for_neural(raw)
                for q in qs:
                    ce_pairs.append((q, dtxt))
                    doc_slots.append(r_idx)
            pair_probs = retriever._score_cross_encoder_pairs(ce_pairs, batch_size=32, max_length=384)
            best_ce_per_doc = [0.0] * len(refs)
            for slot, p in zip(doc_slots, pair_probs):
                if float(p) > best_ce_per_doc[slot]:
                    best_ce_per_doc[slot] = float(p)

            sleep_n = 0
            epi_n = 0
            off_n = 0
            asd_title_n = 0
            covered = set()
            for r in refs:
                raw = retriever.get_reference_by_id(r.ref_id) or {}
                _, _, reasons = classify_clinical_noise(raw, "")
                if "sleep_title" in reasons or "sleep_body" in reasons:
                    sleep_n += 1
                if "epilepsy_title" in reasons or "epilepsy_body" in reasons:
                    epi_n += 1
                if "offtarget_disease_title" in reasons or "animal_model_title" in reasons:
                    off_n += 1
                if re.search(r"\b(autis\w*|asd)\b", r.title, re.IGNORECASE):
                    asd_title_n += 1
                covered.update(dim_set.intersection(r.relevant_dimensions))

            n_ret = max(1, len(refs))
            total_noise = sleep_n + epi_n + off_n
            per_case_rows.append(
                {
                    "case_id": cid,
                    "source": c["source"],
                    "mode_key": key,
                    "mode_zh": label_zh,
                    "latency_ms": round(lat_ms, 2),
                    "sleep_noise_hits": sleep_n,
                    "epilepsy_noise_hits": epi_n,
                    "offtarget_noise_hits": off_n,
                    "any_noise_rate": round(total_noise / n_ret, 4),
                    "asd_title_precision": round(asd_title_n / n_ret, 4),
                    "dim_coverage_ratio": round(len(covered) / max(1, len(dim_set)), 4),
                    "mean_ce_relevance": round(float(np.mean(best_ce_per_doc)), 4),
                }
            )

    df_all = pd.DataFrame(per_case_rows)
    df_all.to_csv(TABLES_DIR / "exp3_rag_ablation_per_case.csv", index=False, encoding="utf-8-sig")

    summary_rows: list[dict[str, Any]] = []
    for key, label_zh, _, _ in configs:
        sub = df_all[df_all["mode_key"] == key]
        summary_rows.append(
            {
                "mode_key": key,
                "mode_zh": label_zh,
                "n_cases": len(sub),
                "total_sleep_hits": int(sub["sleep_noise_hits"].sum()),
                "total_epilepsy_hits": int(sub["epilepsy_noise_hits"].sum()),
                "total_offtarget_hits": int(sub["offtarget_noise_hits"].sum()),
                "noise_rate_pct": round(float(sub["any_noise_rate"].mean()) * 100.0, 2),
                "asd_title_precision_pct": round(float(sub["asd_title_precision"].mean()) * 100.0, 2),
                "dim_coverage_pct": round(float(sub["dim_coverage_ratio"].mean()) * 100.0, 2),
                "mean_ce_relevance": round(float(sub["mean_ce_relevance"].mean()), 4),
                "mean_latency_ms": round(float(sub["latency_ms"].mean()), 1),
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "exp3_rag_ablation_summary.csv", index=False, encoding="utf-8-sig")

    # ---- Figure 4: 2-Panel RAG Ablation Benchmark (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.8))
    x = np.arange(len(df_sum))
    short_labels = ["TF-IDF\n(旧基线)", "TF-IDF\n+噪声过滤", "BM25+BGE\n+RRF", "BM25+BGE+RRF\n+精排 (Ours)"]
    w = 0.34

    bars1 = ax1.bar(x - w / 2, df_sum["noise_rate_pct"], w, color="#EF4444", alpha=0.85, label="无关噪声误召回率 (%) ↓")
    bars2 = ax1.bar(x + w / 2, df_sum["asd_title_precision_pct"], w, color="#2563EB", alpha=0.88, label="标题 ASD 核心聚焦率 (%) ↑")
    for b in bars1:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, color="#991B1B")
    for b in bars2:
        ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, color="#1E3A8A")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.5)
    ax1.set_ylim(0, 114)
    ax1.set_ylabel("百分比 (%)", fontsize=10)
    ax1.set_title(f"(a) 噪声抑制与 ASD 领域聚焦度对比 (N={len(eval_cases)} 临床案例)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="center right", fontsize=8.5)

    bars3 = ax2.bar(x - w / 2, df_sum["mean_ce_relevance"] * 100.0, w, color="#0D9488", alpha=0.88, label="语义相关性得分 (×100) ↑")
    bars4 = ax2.bar(x + w / 2, df_sum["dim_coverage_pct"], w, color="#F59E0B", alpha=0.85, label="激活能力维度覆盖率 (%) ↑")
    for b in bars3:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=8.5, color="#115E59")
    for b in bars4:
        ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=8.5, color="#92400E")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.5)
    ax2.set_ylim(0, 115)
    ax2.set_ylabel("得分 / 覆盖率 (%)", fontsize=10)
    ax2.set_title("(b) 跨模态语义相关性与激活维度覆盖对比", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8.5)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4_rag_ablation_comparison.png", dpi=300)
    plt.close(fig)

    out_summary = {"device": retriever.device, "n_eval_cases": len(eval_cases), "modes": summary_rows}
    (TABLES_DIR / "exp3_summary.json").write_text(json.dumps(out_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Exp 3] Completed! Summary:")
    for r in summary_rows:
        print(
            f"  - {r['mode_zh']:24s} | noise={r['noise_rate_pct']:5.2f}% (sleep={r['total_sleep_hits']}, off={r['total_offtarget_hits']}) "
            f"| ASD_title={r['asd_title_precision_pct']:5.1f}% | CE_rel={r['mean_ce_relevance']:.4f} | dim_cov={r['dim_coverage_pct']:5.1f}% | {r['mean_latency_ms']:5.1f}ms"
        )
    return out_summary


if __name__ == "__main__":
    run_exp3()
