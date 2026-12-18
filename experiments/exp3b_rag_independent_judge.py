"""Phase 6-A Exp 3b: Circular-Bias-Free Independent Blind LLM Judge IR Evaluation (P@6, nDCG@6, MRR, Noise@6)."""

from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path
from typing import Any, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from experiments.exp3_rag_ablation import _synthesize_clinical_queries_from_evidence
from src.agents.llm_client import UnifiedLLMClient
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"
RAW_DIR = OUT_ROOT / "raw"
RAW_EV_DIR = RAW_DIR / "r3_holdout_evidence"


class PaperRelevanceJudgment(BaseModel):
    ref_id: str
    relevance: Literal[0, 1, 2] = Field(
        description="0=无关或临床噪声(如睡眠EEG/纯癫痫/川崎病/动物模型), 1=部分相关(一般ASD/EEG背景), 2=高度相关(直接匹配所查询ASD儿童清醒脑电/行为机制)"
    )
    brief_reason_zh: str


class CasePoolJudgment(BaseModel):
    case_id: str
    judgments: list[PaperRelevanceJudgment]


def _dcg_at_k(rels: list[int], k: int = 6) -> float:
    return sum((2**r - 1) / math.log2(idx + 2) for idx, r in enumerate(rels[:k]))


def _ndcg_at_k(rels: list[int], pool_rels: list[int], k: int = 6) -> float:
    dcg = _dcg_at_k(rels, k)
    ideal = _dcg_at_k(sorted(pool_rels, reverse=True), k)
    return dcg / ideal if ideal > 0 else 0.0


def _mrr_high_rel(rels: list[int]) -> float:
    for idx, r in enumerate(rels):
        if r == 2:
            return 1.0 / (idx + 1)
    return 0.0


def run_exp3b() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    corpus_path = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
    p2_dir = PROJECT_ROOT / "outputs" / "phase2" / "reports"
    p4_dir = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"

    retriever = ClinicalKnowledgeRetriever(corpus_path, default_mode="hybrid_rerank")

    # 10 diverse clinical evaluation cases covering R3 Agent-2 queries, unseen holdout, R1, R2+R3, Rest+R3
    eval_cases: list[dict[str, Any]] = []
    for cid in ("DEMO_NOISY_STRESS_01", "DEMO_HOLDOUT_ASD_01", "DEMO_HOLDOUT_TD_01"):
        trace = json.loads((p2_dir / f"{cid}_agent_trace.json").read_text(encoding="utf-8"))
        eval_cases.append(
            {
                "case_id": cid,
                "queries": trace["knowledge_pack"]["queries_used"],
                "active_dims": [d["dimension_key"] for d in trace["qc_scope_brief"]["active_dimension_directives"]],
            }
        )

    for ev_name in ("HOLDOUT_R3_TD_01_evidence.json", "HOLDOUT_R3_TD_05_evidence.json", "HOLDOUT_R3_ASD_12_evidence.json", "HOLDOUT_R3_ASD_15_evidence.json"):
        ev_p = RAW_EV_DIR / ev_name
        if ev_p.exists():
            ev = json.loads(ev_p.read_text(encoding="utf-8"))
            qs, dims = _synthesize_clinical_queries_from_evidence(ev)
            eval_cases.append({"case_id": ev["case_metadata"]["anonymous_case_id"], "queries": qs, "active_dims": dims})

    for mt_name in ("MULTI_REAL_ASD32_R2_R3_evidence.json", "SINGLE_ASD_R1_evidence.json", "MULTI_REST_PLUS_R3_CALIBRATED_evidence.json"):
        ev_p = p4_dir / mt_name
        if ev_p.exists():
            ev = json.loads(ev_p.read_text(encoding="utf-8"))
            qs, dims = _synthesize_clinical_queries_from_evidence(ev)
            eval_cases.append({"case_id": ev["case_metadata"]["anonymous_case_id"], "queries": qs, "active_dims": dims})

    configs = [
        ("tfidf_unfiltered", "TF-IDF (旧基线)", "tfidf_only", False),
        ("tfidf_filtered", "TF-IDF + 噪声过滤", "tfidf_only", True),
        ("hybrid_no_rerank", "BM25+BGE+RRF (无精排)", "hybrid_no_rerank", True),
        ("hybrid_rerank", "BM25+BGE+RRF+精排 (Ours)", "hybrid_rerank", True),
    ]

    cache_path = RAW_DIR / "rag_independent_judge_labels.json"
    cached_labels: dict[str, dict[str, int]] = (
        json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    )

    llm = UnifiedLLMClient()
    rng = random.Random(2026)

    case_rankings: dict[str, dict[str, list[str]]] = {}
    for c in eval_cases:
        cid = c["case_id"]
        qs = c["queries"]
        dims = c["active_dims"]
        case_rankings[cid] = {}
        union_rids: list[str] = []

        for key, _, mode, filt in configs:
            refs = retriever.retrieve_literature(
                queries=qs,
                target_dimensions=dims,
                top_k=6,
                mode=mode,  # type: ignore[arg-type]
                filter_clinical_noise=filt,
            )
            rids = [r.ref_id for r in refs]
            case_rankings[cid][key] = rids
            for rid in rids:
                if rid not in union_rids:
                    union_rids.append(rid)

        # Blindly judge all pooled unique candidates not yet cached (eliminates circular evaluation bias!)
        existing_map = cached_labels.get(cid, {})
        missing_rids = [rid for rid in union_rids if rid not in existing_map]
        if missing_rids:
            shuffled = list(union_rids)
            rng.shuffle(shuffled)
            pool_items = []
            for rid in shuffled:
                rec = retriever.get_reference_by_id(rid) or {}
                pool_items.append(
                    {
                        "ref_id": rid,
                        "title": rec.get("title", ""),
                        "findings": rec.get("key_evidence_summary", "")[:320],
                    }
                )
            sys_p = (
                "你是孤独症谱系障碍（ASD）儿童脑电与认知-运动评估领域的独立临床文献评审专家。\n"
                "请对下方候选 PubMed 文献逐篇进行严格盲评打分（0 / 1 / 2），不要偏袒任何来源：\n"
                "- 0 分（无关/临床噪声）：睡眠 EEG（如 sleep spindle / non-REM sleep）、纯癫痫/发作检测、非 ASD 主病（如川崎病/卒中）、动物模型（大鼠/小鼠）或与所查任务指标完全无关；\n"
                "- 1 分（部分相关）：属于 ASD 或儿童清醒 EEG/认知相关研究背景，但范式或脑电指标与本次查询核心需求匹配度一般；\n"
                "- 2 分（高度相关）：直接针对 ASD 儿童清醒态下的查询目标维度（如 P300/TBR/功能连接 wPLI/运动 Mu-Beta ERD/执行控制/反应时变异/静息态功率谱），能直接为本案例提供高价值循证支撑。\n"
                "必须为输入列表中的每一条 ref_id 输出且仅输出一条评分。"
            )
            usr_p = (
                f"案例编号：{cid}\n"
                f"激活评估维度：{dims}\n"
                f"检索查询词：{json.dumps(qs, ensure_ascii=False)}\n\n"
                f"待盲评候选文献池（共 {len(pool_items)} 篇，已打乱顺序）：\n"
                f"{json.dumps(pool_items, ensure_ascii=False)}"
            )
            print(f"[Exp 3b] Blind independent judge scoring {len(pool_items)} pooled papers for {cid} ...", flush=True)
            judged = llm.call_json("IndependentIRJudge", sys_p, usr_p, CasePoolJudgment)
            for j in judged.judgments:
                existing_map[j.ref_id] = int(j.relevance)
            cached_labels[cid] = existing_map
            cache_path.write_text(json.dumps(cached_labels, ensure_ascii=False, indent=2), encoding="utf-8")

    # Compute textbook IR metrics from blind independent labels
    per_case_rows: list[dict[str, Any]] = []
    for c in eval_cases:
        cid = c["case_id"]
        rel_map = cached_labels[cid]
        pool_rels = list(rel_map.values())
        for key, label_zh, _, _ in configs:
            rids = case_rankings[cid][key]
            rels = [int(rel_map.get(rid, 0)) for rid in rids]
            n = max(1, len(rels))
            per_case_rows.append(
                {
                    "case_id": cid,
                    "mode_key": key,
                    "mode_zh": label_zh,
                    "precision_at_6": round(sum(r >= 1 for r in rels) / n, 4),
                    "high_rel_at_6": round(sum(r == 2 for r in rels) / n, 4),
                    "noise_rate_at_6": round(sum(r == 0 for r in rels) / n, 4),
                    "ndcg_at_6": round(_ndcg_at_k(rels, pool_rels, k=6), 4),
                    "mrr_high_rel": round(_mrr_high_rel(rels), 4),
                    "mean_grade_0_2": round(float(np.mean(rels)), 4),
                }
            )

    df_pc = pd.DataFrame(per_case_rows)
    df_pc.to_csv(TABLES_DIR / "exp3b_rag_independent_ir_per_case.csv", index=False, encoding="utf-8-sig")

    summary_rows: list[dict[str, Any]] = []
    for key, label_zh, _, _ in configs:
        sub = df_pc[df_pc["mode_key"] == key]
        summary_rows.append(
            {
                "mode_key": key,
                "mode_zh": label_zh,
                "n_cases": len(sub),
                "precision_at_6_pct": round(float(sub["precision_at_6"].mean()) * 100.0, 2),
                "high_rel_at_6_pct": round(float(sub["high_rel_at_6"].mean()) * 100.0, 2),
                "noise_rate_at_6_pct": round(float(sub["noise_rate_at_6"].mean()) * 100.0, 2),
                "ndcg_at_6": round(float(sub["ndcg_at_6"].mean()), 4),
                "mrr_high_rel": round(float(sub["mrr_high_rel"].mean()), 4),
                "mean_grade_0_2": round(float(sub["mean_grade_0_2"].mean()), 4),
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "exp3b_rag_independent_ir_summary.csv", index=False, encoding="utf-8-sig")

    # ---- Figure 4b: Circular-Bias-Free Independent Judge IR Metrics (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.9))
    x = np.arange(len(df_sum))
    short_labels = ["TF-IDF\n(旧基线)", "TF-IDF\n+噪声过滤", "BM25+BGE\n+RRF", "BM25+BGE+RRF\n+精排 (Ours)"]
    w = 0.26

    b1 = ax1.bar(x - w, df_sum["precision_at_6_pct"], w, color="#2563EB", alpha=0.88, label="Precision@6 (相关 ≥1, %)")
    b2 = ax1.bar(x, df_sum["high_rel_at_6_pct"], w, color="#0D9488", alpha=0.90, label="HighRel@6 (高度相关 =2, %)")
    b3 = ax1.bar(x + w, df_sum["noise_rate_at_6_pct"], w, color="#EF4444", alpha=0.85, label="Noise@6 (无关噪声 =0, % ↓)")
    for bars, clr in [(b1, "#1E3A8A"), (b2, "#0F766E"), (b3, "#991B1B")]:
        for b in bars:
            ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=7.8, color=clr, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(short_labels, fontsize=9.2)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("百分比 (%)", fontsize=10)
    ax1.set_title(f"(a) 独立盲评裁判 Precision@6 / 高度相关率 / 噪声率 (N={len(eval_cases)})", fontsize=10.8, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="upper left", fontsize=8.2)

    w2 = 0.34
    b4 = ax2.bar(x - w2 / 2, df_sum["ndcg_at_6"], w2, color="#7C3AED", alpha=0.88, label="nDCG@6 (0–1 分级排序质量) ↑")
    b5 = ax2.bar(x + w2 / 2, df_sum["mrr_high_rel"], w2, color="#F59E0B", alpha=0.88, label="MRR (首个高度相关文献倒数排名) ↑")
    for bars, clr in [(b4, "#5B21B6"), (b5, "#B45309")]:
        for b in bars:
            ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.02, f"{b.get_height():.3f}", ha="center", va="bottom", fontsize=8.5, color=clr, fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(short_labels, fontsize=9.2)
    ax2.set_ylim(0, 1.15)
    ax2.set_ylabel("标准信息检索指标 (0–1)", fontsize=10)
    ax2.set_title("(b) 独立盲评裁判 nDCG@6 与 MRR（消除循环评测偏差）", fontsize=10.8, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8.3)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig4b_rag_independent_ir_metrics.png", dpi=300)
    plt.close(fig)

    summary = {
        "judge_model": llm.model,
        "n_cases": len(eval_cases),
        "total_unique_papers_blindly_judged": sum(len(v) for v in cached_labels.values()),
        "modes": summary_rows,
    }
    (TABLES_DIR / "exp3b_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Exp 3b] Circular-Bias-Free Independent IR Evaluation Completed!")
    for r in summary_rows:
        print(
            f"  - {r['mode_zh']:24s} | P@6={r['precision_at_6_pct']:5.1f}% | HighRel@6={r['high_rel_at_6_pct']:5.1f}% "
            f"| Noise@6={r['noise_rate_at_6_pct']:5.1f}% | nDCG@6={r['ndcg_at_6']:.4f} | MRR={r['mrr_high_rel']:.4f}"
        )
    return summary


if __name__ == "__main__":
    run_exp3b()
