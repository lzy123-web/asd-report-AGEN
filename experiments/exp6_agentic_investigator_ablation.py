"""Experiment 6 (Phase 8): Head-to-Head Ablation — Single-Shot Pipeline vs Bounded Tool-Using Evidence Investigator.

Compares on 5 diverse, challenging real clinical cases (identical Hybrid RAG, Writer Agent 4, & Work-2 B2 Verifier):
  1. DEMO_HOLDOUT_ASD_01      (Unseen ASD R3 with multi-dimensional cross-modal discordance)
  2. DEMO_NOISY_STRESS_01     (Low-QC noisy stress case requiring electrode/region QC drill-down)
  3. SINGLE_ASD_R1            (Rare R1 gross-motor laterality paradigm testing query refinement)
  4. MULTI_REAL_ASD32_R2_R3   (Real multi-task R2+R3 cognitive load drop)
  5. S1_REAL_CROSS_DAY_ASD01  (Real cross-day longitudinal revisit with [M-xx] memory tool)

Objective + Blinded Evaluation:
  - Active-dimension literature relevance coverage (objective tag match)
  - Mean Hybrid RAG relevance score of curated Top-6 papers & candidate pool exploration
  - Work-2 Verifier B2 trust score, 0% PMID fabrication, 0 parent jargon
  - Autonomous tool-calling metrics: steps, tool calls, query refinements, memory queries
  - Randomized, blinded 1-5 clinical judge (zero mention of tools/loops) on:
      literature_specificity, discordance_attribution_depth, claim_evidence_alignment, overall_clinical_quality
  - Transparent latency & token cost comparison
"""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from pydantic import BaseModel, Field

from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import run_five_agent_trustworthy_pipeline
from src.agents.report_renderer import render_draft_report_markdown
from src.agents.schemas import DraftReport
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
P7_REPORT_DIR = PROJECT_ROOT / "outputs" / "phase7" / "reports"

OUT_DIR = PROJECT_ROOT / "outputs" / "phase8"
CKPT_DIR = OUT_DIR / "checkpoints"
REPORT_DIR = OUT_DIR / "reports"
FIG_DIR = PROJECT_ROOT / "outputs" / "phase6" / "figures"

PARENT_JARGON_RE = re.compile(
    r"\b(?:TBR|ERD|ERS|dwPLI|wPLI|IES|P300|robust[_\s]*z)\b|ΔZ|相对功率|潜伏期|四分位距|功能连接|\[E-\d+\]|\[M-\d+\]",
    re.I,
)


class InvestigatorBlindJudgeScore(BaseModel):
    literature_specificity: float = Field(ge=1.0, le=5.0)
    discordance_attribution_depth: float = Field(ge=1.0, le=5.0)
    claim_evidence_alignment: float = Field(ge=1.0, le=5.0)
    overall_clinical_quality: float = Field(ge=1.0, le=5.0)
    brief_rationale_zh: str


def _eval_objective_metrics(
    out: dict[str, Any],
    retriever: ClinicalKnowledgeRetriever,
    latency_sec: float,
    tokens_used: int,
    llm_calls: int,
) -> dict[str, Any]:
    draft: DraftReport = out["draft_report"]
    kpack = out["knowledge_pack"]
    vr = out["verification_result"]
    inv_tr = out["investigation_trace"]
    ev = out["evidence_bundle"]

    active_dims = [
        d for d in ev.get("scope", {}).get("active_dimensions", []) if d != "signal_quality"
    ]
    lit_by_id = {r.ref_id: r for r in kpack.literature_references}

    # Objective active-dimension literature match rate:
    # For each active dimension section, check if at least 1 cited Ref-PMID matches that dimension!
    matched_dim_count = 0
    cited_any_pmid_dim_count = 0
    for sec in draft.professional_view.dimension_sections:
        if sec.dimension_key not in active_dims:
            continue
        sec_pmids = [r for r in sec.cited_ref_ids if r.startswith("Ref-PMID_")]
        if sec_pmids:
            cited_any_pmid_dim_count += 1
        dim_hit = False
        for rid in sec_pmids:
            ref_obj = lit_by_id.get(rid) or retriever.get_knowledge_reference_by_id(rid)
            if ref_obj is not None and sec.dimension_key in (ref_obj.relevant_dimensions or []):
                dim_hit = True
                break
        if dim_hit:
            matched_dim_count += 1

    n_active = max(1, len(active_dims))
    dim_tag_cov = round(matched_dim_count / n_active, 4)
    dim_cite_cov = round(cited_any_pmid_dim_count / n_active, 4)

    mean_rag_score = (
        round(float(np.mean([float(r.relevance_score) for r in kpack.literature_references])), 4)
        if kpack.literature_references
        else 0.0
    )
    cited_pmids = sorted({r for r in draft.all_cited_ref_ids if r.startswith("Ref-PMID_")})
    fab_pmids = [r for r in cited_pmids if retriever.get_reference_by_id(r) is None]

    par = draft.parent_view
    par_txt = " ".join([par.warm_overview_zh, *par.child_strengths_zh, *par.gentle_focus_areas_zh, *par.home_activity_tips_zh])
    jargon_hits = PARENT_JARGON_RE.findall(par_txt)

    return {
        "mode": inv_tr.mode,
        "active_dim_count": len(active_dims),
        "active_dim_pmid_cite_coverage": dim_cite_cov,
        "active_dim_exact_domain_match_coverage": dim_tag_cov,
        "mean_curated_rag_score": mean_rag_score,
        "unique_pubmed_cited_count": len(cited_pmids),
        "cited_pmids": cited_pmids,
        "fabricated_pmids_count": len(fab_pmids),
        "parent_jargon_count": len(jargon_hits),
        "verifier_passed": vr.passed,
        "verifier_overall_trust": round(vr.trust_scores.overall_trust_score, 4),
        "n_verifier_issues": len(vr.issues),
        "n_loop_steps": inv_tr.n_loop_steps,
        "n_tool_calls": inv_tr.n_tool_calls,
        "n_pubmed_searches": inv_tr.n_pubmed_searches,
        "n_query_refinements": inv_tr.n_query_refinements,
        "candidate_pubmed_pool_size": inv_tr.candidate_pubmed_pool_size,
        "memory_queried": inv_tr.memory_queried,
        "latency_sec": round(latency_sec, 2),
        "total_tokens": int(tokens_used),
        "llm_calls": int(llm_calls),
    }


def _blind_judge_pair(
    llm: UnifiedLLMClient,
    case_context_zh: str,
    draft_ss: DraftReport,
    draft_ag: DraftReport,
    swap: bool = False,
) -> dict[str, Any]:
    def _pack(d: DraftReport) -> dict[str, Any]:
        bib = [
            {
                "ref_id": r.ref_id,
                "title": r.title,
                "citation_meta": r.citation_meta,
                "summary": r.key_evidence_summary[:240],
            }
            for r in d.reference_bibliography
            if r.source_type == "pubmed_literature"
        ]
        return {
            "executive_summary_zh": d.professional_view.executive_summary_zh,
            "signal_quality_and_scope_statement_zh": d.professional_view.signal_quality_and_scope_statement_zh,
            "dimension_sections": [
                {
                    "dimension": s.dimension_name_zh,
                    "cross_modal_status": s.cross_modal_status,
                    "quantitative_summary_zh": s.quantitative_summary_zh,
                    "neuro_behavior_interpretation_zh": s.neuro_behavior_interpretation_zh,
                    "cited_ref_ids": s.cited_ref_ids,
                }
                for s in d.professional_view.dimension_sections
            ],
            "cross_task_comparison_zh": d.professional_view.cross_task_comparison_zh,
            "longitudinal_comparison_zh": d.professional_view.longitudinal_comparison_zh,
            "cited_pubmed_bibliography": bib,
        }

    sys_p = (
        "你是一位严格的儿童神经发育与临床脑电（EEG）报告评审专家。请严格依据给定案例背景，对一份匿名临床专业报告"
        "在以下 4 个维度给出 1.0–5.0 分客观评分（保留 1 位小数，要求严格拉开优劣差距）：\n"
        "1. literature_specificity（文献精准契合度：报告引用的 PubMed 文献标题与摘要是否紧扣该儿童的具体任务类型与异常生物标志物，"
        "而非泛泛的通用 ASD 综述或凑数文献）；\n"
        "2. discordance_attribution_depth（跨模态分歧与异常归因深度：是否结合具体异常脑电/行为指标、电极质量或跨任务/纵向信息深入分析神经-行为解离原因）；\n"
        "3. claim_evidence_alignment（论断-证据-文献闭环严谨性：量化描述、机制解读与所引文献内容是否准确对应、无张冠李戴或过度推断）；\n"
        "4. overall_clinical_quality（对临床康复师与神经科学评估的综合专业参考价值）。"
    )

    pairs = [("single_shot", draft_ss), ("agentic_investigator", draft_ag)]
    if swap:
        pairs = list(reversed(pairs))

    scores: dict[str, Any] = {}
    for label, d_obj in pairs:
        usr_p = (
            f"【案例临床背景】\n{case_context_zh}\n\n"
            f"【待评审匿名专业报告与所引 PubMed 文献明细】\n{json.dumps(_pack(d_obj), ensure_ascii=False)}"
        )
        res = llm.call_json("BlindExp6Judge", sys_p, usr_p, InvestigatorBlindJudgeScore, temperature=0.0)
        scores[label] = res.model_dump()
    return scores


def plot_exp6_figure(results: dict[str, Any], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.9), dpi=300)
    agg = results["aggregate"]
    cases = results["cases"]

    # Panel (a): Blinded Clinical Quality Comparison (1-5)
    ax = axes[0]
    labels_a = ["文献精准契合度", "分歧归因深度", "论断-文献严谨性", "综合临床质量"]
    keys_a = [
        "mean_literature_specificity",
        "mean_discordance_attribution_depth",
        "mean_claim_evidence_alignment",
        "mean_overall_clinical_quality",
    ]
    v_ss = [agg["single_shot"][k] for k in keys_a]
    v_ag = [agg["agentic_investigator"][k] for k in keys_a]
    x_a = np.arange(len(labels_a))
    w = 0.35
    b1 = ax.bar(x_a - w / 2, v_ss, w, label="Single-Shot (Agent 2→3 盲搜)", color="#94A3B8")
    b2 = ax.bar(x_a + w / 2, v_ag, w, label="Agentic Investigator (工具循环+反思补搜)", color="#2563EB")
    ax.set_xticks(x_a)
    ax.set_xticklabels(labels_a, fontsize=8.5, rotation=12)
    ax.set_ylim(0, 5.95)
    ax.set_ylabel("独立盲评得分 (1–5)")
    ax.set_title("(a) 专业报告质量盲评对比（n=5 挑战性真实病例）", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper left")
    for bar, v in zip(b1, v_ss):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, color="#475569")
    for bar, v in zip(b2, v_ag):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1D4ED8")

    # Panel (b): Objective Grounding & Retrieval Quality (%)
    ax = axes[1]
    labels_b = ["激活维度\n文献精准匹配率", "精选文献\n平均相关性", "工作二 B2\n可信总分"]
    v_ss_b = [
        agg["single_shot"]["mean_exact_domain_match_coverage"] * 100.0,
        agg["single_shot"]["mean_curated_rag_score"] * 100.0,
        agg["single_shot"]["mean_verifier_trust"] * 100.0,
    ]
    v_ag_b = [
        agg["agentic_investigator"]["mean_exact_domain_match_coverage"] * 100.0,
        agg["agentic_investigator"]["mean_curated_rag_score"] * 100.0,
        agg["agentic_investigator"]["mean_verifier_trust"] * 100.0,
    ]
    x_b = np.arange(len(labels_b))
    b3 = ax.bar(x_b - w / 2, v_ss_b, w, label="Single-Shot", color="#CBD5E1")
    b4 = ax.bar(x_b + w / 2, v_ag_b, w, label="Agentic Investigator", color="#0EA5E9")
    ax.set_xticks(x_b)
    ax.set_xticklabels(labels_b, fontsize=8.8)
    ax.set_ylim(0, 118)
    ax.set_ylabel("得分 / 比例 (%)")
    ax.set_title("(b) 客观文献匹配率、相关性与核验可信度", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=8.0, loc="upper left")
    for bar, v in zip(b3, v_ss_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.0, color="#475569")
    for bar, v in zip(b4, v_ag_b):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#0369A1")

    # Panel (c): Per-Case Autonomous Tool Exploration & Query Refinement Behavior
    ax = axes[2]
    short_names = [
        c["case_id"]
        .replace("DEMO_HOLDOUT_ASD_01", "Holdout\nASD-R3")
        .replace("DEMO_NOISY_STRESS_01", "Noisy\nStress")
        .replace("SINGLE_ASD_R1", "Single\nASD-R1")
        .replace("MULTI_REAL_ASD32_R2_R3", "Multi\nR2+R3")
        .replace("S1_REAL_CROSS_DAY_ASD01", "CrossDay\nASD01")
        for c in cases
    ]
    x_c = np.arange(len(short_names))
    n_calls = [c["agentic_investigator"]["n_tool_calls"] for c in cases]
    n_pool = [c["agentic_investigator"]["candidate_pubmed_pool_size"] for c in cases]
    n_ref = [c["agentic_investigator"]["n_query_refinements"] for c in cases]
    wc = 0.27
    ax.bar(x_c - wc, n_calls, wc, label="只读工具调用次", color="#7C3AED")
    ax.bar(x_c, n_pool, wc, label="探索候选文献池", color="#10B981")
    ax.bar(x_c + wc, n_ref, wc, label="反思改词补搜次", color="#F59E0B")
    ax.set_xticks(x_c)
    ax.set_xticklabels(short_names, fontsize=8.2)
    ax.set_ylabel("次数 / 文献篇数")
    ax.set_ylim(0, max(max(n_calls + n_pool + [10]) * 1.28, 12))
    ax.set_title("(c) 调查员自主工具探索与反思改词轨迹", fontsize=10.8, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(fontsize=7.8, loc="upper left")
    for i in range(len(x_c)):
        ax.text(x_c[i] - wc, n_calls[i] + 0.3, str(n_calls[i]), ha="center", va="bottom", fontsize=7.6, color="#5B21B6", fontweight="bold")
        ax.text(x_c[i], n_pool[i] + 0.3, str(n_pool[i]), ha="center", va="bottom", fontsize=7.6, color="#047857", fontweight="bold")
        ax.text(x_c[i] + wc, n_ref[i] + 0.3, str(n_ref[i]), ha="center", va="bottom", fontsize=7.6, color="#B45309", fontweight="bold")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)
    llm = UnifiedLLMClient()

    case_specs = [
        {
            "case_id": "DEMO_HOLDOUT_ASD_01",
            "evidence_path": P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json",
            "context_zh": "留出集 ASD 儿童 R3 任务，存在多维度显著跨模态分歧与反应时/感知效率异常，需要紧扣具体脑电异常指标检索文献并深入归因。",
        },
        {
            "case_id": "DEMO_NOISY_STRESS_01",
            "evidence_path": P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json",
            "context_zh": "高噪声压力测试病例（低信号质量、多通道坏导），要求严谨下钻通道质控与拒答边界，避免过度解读脑电并引用恰当方法学/行为文献。",
        },
        {
            "case_id": "SINGLE_ASD_R1",
            "evidence_path": P4_DEMO_DIR / "SINGLE_ASD_R1_evidence.json",
            "context_zh": "单任务 R1 粗大运动举手模仿范式（无行为按键、核心为左右手运动皮层 C3/C4 Mu/Beta 节律 ERD 偏侧化），极考验检索词是否精准贴合运动偏侧化而非泛化 R3/P300 文献。",
        },
        {
            "case_id": "MULTI_REAL_ASD32_R2_R3",
            "evidence_path": P4_DEMO_DIR / "MULTI_REAL_ASD32_R2_R3_evidence.json",
            "context_zh": "真实 ASD_32 多任务（R2+R3）同步采集案例，呈现 R2 正确率高而 R3 高难度负荷下骤降及显著 P300/连接异常，需要跨难度负荷与执行控制文献支撑。",
        },
        {
            "case_id": "S1_REAL_CROSS_DAY_ASD01",
            "evidence_path": P7_REPORT_DIR / "S1_REAL_CROSS_DAY_ASD01_stateful_evidence.json",
            "context_zh": "真实跨日复测病例（ASD_01，3 天前与本次均完成 R3），含 [M-xx] 纵向记忆（感知效率 ΔZ=+0.952 提升、额中央 TBR 大幅下降、四维跨模态分歧），需融合纵向重测文献与分歧机制解读。",
        },
    ]

    print("=== [Exp6] Single-Shot vs Bounded Tool-Using Evidence Investigator Ablation (n=5) ===", flush=True)
    case_results: list[dict[str, Any]] = []

    for idx, spec in enumerate(case_specs):
        cid = spec["case_id"]
        ckpt_p = CKPT_DIR / f"{cid}.json"
        if ckpt_p.exists():
            print(f"  [{idx+1}/{len(case_specs)}] Loaded cached {cid}", flush=True)
            case_results.append(json.loads(ckpt_p.read_text(encoding="utf-8")))
            continue

        ev = json.loads(spec["evidence_path"].read_text(encoding="utf-8"))
        print(f"  [{idx+1}/{len(case_specs)}] Running Single-Shot vs Agentic Investigator on {cid}...", flush=True)

        # 1) Single-Shot baseline
        n0, tok0 = len(llm.metrics), sum(m.total_tokens for m in llm.metrics)
        t0 = time.perf_counter()
        out_ss = run_five_agent_trustworthy_pipeline(
            ev, llm=llm, retriever=retriever, max_revision_rounds=0, investigation_mode="single_shot"
        )
        dt_ss = time.perf_counter() - t0
        ev_ss = _eval_objective_metrics(
            out_ss, retriever, dt_ss, sum(m.total_tokens for m in llm.metrics) - tok0, len(llm.metrics) - n0
        )

        # 2) Bounded Tool-Using Evidence Investigator (max_steps=4)
        n1, tok1 = len(llm.metrics), sum(m.total_tokens for m in llm.metrics)
        t1 = time.perf_counter()
        out_ag = run_five_agent_trustworthy_pipeline(
            ev, llm=llm, retriever=retriever, max_revision_rounds=0, investigation_mode="agentic", max_investigator_steps=4
        )
        dt_ag = time.perf_counter() - t1
        ev_ag = _eval_objective_metrics(
            out_ag, retriever, dt_ag, sum(m.total_tokens for m in llm.metrics) - tok1, len(llm.metrics) - n1
        )

        # 3) Blinded Independent Clinical Judge (alternating A/B order)
        judge = _blind_judge_pair(
            llm, spec["context_zh"], out_ss["draft_report"], out_ag["draft_report"], swap=(idx % 2 == 1)
        )
        ev_ss["judge"] = judge["single_shot"]
        ev_ag["judge"] = judge["agentic_investigator"]

        # Persist Agentic reports & tool-call traces for inspection
        (REPORT_DIR / f"{cid}_agentic_report.md").write_text(
            render_draft_report_markdown(out_ag["draft_report"], out_ag["evidence_bundle"]), encoding="utf-8"
        )
        (REPORT_DIR / f"{cid}_agentic_interactive.html").write_text(
            export_interactive_html_report(
                out_ag["draft_report"],
                out_ag["evidence_bundle"],
                verification_result=out_ag["verification_result"].model_dump(),
            ),
            encoding="utf-8",
        )
        (REPORT_DIR / f"{cid}_investigation_trace.json").write_text(
            out_ag["investigation_trace"].model_dump_json(indent=2), encoding="utf-8"
        )

        rec = {
            "case_id": cid,
            "single_shot": ev_ss,
            "agentic_investigator": ev_ag,
            "investigation_trace_summary": {
                "selection_rationale_zh": out_ag["investigation_trace"].selection_rationale_zh,
                "tool_calls": [t.model_dump() for t in out_ag["investigation_trace"].tool_calls],
            },
        }
        ckpt_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        case_results.append(rec)
        print(
            f"    {cid}: Judge Overall SS={ev_ss['judge']['overall_clinical_quality']} vs AG={ev_ag['judge']['overall_clinical_quality']} | "
            f"LitSpec SS={ev_ss['judge']['literature_specificity']} vs AG={ev_ag['judge']['literature_specificity']} | "
            f"DimMatch SS={ev_ss['active_dim_exact_domain_match_coverage']:.0%} vs AG={ev_ag['active_dim_exact_domain_match_coverage']:.0%} | "
            f"Tools={ev_ag['n_tool_calls']} (Refines={ev_ag['n_query_refinements']}, Pool={ev_ag['candidate_pubmed_pool_size']}) | "
            f"Trust SS={ev_ss['verifier_overall_trust']} vs AG={ev_ag['verifier_overall_trust']}",
            flush=True,
        )

    def _agg(method: str, *keys: str) -> float:
        vals = []
        for c in case_results:
            cur: Any = c[method]
            for k in keys:
                cur = cur[k]
            vals.append(float(cur))
        return round(float(np.mean(vals)), 4)

    aggregate = {}
    for m in ("single_shot", "agentic_investigator"):
        aggregate[m] = {
            "mean_literature_specificity": round(_agg(m, "judge", "literature_specificity"), 3),
            "mean_discordance_attribution_depth": round(_agg(m, "judge", "discordance_attribution_depth"), 3),
            "mean_claim_evidence_alignment": round(_agg(m, "judge", "claim_evidence_alignment"), 3),
            "mean_overall_clinical_quality": round(_agg(m, "judge", "overall_clinical_quality"), 3),
            "mean_pmid_cite_coverage": _agg(m, "active_dim_pmid_cite_coverage"),
            "mean_exact_domain_match_coverage": _agg(m, "active_dim_exact_domain_match_coverage"),
            "mean_curated_rag_score": _agg(m, "mean_curated_rag_score"),
            "mean_unique_pubmed_cited": round(_agg(m, "unique_pubmed_cited_count"), 2),
            "total_fabricated_pmids": int(sum(c[m]["fabricated_pmids_count"] for c in case_results)),
            "mean_parent_jargon": round(_agg(m, "parent_jargon_count"), 2),
            "mean_verifier_trust": _agg(m, "verifier_overall_trust"),
            "mean_loop_steps": round(_agg(m, "n_loop_steps"), 2),
            "mean_tool_calls": round(_agg(m, "n_tool_calls"), 2),
            "mean_pubmed_searches": round(_agg(m, "n_pubmed_searches"), 2),
            "mean_query_refinements": round(_agg(m, "n_query_refinements"), 2),
            "mean_candidate_pool_size": round(_agg(m, "candidate_pubmed_pool_size"), 2),
            "mean_latency_sec": round(_agg(m, "latency_sec"), 2),
            "mean_total_tokens": round(_agg(m, "total_tokens"), 1),
        }

    final_payload = {
        "n_cases": len(case_results),
        "cases": case_results,
        "aggregate": aggregate,
        "llm_usage_summary": llm.get_usage_summary(),
    }
    out_json = OUT_DIR / "exp6_agentic_investigator_results.json"
    out_json.write_text(json.dumps(final_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    fig_path = FIG_DIR / "fig7_agentic_investigator_ablation.png"
    plot_exp6_figure(final_payload, fig_path)
    print(f"Saved Exp6 results to {out_json}", flush=True)
    print(f"Saved Exp6 figure to {fig_path}", flush=True)


if __name__ == "__main__":
    main()
