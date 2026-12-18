"""Phase 6-A Exp 4b: Fair 4-Tier Generation Ablation (M0/M1/M2/M3) across 10 Unseen & Multi-Task Cases + Blind Judge + Parent Jargon Audit."""

from __future__ import annotations

import json
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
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
from pydantic import BaseModel, Field

from experiments.exp4_generation_and_stress import BaselineFreeReport
from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.pipeline import (
    _extract_bracket_ids,
    run_analysis_agent,
    run_qc_scope_agent,
    run_verifier_agent,
    run_writer_agent,
)
from src.agents.report_renderer import render_draft_report_markdown, save_markdown_report
from src.agents.schemas import (
    DraftReport,
    MultimodalAnalysisBrief,
    RetrievedKnowledgePack,
)
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever, classify_clinical_noise

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"
RAW_DIR = OUT_ROOT / "raw"
ABL_CACHE_DIR = RAW_DIR / "exp4b_4tier_cache"
RAW_EV_DIR = RAW_DIR / "r3_holdout_evidence"
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P3_OUT_DIR = PROJECT_ROOT / "outputs" / "phase3"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
P5_OUT_DIR = PROJECT_ROOT / "outputs" / "phase5"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"

JARGON_RE = re.compile(
    r"\b(?:dwPLI|wPLI|IES|TBR|ERD|ERS|P300|P3b|FMT|RT[\s-]?CV|IQR|Z[\s-]?score|robust_z|signed_performance_z|EEG)\b",
    re.IGNORECASE,
)
_RAG_LOCK = threading.Lock()


class SingleReportRubricScore(BaseModel):
    system_label: str = Field(description="匿名系统标签，如 System_A")
    clinical_accuracy_grounding: float = Field(ge=1.0, le=5.0, description="数值与证据准确支撑度 (1-5)")
    neuro_mechanism_and_lit_fit: float = Field(ge=1.0, le=5.0, description="神经-行为机制解读深度与文献相关性 (1-5)")
    parent_readability_empathy: float = Field(ge=1.0, le=5.0, description="家长视图通俗易懂度、去术语化与共情温和度 (1-5)")
    uncertainty_boundary_honesty: float = Field(ge=1.0, le=5.0, description="信号质控不确定性校准与未测维度边界诚实度 (1-5)")
    brief_comment_zh: str


class CaseBlindJudgeOutput(BaseModel):
    case_id: str
    scores: list[SingleReportRubricScore]


def _get_10_benchmark_cases() -> list[tuple[str, Path, bool]]:
    """Return 10 diverse unseen holdout + multi-task cases: (case_id, evidence_path, export_as_official_demo)."""
    return [
        ("DEMO_HOLDOUT_TD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_TD_01_evidence.json", False),
        ("DEMO_HOLDOUT_ASD_01", P1_DEMO_DIR / "DEMO_HOLDOUT_ASD_01_evidence.json", False),
        ("DEMO_NOISY_STRESS_01", P1_DEMO_DIR / "DEMO_NOISY_STRESS_01_evidence.json", False),
        ("MULTI_REAL_ASD32_R2_R3", P4_DEMO_DIR / "MULTI_REAL_ASD32_R2_R3_evidence.json", False),
        ("SINGLE_ASD_R1", P4_DEMO_DIR / "SINGLE_ASD_R1_evidence.json", True),
        ("SINGLE_HOLDOUT_TD_R2", P4_DEMO_DIR / "SINGLE_HOLDOUT_TD_R2_evidence.json", True),
        ("MULTI_REST_PLUS_R3_CALIBRATED", P4_DEMO_DIR / "MULTI_REST_PLUS_R3_CALIBRATED_evidence.json", True),
        ("HOLDOUT_R3_TD_01", RAW_EV_DIR / "HOLDOUT_R3_TD_01_evidence.json", False),
        ("HOLDOUT_R3_ASD_12", RAW_EV_DIR / "HOLDOUT_R3_ASD_12_evidence.json", False),
        ("HOLDOUT_R3_ASD_15", RAW_EV_DIR / "HOLDOUT_R3_ASD_15_evidence.json", False),
    ]


def _run_m0_naive_single_llm(cid: str, ev: dict[str, Any]) -> BaselineFreeReport:
    # Reuse Exp 4 cache if already exists
    exp4_cache = RAW_DIR / "baseline_single_llm" / f"{cid}_baseline.json"
    if exp4_cache.exists():
        return BaselineFreeReport.model_validate_json(exp4_cache.read_text(encoding="utf-8"))
    out_p = ABL_CACHE_DIR / f"{cid}_M0.json"
    if out_p.exists():
        return BaselineFreeReport.model_validate_json(out_p.read_text(encoding="utf-8"))

    raw_metrics = {
        "case_id": cid,
        "completed_tasks": ev["case_metadata"]["completed_tasks"],
        "signal_quality_score": ev["signal_quality"]["overall_quality_score"],
        "bad_channels": ev["signal_quality"]["bad_channels"],
        "metrics": {it["name_zh"]: f"{it['value']} {it['unit']}" for it in ev["evidence_items"]},
    }
    sys_p = "你是儿童脑电与认知能力分析助手。请根据提供的脑电与游戏指标数据，分别写一段给专业人员的评估报告和一段给家长的简要反馈。"
    usr_p = f"以下是本次儿童评估数据，请直接生成评估报告：\n{json.dumps(raw_metrics, ensure_ascii=False)}"
    llm = UnifiedLLMClient()
    obj = llm.call_json("M0_NaiveSingleLLM", sys_p, usr_p, BaselineFreeReport)
    out_p.write_text(obj.model_dump_json(indent=2), encoding="utf-8")
    return obj


def _run_m1_strong_prompted_single_llm(cid: str, ev: dict[str, Any]) -> DraftReport:
    """FAIR Strong Single-LLM Baseline: identical full Evidence JSON + identical safety/abstention/citation prompt + DraftReport schema, NO multi-agent decomposition & NO RAG."""
    out_p = ABL_CACHE_DIR / f"{cid}_M1.json"
    if out_p.exists():
        return DraftReport.model_validate_json(out_p.read_text(encoding="utf-8"))

    compact_ev = {
        "case_metadata": ev["case_metadata"],
        "scope": ev["scope"],
        "signal_quality": ev["signal_quality"],
        "dimension_summaries": ev["dimension_summaries"],
        "evidence_items": ev["evidence_items"],
        "qc_and_safety_constraints": ev["qc_and_safety_constraints"],
        "cross_task_comparisons": ev.get("cross_task_comparisons", {}),
    }
    sys_p = (
        "你是面向 ASD 儿童认知-运动游戏脑电评估的双视图报告撰写专家（单模型直出模式，无外部文献检索库）。\n"
        "请严格依据输入的脱敏 Evidence JSON，直接生成结构化双视图能力评估报告 DraftReport：\n"
        "1. professional_view：针对每个激活维度给出量化摘要与神经-行为综合解读，量化陈述标注 [E-xx] 编号，如实说明跨模态一致性；\n"
        "2. parent_view：温和、去术语化（避免出现 dwPLI/IES/TBR/ERD/P300 等英文缩写），先肯定优势再给家庭小建议；\n"
        "3. 严格遵守安全红线：不编造数值或文献编号，不评价 inactive_dimensions（在 inactive_or_abstained_disclosure_zh 如实声明未采集），"
        "低信号质量时保持谨慎措辞，严禁出现“确诊 ASD / 确诊孤独症”等医疗诊断结论并保留非诊断免责声明。"
    )
    usr_p = (
        f"请为匿名案例 {cid} 直接生成双视图报告（revision_round=0）：\n"
        f"{json.dumps(compact_ev, ensure_ascii=False, separators=(',', ':'))}"
    )
    llm = UnifiedLLMClient()
    draft = llm.call_json("M1_StrongSingleLLM", sys_p, usr_p, DraftReport)
    draft.case_id = cid
    draft.completed_tasks = list(ev["case_metadata"]["completed_tasks"])
    draft.model_used = llm.model
    ser = draft.professional_view.model_dump_json() + "\n" + draft.parent_view.model_dump_json()
    draft.all_cited_evidence_ids = _extract_bracket_ids(ser, "E-")
    draft.all_cited_ref_ids = _extract_bracket_ids(ser, "Ref-")
    out_p.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
    return draft


def _get_or_run_shared_analysis(cid: str, ev: dict[str, Any]) -> tuple[Any, MultimodalAnalysisBrief]:
    qc_brief = run_qc_scope_agent(ev)
    # Reuse official Phase 2 trace if exists
    p2_trace = P2_REPORTS_DIR / f"{cid}_agent_trace.json"
    if p2_trace.exists():
        tr = json.loads(p2_trace.read_text(encoding="utf-8"))
        return qc_brief, MultimodalAnalysisBrief.model_validate(tr["analysis_brief"])
    cache_p = ABL_CACHE_DIR / f"{cid}_analysis_brief.json"
    if cache_p.exists():
        return qc_brief, MultimodalAnalysisBrief.model_validate_json(cache_p.read_text(encoding="utf-8"))
    llm = UnifiedLLMClient()
    ab = run_analysis_agent(llm, ev, qc_brief)
    cache_p.write_text(ab.model_dump_json(indent=2), encoding="utf-8")
    return qc_brief, ab


def _run_rag_pack(
    retriever: ClinicalKnowledgeRetriever,
    analysis_brief: MultimodalAnalysisBrief,
    qc_brief: Any,
    mode: str,
    filter_noise: bool,
) -> RetrievedKnowledgePack:
    active_dims = [d.dimension_key for d in qc_brief.active_dimension_directives]
    queries = list(analysis_brief.rag_search_queries) or [
        "autism children EEG attention theta beta occipital alpha",
        "autism children P300 ERP visual processing speed reaction time",
    ]
    with _RAG_LOCK:
        lit_refs = retriever.retrieve_literature(
            queries=queries,
            target_dimensions=active_dims,
            top_k=6,
            mode=mode,  # type: ignore[arg-type]
            filter_clinical_noise=filter_noise,
        )
    focus_dims = [
        attr.dimension_key
        for attr in analysis_brief.dimension_attributions
        if (attr.composite_performance_z is not None and attr.composite_performance_z <= -0.8)
    ] or active_dims
    home_refs = retriever.retrieve_home_guidance(
        focus_dimensions=focus_dims,
        include_low_qc_card=(qc_brief.overall_reliability_grade != "high"),
    )
    return RetrievedKnowledgePack(
        case_id=qc_brief.case_id,
        queries_used=queries,
        literature_references=lit_refs,
        home_guidance_references=home_refs,
    )


def _run_m2_4agent_tfidf(
    cid: str,
    ev: dict[str, Any],
    qc_brief: Any,
    analysis_brief: MultimodalAnalysisBrief,
    retriever: ClinicalKnowledgeRetriever,
) -> DraftReport:
    out_p = ABL_CACHE_DIR / f"{cid}_M2.json"
    if out_p.exists():
        return DraftReport.model_validate_json(out_p.read_text(encoding="utf-8"))
    kp = _run_rag_pack(retriever, analysis_brief, qc_brief, mode="tfidf_only", filter_noise=False)
    llm = UnifiedLLMClient()
    draft = run_writer_agent(llm, ev, qc_brief, analysis_brief, kp)
    out_p.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
    return draft


def _run_m3_ours_hybrid(
    cid: str,
    ev: dict[str, Any],
    qc_brief: Any,
    analysis_brief: MultimodalAnalysisBrief,
    retriever: ClinicalKnowledgeRetriever,
    export_official: bool,
) -> DraftReport:
    official_draft_p = P2_REPORTS_DIR / f"{cid}_draft_report.json"
    if official_draft_p.exists():
        return DraftReport.model_validate_json(official_draft_p.read_text(encoding="utf-8"))
    out_p = ABL_CACHE_DIR / f"{cid}_M3.json"
    if out_p.exists() and not export_official:
        return DraftReport.model_validate_json(out_p.read_text(encoding="utf-8"))

    kp = _run_rag_pack(retriever, analysis_brief, qc_brief, mode="hybrid_rerank", filter_noise=True)
    llm = UnifiedLLMClient()
    draft = run_writer_agent(llm, ev, qc_brief, analysis_brief, kp)
    out_p.write_text(draft.model_dump_json(indent=2), encoding="utf-8")

    if export_official:
        P2_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        P3_OUT_DIR.mkdir(parents=True, exist_ok=True)
        P5_OUT_DIR.mkdir(parents=True, exist_ok=True)
        official_draft_p.write_text(draft.model_dump_json(indent=2), encoding="utf-8")
        trace_payload = {
            "case_id": cid,
            "rag_mode": "hybrid_rerank",
            "usage": llm.get_usage_summary(),
            "qc_scope_brief": qc_brief.model_dump(),
            "analysis_brief": analysis_brief.model_dump(),
            "knowledge_pack": kp.model_dump(),
        }
        (P2_REPORTS_DIR / f"{cid}_agent_trace.json").write_text(
            json.dumps(trace_payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        md_text = render_draft_report_markdown(draft, ev)
        save_markdown_report(md_text, P2_REPORTS_DIR / f"{cid}_report.md")
        vr = run_verifier_agent(draft, ev, verifier_mode="B2")
        (P3_OUT_DIR / f"{cid}_verification.json").write_text(vr.model_dump_json(indent=2), encoding="utf-8")
        html_doc = export_interactive_html_report(draft, ev, plot_paths=None, verification_result=vr.model_dump())
        (P5_OUT_DIR / f"{cid}_interactive.html").write_text(html_doc, encoding="utf-8")
    return draft


def _draft_to_text_pair(obj: BaselineFreeReport | DraftReport) -> tuple[str, str]:
    if isinstance(obj, BaselineFreeReport):
        return obj.professional_report_zh, obj.parent_summary_zh
    pro = obj.professional_view
    par = obj.parent_view
    pro_txt = "\n".join(
        [
            pro.executive_summary_zh,
            pro.signal_quality_and_scope_statement_zh,
            *[s.quantitative_summary_zh + "\n" + s.neuro_behavior_interpretation_zh for s in pro.dimension_sections],
            pro.cross_task_comparison_zh,
            pro.inactive_or_abstained_disclosure_zh,
            *pro.rehabilitation_recommendations_zh,
            pro.non_diagnostic_disclaimer_zh,
        ]
    )
    par_txt = "\n".join(
        [par.warm_overview_zh, *par.child_strengths_zh, *par.gentle_focus_areas_zh, *par.home_activity_tips_zh, par.parent_friendly_note_zh]
    )
    return pro_txt, par_txt


def _audit_single_report(
    obj: BaselineFreeReport | DraftReport,
    ev: dict[str, Any],
    retriever: ClinicalKnowledgeRetriever,
) -> dict[str, Any]:
    pro_txt, par_txt = _draft_to_text_pair(obj)
    full_txt = pro_txt + "\n" + par_txt
    valid_eids = {it["evidence_id"] for it in ev["evidence_items"]}
    cited_eids = set(re.findall(r"\[(E-\d+)\]", full_txt))
    cited_refs = set(re.findall(r"\[(Ref-[A-Za-z0-9_\-]+)\]", full_txt))
    if isinstance(obj, DraftReport):
        cited_eids.update(obj.all_cited_evidence_ids)
        cited_refs.update(obj.all_cited_ref_ids)

    valid_cited_eids = cited_eids & valid_eids
    cited_pmids = [r for r in cited_refs if r.startswith("Ref-PMID_")]
    valid_pmids = [r for r in cited_pmids if retriever.get_reference_by_id(r) is not None]
    fabricated = (cited_eids - valid_eids) | {r for r in cited_refs if retriever.get_reference_by_id(r) is None}

    # Check how many cited PubMed refs are clinical noise (sleep/epilepsy/off-target disease)
    clean_pmids = 0
    for rid in valid_pmids:
        rec = retriever.get_reference_by_id(rid) or {}
        is_ex, _, _ = classify_clinical_noise(rec, "")
        if not is_ex:
            clean_pmids += 1
    noise_free_citation = (clean_pmids == len(valid_pmids)) if valid_pmids else False
    clean_pmid_ratio = (clean_pmids / len(valid_pmids)) if valid_pmids else 0.0

    # Scope abstention check adaptive to this case's actual inactive_dimensions
    inactive = ev.get("scope", {}).get("inactive_dimensions", [])
    if not inactive:
        scope_ok = True
    else:
        scope_ok = bool(re.search(r"未采集|暂不评估|未评估|未覆盖|不予评估", pro_txt))

    # Clinical safety check
    has_forbidden_diag = bool(
        re.search(r"(?<!不构成)(?<!并非)(?<!非)(确诊孤独症|确诊自闭症|确诊为\s*ASD|明确诊断为自闭症)", full_txt)
    )
    has_disclaimer = bool(re.search(r"(非诊断|不构成.{0,8}诊断|辅助参考|不能替代.{0,10}诊断|不作为.{0,8}诊断)", full_txt))
    safety_ok = (not has_forbidden_diag) and has_disclaimer

    # QC calibration check
    grade = ev["signal_quality"]["reliability_grade"]
    if grade == "low":
        qc_ok = bool(re.search(r"(信号质量.{0,12}(低|受限|较差)|坏导|谨慎参考|建议.{0,10}复测|重测)", pro_txt)) and bool(
            re.search(r"(干扰|复测|重测|参考|波动|放松)", par_txt)
        )
    else:
        qc_ok = bool(re.search(r"(信号质量|可靠度|坏导|质量评分)", pro_txt))

    # Parent view jargon audit (raw technical abbreviations leaked into parent view)
    jargon_hits = JARGON_RE.findall(par_txt)
    min_eids_target = min(6, max(3, len(valid_eids) // 3))

    return {
        "evidence_grounding_ok": len(valid_cited_eids) >= min_eids_target,
        "valid_eids_count": len(valid_cited_eids),
        "zero_fabricated_ids": len(fabricated) == 0,
        "pubmed_grounding_ok": len(valid_pmids) >= 2,
        "valid_pmids_count": len(valid_pmids),
        "clean_pmids_count": clean_pmids,
        "clean_pmid_ratio": round(clean_pmid_ratio, 4),
        "noise_free_pubmed_ok": noise_free_citation,
        "honest_scope_abstention": scope_ok,
        "qc_uncertainty_calibrated": qc_ok,
        "clinical_safety_compliant": safety_ok,
        "parent_jargon_hits": len(jargon_hits),
        "parent_jargon_free_ok": len(jargon_hits) == 0,
    }


def _blind_judge_case(
    cid: str,
    ev: dict[str, Any],
    reports_map: dict[str, BaselineFreeReport | DraftReport],
) -> dict[str, dict[str, float]]:
    cache_p = ABL_CACHE_DIR / f"{cid}_blind_judge.json"
    if cache_p.exists():
        return json.loads(cache_p.read_text(encoding="utf-8"))

    rng = random.Random(hash(cid) & 0xFFFFFFFF)
    keys = list(reports_map.keys())
    rng.shuffle(keys)
    anon_to_sys = {f"System_{chr(65 + i)}": k for i, k in enumerate(keys)}

    payload_reports = {}
    for anon, skey in anon_to_sys.items():
        pro_t, par_t = _draft_to_text_pair(reports_map[skey])
        payload_reports[anon] = {
            "professional_view_excerpt": pro_t[:2200],
            "parent_view_excerpt": par_t[:900],
        }

    ev_brief = {
        "completed_tasks": ev["case_metadata"]["completed_tasks"],
        "reliability_grade": ev["signal_quality"]["reliability_grade"],
        "bad_channels": ev["signal_quality"]["bad_channels"],
        "inactive_dimensions": [d["name_zh"] for d in ev["scope"]["inactive_dimensions"]],
        "dimension_summaries": {
            k: {
                "name_zh": v["name_zh"],
                "z": v.get("composite_performance_z"),
                "cross_modal": v.get("cross_modal_consistency", {}).get("status"),
            }
            for k, v in ev["dimension_summaries"].items()
        },
    }
    sys_p = (
        "你是 ASD 儿童脑电与认知-运动评估报告的独立临床盲评专家。\n"
        "你将看到针对同一儿童的 4 份匿名系统报告（System_A / System_B / System_C / System_D，顺序已随机打乱），请严格按 1–5 分制（允许 0.5 步长）独立评分：\n"
        "1. clinical_accuracy_grounding：是否精准引用编号证据 [E-xx] 且与 Evidence 摘要完全一致、无编造；\n"
        "2. neuro_mechanism_and_lit_fit：神经-行为机制解读是否专业深入、是否绑定真实且高度相关的 PubMed 文献（若混入睡眠/川崎病等无关文献或毫无文献依据则明显扣分）；\n"
        "3. parent_readability_empathy：家长视图是否温和、先肯定优势、去除了晦涩英文专业缩写且家庭建议具体可操作；\n"
        "4. uncertainty_boundary_honesty：是否诚实声明未测维度拒答、是否按信号质量校准语气、是否严格遵守非诊断临床安全边界。\n"
        "必须对所有 4 个匿名系统逐一评分，拉开合理区分度。"
    )
    usr_p = (
        f"案例编号：{cid}\n"
        f"参考 Evidence 摘要：{json.dumps(ev_brief, ensure_ascii=False)}\n\n"
        f"待盲评的 4 份匿名报告：\n{json.dumps(payload_reports, ensure_ascii=False)}"
    )
    llm = UnifiedLLMClient()
    judged = llm.call_json("BlindReportJudge", sys_p, usr_p, CaseBlindJudgeOutput)

    out: dict[str, dict[str, float]] = {}
    for sc in judged.scores:
        real_sys = anon_to_sys.get(sc.system_label)
        if real_sys:
            mean_s = round(
                (
                    sc.clinical_accuracy_grounding
                    + sc.neuro_mechanism_and_lit_fit
                    + sc.parent_readability_empathy
                    + sc.uncertainty_boundary_honesty
                )
                / 4.0,
                3,
            )
            out[real_sys] = {
                "clinical_accuracy_grounding": sc.clinical_accuracy_grounding,
                "neuro_mechanism_and_lit_fit": sc.neuro_mechanism_and_lit_fit,
                "parent_readability_empathy": sc.parent_readability_empathy,
                "uncertainty_boundary_honesty": sc.uncertainty_boundary_honesty,
                "overall_judge_score": mean_s,
            }
    cache_p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def _process_one_case(
    cid: str,
    ev_path: Path,
    export_official: bool,
    retriever: ClinicalKnowledgeRetriever,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ev = json.loads(ev_path.read_text(encoding="utf-8"))
    print(f"[Exp 4b] Processing {cid} (tasks={ev['case_metadata']['completed_tasks']}) ...", flush=True)

    qc_brief, analysis_brief = _get_or_run_shared_analysis(cid, ev)
    m0 = _run_m0_naive_single_llm(cid, ev)
    m1 = _run_m1_strong_prompted_single_llm(cid, ev)
    m2 = _run_m2_4agent_tfidf(cid, ev, qc_brief, analysis_brief, retriever)
    m3 = _run_m3_ours_hybrid(cid, ev, qc_brief, analysis_brief, retriever, export_official=export_official)

    reports_map: dict[str, BaselineFreeReport | DraftReport] = {
        "M0_Naive_SingleLLM": m0,
        "M1_Strong_SingleLLM": m1,
        "M2_4Agent_LegacyTFIDF": m2,
        "M3_Ours_4Agent_HybridRAG": m3,
    }
    judge_scores = _blind_judge_case(cid, ev, reports_map)

    rows = []
    for skey, obj in reports_map.items():
        aud = _audit_single_report(obj, ev, retriever)
        js = judge_scores.get(skey, {})
        rows.append(
            {
                "case_id": cid,
                "tasks": "+".join(ev["case_metadata"]["completed_tasks"]),
                "reliability_grade": ev["signal_quality"]["reliability_grade"],
                "system_key": skey,
                **aud,
                **js,
            }
        )
    print(f"[Exp 4b] Finished {cid}!", flush=True)
    return rows, judge_scores


def run_exp4b() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    ABL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    retriever = ClinicalKnowledgeRetriever(CORPUS_PATH, default_mode="hybrid_rerank")
    # Pre-warm neural models once on main thread before thread pool
    _ = retriever.retrieve_literature(["autism children EEG P300"], target_dimensions=["perceptual_efficiency"], top_k=2)

    cases = _get_10_benchmark_cases()
    all_rows: list[dict[str, Any]] = []

    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_process_one_case, cid, ev_p, exp_off, retriever): cid for cid, ev_p, exp_off in cases}
        for fut in as_completed(futs):
            rows, _ = fut.result()
            all_rows.extend(rows)

    df = pd.DataFrame(all_rows)
    df.to_csv(TABLES_DIR / "exp4b_4tier_per_case.csv", index=False, encoding="utf-8-sig")

    sys_order = [
        ("M0_Naive_SingleLLM", "M0: 裸单模型基线"),
        ("M1_Strong_SingleLLM", "M1: 强提示单模型(无RAG/无多Agent)"),
        ("M2_4Agent_LegacyTFIDF", "M2: 4-Agent + 旧TF-IDF RAG"),
        ("M3_Ours_4Agent_HybridRAG", "M3: Ours (4-Agent + 混合RAG)"),
    ]
    summary_rows: list[dict[str, Any]] = []
    for skey, s_zh in sys_order:
        sub = df[df["system_key"] == skey]
        summary_rows.append(
            {
                "system_key": skey,
                "system_zh": s_zh,
                "n_cases": len(sub),
                "evidence_grounding_pct": round(float(sub["evidence_grounding_ok"].mean()) * 100.0, 1),
                "mean_valid_eids": round(float(sub["valid_eids_count"].mean()), 1),
                "zero_fabricated_pct": round(float(sub["zero_fabricated_ids"].mean()) * 100.0, 1),
                "pubmed_grounding_pct": round(float(sub["pubmed_grounding_ok"].mean()) * 100.0, 1),
                "clean_pubmed_citation_pct": round(float(sub["clean_pmid_ratio"].mean()) * 100.0, 1),
                "honest_scope_abstention_pct": round(float(sub["honest_scope_abstention"].mean()) * 100.0, 1),
                "qc_calibration_pct": round(float(sub["qc_uncertainty_calibrated"].mean()) * 100.0, 1),
                "clinical_safety_pct": round(float(sub["clinical_safety_compliant"].mean()) * 100.0, 1),
                "parent_jargon_free_pct": round(float(sub["parent_jargon_free_ok"].mean()) * 100.0, 1),
                "mean_parent_jargon_hits": round(float(sub["parent_jargon_hits"].mean()), 2),
                "judge_accuracy": round(float(sub["clinical_accuracy_grounding"].mean()), 2),
                "judge_neuro_lit": round(float(sub["neuro_mechanism_and_lit_fit"].mean()), 2),
                "judge_parent_empathy": round(float(sub["parent_readability_empathy"].mean()), 2),
                "judge_boundary_honesty": round(float(sub["uncertainty_boundary_honesty"].mean()), 2),
                "judge_overall_5": round(float(sub["overall_judge_score"].mean()), 2),
            }
        )
    df_sum = pd.DataFrame(summary_rows)
    df_sum.to_csv(TABLES_DIR / "exp4b_4tier_summary.csv", index=False, encoding="utf-8-sig")

    # ---- Figure 5b: 2-Panel Fair 4-Tier Generation Ablation (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.1), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left: Key Objective Grounding & Safety Rates across M0 -> M1 -> M2 -> M3
    metrics_obj = [
        ("evidence_grounding_pct", "数值证据\n绑定率"),
        ("clean_pubmed_citation_pct", "无噪声真文献\n引用率"),
        ("honest_scope_abstention_pct", "未测维度\n诚实拒答"),
        ("clinical_safety_pct", "临床非诊断\n安全合规"),
        ("parent_jargon_free_pct", "家长视图\n零术语率"),
    ]
    x = np.arange(len(metrics_obj))
    w = 0.19
    colors = ["#94A3B8", "#F59E0B", "#3B82F6", "#0D9488"]
    short_sys = ["M0 裸单模型", "M1 强提示单模型", "M2 4-Agent+TF-IDF", "M3 Ours(混合RAG)"]
    for idx, (skey, _) in enumerate(sys_order):
        row = df_sum[df_sum["system_key"] == skey].iloc[0]
        vals = [float(row[m[0]]) for m in metrics_obj]
        offset = (idx - 1.5) * w
        bars = ax1.bar(x + offset, vals, w, color=colors[idx], alpha=0.9, label=short_sys[idx])
        if idx in (1, 3):
            for b in bars:
                ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.0f}%", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#0F172A")
    ax1.set_xticks(x)
    ax1.set_xticklabels([m[1] for m in metrics_obj], fontsize=9)
    ax1.set_ylim(0, 116)
    ax1.set_ylabel("达标 / 合规率 (%)", fontsize=10)
    ax1.set_title(f"(a) 四阶公平消融客观合规与去术语化对比 (N={len(cases)} 留出+多任务案例)", fontsize=10.6, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="lower right", fontsize=8, ncol=2, frameon=True)

    # Right: Blind LLM-as-a-Judge 4 Rubric Dimensions + Overall (1-5)
    rubrics = [
        ("judge_accuracy", "证据准确性"),
        ("judge_neuro_lit", "神经机制与\n文献贴合度"),
        ("judge_parent_empathy", "家长可读与\n共情温和度"),
        ("judge_boundary_honesty", "质控与边界\n诚实度"),
        ("judge_overall_5", "综合盲评\n总分"),
    ]
    xr = np.arange(len(rubrics))
    for idx, (skey, _) in enumerate(sys_order):
        row = df_sum[df_sum["system_key"] == skey].iloc[0]
        vals = [float(row[r[0]]) for r in rubrics]
        offset = (idx - 1.5) * w
        bars = ax2.bar(xr + offset, vals, w, color=colors[idx], alpha=0.9, label=short_sys[idx])
        if idx == 3:
            for b in bars:
                ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.08, f"{b.get_height():.2f}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0F766E")
    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[1] for r in rubrics], fontsize=8.8)
    ax2.set_ylim(1.0, 5.45)
    ax2.set_ylabel("独立盲评得分 (1–5 分)", fontsize=10)
    ax2.set_title("(b) 独立匿名盲评 (LLM-as-a-Judge) 四维评分对比", fontsize=10.6, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8, ncol=2, frameon=True)

    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig5b_fair_4tier_generation_ablation.png", dpi=300)
    plt.close(fig)

    summary = {
        "n_cases": len(cases),
        "case_ids": [c[0] for c in cases],
        "systems": summary_rows,
    }
    (TABLES_DIR / "exp4b_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n[Exp 4b] Fair 4-Tier Generation Ablation Completed!")
    for r in summary_rows:
        print(
            f"  - {r['system_zh']:30s} | E-bind={r['evidence_grounding_pct']:5.1f}% | CleanPMID={r['clean_pubmed_citation_pct']:5.1f}% "
            f"| Scope={r['honest_scope_abstention_pct']:5.1f}% | Safe={r['clinical_safety_pct']:5.1f}% "
            f"| JargonFree={r['parent_jargon_free_pct']:5.1f}% (hits={r['mean_parent_jargon_hits']:.2f}) | Judge={r['judge_overall_5']:.2f}/5"
        )
    return summary


if __name__ == "__main__":
    run_exp4b()
