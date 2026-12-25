"""Four-Agent Collaborative Pipeline (Work Point 1): QC&Scope -> Analysis -> Clinical RAG -> Dual-View Writer."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.agents.investigator_agent import run_evidence_investigator_agent
from src.agents.llm_client import UnifiedLLMClient
from src.agents.schemas import (
    DimensionScopeDirective,
    DraftReport,
    InvestigationTrace,
    MultimodalAnalysisBrief,
    QCScopeBrief,
    RetrievedKnowledgePack,
    VerificationResult,
)
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.verification import verify as run_trust_verifier


def run_qc_scope_agent(evidence_bundle: dict[str, Any]) -> QCScopeBrief:
    """Agent 1 (QC & Scope Agent): deterministically derives hard QC & scope directives from Evidence JSON."""
    case_id = evidence_bundle["case_metadata"]["anonymous_case_id"]
    sq = evidence_bundle["signal_quality"]
    grade = sq["reliability_grade"]
    qscore = float(sq["overall_quality_score"])
    bad_chs = list(sq.get("bad_channels", []))
    dim_summaries = evidence_bundle.get("dimension_summaries", {})
    items = evidence_bundle.get("evidence_items", [])
    inactive_list = evidence_bundle.get("scope", {}).get("inactive_dimensions", [])

    # Inspect per-dimension item confidence distribution
    directives: list[DimensionScopeDirective] = []
    for dkey, dinfo in dim_summaries.items():
        d_items = [it for it in items if it["dimension"] == dkey]
        eeg_confs = [it["confidence"] for it in d_items if it["modality"] == "eeg"]
        beh_confs = [it["confidence"] for it in d_items if it["modality"] == "behavior"]

        if grade == "low" or (eeg_confs and all(c in ("low", "abstained") for c in eeg_confs)):
            status = "active_low_conf"
            max_cert = "cautious_low"
            note = "脑电信号质量受限或核心通道坏导，仅可谨慎参考有效行为学指标，禁止对 EEG 指标下强确定性结论。"
        elif grade == "moderate" or any(c == "moderate" for c in eeg_confs):
            status = "active_moderate_conf"
            max_cert = "moderate"
            note = "存在轻中度噪声干扰或局部通道退化，表述应保留适度不确定性。"
        else:
            status = "active_high_conf"
            max_cert = "high"
            note = f"脑电与行为数据质量良好（EEG 有效项={len(eeg_confs)}，行为有效项={len(beh_confs)}）。"

        directives.append(
            DimensionScopeDirective(
                dimension_key=dkey,
                dimension_name_zh=dinfo["name_zh"],
                status=status,
                max_allowed_certainty=max_cert,
                qc_note=note,
            )
        )

    abstained_feats = [
        f"{it['evidence_id']}:{it['name_zh']}({it['confidence_reason']})"
        for it in items
        if it["confidence"] == "abstained"
    ]
    inactive_names = [f"{d['key']}:{d['name_zh']}" for d in inactive_list]
    guardrails = list(evidence_bundle.get("qc_and_safety_constraints", []))
    mem_ctx = evidence_bundle.get("memory_context")
    if isinstance(mem_ctx, dict):
        for g in mem_ctx.get("memory_guardrails", []):
            if g not in guardrails:
                guardrails.append(g)

    qc_summary = (
        f"本次记录整体信号质量评分 {qscore}/100（可靠度等级：{grade}），"
        f"坏导电极 {len(bad_chs)} 个（{bad_chs if bad_chs else '无'}），"
        f"无伪迹有效时段占比 {round(sq.get('clean_segment_ratio', 0.0) * 100, 1)}%，"
        f"有效刺激锁时试次 {sq.get('n_clean_stim_epochs', 0)} 次。"
    )
    intra_mr = evidence_bundle.get("intra_session_multi_run")
    if isinstance(intra_mr, dict) and intra_mr:
        mr_parts = [
            f"{t}({info['run_count']}局/{info['aggregation_mode']}/{info.get('intra_session_trajectory', {}).get('intra_session_pattern', 'n/a')})"
            for t, info in intra_mr.items()
        ]
        qc_summary += f" 同次重复任务聚合：{', '.join(mr_parts)}。"
    if isinstance(mem_ctx, dict) and mem_ctx.get("prior_visit_count", 0) > 0:
        qc_summary += (
            f" 纵向记忆上下文：已加载该儿童（{mem_ctx['child_uid']}）历史 {mem_ctx['prior_visit_count']} 次访问记录"
            f"（最近一次距今 {mem_ctx.get('days_since_last_visit')} 天），共提供 {len(mem_ctx.get('memory_items', []))} 条 [M-xx] 历史证据。"
        )

    return QCScopeBrief(
        case_id=case_id,
        overall_reliability_grade=grade,
        overall_quality_score=qscore,
        bad_channels=bad_chs,
        active_dimension_directives=directives,
        inactive_dimensions=inactive_names,
        abstained_features=abstained_feats,
        mandatory_guardrails=guardrails,
        qc_summary_zh=qc_summary,
    )


def run_analysis_agent(
    llm: UnifiedLLMClient,
    evidence_bundle: dict[str, Any],
    qc_brief: QCScopeBrief,
    extra_history_prompt: str = "",
) -> MultimodalAnalysisBrief:
    """Agent 2 (Analysis Agent): synthesizes dual-modality attributions and drafts individualized RAG queries."""
    system_prompt = (
        "你是孤独症谱系障碍（ASD）神经发育与认知-运动脑电（EEG）多模态数据分析专家 Agent。\n"
        "你的职责是严格基于输入的脱敏 Evidence JSON 和 QCScopeBrief，完成各激活维度的客观归因分析与跨模态一致性解读，"
        "并为下游临床文献检索 Agent 生成 4-6 条精准的英文 PubMed 检索查询词（rag_search_queries）。\n"
        "【硬性原则】\n"
        "1. 严禁编造或修改任何数值，所有提及的本次指标必须附带对应的 [E-xx] 编号，数值与方向必须与 Evidence JSON 100% 一致；\n"
        "2. 若 Evidence JSON 包含 `intra_session_multi_run`（同次重复多局聚合），须结合局间变化证据 [E-xx] 客观分析热身适应、认知疲劳、质量门控剔除或跨局试次池化救回；\n"
        "3. 若 Evidence JSON 包含 `memory_context`（历史纵向记忆），引用历史事实时必须严格使用 [M-xx] 编号并注明时间间隔，严禁将历史记录混写为本次 [E-xx]，严禁将 `stale`（>180天）记录当作当前基线；\n"
        "4. 必须严格遵守 QCScopeBrief 中的 max_allowed_certainty 和 mandatory_guardrails；若某维度为 active_low_conf 或 single_modality_only，"
        "必须明确指出 EEG 置信度受限，仅客观陈述可用模态；\n"
        "5. 严禁评价 inactive_dimensions 中的未采集维度，严禁对 abstained_features 下结论；\n"
        "6. 严禁出现任何临床诊断结论（如“确诊孤独症/中重度自闭症”）。"
    )
    history_block = f"\n\n{extra_history_prompt}" if extra_history_prompt else ""
    user_prompt = (
        "以下是本案例的 QCScopeBrief：\n"
        f"{qc_brief.model_dump_json()}\n\n"
        "以下是本案例的完整脱敏 Evidence JSON：\n"
        f"{json.dumps(evidence_bundle, ensure_ascii=False, separators=(',', ':'))}"
        f"{history_block}"
    )
    return llm.call_json("AnalysisAgent", system_prompt, user_prompt, MultimodalAnalysisBrief)


def run_clinical_rag_agent(
    retriever: ClinicalKnowledgeRetriever,
    analysis_brief: MultimodalAnalysisBrief,
    qc_brief: QCScopeBrief,
    top_k_lit: int = 6,
) -> RetrievedKnowledgePack:
    """Agent 3 (Clinical RAG Agent): retrieves real PubMed PMID/DOI papers and warm Chinese home guidance cards."""
    active_dims = [d.dimension_key for d in qc_brief.active_dimension_directives]
    queries = list(analysis_brief.rag_search_queries)
    if not queries:
        queries = [
            "autism children EEG attention theta beta occipital alpha",
            "autism children P300 ERP visual processing speed reaction time",
            "autism children EEG functional connectivity wPLI motor executive control",
        ]

    lit_refs = retriever.retrieve_literature(queries=queries, target_dimensions=active_dims, top_k=top_k_lit)
    # Focus home guidance on dimensions that show concern, plus general positive support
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


def _extract_bracket_ids(text: str, prefix: str) -> list[str]:
    pattern = rf"\[({re.escape(prefix)}[A-Za-z0-9_\-]+)\]"
    found = re.findall(pattern, text)
    # Preserve order while deduplicating
    seen: set[str] = set()
    out: list[str] = []
    for item in found:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def run_writer_agent(
    llm: UnifiedLLMClient,
    evidence_bundle: dict[str, Any],
    qc_brief: QCScopeBrief,
    analysis_brief: MultimodalAnalysisBrief,
    knowledge_pack: RetrievedKnowledgePack,
    revision_round: int = 0,
    critique_feedback: str = "",
    extra_history_prompt: str = "",
) -> DraftReport:
    """Agent 4 (Dual-View Writer Agent): drafts grounded Professional + Parent views with strict [E-xx]/[Ref-xx] citations."""
    system_prompt = (
        "你是面向 ASD 儿童认知-运动游戏脑电评估的双视图报告撰写专家 Agent。\n"
        "你的任务是严格依据给定的 Evidence JSON、QCScopeBrief、MultimodalAnalysisBrief 与 RetrievedKnowledgePack，"
        "生成结构化、可逐句溯源的双视图能力评估报告：\n"
        "1. professional_view（专业视图，给康复师/研究者）：客观严谨，每个激活维度必须给出量化摘要与神经-行为综合解读：\n"
        "   - 每一条量化或趋势陈述必须在句末或括号内明确标注来源编号 [E-xx]（例如 [E-18]、[E-24]）；\n"
        "   - 【强制文献引用】每个激活维度的 `neuro_behavior_interpretation_zh` 必须引用 `RetrievedKnowledgePack.literature_references` 中最相关的 1–2 篇真实 PubMed 文献编号 `[Ref-PMID_xxxx]`，并将对应编号填入该维度的 `cited_ref_ids`（切勿留空！）；\n"
        "   - 【强制 Z 分数口径规范】提及 Z 分数时，请明确写出 `表现Z=`（对应 `signed_performance_z`，正值代表优于常模、负值代表弱于常模）或 `robust_z=`（对应原始偏离），严禁写含糊的裸 `Z=` 导致方向符号错误；若某指标常模状态为 `within_td_typical`，仅表述为“处于常模参考区间内”，不要追加“但偏高/偏低”的矛盾修饰；\n"
        "   - 如实反映跨模态一致性（concordant / discordant / single_modality_only）；\n"
        "   - 若输入包含 `intra_session_multi_run`（同次重复多局），须在 `intra_session_dynamics_zh` 中详述重复局数、QC 救援/试次池化情况与热身适应或认知疲劳模式（绑定对应 [E-xx]）；若无重复局则留空字符串；\n"
        "   - 若输入包含 `memory_context`（儿童纵向历史记忆），须在 `longitudinal_comparison_zh` 中基于 [M-xx] 进行**有临床深度的纵向整合解读**：不仅列出数值变化，更要结合 `cross_visit_stitching`（如历史 R2 达标而本次 R3 骤降反映多目标负荷瓶颈、历史 R1/Rest 拼图补齐认知-运动画像）与同任务 ΔZ 变化说明临床含义，并明确标注历史日期与间隔天数；若无历史记忆则留空字符串；\n"
        "2. parent_view（家长通俗视图）：温暖、去标签化、完全面向非专业家长：\n"
        "   - 【严格去术语与去代码化】家长视图的所有正文字段（`title`、`warm_overview_zh`、`child_strengths_zh`、`gentle_focus_areas_zh`、`home_activity_tips_zh`、`parent_friendly_note_zh`）严禁出现任何英文缩写、脑电/统计专业术语（如 TBR、ERD、ERS、dwPLI、IES、P300、Z 分数、ΔZ、robust z、相对功率、潜伏期、变异系数、四分位距、功能连接等），也严禁夹杂任何 `[E-xx]`、`[M-xx]`、`[Ref-PMID_xxxx]` 或 `[Ref-HOME_xx]` 方括号编号（`Ref-HOME_xx` 编号仅放入元数据字段 `parent_view.cited_ref_ids`，绝对不要写进给家长看的正文句子里！）；所有脑电与纵向对比均须转译为自然生活化表达（如“比三天前看得更准、反应更轻快了”）；\n"
        "   - 先肯定孩子本次游戏中的优势表现，再温和提出可关注方向与 3–4 条具体可执行的家庭互动小建议；\n"
        "   - 若 `memory_context.intervention_followup` 存在上次建议，请先温和呼应孩子较上次的具体进步或未改善之处，再提出**进阶或调整后的全新家庭建议**，严禁机械照搬上次建议原话；\n"
        "【不可违背的红线】\n"
        "- 绝不可编造或篡改数值，绝不可翻转偏高/偏低方向；\n"
        "- 绝不可引用不在 Evidence JSON 中的 [E-xx]、不在 RetrievedKnowledgePack 中的 [Ref-xx] 或不在 `memory_context.memory_items` 中的 [M-xx]；\n"
        "- 严格区分本次实测 [E-xx] 与历史记忆 [M-xx]：若某条 [M-xx] 的 `freshness_tier == 'stale'`（距今>180天），严禁将其作为当前能力基线或短期疗效依据，必须明确声明“时间跨度超过半年，受自然发育影响仅供参考”；\n"
        "- 严禁将历史任务（如历史 R1/R2/Rest）冒充为本次已采集维度，须在 `inactive_or_abstained_disclosure_zh` 诚实说明本次未采集；\n"
        "- 当 QCScopeBrief 指示 overall_reliability_grade 为 low 或某维度为 active_low_conf 时，严禁对脑电指标下强确定性结论，必须在专业版与家长版均诚实说明信号干扰与复测建议；\n"
        "- 严禁出现“确诊 ASD / 患有自闭症 / 重度自闭症诊断”等临床诊断字眼，必须保留明确的非诊断辅助参考免责声明；\n"
        "- 专业版与家长版的核心能力判断必须保持语义一致，不得自相矛盾；\n"
        "- 仅顶层 `reference_bibliography` 字段固定留空 `[]`（程序会自动根据你正文中引用的 `[Ref-PMID_xxxx]` 与 `[Ref-HOME_xx]` 补全完整书目，正文和 `cited_ref_ids` 必须正常引用文献！）。"
    )

    critique_block = (
        f"\n\n【来自 Verifier Agent 的修订意见（第 {revision_round} 轮修订，请逐条修正）】\n{critique_feedback}"
        if critique_feedback
        else ""
    )

    # Compact evidence table for crisp token usage without losing any exact number
    compact_evidence: dict[str, Any] = {
        "case_metadata": evidence_bundle["case_metadata"],
        "scope": evidence_bundle["scope"],
        "signal_quality": evidence_bundle["signal_quality"],
        "dimension_summaries": evidence_bundle["dimension_summaries"],
        "cross_task_analysis": evidence_bundle.get("cross_task_analysis", {}),
        "evidence_items": evidence_bundle["evidence_items"],
        "qc_and_safety_constraints": evidence_bundle["qc_and_safety_constraints"],
    }
    if evidence_bundle.get("intra_session_multi_run"):
        compact_evidence["intra_session_multi_run"] = evidence_bundle["intra_session_multi_run"]
    if evidence_bundle.get("memory_context"):
        compact_evidence["memory_context"] = evidence_bundle["memory_context"]

    history_block = f"\n\n{extra_history_prompt}" if extra_history_prompt else ""
    user_prompt = (
        f"请为匿名案例 {qc_brief.case_id} 生成双视图评估报告（revision_round={revision_round}，model_used='{llm.model}'）。\n\n"
        f"=== 1. QCScopeBrief ===\n{qc_brief.model_dump_json()}\n\n"
        f"=== 2. MultimodalAnalysisBrief ===\n{analysis_brief.model_dump_json()}\n\n"
        f"=== 3. RetrievedKnowledgePack（正文各激活维度必须引用其中的 Ref-PMID_xxxx 文献编号，仅顶层 reference_bibliography 留空） ===\n{knowledge_pack.model_dump_json()}\n\n"
        f"=== 4. 完整脱敏 Evidence JSON（仅允许引用其中的 evidence_id 与原始真值） ===\n"
        f"{json.dumps(compact_evidence, ensure_ascii=False, separators=(',', ':'))}"
        f"{history_block}"
        f"{critique_block}"
    )

    draft = llm.call_json("DualViewWriterAgent", system_prompt, user_prompt, DraftReport)

    # Deterministically harmonize metadata, cited IDs, and reference bibliography
    draft.case_id = qc_brief.case_id
    draft.completed_tasks = list(evidence_bundle["case_metadata"]["completed_tasks"])
    draft.model_used = llm.model
    draft.revision_round = revision_round

    serialized_text = draft.professional_view.model_dump_json() + "\n" + draft.parent_view.model_dump_json()
    eids = _extract_bracket_ids(serialized_text, "E-")
    rids = _extract_bracket_ids(serialized_text, "Ref-")
    mids = _extract_bracket_ids(serialized_text, "M-")
    for sec in draft.professional_view.dimension_sections:
        for e in sec.cited_evidence_ids:
            if e not in eids:
                eids.append(e)
        for r in sec.cited_ref_ids:
            if r not in rids:
                rids.append(r)
    for r in draft.parent_view.cited_ref_ids:
        if r not in rids:
            rids.append(r)

    draft.all_cited_evidence_ids = eids
    draft.all_cited_ref_ids = rids
    draft.all_cited_memory_ids = mids

    all_refs_map = {
        ref.ref_id: ref
        for ref in (knowledge_pack.literature_references + knowledge_pack.home_guidance_references)
    }
    draft.reference_bibliography = [all_refs_map[rid] for rid in rids if rid in all_refs_map]

    # Deterministically strip any leaked [E-xx]/[M-xx]/[Ref-xx] codes or jargon from parent-facing prose
    from src.agents.parent_sanitizer import sanitize_parent_view_in_place

    sanitize_parent_view_in_place(draft)
    return draft


def _run_investigation_stage(
    evidence_bundle: dict[str, Any],
    qc_brief: QCScopeBrief,
    llm: Any,
    retriever: ClinicalKnowledgeRetriever,
    investigation_mode: str = "auto",
    max_investigator_steps: int = 4,
    extra_history_prompt: str = "",
) -> tuple[MultimodalAnalysisBrief, RetrievedKnowledgePack, InvestigationTrace]:
    """Dispatch between bounded Tool-Using Evidence Investigator and legacy single-shot Analysis -> RAG."""
    if investigation_mode not in ("auto", "agentic", "single_shot"):
        raise ValueError(f"Unsupported investigation_mode: {investigation_mode}")
    use_agentic = (investigation_mode == "agentic") or (
        investigation_mode == "auto" and hasattr(llm, "call_with_tools")
    )
    if use_agentic:
        return run_evidence_investigator_agent(
            llm=llm,
            evidence_bundle=evidence_bundle,
            qc_brief=qc_brief,
            retriever=retriever,
            max_steps=max_investigator_steps,
            extra_history_prompt=extra_history_prompt,
        )

    analysis_brief = run_analysis_agent(
        llm, evidence_bundle, qc_brief, extra_history_prompt=extra_history_prompt
    )
    knowledge_pack = run_clinical_rag_agent(retriever, analysis_brief, qc_brief)
    trace = InvestigationTrace(
        case_id=qc_brief.case_id,
        mode="single_shot",
        n_loop_steps=1,
        n_tool_calls=0,
        n_pubmed_searches=1,
        n_query_refinements=0,
        dimensions_inspected=[d.dimension_key for d in qc_brief.active_dimension_directives],
        memory_queried=bool(evidence_bundle.get("memory_context")),
        candidate_pubmed_pool_size=len(knowledge_pack.literature_references),
        selected_pubmed_ref_ids=[r.ref_id for r in knowledge_pack.literature_references],
        selection_rationale_zh="传统单次直出模式：由 Agent 2 生成查询词后由 Agent 3 一次性检索 Top-6 文献。",
    )
    return analysis_brief, knowledge_pack, trace


def run_four_agent_generation_pipeline(
    evidence_bundle: dict[str, Any],
    llm: UnifiedLLMClient,
    retriever: ClinicalKnowledgeRetriever,
    investigation_mode: str = "auto",
    max_investigator_steps: int = 4,
) -> dict[str, Any]:
    """Execute the full generation pipeline (QC&Scope -> Investigator/Analysis+RAG -> Dual-View Writer)."""
    qc_brief = run_qc_scope_agent(evidence_bundle)
    analysis_brief, knowledge_pack, inv_trace = _run_investigation_stage(
        evidence_bundle=evidence_bundle,
        qc_brief=qc_brief,
        llm=llm,
        retriever=retriever,
        investigation_mode=investigation_mode,
        max_investigator_steps=max_investigator_steps,
    )
    draft_report = run_writer_agent(llm, evidence_bundle, qc_brief, analysis_brief, knowledge_pack)

    return {
        "qc_scope_brief": qc_brief,
        "analysis_brief": analysis_brief,
        "knowledge_pack": knowledge_pack,
        "investigation_trace": inv_trace,
        "draft_report": draft_report,
    }


def run_verifier_agent(
    draft_report: DraftReport,
    evidence_bundle: dict[str, Any],
    verifier_mode: str = "B2",
    semantic_judge: Any = None,
) -> VerificationResult:
    """Agent 5 (Trust Verifier — Work Point 2): verify DraftReport against Evidence JSON & independent sources."""
    return run_trust_verifier(
        draft_report,
        evidence_bundle,
        mode=verifier_mode,
        semantic=semantic_judge,
    )


def run_five_agent_trustworthy_pipeline(
    evidence_bundle: dict[str, Any],
    llm: UnifiedLLMClient,
    retriever: ClinicalKnowledgeRetriever,
    max_revision_rounds: int = 2,
    verifier_mode: str = "B2",
    semantic_judge: Any = None,
    memory_store: Any = None,
    child_uid: str | None = None,
    visit_date: str | None = None,
    writeback_memory: bool = False,
    extra_history_prompt: str = "",
    investigation_mode: str = "auto",
    max_investigator_steps: int = 4,
    refinement_strategy: str = "full_rewrite",
) -> dict[str, Any]:
    """Execute the complete 5-Agent closed-loop pipeline (QC&Scope -> Investigator -> Writer <-> Trust Verifier).

    Supports two closed-loop refinement strategies:
    - `full_rewrite`: legacy whole-report Writer regeneration with critique feedback.
    - `targeted_patch`: Pillar 4 field-level targeted patching + Monotonic Non-Regression Guard.
    """
    working_bundle = dict(evidence_bundle)
    if memory_store is not None and child_uid and visit_date and not working_bundle.get("memory_context"):
        from src.memory.memory_retriever import LongitudinalMemoryRetriever

        mem_ret = LongitudinalMemoryRetriever(memory_store)
        mctx = mem_ret.build_memory_context(
            child_uid=child_uid,
            current_visit_date=visit_date,
            current_evidence_bundle=working_bundle,
        )
        if mctx is not None:
            working_bundle["memory_context"] = mctx
            existing_c = list(working_bundle.get("qc_and_safety_constraints", []))
            for g in mctx.get("memory_guardrails", []):
                if g not in existing_c:
                    existing_c.append(g)
            working_bundle["qc_and_safety_constraints"] = existing_c

    qc_brief = run_qc_scope_agent(working_bundle)
    analysis_brief, knowledge_pack, inv_trace = _run_investigation_stage(
        evidence_bundle=working_bundle,
        qc_brief=qc_brief,
        llm=llm,
        retriever=retriever,
        investigation_mode=investigation_mode,
        max_investigator_steps=max_investigator_steps,
        extra_history_prompt=extra_history_prompt,
    )

    audit_trail: list[dict[str, Any]] = []
    critique = ""
    draft_report: DraftReport | None = None
    verification_result: VerificationResult | None = None

    def _verify_once(d: DraftReport, ev: dict[str, Any]) -> VerificationResult:
        return run_verifier_agent(
            draft_report=d,
            evidence_bundle=ev,
            verifier_mode=verifier_mode,
            semantic_judge=semantic_judge,
        )

    for round_idx in range(max_revision_rounds + 1):
        patch_diag: dict[str, Any] | None = None
        if round_idx == 0 or refinement_strategy != "targeted_patch" or draft_report is None or verification_result is None:
            draft_report = run_writer_agent(
                llm=llm,
                evidence_bundle=working_bundle,
                qc_brief=qc_brief,
                analysis_brief=analysis_brief,
                knowledge_pack=knowledge_pack,
                revision_round=round_idx,
                critique_feedback=critique,
                extra_history_prompt=extra_history_prompt,
            )
            verification_result = _verify_once(draft_report, working_bundle)
        else:
            from src.agents.targeted_refiner import run_targeted_field_patch

            draft_report, verification_result, patch_diag = run_targeted_field_patch(
                llm=llm,
                draft_report=draft_report,
                verification_result=verification_result,
                evidence_bundle=working_bundle,
                knowledge_pack=knowledge_pack,
                verify_fn=_verify_once,
                revision_round=round_idx,
            )

        vmeta = verification_result.verifier_metadata or {}
        audit_entry: dict[str, Any] = {
            "revision_round": round_idx,
            "refinement_strategy": refinement_strategy if round_idx > 0 else "initial_draft",
            "passed": verification_result.passed,
            "triage_decision": vmeta.get("triage_decision", "PASS" if verification_result.passed else "AUTO_REVISE"),
            "calibrated_risk_score": vmeta.get("calibrated_risk_score"),
            "overall_trust_score": verification_result.trust_scores.overall_trust_score,
            "trust_scores": verification_result.trust_scores.model_dump(),
            "n_claims_checked": verification_result.n_claims_checked,
            "n_claims_supported": verification_result.n_claims_supported,
            "n_issues": len(verification_result.issues),
            "issue_categories": [iss.category for iss in verification_result.issues],
        }
        if patch_diag is not None:
            audit_entry["patch_diagnostics"] = patch_diag
        audit_trail.append(audit_entry)
        if verification_result.passed or round_idx >= max_revision_rounds:
            break
        if patch_diag is not None and not patch_diag.get("accepted", True):
            break
        critique = verification_result.structured_critique_for_writer

    assert draft_report is not None and verification_result is not None
    recorded_visit = None
    if writeback_memory and memory_store is not None and child_uid and visit_date:
        recorded_visit = memory_store.record_visit(
            child_uid=child_uid,
            visit_date=visit_date,
            evidence_bundle=working_bundle,
            draft_report=draft_report,
            verification_result=verification_result,
        )

    out_dict: dict[str, Any] = {
        "evidence_bundle": working_bundle,
        "qc_scope_brief": qc_brief,
        "analysis_brief": analysis_brief,
        "knowledge_pack": knowledge_pack,
        "investigation_trace": inv_trace,
        "draft_report": draft_report,
        "verification_result": verification_result,
        "audit_trail": audit_trail,
    }
    if recorded_visit is not None:
        out_dict["recorded_visit"] = recorded_visit.model_dump()
    return out_dict
