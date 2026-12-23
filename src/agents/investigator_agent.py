"""Bounded Tool-Using Evidence Investigator Agent (Phase 8: Native Function Calling + Self-Corrective Agentic RAG).

Replaces the blind single-shot (Agent 2 -> Agent 3) handoff with a bounded ReAct / tool-calling
investigation loop (<= max_steps turns) equipped with 4 deterministic read-only clinical tools:
  1. inspect_dimension_evidence(dimension_key)  - On-demand drill-down into exact [E-xx], region QC, & multi-run trajectory
  2. search_pubmed(query, target_dimension)     - Hybrid RAG search returning real PMIDs, scores & abstracts for self-reflection
  3. query_child_memory(scope)                  - On-demand retrieval of freshness-gated [M-xx] longitudinal history
  4. get_home_guidance_cards(focus_dimensions)  - Retrieval of Chinese home rehabilitation cards [Ref-HOME_xx]

Safety & determinism guarantees:
- All tools are strictly read-only; inactive dimensions are actively refused at tool runtime.
- Loop iterations are hard-capped (`max_steps`), preventing unbounded latency or token blowup.
- Selected literature IDs are strictly verified against the real retrieved candidate pool (0% PMID fabrication).
- Returns the exact frozen (MultimodalAnalysisBrief, RetrievedKnowledgePack, InvestigationTrace) contracts.
"""

from __future__ import annotations

import json
import time
from typing import Any

from src.agents.schemas import (
    InvestigationTrace,
    InvestigatorSynthesisOutput,
    KnowledgeReference,
    MultimodalAnalysisBrief,
    QCScopeBrief,
    RetrievedKnowledgePack,
    ToolCallTraceItem,
)
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever


INVESTIGATOR_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "inspect_dimension_evidence",
            "description": (
                "按需下钻查询某个已激活能力维度的全部精确 [E-xx] 实测数值、TD 常模 Z 分数与百分位、"
                "跨模态分歧细节、脑区通道质量覆盖及同次多局轨迹（禁止查询未采集的 inactive 维度）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dimension_key": {
                        "type": "string",
                        "description": (
                            "已激活的能力维度键名，如 sustained_attention, perceptual_efficiency, "
                            "cognitive_motor_integration, functional_coordination, gross_motor_laterality, resting_baseline。"
                        ),
                    }
                },
                "required": ["dimension_key"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_pubmed",
            "description": (
                "调用本地混合临床知识库 RAG（BM25+BGE+RRF+Cross-Encoder）检索与特定脑电/行为异常特征高度相关的真实 PubMed 文献。"
                "返回真实 Ref-PMID 编号、相关性分数与摘要要点；若返回结果偏泛或分数偏低，请改写更精准的英文神经生理关键词再次调用补搜。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "精准的英文 PubMed 检索词，建议结合具体异常生物标志物（如 'autism children occipital theta ERS P300 latency visual processing'）。",
                    },
                    "target_dimension": {
                        "type": "string",
                        "description": "该次检索服务的目标能力维度键名。",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "本次返回文献篇数（2-5 篇，默认 4）。",
                    },
                },
                "required": ["query", "target_dimension"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "query_child_memory",
            "description": (
                "按需查询该儿童历史来访的三层纵向记忆 [M-xx]（包含时效门控等级 fresh/aging/stale、"
                "跨次任务拼图、同任务纵向 ΔZ、低质交叉校对与上次干预随访记录）。"
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "scope": {
                        "type": "string",
                        "enum": [
                            "all",
                            "longitudinal_deltas",
                            "cross_visit_stitching",
                            "qc_crosscheck",
                            "intervention_followup",
                        ],
                        "description": "要查询的纵向记忆范围，默认 all。",
                    }
                },
                "required": ["scope"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_home_guidance_cards",
            "description": "依据发现的重点关注维度，拉取面向家长的中文家庭康复互动指引卡 [Ref-HOME_xx]。",
            "parameters": {
                "type": "object",
                "properties": {
                    "focus_dimensions": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "需要重点匹配家庭建议的已激活能力维度键名列表。",
                    },
                    "include_low_qc": {
                        "type": "boolean",
                        "description": "若信号质量非高（moderate/low），设为 true 以包含复测说明卡。",
                    },
                },
                "required": ["focus_dimensions"],
            },
        },
    },
]


class _InvestigatorToolbox:
    """Deterministic, read-only execution sandbox for the 4 Evidence Investigator tools."""

    def __init__(
        self,
        evidence_bundle: dict[str, Any],
        qc_brief: QCScopeBrief,
        retriever: ClinicalKnowledgeRetriever,
    ) -> None:
        self.evidence_bundle = evidence_bundle
        self.qc_brief = qc_brief
        self.retriever = retriever

        self.active_dims: list[str] = [d.dimension_key for d in qc_brief.active_dimension_directives]
        self.inactive_dims: set[str] = {
            (d["key"] if isinstance(d, dict) else str(d))
            for d in evidence_bundle.get("scope", {}).get("inactive_dimensions", [])
        }

        # State accumulated across tool calls for audit trace & zero-hallucination verification
        self.inspected_dims: list[str] = []
        self.memory_queried: bool = False
        self.home_cards_queried: bool = False
        self.queries_used: list[str] = []
        self.queries_per_dim: dict[str, list[str]] = {}
        self.search_steps_per_dim: dict[str, set[int]] = {}
        self._refinement_count: int = 0
        self.candidate_lit_pool: dict[str, KnowledgeReference] = {}
        self.candidate_lit_meta: dict[str, dict[str, Any]] = {}
        self.candidate_home_pool: dict[str, KnowledgeReference] = {}
        self.tool_traces: list[ToolCallTraceItem] = []

    def execute(self, step: int, tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
        t0 = time.perf_counter()
        if tool_name == "inspect_dimension_evidence":
            result, summary, ret_ids, top_score = self._tool_inspect_dimension(args)
        elif tool_name == "search_pubmed":
            result, summary, ret_ids, top_score = self._tool_search_pubmed(args, step=step)
        elif tool_name == "query_child_memory":
            result, summary, ret_ids, top_score = self._tool_query_memory(args)
        elif tool_name == "get_home_guidance_cards":
            result, summary, ret_ids, top_score = self._tool_get_home_cards(args)
        else:
            result = {"error": f"Unknown read-only tool '{tool_name}'."}
            summary = f"未知工具调用：{tool_name}"
            ret_ids, top_score = [], None

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.tool_traces.append(
            ToolCallTraceItem(
                step=step,
                tool_name=tool_name,
                arguments=dict(args),
                result_summary_zh=summary,
                returned_ids=ret_ids,
                top_relevance_score=top_score,
                latency_ms=latency_ms,
            )
        )
        return result

    def _tool_inspect_dimension(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], float | None]:
        dim_key = str(args.get("dimension_key", "")).strip()
        if dim_key in self.inactive_dims or (dim_key not in self.active_dims):
            return (
                {
                    "error": "inactive_or_unknown_dimension",
                    "dimension_key": dim_key,
                    "allowed_active_dimensions": self.active_dims,
                    "message": f"维度 '{dim_key}' 未在本次任务中采集，严禁下钻或评估。",
                },
                f"拦截越界维度查询：{dim_key}（未采集）",
                [],
                None,
            )

        if dim_key not in self.inspected_dims:
            self.inspected_dims.append(dim_key)

        dim_summary = self.evidence_bundle.get("dimension_summaries", {}).get(dim_key, {})
        items = [
            it
            for it in self.evidence_bundle.get("evidence_items", [])
            if it.get("dimension") == dim_key
        ]
        directive = next(
            (d.model_dump() for d in self.qc_brief.active_dimension_directives if d.dimension_key == dim_key),
            {},
        )
        sq = self.evidence_bundle.get("signal_quality", {})
        payload: dict[str, Any] = {
            "dimension_key": dim_key,
            "qc_directive": directive,
            "dimension_summary": dim_summary,
            "evidence_items": items,
            "region_qc": sq.get("region_qc", {}),
            "bad_channels": sq.get("bad_channels", []),
        }
        if self.evidence_bundle.get("intra_session_multi_run"):
            payload["intra_session_multi_run"] = {
                t: {
                    "run_count": info.get("run_count"),
                    "aggregation_mode": info.get("aggregation_mode"),
                    "pooled_rescues": info.get("pooled_rescues"),
                    "intra_session_trajectory": info.get("intra_session_trajectory"),
                }
                for t, info in self.evidence_bundle["intra_session_multi_run"].items()
            }
        if self.evidence_bundle.get("cross_task_analysis"):
            payload["cross_task_analysis"] = self.evidence_bundle["cross_task_analysis"]

        eids = [str(it["evidence_id"]) for it in items]
        cm_obj = dim_summary.get("cross_modal_consistency")
        cm_status = cm_obj.get("status", "") if isinstance(cm_obj, dict) else str(cm_obj or "")
        summary = f"下钻维度 {dim_key}：返回 {len(items)} 条 [E-xx]（跨模态={cm_status}，综合Z={dim_summary.get('composite_performance_z')}）"
        return payload, summary, eids, None

    def _tool_search_pubmed(
        self, args: dict[str, Any], step: int = 1
    ) -> tuple[dict[str, Any], str, list[str], float | None]:
        query = str(args.get("query", "")).strip()
        target_dim = str(args.get("target_dimension", "")).strip()
        top_k = int(args.get("top_k", 4) or 4)
        top_k = max(2, min(6, top_k))

        if not query:
            return {"error": "empty_query", "results": []}, "检索词为空", [], None

        target_dims_arg = [target_dim] if target_dim in self.active_dims else list(self.active_dims)
        refs = self.retriever.retrieve_literature(
            queries=[query],
            target_dimensions=target_dims_arg,
            top_k=top_k,
        )

        if query not in self.queries_used:
            self.queries_used.append(query)
        dim_bucket = target_dim if target_dim in self.active_dims else "general"
        prev_qs = self.queries_per_dim.setdefault(dim_bucket, [])
        prev_steps = self.search_steps_per_dim.setdefault(dim_bucket, set())
        # Strictly count as self-corrective refinement ONLY when a new query is issued
        # in a LATER step (after observing prior step's search results), not parallel calls in the same step.
        has_earlier_step = any(s < step for s in prev_steps)
        is_new_query = query.lower() not in {q.lower() for q in prev_qs}
        is_refinement = has_earlier_step and is_new_query
        if is_refinement:
            self._refinement_count += 1
        if query not in prev_qs:
            prev_qs.append(query)
        prev_steps.add(step)

        results_payload: list[dict[str, Any]] = []
        for r in refs:
            existing = self.candidate_lit_pool.get(r.ref_id)
            if existing is None or r.relevance_score > existing.relevance_score:
                self.candidate_lit_pool[r.ref_id] = r
            meta_entry = self.candidate_lit_meta.setdefault(
                r.ref_id, {"matched_queries": [], "target_dimensions": [], "best_score": 0.0}
            )
            if query not in meta_entry["matched_queries"]:
                meta_entry["matched_queries"].append(query)
            if dim_bucket not in meta_entry["target_dimensions"]:
                meta_entry["target_dimensions"].append(dim_bucket)
            meta_entry["best_score"] = max(float(meta_entry["best_score"]), float(r.relevance_score))

            results_payload.append(
                {
                    "ref_id": r.ref_id,
                    "title": r.title,
                    "citation_meta": r.citation_meta,
                    "relevant_dimensions": r.relevant_dimensions,
                    "relevance_score": round(float(r.relevance_score), 4),
                    "key_evidence_summary": r.key_evidence_summary[:320],
                }
            )

        top_score = round(max((float(r.relevance_score) for r in refs), default=0.0), 4) if refs else 0.0
        ref_ids = [r.ref_id for r in refs]
        quality_hint = (
            "高相关性匹配，可直接采用。"
            if top_score >= 0.55
            else "最高精排分偏低（<0.55），建议结合具体脑电/行为异常词改写英文检索词补查一轮。"
        )
        refine_tag = "（反思改词补查）" if is_refinement else ""
        summary = f"检索 PubMed [{dim_bucket}]{refine_tag}：返回 {len(refs)} 篇（最高分={top_score}）"
        return (
            {
                "query": query,
                "target_dimension": dim_bucket,
                "is_refinement_search": is_refinement,
                "top_relevance_score": top_score,
                "quality_assessment": quality_hint,
                "results": results_payload,
            },
            summary,
            ref_ids,
            top_score,
        )

    def _tool_query_memory(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], float | None]:
        scope = str(args.get("scope", "all")).strip()
        self.memory_queried = True
        mctx = self.evidence_bundle.get("memory_context")
        if not isinstance(mctx, dict) or not mctx.get("memory_items"):
            return (
                {"available": False, "message": "当前案例无历史来访纵向记忆。"},
                "查询儿童记忆：无历史记录（首次访问）",
                [],
                None,
            )

        all_items = list(mctx.get("memory_items", []))
        scope_type_map = {
            "longitudinal_deltas": {"longitudinal_delta"},
            "cross_visit_stitching": {"cross_visit_task_stitch", "cross_visit_rest_baseline"},
            "qc_crosscheck": {"qc_cross_check", "operational_prior"},
            "intervention_followup": {"intervention_followup"},
        }
        if scope in scope_type_map:
            filtered = [m for m in all_items if m.get("memory_type") in scope_type_map[scope]]
        else:
            filtered = all_items

        payload: dict[str, Any] = {
            "available": True,
            "child_uid": mctx.get("child_uid"),
            "prior_visit_count": mctx.get("prior_visit_count"),
            "days_since_last_visit": mctx.get("days_since_last_visit"),
            "freshness_policy": mctx.get("freshness_policy"),
            "memory_guardrails": mctx.get("memory_guardrails", []),
            "memory_items": filtered,
        }
        if scope in ("all", "cross_visit_stitching"):
            payload["cross_visit_stitching"] = mctx.get("cross_visit_stitching", {})
        if scope in ("all", "longitudinal_deltas"):
            payload["longitudinal_dimension_deltas"] = mctx.get("longitudinal_dimension_deltas", {})
        if scope in ("all", "intervention_followup"):
            payload["intervention_followup"] = mctx.get("intervention_followup", {})
        if scope in ("all", "qc_crosscheck"):
            payload["qc_cross_check_notes"] = mctx.get("qc_cross_check_notes", [])
            payload["operational_prep_hints"] = mctx.get("operational_prep_hints", [])

        mids = [str(m["memory_id"]) for m in filtered]
        summary = f"查询儿童纵向记忆 ({scope})：召回 {len(filtered)} 条 [M-xx]（距上次 {mctx.get('days_since_last_visit')} 天）"
        return payload, summary, mids, None

    def _tool_get_home_cards(
        self, args: dict[str, Any]
    ) -> tuple[dict[str, Any], str, list[str], float | None]:
        self.home_cards_queried = True
        raw_dims = args.get("focus_dimensions") or self.active_dims
        focus_dims = [str(d) for d in raw_dims if str(d) in self.active_dims] or list(self.active_dims)
        include_low_qc = bool(args.get("include_low_qc", False)) or (self.qc_brief.overall_reliability_grade != "high")
        cards = self.retriever.retrieve_home_guidance(
            focus_dimensions=focus_dims,
            include_low_qc_card=include_low_qc,
        )
        for c in cards:
            self.candidate_home_pool[c.ref_id] = c
        cids = [c.ref_id for c in cards]
        summary = f"匹配中文家庭指引卡：返回 {len(cards)} 张（focus={focus_dims}）"
        return (
            {
                "focus_dimensions": focus_dims,
                "cards": [
                    {
                        "ref_id": c.ref_id,
                        "title": c.title,
                        "relevant_dimensions": c.relevant_dimensions,
                        "key_evidence_summary": c.key_evidence_summary,
                    }
                    for c in cards
                ],
            },
            summary,
            cids,
            None,
        )

    @property
    def n_query_refinements(self) -> int:
        return self._refinement_count

    @property
    def n_pubmed_searches(self) -> int:
        return sum(1 for tr in self.tool_traces if tr.tool_name == "search_pubmed")


def _build_compact_executive_dashboard(
    evidence_bundle: dict[str, Any],
    qc_brief: QCScopeBrief,
) -> dict[str, Any]:
    """Build compact initial overview (omitting raw per-item [E-xx] walls so Investigator drills down purposefully)."""
    dim_overview = {}
    for dkey, dinfo in evidence_bundle.get("dimension_summaries", {}).items():
        cm_obj = dinfo.get("cross_modal_consistency")
        cm_status = cm_obj.get("status", "") if isinstance(cm_obj, dict) else str(cm_obj or "")
        dim_overview[dkey] = {
            "name_zh": dinfo.get("name_zh"),
            "composite_performance_z": dinfo.get("composite_performance_z"),
            "display_index_0_100": dinfo.get("display_index_0_100"),
            "cross_modal_status": cm_status,
            "n_evidence_items": len(dinfo.get("evidence_ids", [])),
        }

    global_qc_items = [
        it for it in evidence_bundle.get("evidence_items", []) if it.get("dimension") == "signal_quality"
    ]
    mctx = evidence_bundle.get("memory_context")
    has_mem = isinstance(mctx, dict) and bool(mctx.get("memory_items"))
    return {
        "case_metadata": evidence_bundle["case_metadata"],
        "qc_scope_brief": qc_brief.model_dump(),
        "global_qc_evidence": global_qc_items,
        "dimension_overview": dim_overview,
        "has_intra_session_multi_run": bool(evidence_bundle.get("intra_session_multi_run")),
        "has_cross_task_analysis": bool(
            (evidence_bundle.get("cross_task_analysis") or {}).get("resting_baseline_calibration")
            or (evidence_bundle.get("cross_task_analysis") or {}).get("difficulty_progression")
        ),
        "has_child_memory": has_mem,
        "child_memory_preview": (
            {
                "child_uid": mctx.get("child_uid"),
                "prior_visit_count": mctx.get("prior_visit_count"),
                "days_since_last_visit": mctx.get("days_since_last_visit"),
                "n_memory_items": len(mctx.get("memory_items", [])),
            }
            if has_mem
            else None
        ),
    }


def _curate_verified_literature(
    selected_ids: list[str],
    toolbox: _InvestigatorToolbox,
    retriever: ClinicalKnowledgeRetriever,
    active_dims: list[str],
    top_k_lit: int = 6,
) -> list[KnowledgeReference]:
    """Assemble Top-K verified PubMed references strictly from real retrieved pool (0% fabrication)."""
    chosen: list[KnowledgeReference] = []
    seen: set[str] = set()

    # 1. Honor Investigator's explicitly curated selections that exist in the real retrieved pool
    for rid in selected_ids:
        rid_clean = str(rid).strip()
        if rid_clean in seen:
            continue
        if rid_clean in toolbox.candidate_lit_pool:
            chosen.append(toolbox.candidate_lit_pool[rid_clean])
            seen.add(rid_clean)
        if len(chosen) >= top_k_lit:
            break

    # 2. Back-fill remaining slots from the candidate pool prioritizing active-dimension diversity + best score
    if len(chosen) < top_k_lit and toolbox.candidate_lit_pool:
        covered_dims = {d for r in chosen for d in r.relevant_dimensions}
        remaining = [r for rid, r in toolbox.candidate_lit_pool.items() if rid not in seen]
        remaining.sort(
            key=lambda r: (
                1 if any((d in active_dims and d not in covered_dims) for d in r.relevant_dimensions) else 0,
                float(r.relevance_score),
            ),
            reverse=True,
        )
        for r in remaining:
            if len(chosen) >= top_k_lit:
                break
            chosen.append(r)
            seen.add(r.ref_id)
            covered_dims.update(r.relevant_dimensions)

    # 3. Deterministic safety fallback if Investigator never called search_pubmed
    if len(chosen) < top_k_lit:
        fallback_qs = toolbox.queries_used or [
            "autism children EEG attention theta beta occipital alpha",
            "autism children P300 ERP visual processing speed reaction time",
            "autism children EEG functional connectivity wPLI motor executive control",
        ]
        fb_refs = retriever.retrieve_literature(queries=fallback_qs, target_dimensions=active_dims, top_k=top_k_lit)
        for r in fb_refs:
            if r.ref_id not in seen and len(chosen) < top_k_lit:
                chosen.append(r)
                seen.add(r.ref_id)

    return chosen[:top_k_lit]


def _curate_verified_home_cards(
    selected_ids: list[str],
    toolbox: _InvestigatorToolbox,
    retriever: ClinicalKnowledgeRetriever,
    analysis_brief: MultimodalAnalysisBrief,
    qc_brief: QCScopeBrief,
) -> list[KnowledgeReference]:
    chosen: list[KnowledgeReference] = []
    seen: set[str] = set()
    for rid in selected_ids:
        rid_clean = str(rid).strip()
        if rid_clean in toolbox.candidate_home_pool and rid_clean not in seen:
            chosen.append(toolbox.candidate_home_pool[rid_clean])
            seen.add(rid_clean)

    if not chosen and toolbox.candidate_home_pool:
        chosen = list(toolbox.candidate_home_pool.values())
    if not chosen:
        active_dims = [d.dimension_key for d in qc_brief.active_dimension_directives]
        focus_dims = [
            a.dimension_key
            for a in analysis_brief.dimension_attributions
            if a.composite_performance_z is not None and a.composite_performance_z <= -0.8
        ] or active_dims
        chosen = retriever.retrieve_home_guidance(
            focus_dimensions=focus_dims,
            include_low_qc_card=(qc_brief.overall_reliability_grade != "high"),
        )
    return chosen


def run_evidence_investigator_agent(
    llm: Any,
    evidence_bundle: dict[str, Any],
    qc_brief: QCScopeBrief,
    retriever: ClinicalKnowledgeRetriever,
    max_steps: int = 4,
    top_k_lit: int = 6,
    extra_history_prompt: str = "",
) -> tuple[MultimodalAnalysisBrief, RetrievedKnowledgePack, InvestigationTrace]:
    """Execute the bounded Tool-Using Evidence Investigator loop + strict schema final synthesis.

    Returns:
        (analysis_brief, knowledge_pack, investigation_trace)
    """
    toolbox = _InvestigatorToolbox(evidence_bundle, qc_brief, retriever)
    dashboard = _build_compact_executive_dashboard(evidence_bundle, qc_brief)
    active_dims = list(toolbox.active_dims)

    system_prompt = (
        "你是面向 ASD 儿童认知-运动脑电（EEG）评估的【自主循证调查员 Agent（Evidence Investigator）】。\n"
        "你拥有 4 个受控只读工具，必须采用“先下钻查证 → 再靶向检索 → 自我反思补搜 → 汇总精选”的科学调查流程：\n"
        "1. 【按需下钻证据】：首先并行调用 `inspect_dimension_evidence` 深入查看各激活维度的全部 [E-xx] 精确真值、跨模态分歧细节与脑区质控；"
        "若 `has_child_memory` 为 true，同时调用 `query_child_memory(scope='all')` 获取历史 [M-xx] 纵向记忆与时效门控。\n"
        "2. 【靶向循证检索】：根据你下钻发现的**具体异常生物标志物或跨模态分歧模式**（例如枕顶 Theta ERS 减弱而 P300 正常、Alpha 超连接、"
        "TBR 升高斜率、R1 双侧 Mu 偏侧化特征等），为每个激活维度或关键异常调用 `search_pubmed` 检索高相关真实文献。\n"
        "3. 【自我反思与改词补搜（Self-Corrective RAG）】：仔细审阅 `search_pubmed` 返回的论文标题、相关性分数与摘要要点。"
        "如果某一关键激活维度的最高分 < 0.55，或返回的论文仅是泛泛综述而非针对该儿童的具体特征，请**立即改写更精准的英文神经生理检索词再补查 1 轮**！\n"
        "4. 【家庭指引匹配】：调用 `get_home_guidance_cards` 为薄弱或需关注的维度拉取家庭互动指导卡。\n"
        "5. 【硬性安全边界】：严禁查询或评价 `inactive_dimensions`；严禁编造数值或诊断结论；总工具调用轮数不超过 "
        f"{max_steps} 轮，证据充分后直接用简洁中文总结你的调查发现与拟精选的 Top-{top_k_lit} 文献编号即可。"
    )

    history_block = f"\n\n{extra_history_prompt}" if extra_history_prompt else ""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": (
                f"请对匿名案例 `{qc_brief.case_id}` 开展循证调查。以下是紧凑全局概览（具体 [E-xx] 与文献请调用工具按需获取）：\n"
                f"{json.dumps(dashboard, ensure_ascii=False, separators=(',', ':'))}"
                f"{history_block}"
            ),
        },
    ]

    loop_steps = 0
    nudged_once = False
    final_investigator_notes = ""

    for step in range(1, max_steps + 1):
        loop_steps = step
        turn = llm.call_with_tools(
            agent_name=f"EvidenceInvestigator_Step{step}",
            messages=messages,
            tools=INVESTIGATOR_TOOLS,
            tool_choice="auto",
        )
        tcs = turn.get("tool_calls") or []
        assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn.get("content", "")}
        if tcs:
            assistant_msg["tool_calls"] = [
                {"id": tc["id"], "type": "function", "function": tc["function"]} for tc in tcs
            ]
        messages.append(assistant_msg)

        if not tcs:
            # Self-check coverage before exiting early
            missing_dims = [d for d in active_dims if d not in toolbox.inspected_dims]
            missing_pubmed_dims = [
                d for d in active_dims
                if d not in toolbox.queries_per_dim
                and not any(d in r.relevant_dimensions for r in toolbox.candidate_lit_pool.values())
            ]
            need_memory = bool(dashboard["has_child_memory"] and not toolbox.memory_queried)
            need_home = not toolbox.home_cards_queried
            low_score_dims = [
                d for d, qs in toolbox.queries_per_dim.items()
                if len(toolbox.search_steps_per_dim.get(d, set())) <= 1
                and max(
                    (
                        r.relevance_score
                        for rid, r in toolbox.candidate_lit_pool.items()
                        if d in toolbox.candidate_lit_meta.get(rid, {}).get("target_dimensions", [])
                    ),
                    default=0.0,
                )
                < 0.50
            ]

            if step < max_steps and not nudged_once and (
                missing_dims or missing_pubmed_dims or need_memory or need_home or low_score_dims
            ):
                nudged_once = True
                nudge_parts: list[str] = ["调查完整性自查提醒（请补齐后再结束调查）："]
                if missing_dims:
                    nudge_parts.append(f"- 尚未下钻查看维度 {missing_dims}，请调用 inspect_dimension_evidence。")
                if need_memory:
                    nudge_parts.append("- 存在历史纵向记忆，请调用 query_child_memory(scope='all')。")
                if missing_pubmed_dims:
                    nudge_parts.append(f"- 维度 {missing_pubmed_dims} 尚无高相关 PubMed 文献覆盖，请调用 search_pubmed。")
                if low_score_dims:
                    nudge_parts.append(f"- 维度 {low_score_dims} 首轮文献精排分偏低（<0.50），请改写更精准的英文检索词再调用 search_pubmed 补查 1 轮。")
                if need_home:
                    nudge_parts.append("- 尚未拉取家庭指导卡，请调用 get_home_guidance_cards。")
                messages.append({"role": "user", "content": "\n".join(nudge_parts)})
                continue

            final_investigator_notes = turn.get("content", "")
            break

        # Execute all tool calls requested in this turn deterministically
        for tc in tcs:
            fn_name = tc["function"]["name"]
            fn_args = tc.get("parsed_arguments") or {}
            tool_out = toolbox.execute(step=step, tool_name=fn_name, args=fn_args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(tool_out, ensure_ascii=False, separators=(",", ":")),
                }
            )

    # Ensure deterministic safety coverage before final structured synthesis
    if not toolbox.candidate_lit_pool:
        toolbox.execute(
            step=loop_steps + 1,
            tool_name="search_pubmed",
            args={
                "query": "autism children EEG attention P300 connectivity motor executive",
                "target_dimension": active_dims[0] if active_dims else "sustained_attention",
                "top_k": top_k_lit,
            },
        )
    if not toolbox.candidate_home_pool:
        toolbox.execute(
            step=loop_steps + 1,
            tool_name="get_home_guidance_cards",
            args={
                "focus_dimensions": active_dims,
                "include_low_qc": qc_brief.overall_reliability_grade != "high",
            },
        )

    # Stage 2: Strict schema synthesis from verified tool observations + complete candidate pools
    candidate_lit_summary = [
        {
            "ref_id": r.ref_id,
            "title": r.title,
            "citation_meta": r.citation_meta,
            "relevant_dimensions": r.relevant_dimensions,
            "relevance_score": round(float(r.relevance_score), 4),
            "matched_for_dimensions": toolbox.candidate_lit_meta.get(r.ref_id, {}).get("target_dimensions", []),
            "key_evidence_summary": r.key_evidence_summary[:300],
        }
        for r in sorted(toolbox.candidate_lit_pool.values(), key=lambda x: x.relevance_score, reverse=True)
    ]
    candidate_home_summary = [
        {
            "ref_id": c.ref_id,
            "title": c.title,
            "relevant_dimensions": c.relevant_dimensions,
        }
        for c in toolbox.candidate_home_pool.values()
    ]

    synth_system = (
        "你是循证调查综合汇总器（Evidence Investigator Synthesizer）。\n"
        "请严格基于工具调查结果与原始 Evidence JSON，输出结构化 `InvestigatorSynthesisOutput`：\n"
        "1. `analysis_brief`（`MultimodalAnalysisBrief`）：覆盖全部激活维度，数值与方向 100% 忠于 Evidence JSON 并绑定精确 [E-xx]；"
        "若有历史记忆 [M-xx] 或同次多局轨迹，请一并融入客观归因；`rag_search_queries` 填入实际执行过的英文检索词；\n"
        f"2. `selected_literature_ref_ids`：从下方真实候选文献池中精选最多 {top_k_lit} 篇最贴合本儿童具体异常/分歧特征、且兼顾各激活维度覆盖的 `Ref-PMID_xxxx` 编号（严禁编造池外编号！）；\n"
        "3. `selected_home_ref_ids`：从下方候选家庭指导卡池中选择最贴合的 `Ref-HOME_xx` 编号；\n"
        "4. `selection_rationale_zh`：简明说明本轮调查下钻发现了哪些关键特征、是否进行了反思改词补搜，以及为何精选上述文献。"
    )

    synth_user = (
        f"=== 1. QCScopeBrief ===\n{qc_brief.model_dump_json()}\n\n"
        f"=== 2. 调查员工具轨迹摘要与发现笔记 ===\n"
        f"调查步骤数: {loop_steps} ｜ 工具调用次数: {len(toolbox.tool_traces)} ｜ 改词补搜次数: {toolbox.n_query_refinements}\n"
        f"轨迹: {json.dumps([t.model_dump() for t in toolbox.tool_traces], ensure_ascii=False)}\n"
        f"调查员总结笔记: {final_investigator_notes}\n\n"
        f"=== 3. 完整脱敏 Evidence JSON（确保数值 100% 精确） ===\n"
        f"{json.dumps(evidence_bundle, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"=== 4. 真实检索到的候选 PubMed 文献池（仅允许从中选择） ===\n"
        f"{json.dumps(candidate_lit_summary, ensure_ascii=False)}\n\n"
        f"=== 5. 候选家庭指导卡池 ===\n"
        f"{json.dumps(candidate_home_summary, ensure_ascii=False)}"
        f"{history_block}"
    )

    synth = llm.call_json("EvidenceInvestigatorSynthesizer", synth_system, synth_user, InvestigatorSynthesisOutput)
    analysis_brief = synth.analysis_brief
    analysis_brief.case_id = qc_brief.case_id
    if toolbox.queries_used:
        analysis_brief.rag_search_queries = list(toolbox.queries_used)

    curated_lit = _curate_verified_literature(
        selected_ids=synth.selected_literature_ref_ids,
        toolbox=toolbox,
        retriever=retriever,
        active_dims=active_dims,
        top_k_lit=top_k_lit,
    )
    curated_home = _curate_verified_home_cards(
        selected_ids=synth.selected_home_ref_ids,
        toolbox=toolbox,
        retriever=retriever,
        analysis_brief=analysis_brief,
        qc_brief=qc_brief,
    )

    knowledge_pack = RetrievedKnowledgePack(
        case_id=qc_brief.case_id,
        queries_used=list(toolbox.queries_used),
        literature_references=curated_lit,
        home_guidance_references=curated_home,
    )

    inv_trace = InvestigationTrace(
        case_id=qc_brief.case_id,
        mode="agentic_tool_loop",
        n_loop_steps=loop_steps,
        n_tool_calls=len(toolbox.tool_traces),
        n_pubmed_searches=toolbox.n_pubmed_searches,
        n_query_refinements=toolbox.n_query_refinements,
        dimensions_inspected=list(toolbox.inspected_dims),
        memory_queried=toolbox.memory_queried,
        candidate_pubmed_pool_size=len(toolbox.candidate_lit_pool),
        selected_pubmed_ref_ids=[r.ref_id for r in curated_lit],
        selection_rationale_zh=synth.selection_rationale_zh,
        tool_calls=list(toolbox.tool_traces),
    )

    return analysis_brief, knowledge_pack, inv_trace
