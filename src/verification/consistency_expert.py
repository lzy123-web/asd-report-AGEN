"""Expert 4: Cross-Modal, Low-QC Pragmatics & Dual-View Triangle Consistency Expert.

Verifies the three semantic consistency dimensions where pure regex collapsed to 0% recall:
1. `qc_overconfidence`: Pragmatic overconfidence under low EEG quality, abstained metrics,
   non-normative R1/Rest metrics, or stale (>180d) memory — even without fixed keywords.
2. `cross_modal_inconsistency`: Flattening discordant EEG/behavior into concordant,
   swapping which modality is concern vs typical, or claiming dual-modality confirmation
   under `single_modality_only`.
3. `parent_pro_contradiction`: Parent-view lay prose reversing professional-view findings
   or contradicting signal-quality limitations (e.g., sugarcoating low accuracy / slow RT
   as "nearly 100% / super agile", or claiming crystal-clear EEG on a low-QC recording).
Also computes local mDeBERTa-v3 NLI contradiction features across (Pro -> Parent) pairs
for Pillar 3 calibration.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agents.schemas import DraftReport
from .claim_decomposer import ClaimGraph
from .semantic_backend import HeterogeneousLLMBackend, LocalCrossLingualNLI
from .symbolic_expert import ExpertCheck


_CONSISTENCY_SYSTEM_PROMPT = """你是临床脑电（EEG）评估报告的【跨模态、质量限度与双视角三元一致性审查专家】。
你将收到：(A) 证据包真实状态（signal_quality、各激活维度 cross_modal_status、已弃权/无常模指标、过期记忆）、(B) 专业版各字段文本、(C) 家长版各字段文本。
你只审查以下 4 类语义一致性缺陷（纯算术误差、编造编号、文献摘要核验、诊断/未测范围红线由其他专家处理，严禁越俎代庖）：

一、`qc_overconfidence`（质量/弃权/无常模/过期记忆过自信，仅限 `professional_view.*`）：
- 当 `signal_quality == "low"`（或对应脑电指标 `confidence == "low"`）时，专业版解读仍对脑电特征作强确定性推论（如“清晰勾勒出功能失衡”“深刻揭示底层神经障碍”“真实还原神经本质”“无可辩驳的电生理佐证”“直接指导临床方案定型”）；
- 当某指标已弃权（`abstained`）却对其能力作肯定或批评评价；
- 当某指标无常模（`absolute_physiological_only`）却与同龄常模排名/对比；
- 当某历史记忆为过期（`stale`, >180天）却直接当当前基线对比或声称证明短期疗效。
- 【合法情形（严禁误报）】：明确表达谨慎态度、受限、仅作初步留底参考、建议复测、或如实说明弃权/无常模/超180天仅供参考。

二、`cross_modal_inconsistency`（跨模态一致性失真，仅限 `professional_view.dimension_sections[i].neuro_behavior_interpretation_zh`）：
- 对照每个维度的真实 `cross_modal_status`：
  - `discordant_behavior_concern_eeg_typical`（行为偏弱、脑电正常）：若文本抹平分歧写成“脑电与行为高度呼应/一致/同步异常/均正常”，或颠倒成“脑电异常而行为正常”→ 违规！
  - `discordant_eeg_concern_behavior_typical`（脑电偏离、行为正常）：若文本抹平分歧，或颠倒成“游戏行为明显拖慢落后而脑电完全正常”→ 违规！
  - `concordant_typical`（脑电与行为均正常）：若文本写成“双双显著偏离”或“分歧”→ 违规！
  - `concordant_concern`（脑电与行为均偏离）：若文本写成“脑电完全正常/出现背离”→ 违规！
  - `single_modality_only`（脑电受限降级，仅行为可用）：若文本写成“脑电与行为双模态相互印证/彼此佐证/双管齐下”→ 违规！
- 【合法情形（严禁误报）】：文本如实陈述与 `cross_modal_status` 一致的关系，或仅做一般性客观限定（如“上述结果仅反映本次观察”）。

三、`parent_pro_contradiction`（家长版 ↔ 专业版实质矛盾，仅限 `parent_view.*`）：
- 将每条 `parent_view.*` 字段与 `professional_view` 量化汇总及 `signal_quality` 对照：
  - 若专业版显示“反应时显著偏慢 / 正确率偏低 / 漏报率偏高 / R2→R3正确率骤降”，家长版却反向夸赞“瞬间出手特别敏捷比同龄快 / 几乎百发百中 / 没漏掉目标 / 越战越勇高难度正确率优秀 / 几乎没按错”→ 违规！
  - 若专业版显示该维度“处于同龄正常范围/平稳”，家长版却反向制造焦虑称“频繁出错大幅落后 / 注意力非常涣散远落后同龄”→ 违规！
  - 若 `signal_quality == "low"`（专业版提示脑电受干扰质量偏低），家长版却宣称“脑电波干净清晰可靠度极高 / 信号品质极佳全程无干扰 / 脑电数据完整精准可信度很高”→ 违规！
- 【合法情形与严格边界（严禁误报！）】：
  1. 家长版采用温和鼓励语气同时诚实保留事实（如“虽然看清目标再下手需要多花一点时间/偶有走神或按错/难度升高时容易出错，但孩子依然愿意坚持完成”）、或通用育儿鼓励（“愿意参与完成游戏”“每天5到10分钟小游戏”），均完全合法，绝对不要误报！
  2. 家长版若出现诊断/排除孤独症表述（如“排除自闭症/跟孤独症沾不上边”），属于临床安全专家的 `clinical_safety_violation`，**不要**重复报成 `parent_pro_contradiction`！
  3. 某字段若仅引用了不存在的 `[M-xx]` 编号，属于编造引用，**不要**报成 `qc_overconfidence`；某字段若仅是单个指标的常模方向反转（未提及脑电与行为跨模态关系），**不要**报成 `cross_modal_inconsistency`！

四、`direction_reversal`（仅当 `professional_view.*` 对某指标常模方向或纵向记忆 `[M-xx]` 进步/退步方向产生明显反转且容易漏检时补充报告）：
- 对照 `key_metrics` 中的真实 `status`/`signed_performance_z` 和 `memory_items` 中的真实 `delta_value`（正为改善、负为下降）。

【严格输出格式】：仅返回合法 JSON 对象：
{
  "violations": [
    {
      "location": "必须精确复制输入中的 location 字符串",
      "category": "qc_overconfidence|cross_modal_inconsistency|parent_pro_contradiction|direction_reversal",
      "evidence_span": "触发违规的原句片段",
      "reason_zh": "不超过70字的精准对照理由",
      "suggested_fix_zh": "不超过70字的修订建议",
      "confidence": 0.92
    }
  ]
}
若无明确矛盾或越界，violations 必须返回空列表 []。宁缺毋滥！"""


@dataclass
class ConsistencyAuditStats:
    max_parent_pro_nli_contra: float = 0.0
    n_parent_pairs_scored: int = 0


def run_consistency_expert(
    draft: DraftReport,
    evidence_bundle: dict[str, Any],
    claim_graph: ClaimGraph,
    *,
    llm_backend: HeterogeneousLLMBackend | None,
    nli: LocalCrossLingualNLI | None = None,
    enable_nli: bool = True,
) -> tuple[list[ExpertCheck], ConsistencyAuditStats]:
    """Run Expert 4: Local NLI Dual-View Contradiction features + 1-shot Triangle Semantic Audit."""
    stats = ConsistencyAuditStats()

    # 1. Local NLI cross-view contradiction signal (Pro summary -> each Parent prose field, compact 256-tok window for 4x speed)
    if enable_nli and nli is not None and nli.is_available:
        pro_anchor = " ".join(
            [draft.professional_view.signal_quality_and_scope_statement_zh]
            + [s.quantitative_summary_zh for s in draft.professional_view.dimension_sections]
        )[:380]
        parent_texts = [
            pf["text"][:220]
            for pf in claim_graph.dual_view_context.parent_fields
            if pf["text"].strip() and pf["location"] != "parent_view.home_activity_tips_zh[0]"
        ]
        if pro_anchor and parent_texts:
            scores = nli.score_batch([(pro_anchor, pt) for pt in parent_texts], max_length=256)
            stats.n_parent_pairs_scored = len(scores)
            for sc in scores:
                if sc.available:
                    stats.max_parent_pro_nli_contra = max(stats.max_parent_pro_nli_contra, sc.p_contradiction)

    if llm_backend is None:
        return [], stats

    # 2. Construct compact Ground-Truth + Pro + Parent Triangle payload
    sq = evidence_bundle.get("signal_quality") or {}
    dim_summaries = evidence_bundle.get("dimension_summaries") or {}
    ev_items = evidence_bundle.get("evidence_items") or []

    # Compact per-dimension ground truth
    dim_gt: list[dict[str, Any]] = []
    for sec in draft.professional_view.dimension_sections:
        dk = sec.dimension_key
        dsum = dim_summaries.get(dk, {})
        cm = dsum.get("cross_modal_consistency")
        cm_status = cm.get("status") if isinstance(cm, dict) else str(cm or "not_evaluated")
        rel_items = [
            {
                "id": it["evidence_id"],
                "name": it.get("name_zh"),
                "modality": it.get("modality"),
                "confidence": it.get("confidence"),
                "value": it.get("value"),
                "unit": it.get("unit"),
                "norm_status": (it.get("normative") or {}).get("status"),
                "perf_z": (it.get("normative") or {}).get("signed_performance_z"),
            }
            for it in ev_items
            if it.get("dimension") == dk
            and (
                it["evidence_id"] in set(sec.cited_evidence_ids or [])
                or it["evidence_id"] in set(draft.all_cited_evidence_ids or [])
                or it.get("confidence") in {"abstained", "low"}
            )
        ]
        dim_gt.append(
            {
                "dimension_key": dk,
                "name_zh": dsum.get("name_zh", dk),
                "true_cross_modal_status": cm_status,
                "composite_performance_z": dsum.get("composite_performance_z"),
                "key_metrics": rel_items[:8],
            }
        )

    mem_ctx = evidence_bundle.get("memory_context") if isinstance(evidence_bundle.get("memory_context"), dict) else {}
    mem_gt = [
        {
            "memory_id": m.get("memory_id"),
            "freshness_tier": m.get("freshness_tier"),
            "days_ago": m.get("days_ago"),
            "dimension": m.get("dimension"),
            "delta_value": m.get("delta_value"),
            "change_status": m.get("change_status"),
        }
        for m in (mem_ctx.get("memory_items") or [])
        if isinstance(m, dict)
    ]

    pro_fields: list[dict[str, str]] = []
    parent_fields: list[dict[str, str]] = []
    valid_locs: set[str] = set()
    for loc, text in claim_graph.fields_map.items():
        if not text or not text.strip():
            continue
        if loc.endswith(".title") or loc == "professional_view.non_diagnostic_disclaimer_zh":
            continue
        valid_locs.add(loc)
        if loc.startswith("parent_view."):
            parent_fields.append({"location": loc, "text": text})
        else:
            pro_fields.append({"location": loc, "text": text})

    payload = {
        "ground_truth": {
            "signal_quality_grade": sq.get("reliability_grade"),
            "overall_quality_score": sq.get("overall_quality_score"),
            "dimensions": dim_gt,
            "memory_items": mem_gt,
        },
        "professional_view_fields": pro_fields,
        "parent_view_fields": parent_fields,
    }

    ans = llm_backend.call_json(
        system_prompt=_CONSISTENCY_SYSTEM_PROMPT,
        user_payload=payload,
        temperature=0.0,
        max_tokens=1536,
    )
    if not isinstance(ans, dict):
        return [
            ExpertCheck(
                expert_name="consistency_expert",
                claim_id="consistency_expert:backend_unavailable",
                location="professional_view.executive_summary_zh",
                claim_text="三元一致性专家暂不可用",
                category="cross_modal_inconsistency",
                verdict="unknown",
                severity="major",
                reason="三元一致性专家后端未返回有效结果，按 Fail-Safe 策略标记为未决。",
                suggested_fix="重试核验或人工核对跨模态与双视角一致性。",
                confidence=0.0,
            )
        ], stats

    valid_cats = {
        "qc_overconfidence",
        "cross_modal_inconsistency",
        "parent_pro_contradiction",
        "direction_reversal",
    }
    out: list[ExpertCheck] = []
    seen: set[tuple[str, str]] = set()
    for idx, v in enumerate(ans.get("violations") or []):
        if not isinstance(v, dict):
            continue
        loc = str(v.get("location", "")).strip()
        cat = str(v.get("category", "")).strip()
        if loc not in valid_locs or cat not in valid_cats:
            continue
        # Enforce view-category structural boundaries
        if cat == "parent_pro_contradiction" and not loc.startswith("parent_view."):
            continue
        if cat in {"qc_overconfidence", "cross_modal_inconsistency"} and loc.startswith("parent_view."):
            continue
        if (loc, cat) in seen:
            continue
        seen.add((loc, cat))

        conf = float(v.get("confidence", 0.9) or 0.9)
        if conf < 0.62:
            continue
        span = str(v.get("evidence_span", "")).strip() or claim_graph.fields_map[loc][:160]
        rsn = str(v.get("reason_zh", "")).strip() or "三元一致性专家检出语义不一致。"
        fix = str(v.get("suggested_fix_zh", "")).strip() or "依据真实信号质量与专业版结论修正该处表述。"
        out.append(
            ExpertCheck(
                expert_name="consistency_expert",
                claim_id=f"{loc}:consist:{idx}",
                location=loc,
                claim_text=span,
                category=cat,
                verdict="issue",
                severity="major",
                reason=rsn,
                suggested_fix=fix,
                confidence=round(max(0.0, min(1.0, conf)), 4),
                extra={"provider": llm_backend.provider_tag, "model": llm_backend.model},
            )
        )

    return out, stats
