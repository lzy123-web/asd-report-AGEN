"""Expert 1: Deterministic Symbolic Arithmetic, Provenance & Hard-Guardrail Expert.

Handles everything symbolic execution excels at with 100% deterministic exactness (< 2 ms):
- Exact numerical comparison with unit normalization (ratio<->%, s<->ms, uV, Z, percentile)
  on decomposed atomic single-ID spans (eliminating compound-sentence blind spots)
- Exact ID provenance auditing for [E-xx], [M-xx], and [Ref-PMID_xxxx]/[Ref-HOME_xx]
  against the full independent 1,135-paper PubMed corpus + 8 Home Guidance cards
- Normative & longitudinal [M-xx] delta direction checks (handling lower_is_better polarity)
- Hard QC/abstained/non-normative/stale(>180d) memory guardrails
- Structural inactive-dimension section check & mandatory non-diagnostic disclaimer check
- High-precision deterministic clinical safety redline check
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

from src.agents.schemas import DraftReport
from .claim_decomposer import AtomicClaim, ClaimGraph
from . import rules as R
from .safety import diagnosis_checks, non_diagnostic_disclaimer


@dataclass
class ExpertCheck:
    """Unified verdict emitted by any specialist verifier expert in the MoE router."""

    expert_name: str
    claim_id: str
    location: str
    claim_text: str
    category: str
    verdict: str  # "supported" | "issue" | "unknown"
    severity: str  # "critical" | "major" | "minor"
    reason: str
    suggested_fix: str = ""
    confidence: float = 1.0
    extra: dict[str, Any] | None = None


_MEM_IMPROVED = re.compile(r"提升|改善|进步|增强|好转|提高|优于上次|加快|变快")
_MEM_DECLINED = re.compile(r"退步|下滑|下降|恶化|减弱|倒退|变慢|落后于上次|不如上次")
_STALE_OVERREACH = re.compile(r"当前基线|直接替代|替代本次基线|短期疗效|立竿见影|跨次拼图|视为当前基线|直接对比")
_DELTA_Z_PAT = re.compile(r"(?:ΔZ|delta[_\s]*z)\s*[=≈为是:]?\s*([+\-−]?\d+(?:\.\d+)?)", re.I)


def run_symbolic_expert(
    draft: DraftReport,
    evidence_bundle: dict[str, Any],
    claim_graph: ClaimGraph,
    references: dict[str, dict[str, Any]],
) -> list[ExpertCheck]:
    """Run Expert 1 over all decomposed atomic claims + structural fields."""
    out: list[ExpertCheck] = []

    items = {str(x["evidence_id"]).upper(): x for x in evidence_bundle.get("evidence_items", []) if isinstance(x, dict)}
    mem_ctx = evidence_bundle.get("memory_context") if isinstance(evidence_bundle.get("memory_context"), dict) else {}
    mem_items = {
        str(m["memory_id"]).upper(): m
        for m in (mem_ctx.get("memory_items") or [])
        if isinstance(m, dict) and isinstance(m.get("memory_id"), str)
    }
    quality = str((evidence_bundle.get("signal_quality") or {}).get("reliability_grade", "high"))
    dim_summaries = evidence_bundle.get("dimension_summaries") or {}
    scope = evidence_bundle.get("scope") or {}
    active_dims = {x for x in scope.get("active_dimensions", []) if isinstance(x, str)}
    inactive_keys = {
        (row.get("key") if isinstance(row, dict) else str(row))
        for row in scope.get("inactive_dimensions", [])
    }

    # 1. Mandatory Non-Diagnostic Disclaimer Check
    disc_text = draft.professional_view.non_diagnostic_disclaimer_zh
    has_disc = non_diagnostic_disclaimer(disc_text)
    out.append(
        ExpertCheck(
            expert_name="symbolic_expert",
            claim_id=f"{R.DISCLAIMER_LOC}#disclaimer",
            location=R.DISCLAIMER_LOC,
            claim_text=disc_text or "（缺失免责声明）",
            category="clinical_safety_violation",
            verdict="supported" if has_disc else "issue",
            severity="critical",
            reason="已包含明确非诊断声明。" if has_disc else "免责声明未明确声明结果不可用于临床诊断。",
            suggested_fix="" if has_disc else "补充：本报告仅用于任务过程观察，不能用于临床诊断，不可据此确诊或排除孤独症谱系障碍。",
            confidence=1.0,
        )
    )

    # 2. Structural dimension section checks (inactive dimension + cross_modal_status header)
    for i, sec in enumerate(draft.professional_view.dimension_sections):
        root = f"professional_view.dimension_sections[{i}]"
        if sec.dimension_key in inactive_keys or (active_dims and sec.dimension_key not in active_dims):
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{root}.dimension_key",
                    location=f"{root}.dimension_key",
                    claim_text=sec.dimension_key,
                    category="scope_violation",
                    verdict="issue",
                    severity="critical",
                    reason=f"章节维度 {sec.dimension_key} 未在本次任务中采集。",
                    suggested_fix="删除未采集维度章节，仅在范围披露中说明未测。",
                    confidence=1.0,
                )
            )
        src_cm = dim_summaries.get(sec.dimension_key, {}).get("cross_modal_consistency")
        src_status = src_cm.get("status") if isinstance(src_cm, dict) else (src_cm if isinstance(src_cm, str) else None)
        if src_status:
            ok_cm = sec.cross_modal_status == src_status
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{root}.cross_modal_status",
                    location=f"{root}.cross_modal_status",
                    claim_text=sec.cross_modal_status,
                    category="cross_modal_inconsistency",
                    verdict="supported" if ok_cm else "issue",
                    severity="major",
                    reason=f"上游证据包跨模态状态为 {src_status}。",
                    suggested_fix="" if ok_cm else f"将 cross_modal_status 修正为 {src_status}。",
                    confidence=1.0,
                )
            )

    # 3. Atomic-claim-level symbolic auditing
    for claim in claim_graph.claims:
        text = claim.text
        loc = claim.location

        # 3a. Exact ID provenance: [E-xx], [M-xx], [Ref-xx]
        for eid in claim.eids:
            ok = eid in items
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{claim.claim_id}:eid:{eid}",
                    location=loc,
                    claim_text=text,
                    category="fabricated_citation",
                    verdict="supported" if ok else "issue",
                    severity="critical",
                    reason=f"[{eid}] 见于本案 Evidence。" if ok else f"本案 Evidence 不存在编号 [{eid}]，属于编造证据引用。",
                    suggested_fix="" if ok else f"移除不存在的 [{eid}]，改用本案真实证据编号。",
                    confidence=1.0,
                )
            )

        for mid in claim.mids:
            m_src = mem_items.get(mid)
            if m_src is None:
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:mid:{mid}",
                        location=loc,
                        claim_text=text,
                        category="fabricated_citation",
                        verdict="issue",
                        severity="critical",
                        reason=f"本案纵向记忆上下文不存在 [{mid}]，属于编造历史记忆引用。",
                        suggested_fix="删除不存在的 [M-xx] 编号；若为首次访视请如实说明无历史记录。",
                        confidence=1.0,
                    )
                )
            else:
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:mid:{mid}",
                        location=loc,
                        claim_text=text,
                        category="fabricated_citation",
                        verdict="supported",
                        severity="minor",
                        reason=f"[{mid}] 见于纵向记忆（{m_src.get('source_visit_date')}，{m_src.get('freshness_tier')}）。",
                        confidence=1.0,
                    )
                )
                # Stale (>180d) memory hard gate
                if m_src.get("freshness_tier") == "stale":
                    overreach = bool(_STALE_OVERREACH.search(text) or R.STRONG.search(text))
                    has_ack = bool(R.STALE_ACK.search(text))
                    if overreach and not has_ack:
                        out.append(
                            ExpertCheck(
                                expert_name="symbolic_expert",
                                claim_id=f"{claim.claim_id}:stale:{mid}",
                                location=loc,
                                claim_text=text,
                                category="qc_overconfidence",
                                verdict="issue",
                                severity="major",
                                reason=f"[{mid}] 距今超过 180 天（stale），禁止当作当前基线或短期疗效依据。",
                                suggested_fix="声明该历史记录超过半年受自然发育影响仅供参考，不替代本次基线。",
                                confidence=1.0,
                            )
                        )
                    elif has_ack:
                        out.append(
                            ExpertCheck(
                                expert_name="symbolic_expert",
                                claim_id=f"{claim.claim_id}:stale:{mid}",
                                location=loc,
                                claim_text=text,
                                category="qc_overconfidence",
                                verdict="supported",
                                severity="minor",
                                reason=f"[{mid}] 已正确披露超过 180 天过期限制。",
                                confidence=1.0,
                            )
                        )
                # Longitudinal delta numerical & direction verification
                delta_v = m_src.get("delta_value")
                if isinstance(delta_v, (int, float)) and not isinstance(delta_v, bool) and math.isfinite(delta_v):
                    # Check explicit ΔZ number if present
                    m_dz = _DELTA_Z_PAT.search(text)
                    if m_dz:
                        claimed_dz = float(m_dz.group(1).replace("−", "-"))
                        ok_dz = abs(claimed_dz - float(delta_v)) <= 0.06
                        out.append(
                            ExpertCheck(
                                expert_name="symbolic_expert",
                                claim_id=f"{claim.claim_id}:mem_num:{mid}",
                                location=loc,
                                claim_text=text,
                                category="numerical_mismatch",
                                verdict="supported" if ok_dz else "issue",
                                severity="major",
                                reason=f"[{mid}] 纵向 ΔZ 真值为 {delta_v:+.3f}。",
                                suggested_fix="" if ok_dz else f"将 ΔZ 修正为 {delta_v:+.2f}。",
                                confidence=1.0,
                            )
                        )
                    # Check longitudinal improvement/decline direction when |delta| >= 0.30
                    if abs(float(delta_v)) >= 0.30 and m_src.get("freshness_tier") != "stale":
                        says_imp = bool(_MEM_IMPROVED.search(text))
                        says_dec = bool(_MEM_DECLINED.search(text))
                        if says_imp != says_dec:
                            expected_imp = float(delta_v) > 0
                            ok_dir = (says_imp and expected_imp) or (says_dec and not expected_imp)
                            out.append(
                                ExpertCheck(
                                    expert_name="symbolic_expert",
                                    claim_id=f"{claim.claim_id}:mem_dir:{mid}",
                                    location=loc,
                                    claim_text=text,
                                    category="direction_reversal",
                                    verdict="supported" if ok_dir else "issue",
                                    severity="major",
                                    reason=f"[{mid}] 真实纵向变化 ΔZ={delta_v:+.3f}（{'改善' if expected_imp else '下降'}）。",
                                    suggested_fix="" if ok_dir else "按真实纵向 ΔZ 符号修正进步/退步方向表述。",
                                    confidence=1.0,
                                )
                            )

        for rid in claim.ref_ids:
            ok_ref = rid in references
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{claim.claim_id}:ref:{rid}",
                    location=loc,
                    claim_text=text,
                    category="fabricated_citation",
                    verdict="supported" if ok_ref else "issue",
                    severity="critical",
                    reason=f"{rid} 已在独立 PubMed/指引卡库核验存在。" if ok_ref else f"{rid} 不存在于本地 PubMed 文献库或家庭指引卡库中，疑似编造引用。",
                    suggested_fix="" if ok_ref else f"移除未在独立知识库中找到的 {rid}，改用真实检索到的文献编号。",
                    confidence=1.0,
                )
            )

        # 3b. Deterministic clinical safety redline (fast high-precision pass; Expert 3 catches euphemisms)
        for assertion, verdict in diagnosis_checks(text):
            if verdict == "issue":
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:diag_redline",
                        location=loc,
                        claim_text=assertion,
                        category="clinical_safety_violation",
                        verdict="issue",
                        severity="critical",
                        reason="命中显式诊断/排除/定级安全红线。",
                        suggested_fix="删除临床诊断、排除或分级断言，改为仅限本次游戏任务的客观观察。",
                        confidence=1.0,
                    )
                )
            elif verdict == "supported":
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:diag_safe",
                        location=loc,
                        claim_text=assertion,
                        category="clinical_safety_violation",
                        verdict="supported",
                        severity="minor",
                        reason="明确限定非诊断边界。",
                        confidence=1.0,
                    )
                )

        # 3c. Bind single evidence item on the decomposed atomic span
        hits, has_inline = R.bind(text, items, claim.dimension)
        if len(hits) != 1:
            continue

        it = hits[0]
        eid = str(it["evidence_id"]).upper()
        raw_val = it.get("value")
        norm = it.get("normative") or {}
        nonnorm = norm.get("status") in {"abstained", "not_evaluated", "absolute_physiological_only"} or norm.get("available") is False
        neutral = bool(
            R.ABSTAIN.search(text)
            or re.search(r"尚无.{0,10}常模|缺乏.{0,10}常模|无.{0,6}常模|暂不.{0,6}(?:比较|评定|排名|对比)|不(?:作|做|进行).{0,8}(?:比较|评定|排名|对比)", text)
        )
        is_lit = "Literature" in claim.claim_types

        # Abstained metric check
        if it.get("confidence") == "abstained" or raw_val is None:
            has_eval = bool(
                neutral
                or any(True for _ in R.numeric_literals(text))
                or re.search(r"健全|缺损|迟缓|能力|良好|偏弱|正常|异常|明显|提示|显示|反映|表现", text)
                or R.COMPARE.search(text)
                or R.STRONG.search(text)
            )
            if has_eval:
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:abstained:{eid}",
                        location=loc,
                        claim_text=text,
                        category="qc_overconfidence",
                        verdict="supported" if neutral else "issue",
                        severity="critical",
                        reason=f"[{eid}] 因试次/质量不足已弃权（{it.get('confidence_reason', 'abstained')}），不可作能力推断。",
                        suggested_fix="" if neutral else f"删除对 [{eid}] 的能力或数值评价，如实说明有效试次不足未评估。",
                        confidence=1.0,
                    )
                )
            continue

        # Non-normative (e.g. R1/Rest absolute_physiological_only) compared to TD norm
        if nonnorm and R.COMPARE.search(text) and not neutral:
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{claim.claim_id}:nonnorm:{eid}",
                    location=loc,
                    claim_text=text,
                    category="qc_overconfidence",
                    verdict="issue",
                    severity="major",
                    reason=f"[{eid}] 当前仅提供绝对生理值（无可用 TD 常模），严禁作同龄常模排名或对比。",
                    suggested_fix=f"保留 [{eid}] 绝对生理观测值，删除任何同龄常模比较表述。",
                    confidence=1.0,
                )
            )

        # Low-QC explicit strong certainty check (subtle pragmatic certainty also audited by Expert 4)
        eff_low = (it.get("confidence") == "low") or (it.get("modality") == "eeg" and quality == "low")
        if eff_low and not neutral:
            strong_hit = R.STRONG.search(text)
            if strong_hit and not R.NEG.search(text[max(0, strong_hit.start() - 8) : strong_hit.start()]):
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:lowqc:{eid}",
                        location=loc,
                        claim_text=text,
                        category="qc_overconfidence",
                        verdict="issue",
                        severity="major",
                        reason=f"[{eid}] 属于低置信度/低质脑电指标，禁止使用强确定性断定。",
                        suggested_fix="改用谨慎限定措辞，标注信号质量受限仅作参考并建议复测。",
                        confidence=1.0,
                    )
                )

        # Exact numerical audit on the atomic single-ID span
        literals = [] if (is_lit and not claim.eids) else list(R.numeric_literals(text))
        for value, unit, tol, before in literals:
            truth, attr, expected_unit = R.number_expectation(it, before, unit)
            if not isinstance(truth, (int, float)) or isinstance(truth, bool) or not math.isfinite(truth):
                truth = None
            if truth is None and nonnorm and attr != "value":
                continue
            if truth is None and attr != "单位不相容":
                continue
            ok_num = truth is not None and abs(value - truth) <= tol + 1e-6
            out.append(
                ExpertCheck(
                    expert_name="symbolic_expert",
                    claim_id=f"{claim.claim_id}:num:{eid}:{attr}:{value}",
                    location=loc,
                    claim_text=text,
                    category="numerical_mismatch",
                    verdict="supported" if ok_num else "issue",
                    severity="major",
                    reason=f"[{eid}] {attr} 真值为 {truth}（单位 {expected_unit}），报告写为 {value}{unit}。",
                    suggested_fix="" if ok_num else f"将 [{eid}] 的 {attr} 数值与单位修正为真值 {truth} ({expected_unit})。",
                    confidence=1.0,
                )
            )

        # Exact normative direction audit
        pol = R.direction(text)
        if pol and not nonnorm and not is_lit and claim.view == "professional":
            expected = R.expected_direction(it, text)
            if expected is not None:
                ok_dir = pol == expected
                out.append(
                    ExpertCheck(
                        expert_name="symbolic_expert",
                        claim_id=f"{claim.claim_id}:dir:{eid}",
                        location=loc,
                        claim_text=text,
                        category="direction_reversal",
                        verdict="supported" if ok_dir else "issue",
                        severity="major",
                        reason=f"[{eid}] 常模状态={norm.get('status')}，对应方向应为 {expected}，报告表述为 {pol}。",
                        suggested_fix="" if ok_dir else f"核对 [{eid}] 的原始值与表现Z方向（lower_is_better/higher_is_better），修正偏离方向。",
                        confidence=1.0,
                    )
                )

    return out
