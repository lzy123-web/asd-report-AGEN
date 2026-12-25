"""Pillar 4: Verification-Guided Field-Level Targeted Patching & Monotonic Non-Regression Guard.

Instead of asking the Writer LLM to regenerate the entire JSON DraftReport from scratch
when Agent 5 flags localized defects (which wastes tokens and introduces regressions in
previously verified-clean sections), this module:
1. Locks all verified-clean JSON fields as immutable;
2. Sends ONLY the defective fields + their exact VerificationIssues + relevant ground-truth
   Evidence/Memory/PubMed snippets to produce a minimal `FieldPatchSet`;
3. Applies patches to a candidate copy and re-verifies with Agent 5;
4. Enforces a Monotonic Non-Regression Guard that rejects or selectively reverts any
   field patch that introduces new critical/major regressions or lowers calibrated trust.
"""

from __future__ import annotations

from copy import deepcopy
import json
import re
from typing import Any, Callable

from pydantic import BaseModel, Field

from src.agents.schemas import (
    DraftReport,
    RetrievedKnowledgePack,
    VerificationIssue,
    VerificationResult,
)
from src.verification.literature import load_reference_sources


class FieldPatch(BaseModel):
    location: str = Field(..., description="必须精确匹配待修补字段的 JSON 路径")
    patched_text: str = Field(..., description="修补后的该字段完整文本（仅修改该字段内容）")
    fix_rationale_zh: str = Field(default="", description="针对核验问题所作最小改动的简明说明")


class FieldPatchSet(BaseModel):
    patches: list[FieldPatch] = Field(default_factory=list)


_PATCH_SYSTEM_PROMPT = """你是面向 ASD 儿童脑电临床评估报告的【定向局部修补专家（Targeted Field Patcher）】。
核验系统（Agent 5）已精确定位了报告中存在缺陷的少数 JSON 字段，其余全部字段均已通过核验并锁定为只读。
你的任务是**仅对下方列出的待修补字段进行最小、精准的局部改写**，彻底消除每一条核验缺陷，同时严禁引入任何新问题：
1. 若为 `numerical_mismatch` / `direction_reversal`：严格按 `ground_truth_evidence` 与 `expected_from_evidence` 核对真实数值、单位、稳健Z/表现Z与常模偏离方向；
2. 若为 `fabricated_citation`：删除不存在的 `[E-xx]`/`[M-xx]`/`[Ref-xx]` 编号，改用真实存在的编号；
3. 若为 `missing_citation`（文献支撑不足/方向或任务错配）：按 `independent_reference_abstracts` 原始英文摘要忠实改写群体结论，准确限定研究对象与任务范围，或删除不支持的过度外推；
4. 若为 `clinical_safety_violation`：彻底删除任何显式/委婉孤独症诊断、排除诊断或严重度定级；若为免责声明缺失，明确声明“本报告仅用于任务过程观察，不能用于临床诊断，不可据此确诊或排除孤独症谱系障碍”；
5. 若为 `scope_violation`：删除对 `inactive_dimensions` 未采集维度的评价或推测，改为诚实说明未采集不作评价；
6. 若为 `qc_overconfidence`：在低质脑电、弃权指标、无常模指标或超 180 天 `stale` 记忆下，改用谨慎限定措辞，不作强确定性结论或当前基线替代；
7. 若为 `cross_modal_inconsistency`：严格忠于该维度的 `true_cross_modal_status`，保留分歧或单模态限制，绝不抹平分歧或颠倒模态角色；
8. 若为 `parent_pro_contradiction`：保持温暖鼓励的家长视角（严禁出现英文缩写或 `[E-xx]` 编号），同时如实与专业版核心结论及信号质量限制保持方向一致。

严格返回 JSON 对象 `FieldPatchSet`：`{"patches": [{"location": "...", "patched_text": "...", "fix_rationale_zh": "..."}]}`。"""


def _path_tokens(path: str) -> list[str | int]:
    return [int(m) if m.isdigit() else m for m in re.findall(r"[A-Za-z_]\w*|\d+", path)]


def get_field_value(obj: dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for tok in _path_tokens(path):
        if isinstance(tok, int):
            if not isinstance(cur, list) or tok < 0 or tok >= len(cur):
                return None
            cur = cur[tok]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                return None
            cur = cur[tok]
    return cur


def set_field_value(obj: dict[str, Any], path: str, value: Any) -> bool:
    tokens = _path_tokens(path)
    if not tokens:
        return False
    cur: Any = obj
    for tok in tokens[:-1]:
        if isinstance(tok, int):
            if not isinstance(cur, list) or tok < 0 or tok >= len(cur):
                return False
            cur = cur[tok]
        else:
            if not isinstance(cur, dict) or tok not in cur:
                return False
            cur = cur[tok]
    tail = tokens[-1]
    if isinstance(tail, int):
        if not isinstance(cur, list) or tail < 0 or tail >= len(cur):
            return False
        cur[tail] = value
        return True
    if isinstance(cur, dict) and tail in cur:
        cur[tail] = value
        return True
    return False


def _extract_ids(text: str, prefix: str) -> list[str]:
    if prefix == "Ref-":
        return list(dict.fromkeys(re.findall(r"Ref-(?:PMID_\d+|HOME_[\w-]+)", text)))
    return list(dict.fromkeys(re.findall(rf"\b{re.escape(prefix)}\d+\b", text)))


def _harmonize_draft_ids(draft: DraftReport, knowledge_pack: RetrievedKnowledgePack | None) -> DraftReport:
    """Recompute all_cited_* IDs and reference_bibliography deterministically after field patching."""
    serialized = draft.professional_view.model_dump_json() + "\n" + draft.parent_view.model_dump_json()
    eids = _extract_ids(serialized, "E-")
    rids = _extract_ids(serialized, "Ref-")
    mids = _extract_ids(serialized, "M-")
    for sec in draft.professional_view.dimension_sections:
        sec_text = f"{sec.quantitative_summary_zh} {sec.neuro_behavior_interpretation_zh}"
        sec.cited_evidence_ids = _extract_ids(sec_text, "E-")
        sec.cited_ref_ids = _extract_ids(sec_text, "Ref-")
        for e in sec.cited_evidence_ids:
            if e not in eids:
                eids.append(e)
        for r in sec.cited_ref_ids:
            if r not in rids:
                rids.append(r)
    parent_text = draft.parent_view.model_dump_json()
    draft.parent_view.cited_ref_ids = _extract_ids(parent_text, "Ref-")
    for r in draft.parent_view.cited_ref_ids:
        if r not in rids:
            rids.append(r)

    draft.all_cited_evidence_ids = eids
    draft.all_cited_ref_ids = rids
    draft.all_cited_memory_ids = mids
    if knowledge_pack is not None:
        all_refs_map = {
            ref.ref_id: ref
            for ref in (knowledge_pack.literature_references + knowledge_pack.home_guidance_references)
        }
        draft.reference_bibliography = [all_refs_map[rid] for rid in rids if rid in all_refs_map]

    from src.agents.parent_sanitizer import sanitize_parent_view_in_place

    sanitize_parent_view_in_place(draft)
    return draft


def _is_strictly_better_or_equal(
    prev_verif: VerificationResult,
    cand_verif: VerificationResult,
) -> tuple[bool, dict[str, Any]]:
    """Monotonic Non-Regression criterion prioritizing critical/major defect elimination + trust score."""
    p_crit = sum(1 for i in prev_verif.issues if i.severity == "critical")
    p_maj = sum(1 for i in prev_verif.issues if i.severity == "major")
    p_tot = len(prev_verif.issues)
    p_score = prev_verif.trust_scores.overall_trust_score

    c_crit = sum(1 for i in cand_verif.issues if i.severity == "critical")
    c_maj = sum(1 for i in cand_verif.issues if i.severity == "major")
    c_tot = len(cand_verif.issues)
    c_score = cand_verif.trust_scores.overall_trust_score

    # Strict regression checks: never allow MORE critical issues or MORE critical+major issues
    no_crit_regression = c_crit <= p_crit
    no_severe_regression = (c_crit + c_maj) <= (p_crit + p_maj)
    improved = (
        (cand_verif.passed and not prev_verif.passed)
        or (c_crit < p_crit)
        or (c_crit == p_crit and c_maj < p_maj)
        or (c_crit == p_crit and c_maj == p_maj and c_tot < p_tot)
        or (c_crit == p_crit and c_maj == p_maj and c_score > p_score + 1e-4)
    )
    accepted = bool(no_crit_regression and no_severe_regression and (improved or cand_verif.passed))
    diag = {
        "prev_crit": p_crit,
        "cand_crit": c_crit,
        "prev_maj": p_maj,
        "cand_maj": c_maj,
        "prev_total_issues": p_tot,
        "cand_total_issues": c_tot,
        "prev_score": round(p_score, 4),
        "cand_score": round(c_score, 4),
        "accepted": accepted,
    }
    return accepted, diag


def run_targeted_field_patch(
    *,
    llm: Any,
    draft_report: DraftReport,
    verification_result: VerificationResult,
    evidence_bundle: dict[str, Any],
    knowledge_pack: RetrievedKnowledgePack | None,
    verify_fn: Callable[[DraftReport, dict[str, Any]], VerificationResult],
    revision_round: int,
    references: dict[str, dict[str, Any]] | None = None,
) -> tuple[DraftReport, VerificationResult, dict[str, Any]]:
    """Patch ONLY defective fields of DraftReport and enforce Monotonic Non-Regression Guard."""
    draft_dict = draft_report.model_dump()
    refs_db = load_reference_sources() if references is None else references

    # Group issues by valid string field locations in DraftReport
    issues_by_loc: dict[str, list[dict[str, Any]]] = {}
    for iss in verification_result.issues:
        cur_val = get_field_value(draft_dict, iss.location)
        if not isinstance(cur_val, str):
            continue
        issues_by_loc.setdefault(iss.location, []).append(
            {
                "issue_id": iss.issue_id,
                "category": iss.category,
                "severity": iss.severity,
                "claim_text": iss.claim_text,
                "expected_from_evidence": iss.expected_from_evidence,
                "suggested_fix_zh": iss.suggested_fix_zh,
            }
        )

    if not issues_by_loc:
        return draft_report, verification_result, {
            "strategy": "targeted_patch",
            "n_fields_targeted": 0,
            "n_fields_patched": 0,
            "accepted": False,
            "reason": "no_patchable_string_locations",
        }

    # Gather focused ground-truth context for ONLY the relevant dimensions, IDs, and refs
    fields_to_patch = [
        {
            "location": loc,
            "current_text": get_field_value(draft_dict, loc),
            "issues": iss_list,
        }
        for loc, iss_list in issues_by_loc.items()
    ]

    cited_rids = set(draft_report.all_cited_ref_ids or [])
    for loc_info in fields_to_patch:
        cited_rids.update(_extract_ids(str(loc_info["current_text"]), "Ref-"))
    ref_abstracts = {
        rid: {
            "title": refs_db[rid].get("title", ""),
            "findings": refs_db[rid].get("findings", []),
            "task_or_state": refs_db[rid].get("task_or_state", ""),
        }
        for rid in sorted(cited_rids)
        if rid in refs_db
    }

    compact_ev = {
        "signal_quality": evidence_bundle.get("signal_quality", {}),
        "scope": evidence_bundle.get("scope", {}),
        "dimension_summaries": {
            k: {
                "name_zh": v.get("name_zh"),
                "composite_performance_z": v.get("composite_performance_z"),
                "true_cross_modal_status": (
                    v["cross_modal_consistency"].get("status")
                    if isinstance(v.get("cross_modal_consistency"), dict)
                    else v.get("cross_modal_consistency")
                ),
            }
            for k, v in (evidence_bundle.get("dimension_summaries") or {}).items()
        },
        "evidence_items": [
            {
                "id": it["evidence_id"],
                "dim": it.get("dimension"),
                "name": it.get("name_zh"),
                "val": it.get("value"),
                "unit": it.get("unit"),
                "conf": it.get("confidence"),
                "norm": it.get("normative"),
            }
            for it in evidence_bundle.get("evidence_items", [])
        ],
        "memory_context": evidence_bundle.get("memory_context"),
        "professional_view_reference": {
            "signal_quality_and_scope_statement_zh": draft_report.professional_view.signal_quality_and_scope_statement_zh,
            "section_summaries": [
                {
                    "dimension_key": s.dimension_key,
                    "cross_modal_status": s.cross_modal_status,
                    "quantitative_summary_zh": s.quantitative_summary_zh,
                }
                for s in draft_report.professional_view.dimension_sections
            ],
        },
    }

    user_payload = {
        "revision_round": revision_round,
        "fields_to_patch": fields_to_patch,
        "ground_truth_evidence": compact_ev,
        "independent_reference_abstracts": ref_abstracts,
    }

    patch_set: FieldPatchSet = llm.call_json(
        "TargetedPatchRefiner",
        _PATCH_SYSTEM_PROMPT,
        json.dumps(user_payload, ensure_ascii=False, separators=(",", ":")),
        FieldPatchSet,
    )

    cand_dict = deepcopy(draft_dict)
    applied_locs: list[str] = []
    for p in patch_set.patches:
        if p.location not in issues_by_loc:
            continue
        if not p.patched_text or not p.patched_text.strip():
            continue
        if set_field_value(cand_dict, p.location, p.patched_text.strip()):
            applied_locs.append(p.location)

    if not applied_locs:
        return draft_report, verification_result, {
            "strategy": "targeted_patch",
            "n_fields_targeted": len(issues_by_loc),
            "n_fields_patched": 0,
            "accepted": False,
            "reason": "no_valid_patches_returned",
        }

    cand_dict["revision_round"] = revision_round
    cand_draft = _harmonize_draft_ids(DraftReport.model_validate(cand_dict), knowledge_pack)
    cand_verif = verify_fn(cand_draft, evidence_bundle)

    # Monotonic Non-Regression Guard
    accepted, mono_diag = _is_strictly_better_or_equal(verification_result, cand_verif)
    regressions_blocked = 0

    if not accepted and len(applied_locs) > 1:
        # Selective rollback: keep only patches at locations that did NOT worsen issues
        prev_loc_counts: dict[str, int] = {}
        for i in verification_result.issues:
            prev_loc_counts[i.location] = prev_loc_counts.get(i.location, 0) + 1
        cand_loc_counts: dict[str, int] = {}
        for i in cand_verif.issues:
            cand_loc_counts[i.location] = cand_loc_counts.get(i.location, 0) + 1

        partial_dict = deepcopy(draft_dict)
        kept_locs: list[str] = []
        for loc in applied_locs:
            if cand_loc_counts.get(loc, 0) < prev_loc_counts.get(loc, 0):
                set_field_value(partial_dict, loc, get_field_value(cand_dict, loc))
                kept_locs.append(loc)
            else:
                regressions_blocked += 1

        if kept_locs:
            partial_dict["revision_round"] = revision_round
            partial_draft = _harmonize_draft_ids(DraftReport.model_validate(partial_dict), knowledge_pack)
            partial_verif = verify_fn(partial_draft, evidence_bundle)
            accepted2, mono_diag2 = _is_strictly_better_or_equal(verification_result, partial_verif)
            if accepted2:
                return partial_draft, partial_verif, {
                    "strategy": "targeted_patch_partial_rollback",
                    "n_fields_targeted": len(issues_by_loc),
                    "n_fields_patched": len(kept_locs),
                    "patched_locations": kept_locs,
                    "regressions_blocked": regressions_blocked,
                    **mono_diag2,
                }

    if accepted:
        return cand_draft, cand_verif, {
            "strategy": "targeted_patch",
            "n_fields_targeted": len(issues_by_loc),
            "n_fields_patched": len(applied_locs),
            "patched_locations": applied_locs,
            "regressions_blocked": regressions_blocked,
            **mono_diag,
        }

    # Full rollback if candidate regressed
    return draft_report, verification_result, {
        "strategy": "targeted_patch_rolled_back",
        "n_fields_targeted": len(issues_by_loc),
        "n_fields_patched": 0,
        "patched_locations": [],
        "regressions_blocked": len(applied_locs),
        **mono_diag,
    }
