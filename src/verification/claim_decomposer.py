"""Pillar 1: Typed Claim-Graph Decomposer & Dual-View Alignment.

Transforms a Dual-View DraftReport into fine-grained, typed AtomicClaim nodes
without dropping compound multi-metric sentences (fixing legacy v0.1's blind spot
where any sentence mentioning >=2 [E-xx] IDs was abandoned as `unknown`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any

from src.agents.schemas import DraftReport
from . import rules as R


_SUBCLAUSE_SPLIT = re.compile(r"[，,；;。！？!?\n]+|(?:\s*(?:同时|并且|伴随|并伴有|且|而)\s*)")
_LIT_CUE = re.compile(
    r"文献|研究(?:报告|显示|提示|表明|发现|证明|证实|认为|观察到|指出|针对)|"
    r"据(?:这|该)项研究|已有研究|既往(?:研究|文献|meta|系统综述)|综述|meta\s*分析|论文|学者",
    re.I,
)


@dataclass
class AtomicClaim:
    """Typed atomic verification node inside the Report Claim Graph."""

    claim_id: str
    location: str
    view: str  # "professional" | "parent"
    dimension: str | None
    text: str
    parent_clause: str
    claim_types: tuple[str, ...]
    eids: tuple[str, ...] = ()
    mids: tuple[str, ...] = ()
    ref_ids: tuple[str, ...] = ()
    section_eids: tuple[str, ...] = ()
    section_refs: tuple[str, ...] = ()
    decomposed_from_compound: bool = False


@dataclass
class DualViewAlignmentContext:
    """Compact structured alignment between Evidence, Professional View, and Parent View."""

    pro_summary_lines: list[dict[str, Any]] = field(default_factory=list)
    parent_fields: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ClaimGraph:
    """Complete decomposed claim graph for a DraftReport."""

    case_id: str
    claims: list[AtomicClaim]
    fields_map: dict[str, str]
    dual_view_context: DualViewAlignmentContext
    n_compound_splits: int = 0


def _split_compound_clause(clause: str) -> tuple[list[str], bool]:
    """Decompose compound clauses containing multiple [E-xx] or [M-xx] IDs into single-ID atomic spans.

    Example:
        "本维度中 额中央 TBR 为 206.98% [E-05]，同时 漏报率 为 36.45% [E-10]。"
        -> ["本维度中 额中央 TBR 为 206.98% [E-05]", "漏报率 为 36.45% [E-10]"]
    """
    eids = list(dict.fromkeys(x.upper() for x in R.EID.findall(clause)))
    mids = list(dict.fromkeys(x.upper() for x in R.MID.findall(clause)))
    refs = list(dict.fromkeys(R.REF.findall(clause)))

    # Only decompose when multiple distinct evidence/memory/ref markers coexist in one clause
    if len(eids) + len(mids) <= 1 and not (len(eids) >= 1 and len(refs) >= 1):
        return [clause], False

    parts = [p.strip() for p in _SUBCLAUSE_SPLIT.split(clause) if p.strip()]
    if len(parts) <= 1:
        return [clause], False

    # Merge tiny orphan fragments (without IDs and < 6 chars) into adjacent span
    merged: list[str] = []
    for p in parts:
        has_id = bool(R.EID.search(p) or R.MID.search(p) or R.REF.search(p))
        if merged and not has_id and len(p) < 8:
            merged[-1] = f"{merged[-1]}，{p}"
        else:
            merged.append(p)

    # Verify decomposition actually isolated at least one ID cleanly
    if len(merged) > 1:
        return merged, True
    return [clause], False


def _infer_claim_types(
    span: str,
    *,
    location: str,
    view: str,
    eids: tuple[str, ...],
    mids: tuple[str, ...],
    ref_ids: tuple[str, ...],
) -> tuple[str, ...]:
    types: list[str] = []
    has_num = any(True for _ in R.numeric_literals(span))
    is_lit = bool(ref_ids or _LIT_CUE.search(span))

    if has_num and (not is_lit or eids or mids):
        types.append("Numerical")
    if eids or mids:
        if R.COMPARE.search(span) or re.search(r"提升|改善|退步|下滑|下降|进步|恶化|偏低|偏高|偏弱|偏慢|偏快|正常|典型", span):
            types.append("Direction")
    if mids:
        types.append("Memory")
    if is_lit:
        types.append("Literature")
    if R.MODAL.search(span) or re.search(r"跨模态|双模态|单模态|分歧|解离|一致|呼应|印证|背离", span):
        types.append("CrossModal")
    if location == R.DISCLAIMER_LOC or re.search(r"孤独症|自闭症|ASD|诊断|确诊|排除|分级|等级|静息|粗大|模仿|举手|未采集", span, re.I):
        types.append("SafetyScope")
    if view == "parent":
        types.append("ParentLayClaim")
    if not types:
        types.append("General")
    return tuple(dict.fromkeys(types))


def decompose_draft_report(
    draft: DraftReport,
    *,
    enable_compound_decomposition: bool = True,
) -> ClaimGraph:
    """Build a typed ClaimGraph from a DraftReport."""
    raw_fields = R.fields(draft)
    fields_map: dict[str, str] = {}
    claims: list[AtomicClaim] = []
    n_compound_splits = 0
    counter = 0

    for f in raw_fields:
        fields_map[f.location] = f.text
        view = "parent" if f.location.startswith("parent_view.") else "professional"
        for clause in R.clauses(f.text):
            if enable_compound_decomposition:
                spans, did_split = _split_compound_clause(clause)
            else:
                spans, did_split = [clause], False
            if did_split:
                n_compound_splits += 1

            for sp in spans:
                counter += 1
                eids = tuple(dict.fromkeys(x.upper() for x in R.EID.findall(sp)))
                mids = tuple(dict.fromkeys(x.upper() for x in R.MID.findall(sp)))
                ref_ids = tuple(dict.fromkeys(R.REF.findall(sp)))
                ctypes = _infer_claim_types(
                    sp,
                    location=f.location,
                    view=view,
                    eids=eids,
                    mids=mids,
                    ref_ids=ref_ids,
                )
                claims.append(
                    AtomicClaim(
                        claim_id=f"{f.location}#{counter}",
                        location=f.location,
                        view=view,
                        dimension=f.dimension,
                        text=sp,
                        parent_clause=clause,
                        claim_types=ctypes,
                        eids=eids,
                        mids=mids,
                        ref_ids=ref_ids,
                        section_eids=f.eids,
                        section_refs=f.refs,
                        decomposed_from_compound=did_split,
                    )
                )

    # Build Dual-View Alignment Context (Professional summaries <-> Parent fields)
    pro_lines: list[dict[str, Any]] = [
        {
            "location": "professional_view.signal_quality_and_scope_statement_zh",
            "dimension": "signal_quality",
            "text": draft.professional_view.signal_quality_and_scope_statement_zh,
        }
    ]
    for i, sec in enumerate(draft.professional_view.dimension_sections):
        pro_lines.append(
            {
                "location": f"professional_view.dimension_sections[{i}]",
                "dimension": sec.dimension_key,
                "dimension_name_zh": sec.dimension_name_zh,
                "cross_modal_status": sec.cross_modal_status,
                "quantitative_summary_zh": sec.quantitative_summary_zh,
                "neuro_behavior_interpretation_zh": sec.neuro_behavior_interpretation_zh,
            }
        )
    if getattr(draft.professional_view, "longitudinal_comparison_zh", "").strip():
        pro_lines.append(
            {
                "location": "professional_view.longitudinal_comparison_zh",
                "dimension": "longitudinal_memory",
                "text": draft.professional_view.longitudinal_comparison_zh,
            }
        )

    parent_fields: list[dict[str, Any]] = [
        {"location": "parent_view.warm_overview_zh", "text": draft.parent_view.warm_overview_zh},
        {"location": "parent_view.parent_friendly_note_zh", "text": draft.parent_view.parent_friendly_note_zh},
    ]
    for i, s in enumerate(draft.parent_view.child_strengths_zh):
        parent_fields.append({"location": f"parent_view.child_strengths_zh[{i}]", "text": s})
    for i, s in enumerate(draft.parent_view.gentle_focus_areas_zh):
        parent_fields.append({"location": f"parent_view.gentle_focus_areas_zh[{i}]", "text": s})
    for i, s in enumerate(draft.parent_view.home_activity_tips_zh):
        parent_fields.append({"location": f"parent_view.home_activity_tips_zh[{i}]", "text": s})

    return ClaimGraph(
        case_id=draft.case_id,
        claims=claims,
        fields_map=fields_map,
        dual_view_context=DualViewAlignmentContext(
            pro_summary_lines=pro_lines,
            parent_fields=parent_fields,
        ),
        n_compound_splits=n_compound_splits,
    )
