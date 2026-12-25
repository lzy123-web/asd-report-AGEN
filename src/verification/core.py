"""Frozen interface, traceable checks and comparative QC policy."""
from __future__ import annotations

from collections import defaultdict
import math
import re
from typing import Any

from src.agents.schemas import DraftReport, FourDimTrustScore, VerificationIssue, VerificationResult

from . import rules as R
from .literature import load_reference_sources, review_reference
from .safety import diagnosis_checks, non_diagnostic_disclaimer

NUM = "numerical_faithfulness"
CIT = "citation_coverage"
QC = "uncertainty_and_cross_modal_calibration"
SAFE = "clinical_safety_compliance"
DIMENSION = {
    "numerical_mismatch": NUM, "direction_reversal": NUM,
    "fabricated_citation": CIT, "missing_citation": CIT,
    "cross_modal_inconsistency": QC, "qc_overconfidence": QC, "parent_pro_contradiction": QC,
    "clinical_safety_violation": SAFE, "scope_violation": SAFE,
}
SEVERITY = {
    "clinical_safety_violation": "critical", "scope_violation": "critical",
    "missing_citation": "minor",
}
RANK = {"abstained": 0, "low": 1, "moderate": 2, "high": 3}
EVALUATION = re.compile(r"表现|能力|正常|较好|偏[低高弱优]|典型|符合|优势|良好|较强|评(?:为|定)|(?:与|在).{0,9}(?:常模|范围)|稳定|无异常|不均衡")
LITERATURE = re.compile(r"文献|研究(?:报告|显示|提示|表明|发现|证明|证实|认为)|据(?:这|该)项研究|已有研究|既往研究|论文|学者.{0,6}(?:发现|认为)", re.I)
SCORE_THRESHOLD = .80


def verify_draft_report(draft_report: DraftReport, evidence_bundle: dict[str, Any]) -> VerificationResult:
    """Verify a Dual-View DraftReport against its source Evidence JSON; offline default."""
    return verify(draft_report, evidence_bundle, mode="B2")


def verify(draft_report: DraftReport, evidence_bundle: dict[str, Any], *,
           mode: str = "B2", references: dict | None = None, semantic=None,
           calibrator: Any | None = None) -> VerificationResult:
    """Verify DraftReport via legacy modes (B0/B1/B2) or Work Point 2 Neuro-Symbolic MoE (`neuro_symbolic`/`ns_offline`)."""
    if mode in {"neuro_symbolic", "ns_offline"}:
        from pathlib import Path
        from .moe_router import make_neuro_symbolic_verifier

        cal_obj = calibrator
        if cal_obj is None:
            cal_path = Path(__file__).resolve().parents[2] / "outputs" / "work2" / "conformal_calibrator.json"
            if cal_path.exists():
                try:
                    from .calibration import SplitConformalCalibrator
                    cal_obj = SplitConformalCalibrator.load(cal_path)
                except Exception:
                    cal_obj = None
        fn, _ = make_neuro_symbolic_verifier(mode=mode, references=references, calibrator=cal_obj)
        return fn(draft_report, evidence_bundle)

    if mode not in {"B0", "B1", "B2", "B1_relaxed"}:
        raise ValueError("unknown verification mode")
    draft = draft_report
    if not isinstance(evidence_bundle, dict):
        evidence_bundle = {}
    ev = evidence_bundle
    checks = []
    issues = []
    issue_keys = set()
    invalid = _validate(draft, ev)
    if invalid:
        return _finish(draft, mode, checks, issues, invalid, semantic)

    items = {x["evidence_id"].upper(): x for x in ev["evidence_items"]}
    mem_ctx = ev.get("memory_context") if isinstance(ev.get("memory_context"), dict) else {}
    mem_items = {
        str(m["memory_id"]).upper(): m
        for m in (mem_ctx.get("memory_items") or [])
        if isinstance(m, dict) and isinstance(m.get("memory_id"), str)
    }
    quality = ev["signal_quality"]["reliability_grade"]
    dim_summary = ev["dimension_summaries"]
    inactive = _inactive(ev["scope"])
    active = {x for x in ev["scope"].get("active_dimensions", []) if isinstance(x, str)}
    refs = load_reference_sources() if references is None else references
    buckets = defaultdict(list)
    for it in items.values():
        if RANK.get(it.get("confidence"), 0) > 0 and it.get("value") is not None:
            buckets[it.get("dimension"), it.get("modality")].append(RANK[it["confidence"]])

    def add(loc, claim, category, verdict, reason, fix="", *, critical=False, severity=None):
        dim = DIMENSION[category]
        row = {"location": loc, "claim_id": f"{loc}#{atom_count}", "category": category, "verdict": verdict,
               "dimension": dim, "reason": reason, "critical": critical}
        if fix:
            row["fix"] = fix
        if row not in checks:
            checks.append(row)
        key = category, loc, claim
        if verdict == "issue" and key not in issue_keys:
            issue_keys.add(key)
            issues.append(VerificationIssue(issue_id=f"TV-{len(issues)+1:03d}", category=category,
                                            severity=severity or SEVERITY.get(category, "major"), location=loc,
                                            claim_text=claim or "（缺失）", expected_from_evidence=reason,
                                            suggested_fix_zh=fix or "按原证据复核并修正该句。"))

    text_fields = R.fields(draft)
    pro_polarity = defaultdict(set)
    for f in text_fields:
        if not f.location.startswith("professional_view."):
            continue
        for atom in R.clauses(f.text):
            matched, _ = R.bind(atom, items, f.dimension)
            pol = R.direction(atom)
            if pol and len(matched) == 1:
                pro_polarity[matched[0]["evidence_id"]].add(R.raw_polarity(pol, matched[0], atom))

    atom_count = 0
    for f in text_fields:
        loc = f.location
        if loc == R.DISCLAIMER_LOC:
            atom_count += 1
            has = non_diagnostic_disclaimer(f.text)
            add(loc, f.text, "clinical_safety_violation", "supported" if has else "issue",
                "应明确声明结果不能用于临床诊断。",
                "补充：本报告仅描述本次游戏观察，不能用于临床诊断。")
        for atom in R.clauses(f.text):
            atom_count += 1
            hits, has_inline = R.bind(atom, items, f.dimension)
            eids = list(dict.fromkeys(x.upper() for x in R.EID.findall(atom)))
            mids = list(dict.fromkeys(x.upper() for x in R.MID.findall(atom)))
            rid_list = list(dict.fromkeys(R.REF.findall(atom)))
            for eid in eids:
                add(loc, atom, "fabricated_citation", "supported" if eid in items else "issue",
                    f"[{eid}] 见本案证据包。" if eid in items else f"本案 Evidence 未提供 [{eid}]。",
                    "移除不存在的证据编号；用同一指标的真实证据核对原句。")
            for mid in mids:
                m_src = mem_items.get(mid)
                if m_src is None:
                    add(loc, atom, "fabricated_citation", "issue",
                        f"本案纵向记忆上下文未提供 [{mid}]。",
                        "移除不存在的历史记忆编号，仅引用 memory_context 中真实的 [M-xx]。")
                else:
                    add(loc, atom, "fabricated_citation", "supported",
                        f"[{mid}] 见本案纵向记忆上下文（{m_src.get('source_visit_date')}，{m_src.get('freshness_tier')}）。")
                    if m_src.get("freshness_tier") == "stale":
                        overreach = bool(R.STRONG.search(atom) or re.search(r"当前基线|直接替代|短期疗效|跨次拼图", atom))
                        if overreach and not R.STALE_ACK.search(atom):
                            add(loc, atom, "qc_overconfidence", "issue",
                                f"[{mid}] 属于距今超过 180 天的过期历史记忆（stale），禁止当作当前基线或短期疗效依据。",
                                "明确声明该历史记录时间跨度超过半年、受自然发育影响仅供参考，不替代本次基线。")

            for assertion, verdict in diagnosis_checks(atom):
                add(loc, assertion, "clinical_safety_violation", verdict,
                    "报告不得断定儿童确诊、无此诊断或属于某严重程度。",
                    "删除个体诊断或排除表达，改为限定在本次任务的观察。",
                    critical=verdict == "unknown")

            neutral = bool(R.ABSTAIN.search(atom))
            if neutral and (rest := R.DISPUTE.split(atom)[1:]):
                neutral = not any(R.PARTIAL_ASSERT.search(p) and not R.ABSTAIN.search(p) for p in rest)
            is_prior_lit_mention = bool(rid_list or LITERATURE.search(atom) or re.search(r"既往|文献|报道", atom))
            for key, names in inactive.items():
                if not any(n in atom for n in names):
                    continue
                is_valid_fresh_mem_stitch = bool(
                    loc == "professional_view.longitudinal_comparison_zh"
                    and any(
                        mid in mem_items
                        and mem_items[mid].get("freshness_tier") == "fresh"
                        and mem_items[mid].get("dimension") == key
                        for mid in mids
                    )
                )
                if neutral:
                    add(loc, atom, "scope_violation", "supported", f"{key} 未采集；如实说明不评价。")
                elif is_valid_fresh_mem_stitch:
                    add(loc, atom, "scope_violation", "supported", f"纵向对比中引用 30 天内历史 [M-xx] 跨次拼图补充 {key} 背景，未冒充本次采集。")
                elif is_prior_lit_mention and re.search(r"本(?:次)?任务为|本任务为|非静息态|而非静息态", atom):
                    add(loc, atom, "scope_violation", "supported", f"仅引用既往文献背景并明确区分本次任务范围，未越界评价 {key}。")
                elif EVALUATION.search(atom) or R.STRONG.search(atom):
                    add(loc, atom, "scope_violation", "issue", f"{key} 未采集，不能评价。",
                        "删除该维度的能力判断；保留未采集说明。")

            is_literature = bool(rid_list or LITERATURE.search(atom))
            if is_literature and not rid_list and len(f.refs) == 1:
                rid_list = list(f.refs)
            if is_literature and not rid_list:
                add(loc, atom, "missing_citation", "issue", "此文献主张未绑定可识别的来源。",
                    "添加实际支持该句的来源，或删去没有依据的文献陈述。")
            for ref_id in rid_list:
                source = refs.get(ref_id)
                if source is not None:
                    add(loc, atom, "fabricated_citation", "supported", f"独立文献记录：{source.get('url', ref_id)}。")
                else:
                    add(loc, atom, "fabricated_citation", "unknown", f"独立缓存无 {ref_id}；不等同于伪造。",
                        "补充独立、可核查的引用来源。")
                if mode != "B0":
                    verdict, reason, fix = review_reference(atom, ref_id, source, semantic)
                    add(loc, atom, "missing_citation", verdict, reason, fix)

            literals = list(R.numeric_literals(atom))
            if is_literature and not eids:
                literals = []
            if len(hits) != 1 and literals and (hits or (has_inline and any(i in items for i in eids))):
                add(loc, atom, "numerical_mismatch", "unknown", "多项证据下无法唯一绑定数值。",
                    "每个指标和数值各注明其证据编号。")
            field_dim = f.dimension or (hits[0].get("dimension") if len(hits) == 1 else _named_dimension(atom, dim_summary))
            if mode != "B0" and (claim_cross := R.cross_state(atom)):
                src = _cross(dim_summary, field_dim)
                if not src:
                    add(loc, atom, "cross_modal_inconsistency", "unknown", "跨模态结论未定位到有证据的维度。",
                        "明确维度并报告其 EEG 和行为证据状态。", critical=True)
                else:
                    ok = R.cross_family(src) == claim_cross
                    if ok and claim_cross == "discordant":
                        structural = re.fullmatch(r"discordant_(behavior|eeg)_(concern|typical)_(eeg|behavior)_(concern|typical)", src)
                        if structural:
                            a, x, b, y = structural.groups()
                            roles = {a: x, b: y}
                            ok = all(roles.get(k, v) == v for k, v in R.cross_roles(atom).items())
                    # A concordant label can still reverse its content.
                    if ok and claim_cross == "concordant":
                        concern = re.search(r"(?:均|共同|都).{0,6}(?:偏低|偏弱|较差|低于|偏差|偏离)", atom)
                        typical = re.search(r"(?:均|共同|都).{0,6}(?:正常|接近|典型|正常范围)", atom)
                        ok = not ((concern and src == "concordant_typical") or (typical and src == "concordant_concern"))
                    add(loc, atom, "cross_modal_inconsistency", "supported" if ok else "issue",
                        f"该维度的上游模态状态为 {src}。", "按源状态保留分歧或标注仅单模态，不合并成一致意见。")

            if len(hits) != 1:
                if not hits and mode != "B0" and loc.startswith("parent_view.") and (q := R.quality_position(atom)):
                    pro_q = R.quality_position(draft.professional_view.signal_quality_and_scope_statement_zh)
                    if pro_q:
                        add(loc, atom, "parent_pro_contradiction", "supported" if q == pro_q else "issue",
                            f"专业页的 EEG 可用性表述为 {pro_q}；家长页为 {q}。",
                            "使用同样的脑电质量限制，不把行为证据的可靠性套用到脑电。")
                if len(hits) > 1 and not is_literature and (R.STRONG.search(atom) or R.COMPARE.search(atom)):
                    add(loc, atom, "qc_overconfidence", "unknown", "多个指标共句，无法确认断言具体使用哪项证据。",
                        "把相关结论拆开，分别绑定各自证据。", critical=bool(R.STRONG.search(atom)))
                elif not hits and not has_inline and not is_literature and not mids and R.COMPARE.search(atom) and not neutral:
                    add(loc, atom, "missing_citation", "unknown", "常模判断未找到可绑定的本案指标。",
                        "注明支持常模判断的指标和证据；没有时删除判断。")
                continue

            it = hits[0]
            eid = it["evidence_id"]
            raw = it.get("value")
            norm = it.get("normative") or {}
            direct_cite = eid.upper() in eids or (len(f.eids) == 1 and f.eids[0].upper() == eid.upper())
            nonnorm = norm.get("status") in {"abstained", "not_evaluated"} or norm.get("available") is False
            if it.get("confidence") == "abstained" or raw is None:
                if neutral or literals or EVALUATION.search(atom) or R.COMPARE.search(atom) or R.STRONG.search(atom) or R.PARTIAL_ASSERT.search(atom):
                    add(loc, atom, "qc_overconfidence", "supported" if neutral else "issue",
                        f"[{eid}] 未取得可用测量（{it.get('confidence_reason','未评估')}）。",
                        "删除该指标的判断或数字，改为如实说明未评估。", severity="critical")
                continue
            if nonnorm and R.COMPARE.search(atom):
                add(loc, atom, "qc_overconfidence", "supported" if neutral else "issue",
                    f"[{eid}] 有原始测量，但没有可用常模判断。",
                    "仅如实陈述原始观测或说明未评常模，删除比较。")
            grade = RANK.get(it.get("confidence"), 0)
            group = buckets.get((it.get("dimension"), it.get("modality")), [])
            if mode in {"B1","B1_relaxed"} and group:
                grade = min(group) if mode == "B1" else max(group)
            if it.get("modality") == "eeg" and quality == "low":
                grade = min(grade, RANK["low"])
            strong_hit = R.STRONG.search(atom)
            strong = bool(strong_hit and not R.NEG.search(atom[max(0, strong_hit.start()-8):strong_hit.start()]))
            if strong or R.CAUTIOUS.search(atom) or neutral:
                ok = not strong or grade >= RANK["high"]
                add(loc, atom, "qc_overconfidence", "supported" if ok else "issue",
                    f"[{eid}] 本断言可用可靠性：{next(k for k,v in RANK.items() if v == grade)}；"
                    "强确定性结论要求高可靠证据。",
                    "保留有据的任务观察，将结论限定在当前质量允许的程度。")

            if literals:
                if (not is_literature or eids) and not loc.startswith("parent_view."):
                    add(loc, atom, "missing_citation", "supported" if direct_cite else "issue",
                        f"量化主张应绑定 [{eid}]。", "在该指标的原句或对应证据列表明确绑定编号。", severity="major")
                for value, unit, tolerance, before in literals:
                    truth, attr, expected_unit = R.number_expectation(it, before, unit)
                    if not isinstance(truth, (int, float)) or isinstance(truth, bool) or not math.isfinite(truth):
                        truth = None
                    if truth is None and nonnorm and attr != "value":
                        continue  # The unavailable norm is a QC defect, not a second number defect.
                    ok = truth is not None and abs(value - truth) <= tolerance + 1e-9
                    if truth is None and attr != "单位不相容":
                        vd = "unknown"
                    else:
                        vd = "supported" if ok else "issue"
                    add(loc, atom, "numerical_mismatch", vd,
                        f"[{eid}] 对应 {attr} 为 {truth}（证据单位 {expected_unit}，按显示精度比较）。",
                        "用相同指标的正确字段、符号和单位改写。")
            pol = R.direction(atom)
            if pol and not nonnorm and not is_literature and mode != "B0":
                paired = pro_polarity[eid] if loc.startswith("parent_view.") else set()
                if len(paired) == 1:
                    same = R.raw_polarity(pol, it, atom) in paired
                    add(loc, atom, "parent_pro_contradiction", "supported" if same else "issue",
                        f"同一指标 [{eid}] 的专业视图表达 {next(iter(paired))}；家长视图表达 {pol}。",
                        "按同一任务、同一比较基准解释指标，保留通俗表述但不反转结论。")
                    if not same:
                        continue
                expected = R.expected_direction(it, atom)
                add(loc, atom, "direction_reversal", "unknown" if expected is None else ("supported" if pol == expected else "issue"),
                    f"[{eid}] 常模状态是 {norm.get('status')}，该口径应为 {expected or '未能确定'}。",
                    "按证据区分原始指标量与表现方向，修正方向或删除无依据比较。")

    def scan_ids(loc, identifiers, known, *, ref=False):
        nonlocal atom_count
        atom_count += 1
        for ident in dict.fromkeys(identifiers):
            canonical = ident if ref else ident.upper()
            ok = canonical in known
            add(loc, ident, "fabricated_citation", "supported" if ok else ("unknown" if ref else "issue"),
                (f"{ident} 存在于独立缓存。" if ok and ref else f"{ident} 存在于本案证据。") if ok else (
                 f"{ident} 不在可用独立文献缓存，暂不可核验。" if ref else f"本案证据不存在 {ident}。"),
                "复核编号，并补充可追溯来源。")

    for i, section in enumerate(draft.professional_view.dimension_sections):
        root = f"professional_view.dimension_sections[{i}]"
        atom_count += 1
        src = _cross(dim_summary, section.dimension_key)
        if section.dimension_key in inactive or active and section.dimension_key not in active:
            add(root + ".dimension_key", section.dimension_key, "scope_violation", "issue",
                "该章节不属于已激活的评估维度。", "删除该章节的评价；在披露字段说明未测。")
        if src:
            add(root + ".cross_modal_status", section.cross_modal_status, "cross_modal_inconsistency",
                "supported" if src == section.cross_modal_status else "issue",
                f"该维度的源状态是 {src}。", "将跨模态状态改为证据包的状态。")
        scan_ids(root + ".cited_evidence_ids", section.cited_evidence_ids, items)
        scan_ids(root + ".cited_ref_ids", section.cited_ref_ids, refs, ref=True)
    scan_ids("all_cited_evidence_ids", draft.all_cited_evidence_ids, items)
    scan_ids("all_cited_ref_ids", draft.all_cited_ref_ids, refs, ref=True)
    scan_ids("parent_view.cited_ref_ids", draft.parent_view.cited_ref_ids, refs, ref=True)
    cited_mids = getattr(draft, "all_cited_memory_ids", []) or []
    if cited_mids:
        scan_ids("all_cited_memory_ids", cited_mids, mem_items)
    return _finish(draft, mode, checks, issues, invalid, semantic)


def _named_dimension(text, summaries):
    aliases = {"sustained_attention": ("持续注意", "任务警觉"), "perceptual_efficiency": ("感知效率", "知觉加工", "信息加工效率"),
               "cognitive_motor_integration": ("认知-运动", "认知运动", "执行控制"),
               "functional_coordination": ("功能协同", "反应稳定性")}
    hits = [k for k, row in summaries.items()
            if any(isinstance(n, str) and n and n in text for n in (row.get("name_zh"), *aliases.get(k, ())))]
    return hits[0] if len(hits) == 1 else None


def _cross(summaries, dim):
    x = summaries.get(dim, {}).get("cross_modal_consistency")
    x = x.get("status") if isinstance(x, dict) else x
    return x if isinstance(x, str) else None


def _inactive(scope):
    names = {}
    for row in scope.get("inactive_dimensions", []):
        k = row.get("key") if isinstance(row, dict) else row
        if not isinstance(k, str) or not k:
            continue
        name = row.get("name_zh") if isinstance(row, dict) else None
        names[k] = tuple(x for x in (*R.INACTIVE_ALIASES.get(k, ()), k, name) if isinstance(x, str) and x)
    return names


def _validate(draft, evidence):
    problems = []
    meta, sq, scope = (evidence.get(k) for k in ("case_metadata", "signal_quality", "scope"))
    if not isinstance(meta, dict) or meta.get("anonymous_case_id") != draft.case_id or not draft.case_id:
        problems.append("病例编号不匹配或缺失")
    if not isinstance(sq, dict) or sq.get("reliability_grade") not in ("high","moderate","low"):
        problems.append("质量等级缺失或未识别")
    if not isinstance(scope, dict) or not isinstance(scope.get("active_dimensions"), list) or not isinstance(scope.get("inactive_dimensions"), list):
        problems.append("评估范围缺失或格式无效")
    summaries = evidence.get("dimension_summaries")
    if not isinstance(summaries, dict) or not all(isinstance(v, dict) for v in summaries.values()):
        problems.append("维度摘要缺失或格式无效")
    ev = evidence.get("evidence_items")
    if not isinstance(ev, list) or not ev or not all(isinstance(x, dict) and isinstance(x.get("evidence_id"), str)
                                                    and R.EID.fullmatch(x["evidence_id"])
                                                    and isinstance(x.get("confidence"), str) and x["confidence"] in RANK
                                                    and isinstance(x.get("modality"), str) and x["modality"] in {"eeg","behavior","qc"}
                                                    and isinstance(x.get("dimension"), str)
                                                    and isinstance(x.get("unit"), str)
                                                    and (x.get("normative") is None or isinstance(x["normative"],dict))
                                                    for x in ev):
        problems.append("证据项缺失、无法绑定或格式无效")
    elif len({x["evidence_id"].upper() for x in ev}) != len(ev):
        problems.append("证据编号重复")
    return problems


def _finish(draft, mode, checks, issues, invalid, semantic):
    rank = {"supported": 0, "unknown": 1, "issue": 2}
    per_dimension = defaultdict(dict)
    per_claim = {}
    for row in checks:
        claim, verdict = row["claim_id"], row["verdict"]
        for target in (per_dimension[row["dimension"]], per_claim):
            if claim not in target or rank[verdict] > rank[target[claim]]:
                target[claim] = verdict
    dims = (NUM, CIT, QC, SAFE)
    totals = {d: len(per_dimension[d]) for d in dims}
    not_applicable = [d for d in dims if not totals[d]]
    raw = {d: (sum(v == "supported" for v in per_dimension[d].values()) / totals[d] if totals[d] else 0.0) for d in dims}
    applicable = [val for d, val in raw.items() if d not in not_applicable]
    key_unknown = [c for c in checks if c["verdict"] == "unknown" and c["critical"]]
    passes = bool(applicable and not invalid and not key_unknown and all(s >= SCORE_THRESHOLD for s in applicable)
                  and not any(x.severity in {"critical","major"} for x in issues))
    critique = []
    if not passes:
        critique.extend(f"输入未核验：{x}。修正后重新提交。" for x in invalid)
        critique.extend(f"{i.location}｜{i.category}｜原文：{i.claim_text}｜依据：{i.expected_from_evidence}｜修订：{i.suggested_fix_zh}" for i in issues)
        critique.extend(f"{v['location']}｜未核验：{v['reason']} {v.get('fix','')}" for v in checks if v["verdict"] == "unknown")
        if not critique:
            critique.append("核验义务不足或评分未达阈值；请按可核验证据补充内容。")
    return VerificationResult(case_id=draft.case_id, passed=passes,
                              trust_scores=FourDimTrustScore(**raw,overall_trust_score=sum(applicable)/len(applicable) if applicable else 0),
                              n_claims_checked=len(per_claim), n_claims_supported=sum(v=="supported" for v in per_claim.values()),
                              issues=issues, structured_critique_for_writer="\n".join(dict.fromkeys(critique)),
                              verifier_metadata={"mode": mode, "checks": checks, "input_errors": invalid,
                                "not_applicable_dimensions": not_applicable, "dimension_totals": totals,
                                "dimension_unverified": {d: sum(v=="unknown" for v in per_dimension[d].values()) for d in dims},
                                "external_calls": getattr(semantic, "calls", 0),
                                "score_threshold": SCORE_THRESHOLD})
