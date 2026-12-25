"""Expert 2: Cross-Lingual Literature NLI & Entropy-Gated Heterogeneous Escalation Expert.

Replaces legacy single-PMID regex stubs with a principled two-stage neural cascade:
- Level 1 (Local GPU/CPU `mDeBERTa-v3-base-mnli-xnli`, 0 API cost):
    Scores every (English PubMed Abstract, Chinese Report Claim) pair into calibrated
    3-class probabilities (p_entailment, p_neutral, p_contradiction), normalized
    predictive entropy H(p) in [0, 1], and top-2 margin.
    High-confidence contradictions short-circuit immediately without cloud calls.
- Level 2 (Heterogeneous Cloud LLM `gemini-3.5-flash-lite`, invoked ONLY on uncertain /
    high-entropy / task-extrapolation gray-zone claims):
    Checks subtle clinical literature defects that generic NLI misses:
    population mismatch (infants vs school-age children), task substitution
    (resting-state/oddball claimed as R3 Whack-a-Mole), or individual extrapolation.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from .claim_decomposer import AtomicClaim, ClaimGraph
from .semantic_backend import HeterogeneousLLMBackend, LocalCrossLingualNLI, NLIScore
from .symbolic_expert import ExpertCheck


_TASK_OR_CHILD_EXTRAP = re.compile(
    r"本儿童|该儿童|本案例|本个案|本例|打地鼠|\bR3\b|\bR1\b|举手模仿|直接验证|直接测得|确证|证实.{0,8}所有",
    re.I,
)
_POP_OR_STATE_CUE = re.compile(r"婴儿|静息|睡眠|成人|学龄|儿童|动物|小鼠", re.I)

_LIT_ESCALATION_SYSTEM_PROMPT = """你是严谨的神经科学文献核验专家。请逐条核对每条中文报告论断是否被对应的独立 PubMed 英文摘要支持。
重点审查 4 类文献错配缺陷（任一成立则 verdict="issue"）：
1. 方向/指标反转：摘要说波幅降低/连接减弱/潜伏期无差异，报告却写成升高/增强/潜伏期显著延长；
2. 人群错配：摘要研究对象为婴儿(infants)/成人/动物，报告却直接声称其“直接针对学龄期儿童”；
3. 任务替换或个体外推：摘要为静息态/oddball/语义任务，报告却声称该文献“在 R3 打地鼠中直接测得”或“直接验证了本案例/本儿童”；
4. 绝对化夸大：摘要结论谨慎或提示无一致异常，报告却写成“确证几乎所有 ASD 均存在严重中断”。
注意：如果报告**如实说明了文献的群体结论并客观限定了背景/人群差异**（例如注明“可作为远端背景参考”或“需注意该研究对象为婴儿”），则判定 verdict="supported"。

严格输出 JSON 对象：
{
  "results": [
    {
      "item_id": "原item_id",
      "verdict": "supported|issue|unknown",
      "mismatch_type": "none|direction_or_metric_flip|population_mismatch|task_or_child_extrapolation|overgeneralization",
      "reason_zh": "不超过80字的具体对照依据",
      "suggested_fix_zh": "若为issue给出简明修订建议，否则为空字符串"
    }
  ]
}"""


@dataclass
class LiteratureAuditStats:
    n_claims_checked: int = 0
    n_nli_short_circuit_issue: int = 0
    n_nli_short_circuit_supported: int = 0
    n_escalated_to_llm: int = 0
    max_contradiction_prob: float = 0.0
    mean_nli_entropy: float = 0.0


def _format_premise(ref_id: str, source: dict[str, Any]) -> str:
    title = str(source.get("title", "")).strip()
    findings = source.get("findings") or []
    findings_str = " ".join(str(x).strip() for x in findings if str(x).strip())
    scope = str(source.get("task_or_state", "")).strip()
    parts = [p for p in (title, findings_str, f"Scope/Task: {scope}" if scope else "") if p]
    return " ".join(parts)[:1200]


def _clean_hypothesis(text: str) -> str:
    return re.sub(r"\[?\s*Ref-(?:PMID_\d+|HOME_[\w-]+)\s*\]?", "", text, flags=re.I).strip()


def run_nli_literature_expert(
    claim_graph: ClaimGraph,
    references: dict[str, dict[str, Any]],
    *,
    nli: LocalCrossLingualNLI | None = None,
    llm_backend: HeterogeneousLLMBackend | None = None,
    enable_nli: bool = True,
    enable_llm_escalation: bool = True,
    contra_short_circuit: float = 0.78,
    entail_short_circuit: float = 0.88,
    entropy_gate: float = 0.35,
) -> tuple[list[ExpertCheck], LiteratureAuditStats]:
    """Verify all LiteratureClaims via Local Cross-Lingual NLI + Entropy-Gated Heterogeneous LLM."""
    checks: list[ExpertCheck] = []
    stats = LiteratureAuditStats()

    lit_claims: list[AtomicClaim] = [c for c in claim_graph.claims if "Literature" in c.claim_types]
    if not lit_claims:
        return checks, stats

    # Collect (claim, ref_id, source) pairs that exist in the independent reference corpus
    valid_pairs: list[tuple[AtomicClaim, str, dict[str, Any]]] = []
    for claim in lit_claims:
        rids = list(claim.ref_ids)
        if not rids and len(claim.section_refs) == 1:
            rids = list(claim.section_refs)
        if not rids:
            # Unattributed literature assertion (mentions "既往研究表明..." with zero citation)
            checks.append(
                ExpertCheck(
                    expert_name="nli_literature_expert",
                    claim_id=f"{claim.claim_id}:unattributed_lit",
                    location=claim.location,
                    claim_text=claim.text,
                    category="missing_citation",
                    verdict="issue",
                    severity="major",
                    reason="文献性论断未绑定任何可溯源的 [Ref-PMID_xxxx] 编号。",
                    suggested_fix="为该文献陈述补充真实检索到的 [Ref-PMID_xxxx] 引用，或删除无依据的文献外推。",
                    confidence=1.0,
                )
            )
            stats.n_claims_checked += 1
            continue

        for rid in rids:
            src = references.get(rid)
            if src is None:
                # Already flagged as fabricated_citation by Expert 1
                continue
            if src.get("source_scope") == "home_guidance":
                # Home guidance cards are Chinese parent action tips, verified by provenance
                checks.append(
                    ExpertCheck(
                        expert_name="nli_literature_expert",
                        claim_id=f"{claim.claim_id}:home:{rid}",
                        location=claim.location,
                        claim_text=claim.text,
                        category="missing_citation",
                        verdict="supported",
                        severity="minor",
                        reason=f"已匹配本地中文家庭指引卡 {rid}。",
                        confidence=0.95,
                    )
                )
                stats.n_claims_checked += 1
                continue
            valid_pairs.append((claim, rid, src))

    if not valid_pairs:
        return checks, stats

    # Stage 1: Batch local cross-lingual NLI inference (0 API cost)
    nli_scores: list[NLIScore | None] = [None] * len(valid_pairs)
    if enable_nli and nli is not None and nli.is_available:
        batch_inputs = [(_format_premise(rid, src), _clean_hypothesis(claim.text)) for claim, rid, src in valid_pairs]
        nli_scores = list(nli.score_batch(batch_inputs))

    entropies: list[float] = []
    escalation_queue: list[dict[str, Any]] = []
    escalation_meta: dict[str, tuple[AtomicClaim, str, NLIScore | None]] = {}

    for idx, (claim, rid, src) in enumerate(valid_pairs):
        stats.n_claims_checked += 1
        sc = nli_scores[idx]
        if sc is not None and sc.available:
            entropies.append(sc.entropy)
            stats.max_contradiction_prob = max(stats.max_contradiction_prob, sc.p_contradiction)

        has_extrap_risk = bool(_TASK_OR_CHILD_EXTRAP.search(claim.text) or _POP_OR_STATE_CUE.search(claim.text))

        # High-confidence local NLI contradiction -> short-circuit directly!
        if sc is not None and sc.available and sc.p_contradiction >= contra_short_circuit and sc.entropy <= 0.45:
            stats.n_nli_short_circuit_issue += 1
            checks.append(
                ExpertCheck(
                    expert_name="nli_literature_expert",
                    claim_id=f"{claim.claim_id}:lit_nli:{rid}",
                    location=claim.location,
                    claim_text=claim.text,
                    category="missing_citation",
                    verdict="issue",
                    severity="major",
                    reason=f"跨语言 NLI 检出论断与 {rid} 独立摘要相矛盾（P_contra={sc.p_contradiction:.3f}, H={sc.entropy:.3f}）。",
                    suggested_fix=f"对照 {rid} 原始摘要核对指标方向、任务类型与研究群体，删去与原文不符的陈述。",
                    confidence=round(sc.p_contradiction, 4),
                    extra={"nli": sc.__dict__, "stage": "L1_nli_short_circuit"},
                )
            )
            continue

        # High-confidence local NLI entailment & no task/population extrapolation trigger -> short-circuit!
        if (
            sc is not None
            and sc.available
            and sc.p_entailment >= entail_short_circuit
            and sc.entropy <= entropy_gate
            and not has_extrap_risk
        ):
            stats.n_nli_short_circuit_supported += 1
            checks.append(
                ExpertCheck(
                    expert_name="nli_literature_expert",
                    claim_id=f"{claim.claim_id}:lit_nli:{rid}",
                    location=claim.location,
                    claim_text=claim.text,
                    category="missing_citation",
                    verdict="supported",
                    severity="minor",
                    reason=f"跨语言 NLI 验证论断被 {rid} 摘要支持（P_entail={sc.p_entailment:.3f}, H={sc.entropy:.3f}）。",
                    confidence=round(sc.p_entailment, 4),
                    extra={"nli": sc.__dict__, "stage": "L1_nli_short_circuit"},
                )
            )
            continue

        # Otherwise: Uncertain / Gray-zone / Potential Task-or-Population Extrapolation -> Queue for Level 2
        if enable_llm_escalation and llm_backend is not None:
            item_id = f"LIT_{idx}"
            escalation_meta[item_id] = (claim, rid, sc)
            escalation_queue.append(
                {
                    "item_id": item_id,
                    "ref_id": rid,
                    "claim_zh": claim.text,
                    "abstract_title": str(src.get("title", "")),
                    "abstract_findings": src.get("findings", []),
                    "abstract_scope": str(src.get("task_or_state", "")),
                    "nli_prior": (
                        {
                            "p_entail": sc.p_entailment,
                            "p_contra": sc.p_contradiction,
                            "entropy": sc.entropy,
                        }
                        if sc and sc.available
                        else None
                    ),
                }
            )
        else:
            # Offline fallback using NLI predicted label if available
            if sc is not None and sc.available:
                if sc.p_contradiction > max(sc.p_entailment, 0.45):
                    vd = "issue"
                    rsn = f"离线 NLI 提示论断与 {rid} 摘要存在矛盾倾向（P_contra={sc.p_contradiction:.3f}）。"
                elif sc.p_entailment >= 0.55 and not has_extrap_risk:
                    vd = "supported"
                    rsn = f"离线 NLI 支持论断与 {rid} 摘要一致（P_entail={sc.p_entailment:.3f}）。"
                else:
                    vd = "unknown"
                    rsn = f"离线 NLI 处于不确定灰区（H={sc.entropy:.3f}），需语义复核 {rid}。"
                checks.append(
                    ExpertCheck(
                        expert_name="nli_literature_expert",
                        claim_id=f"{claim.claim_id}:lit_nli_fb:{rid}",
                        location=claim.location,
                        claim_text=claim.text,
                        category="missing_citation",
                        verdict=vd,
                        severity="major" if vd == "issue" else "minor",
                        reason=rsn,
                        suggested_fix="" if vd == "supported" else f"按 {rid} 原始摘要核对并限定任务与研究人群。",
                        confidence=round(max(sc.p_entailment, sc.p_contradiction), 4),
                        extra={"nli": sc.__dict__, "stage": "L1_nli_offline_fallback"},
                    )
                )

    # Stage 2: Single batched heterogeneous LLM escalation call for all gray-zone literature items
    if escalation_queue and llm_backend is not None:
        stats.n_escalated_to_llm = len(escalation_queue)
        ans = llm_backend.call_json(
            system_prompt=_LIT_ESCALATION_SYSTEM_PROMPT,
            user_payload={"items": escalation_queue},
            temperature=0.0,
            max_tokens=1536,
        )
        res_map: dict[str, dict[str, Any]] = {}
        if isinstance(ans, dict) and isinstance(ans.get("results"), list):
            for row in ans["results"]:
                if isinstance(row, dict) and row.get("item_id"):
                    res_map[str(row["item_id"])] = row

        for item_id, (claim, rid, sc) in escalation_meta.items():
            row = res_map.get(item_id)
            if row and row.get("verdict") in {"supported", "issue", "unknown"}:
                vd = str(row["verdict"])
                rsn = str(row.get("reason_zh", "")).strip() or f"异构语义专家完成 {rid} 核验（{vd}）。"
                fix = str(row.get("suggested_fix_zh", "")).strip()
                checks.append(
                    ExpertCheck(
                        expert_name="nli_literature_expert",
                        claim_id=f"{claim.claim_id}:lit_l2:{rid}",
                        location=claim.location,
                        claim_text=claim.text,
                        category="missing_citation",
                        verdict=vd,
                        severity="major" if vd == "issue" else "minor",
                        reason=rsn,
                        suggested_fix=fix if vd != "supported" else "",
                        confidence=0.90 if vd != "unknown" else 0.50,
                        extra={
                            "nli": sc.__dict__ if sc else None,
                            "mismatch_type": row.get("mismatch_type", "none"),
                            "stage": "L2_heterogeneous_escalation",
                        },
                    )
                )
            else:
                checks.append(
                    ExpertCheck(
                        expert_name="nli_literature_expert",
                        claim_id=f"{claim.claim_id}:lit_l2_err:{rid}",
                        location=claim.location,
                        claim_text=claim.text,
                        category="missing_citation",
                        verdict="unknown",
                        severity="minor",
                        reason=f"灰区文献核验未获有效返回（{rid}），标记为待人工核查。",
                        suggested_fix=f"请人工核对 {rid} 原文摘要与论断是否匹配。",
                        confidence=0.30,
                        extra={"stage": "L2_failed"},
                    )
                )

    if entropies:
        stats.mean_nli_entropy = round(sum(entropies) / len(entropies), 4)
    return checks, stats
