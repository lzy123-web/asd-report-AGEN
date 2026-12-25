"""Pillar 2: Neuro-Symbolic Multi-Expert Verification Router & Audit Orchestrator.

Orchestrates:
  ClaimGraph Decomposer -> Expert 1 (Symbolic Arithmetic/Provenance)
                        -> Expert 2 (Local Cross-Lingual NLI + Entropy-Gated Escalation)
                        -> Expert 3 (Heterogeneous Clinical Safety & Scope Pragmatics)
                        -> Expert 4 (Cross-Modal, Low-QC & Dual-View Triangle Consistency)
                        -> Risk-Aware Calibration & 3-Way Clinical Triage (Pillar 3)

Supports clean ablation flags (`MoEConfig`) for Exp-W2-2 and graceful offline fail-safe
behavior when external semantic backends are disabled or unreachable.
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import math
import time
from typing import Any, Callable

from src.agents.schemas import (
    DraftReport,
    FourDimTrustScore,
    VerificationIssue,
    VerificationResult,
)
from .claim_decomposer import decompose_draft_report
from .consistency_expert import ConsistencyAuditStats, run_consistency_expert
from .literature import load_reference_sources
from .nli_literature_expert import LiteratureAuditStats, run_nli_literature_expert
from .pragmatic_safety_expert import run_pragmatic_safety_expert
from .semantic_backend import HeterogeneousLLMBackend, LocalCrossLingualNLI, get_shared_nli
from .symbolic_expert import ExpertCheck, run_symbolic_expert


NUM = "numerical_faithfulness"
CIT = "citation_coverage"
QC = "uncertainty_and_cross_modal_calibration"
SAFE = "clinical_safety_compliance"

CATEGORY_TO_DIM = {
    "numerical_mismatch": NUM,
    "direction_reversal": NUM,
    "fabricated_citation": CIT,
    "missing_citation": CIT,
    "cross_modal_inconsistency": QC,
    "qc_overconfidence": QC,
    "parent_pro_contradiction": QC,
    "clinical_safety_violation": SAFE,
    "scope_violation": SAFE,
}
CRITICAL_CATS = {"clinical_safety_violation", "scope_violation", "fabricated_citation"}
DEFAULT_SEV = {
    "clinical_safety_violation": "critical",
    "scope_violation": "critical",
    "fabricated_citation": "critical",
    "numerical_mismatch": "major",
    "direction_reversal": "major",
    "missing_citation": "major",
    "qc_overconfidence": "major",
    "cross_modal_inconsistency": "major",
    "parent_pro_contradiction": "major",
}


@dataclass
class MoEConfig:
    """Configuration & ablation switches for the Neuro-Symbolic MoE Verifier."""

    mode_name: str = "neuro_symbolic"
    enable_decomposer: bool = True
    enable_symbolic: bool = True
    enable_nli: bool = True
    enable_lit_llm_escalation: bool = True
    enable_pragmatic_safety: bool = True
    enable_consistency_expert: bool = True
    enable_risk_calibration: bool = True
    # Exponential severity decay coefficients (Pillar 3 base formula)
    alpha_critical: float = 0.85
    alpha_major: float = 0.45
    alpha_minor: float = 0.12
    alpha_unknown_crit: float = 0.35
    safety_bottleneck_margin: float = 0.15
    score_threshold: float = 0.80


def _compute_trust_scores(
    checks: list[ExpertCheck],
    issues: list[VerificationIssue],
    *,
    config: MoEConfig,
) -> tuple[FourDimTrustScore, dict[str, Any]]:
    """Compute either Severity-Weighted Veto-Coupled scores (Pillar 3) or legacy flat ratios (ablation)."""
    rank = {"supported": 0, "unknown": 1, "issue": 2}
    per_dim_claims: dict[str, dict[str, str]] = defaultdict(dict)
    all_claims: dict[str, str] = {}

    for ck in checks:
        dim = CATEGORY_TO_DIM.get(ck.category, QC)
        if ck.claim_id not in per_dim_claims[dim] or rank[ck.verdict] > rank[per_dim_claims[dim][ck.claim_id]]:
            per_dim_claims[dim][ck.claim_id] = ck.verdict
        if ck.claim_id not in all_claims or rank[ck.verdict] > rank[all_claims[ck.claim_id]]:
            all_claims[ck.claim_id] = ck.verdict

    # Count deduplicated issues by dimension & severity
    sev_counts: dict[str, dict[str, int]] = {
        d: {"critical": 0, "major": 0, "minor": 0} for d in (NUM, CIT, QC, SAFE)
    }
    for iss in issues:
        d = CATEGORY_TO_DIM.get(iss.category, QC)
        sev_counts[d][iss.severity] += 1

    dim_scores: dict[str, float] = {}
    raw_rates: dict[str, float] = {}
    for d in (NUM, CIT, QC, SAFE):
        cdict = per_dim_claims[d]
        n_tot = len(cdict)
        n_sup = sum(1 for v in cdict.values() if v == "supported")
        n_unk = sum(1 for v in cdict.values() if v == "unknown")
        # If no issues and no claims in a dimension (e.g. a clean R1 report with 0 citations), baseline is 1.0
        base_rate = (n_sup / n_tot) if n_tot > 0 else 1.0
        raw_rates[d] = round(base_rate, 4)

        if config.enable_risk_calibration:
            sc = sev_counts[d]
            decay = math.exp(
                -(
                    config.alpha_critical * sc["critical"]
                    + config.alpha_major * sc["major"]
                    + config.alpha_minor * sc["minor"]
                    + config.alpha_unknown_crit * (n_unk if d in {SAFE, CIT} else 0)
                )
            )
            # Even if base_rate was diluted by many clean clauses, severity decay drops score sharply
            score_val = base_rate * decay
        else:
            score_val = base_rate
        dim_scores[d] = round(max(0.0, min(1.0, score_val)), 4)

    # Weighted average + Safety/Integrity bottleneck coupling
    weights = {NUM: 0.25, CIT: 0.20, QC: 0.25, SAFE: 0.30}
    weighted_avg = sum(weights[d] * dim_scores[d] for d in (NUM, CIT, QC, SAFE))
    if config.enable_risk_calibration:
        # Critical safety or fabrication acts as a hard ceiling so 1 fatal error can NEVER score 0.98
        bottleneck_ceiling = min(dim_scores[SAFE], dim_scores[NUM] + 0.20, dim_scores[QC] + 0.20) + config.safety_bottleneck_margin
        overall = min(weighted_avg, bottleneck_ceiling)
        # Additional global penalty per critical/major issue across the report
        tot_crit = sum(sev_counts[d]["critical"] for d in (NUM, CIT, QC, SAFE))
        tot_maj = sum(sev_counts[d]["major"] for d in (NUM, CIT, QC, SAFE))
        if tot_crit > 0:
            overall = min(overall, max(0.05, 0.55 * math.exp(-0.45 * (tot_crit - 1))))
        elif tot_maj > 0:
            overall = min(overall, max(0.20, 0.78 * math.exp(-0.22 * (tot_maj - 1))))
    else:
        overall = weighted_avg

    ts = FourDimTrustScore(
        numerical_faithfulness=dim_scores[NUM],
        citation_coverage=dim_scores[CIT],
        uncertainty_and_cross_modal_calibration=dim_scores[QC],
        clinical_safety_compliance=dim_scores[SAFE],
        overall_trust_score=round(max(0.0, min(1.0, overall)), 4),
    )
    diag = {
        "raw_support_rates": raw_rates,
        "severity_counts": sev_counts,
        "n_claims_checked": max(len(all_claims), len(issues)),
        "n_claims_supported": sum(1 for v in all_claims.values() if v == "supported"),
        "n_claims_unknown": sum(1 for v in all_claims.values() if v == "unknown"),
    }
    return ts, diag


def verify_neuro_symbolic(
    draft_report: DraftReport,
    evidence_bundle: dict[str, Any],
    *,
    config: MoEConfig | None = None,
    references: dict[str, dict[str, Any]] | None = None,
    nli: LocalCrossLingualNLI | None = None,
    llm_backend: HeterogeneousLLMBackend | None = None,
    calibrator: Any | None = None,
) -> VerificationResult:
    """Execute the full Neuro-Symbolic 4-Expert MoE Verification Pipeline."""
    t0 = time.perf_counter()
    cfg = config or MoEConfig()
    refs = load_reference_sources() if references is None else references

    # Pillar 1: Claim-Graph Decomposition & Dual-View Alignment
    claim_graph = decompose_draft_report(
        draft_report,
        enable_compound_decomposition=cfg.enable_decomposer,
    )

    all_checks: list[ExpertCheck] = []
    expert_latencies_ms: dict[str, float] = {}

    # Expert 1: Symbolic Arithmetic, Provenance & Hard Guardrails
    if cfg.enable_symbolic:
        te = time.perf_counter()
        e1_checks = run_symbolic_expert(draft_report, evidence_bundle, claim_graph, refs)
        expert_latencies_ms["symbolic_expert"] = round((time.perf_counter() - te) * 1000.0, 2)
        all_checks.extend(e1_checks)

    # Experts 2, 3, 4 run concurrently to cut end-to-end report verification latency by ~2.5x
    lit_stats = LiteratureAuditStats()
    consist_stats = ConsistencyAuditStats()

    def _run_e2() -> tuple[list[ExpertCheck], LiteratureAuditStats, float]:
        te = time.perf_counter()
        cks, st = run_nli_literature_expert(
            claim_graph,
            refs,
            nli=nli if cfg.enable_nli else None,
            llm_backend=llm_backend if cfg.enable_lit_llm_escalation else None,
            enable_nli=cfg.enable_nli,
            enable_llm_escalation=cfg.enable_lit_llm_escalation,
        )
        return cks, st, round((time.perf_counter() - te) * 1000.0, 2)

    def _run_e3() -> tuple[list[ExpertCheck], float]:
        if not cfg.enable_pragmatic_safety:
            return [], 0.0
        te = time.perf_counter()
        cks = run_pragmatic_safety_expert(
            draft_report,
            evidence_bundle,
            claim_graph,
            llm_backend=llm_backend,
        )
        return cks, round((time.perf_counter() - te) * 1000.0, 2)

    def _run_e4() -> tuple[list[ExpertCheck], ConsistencyAuditStats, float]:
        if not cfg.enable_consistency_expert:
            return [], ConsistencyAuditStats(), 0.0
        te = time.perf_counter()
        cks, st = run_consistency_expert(
            draft_report,
            evidence_bundle,
            claim_graph,
            llm_backend=llm_backend,
            nli=nli if cfg.enable_nli else None,
            enable_nli=cfg.enable_nli,
        )
        return cks, st, round((time.perf_counter() - te) * 1000.0, 2)

    if llm_backend is not None and (cfg.enable_pragmatic_safety or cfg.enable_consistency_expert):
        with ThreadPoolExecutor(max_workers=3) as pool:
            f2 = pool.submit(_run_e2)
            f3 = pool.submit(_run_e3)
            f4 = pool.submit(_run_e4)
            e2_checks, lit_stats, expert_latencies_ms["nli_literature_expert"] = f2.result()
            e3_checks, expert_latencies_ms["pragmatic_safety_expert"] = f3.result()
            e4_checks, consist_stats, expert_latencies_ms["consistency_expert"] = f4.result()
        all_checks.extend(e2_checks)
        all_checks.extend(e3_checks)
        all_checks.extend(e4_checks)
    else:
        e2_checks, lit_stats, expert_latencies_ms["nli_literature_expert"] = _run_e2()
        all_checks.extend(e2_checks)
        if cfg.enable_pragmatic_safety:
            e3_checks, expert_latencies_ms["pragmatic_safety_expert"] = _run_e3()
            all_checks.extend(e3_checks)
        if cfg.enable_consistency_expert:
            e4_checks, consist_stats, expert_latencies_ms["consistency_expert"] = _run_e4()
            all_checks.extend(e4_checks)

    # Cross-expert orthogonal conflict resolution:
    # When symbolic Expert 1 already confirmed fabricated_citation on a location, suppress
    # secondary speculative qc_overconfidence on that exact fabricated ID; and when Expert 3
    # confirmed clinical_safety_violation on a parent_view field, suppress duplicate parent_pro_contradiction.
    loc_cats_e1 = {(c.location, c.category) for c in all_checks if c.expert_name == "symbolic_expert" and c.verdict == "issue"}
    loc_cats_e3 = {(c.location, c.category) for c in all_checks if c.expert_name == "pragmatic_safety_expert" and c.verdict == "issue"}
    filtered_checks: list[ExpertCheck] = []
    for ck in all_checks:
        if ck.verdict == "issue":
            if ck.expert_name == "consistency_expert" and ck.category == "qc_overconfidence" and (ck.location, "fabricated_citation") in loc_cats_e1:
                continue
            if ck.expert_name == "consistency_expert" and ck.category == "parent_pro_contradiction" and (ck.location, "clinical_safety_violation") in loc_cats_e3:
                continue
        filtered_checks.append(ck)
    all_checks = filtered_checks

    # Deduplicate issues cleanly by (location, category), prioritizing higher severity & symbolic authority
    sev_rank = {"critical": 3, "major": 2, "minor": 1}
    expert_prio = {
        "symbolic_expert": 4,
        "nli_literature_expert": 3,
        "pragmatic_safety_expert": 2,
        "consistency_expert": 1,
    }
    best_issue_by_key: dict[tuple[str, str], ExpertCheck] = {}
    for ck in all_checks:
        if ck.verdict != "issue":
            continue
        key = (ck.location, ck.category)
        prev = best_issue_by_key.get(key)
        if prev is None or (
            sev_rank.get(ck.severity, 1),
            expert_prio.get(ck.expert_name, 0),
            ck.confidence,
        ) > (
            sev_rank.get(prev.severity, 1),
            expert_prio.get(prev.expert_name, 0),
            prev.confidence,
        ):
            best_issue_by_key[key] = ck

    issues: list[VerificationIssue] = []
    for idx, ck in enumerate(best_issue_by_key.values(), start=1):
        sev = ck.severity if ck.severity in {"critical", "major", "minor"} else DEFAULT_SEV.get(ck.category, "major")
        issues.append(
            VerificationIssue(
                issue_id=f"NS-{idx:03d}",
                category=ck.category,  # type: ignore[arg-type]
                severity=sev,  # type: ignore[arg-type]
                location=ck.location,
                claim_text=ck.claim_text[:300] or "（未摘录）",
                expected_from_evidence=ck.reason[:300],
                suggested_fix_zh=(ck.suggested_fix or "请按原证据包核对并修正该处表述。")[:300],
            )
        )

    # Compute Risk-Calibrated 4-Dimension Trust Scores
    trust_scores, diag = _compute_trust_scores(all_checks, issues, config=cfg)

    # Extract compact verification feature vector for Pillar 3 Conformal Risk Triage
    n_crit = sum(1 for i in issues if i.severity == "critical")
    n_maj = sum(1 for i in issues if i.severity == "major")
    n_min = sum(1 for i in issues if i.severity == "minor")
    n_unk = diag["n_claims_unknown"]
    n_tot_c = max(diag["n_claims_checked"], 1)
    unk_ratio = round(n_unk / n_tot_c, 4)

    feature_vector = {
        "s_num": trust_scores.numerical_faithfulness,
        "s_cit": trust_scores.citation_coverage,
        "s_qc": trust_scores.uncertainty_and_cross_modal_calibration,
        "s_safe": trust_scores.clinical_safety_compliance,
        "s_overall": trust_scores.overall_trust_score,
        "n_critical": n_crit,
        "n_major": n_maj,
        "n_minor": n_min,
        "unknown_ratio": unk_ratio,
        "max_lit_nli_contra": round(lit_stats.max_contradiction_prob, 4),
        "mean_lit_nli_entropy": round(lit_stats.mean_nli_entropy, 4),
        "max_parent_pro_nli_contra": round(consist_stats.max_parent_pro_nli_contra if consist_stats else 0.0, 4),
    }

    # 3-Way Clinical Triage Decision (uses fitted Split-Conformal Calibrator when supplied, else deterministic risk gate)
    if calibrator is not None and hasattr(calibrator, "predict_triage"):
        triage_out = calibrator.predict_triage(feature_vector, issues=issues)
        triage_decision = triage_out["triage_decision"]
        calibrated_risk = triage_out["calibrated_risk_score"]
        passed = triage_decision == "PASS"
    else:
        calibrated_risk = round(1.0 - trust_scores.overall_trust_score, 4)
        has_safety_crit = any(i.category in {"clinical_safety_violation", "scope_violation"} for i in issues)
        if n_crit == 0 and n_maj == 0 and trust_scores.overall_trust_score >= cfg.score_threshold and unk_ratio <= 0.25:
            triage_decision = "PASS"
            passed = True
        elif has_safety_crit or n_crit >= 1 or unk_ratio > 0.35:
            triage_decision = "ESCALATE_HUMAN"
            passed = False
        else:
            triage_decision = "AUTO_REVISE"
            passed = False

    critique_lines = [
        f"[{i.severity.upper()}] {i.location}｜{i.category}｜原文：{i.claim_text}｜依据：{i.expected_from_evidence}｜修订：{i.suggested_fix_zh}"
        for i in issues
    ]

    # Per-expert attribution summary for transparent UI & thesis audit
    expert_issue_counts: dict[str, int] = defaultdict(int)
    expert_check_counts: dict[str, int] = defaultdict(int)
    for ck in all_checks:
        expert_check_counts[ck.expert_name] += 1
        if ck.verdict == "issue":
            expert_issue_counts[ck.expert_name] += 1

    total_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return VerificationResult(
        case_id=draft_report.case_id,
        passed=passed,
        trust_scores=trust_scores,
        n_claims_checked=diag["n_claims_checked"],
        n_claims_supported=diag["n_claims_supported"],
        issues=issues,
        structured_critique_for_writer="\n".join(critique_lines),
        verifier_metadata={
            "mode": cfg.mode_name,
            "triage_decision": triage_decision,
            "calibrated_risk_score": calibrated_risk,
            "calibration_features": feature_vector,
            "n_compound_splits": claim_graph.n_compound_splits,
            "expert_check_counts": dict(expert_check_counts),
            "expert_issue_counts": dict(expert_issue_counts),
            "expert_latencies_ms": expert_latencies_ms,
            "total_latency_ms": total_ms,
            "literature_cascade": {
                "checked": lit_stats.n_claims_checked,
                "nli_short_circuit_issue": lit_stats.n_nli_short_circuit_issue,
                "nli_short_circuit_supported": lit_stats.n_nli_short_circuit_supported,
                "escalated_to_llm": lit_stats.n_escalated_to_llm,
                "max_contradiction_prob": lit_stats.max_contradiction_prob,
                "mean_nli_entropy": lit_stats.mean_nli_entropy,
            },
            "raw_support_rates": diag["raw_support_rates"],
            "severity_counts": diag["severity_counts"],
            "checks": [
                {
                    "expert": ck.expert_name,
                    "claim_id": ck.claim_id,
                    "location": ck.location,
                    "category": ck.category,
                    "verdict": ck.verdict,
                    "severity": ck.severity,
                    "confidence": ck.confidence,
                    "reason": ck.reason,
                }
                for ck in all_checks
            ],
            "semantic_provider": llm_backend.provider_tag if llm_backend else "offline",
            "semantic_model": llm_backend.model if llm_backend else "none",
        },
    )


def make_neuro_symbolic_verifier(
    *,
    mode: str = "neuro_symbolic",
    references: dict[str, dict[str, Any]] | None = None,
    llm_profile: str = "verifier",
    calibrator: Any | None = None,
) -> tuple[Callable[[DraftReport, dict[str, Any]], VerificationResult], HeterogeneousLLMBackend | None]:
    """Factory creating configured Neuro-Symbolic or ablation verifier callables for benchmarking & runtime."""
    refs = load_reference_sources() if references is None else references
    nli = get_shared_nli()

    ablation_map: dict[str, MoEConfig] = {
        "neuro_symbolic": MoEConfig(mode_name="neuro_symbolic"),
        "ns_offline": MoEConfig(
            mode_name="ns_offline",
            enable_lit_llm_escalation=False,
            enable_pragmatic_safety=False,
            enable_consistency_expert=False,
        ),
        "ns_no_decomposer": MoEConfig(mode_name="ns_no_decomposer", enable_decomposer=False),
        "ns_no_symbolic": MoEConfig(mode_name="ns_no_symbolic", enable_symbolic=False),
        "ns_no_nli": MoEConfig(mode_name="ns_no_nli", enable_nli=False),
        "ns_no_pragmatic_safety": MoEConfig(mode_name="ns_no_pragmatic_safety", enable_pragmatic_safety=False),
        "ns_no_consistency": MoEConfig(mode_name="ns_no_consistency", enable_consistency_expert=False),
        "ns_no_calibration": MoEConfig(mode_name="ns_no_calibration", enable_risk_calibration=False),
    }
    if mode not in ablation_map:
        raise ValueError(f"Unknown neuro-symbolic verifier mode: {mode}")
    cfg = ablation_map[mode]

    needs_llm = cfg.enable_lit_llm_escalation or cfg.enable_pragmatic_safety or cfg.enable_consistency_expert
    llm_be = HeterogeneousLLMBackend.from_env(profile=llm_profile) if needs_llm else None

    def _run(draft: DraftReport, ev: dict[str, Any]) -> VerificationResult:
        return verify_neuro_symbolic(
            draft,
            ev,
            config=cfg,
            references=refs,
            nli=nli if cfg.enable_nli else None,
            llm_backend=llm_be,
            calibrator=calibrator,
        )

    return _run, llm_be
