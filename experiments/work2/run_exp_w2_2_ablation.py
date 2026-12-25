"""Exp-W2-2: Paired Counterfactual Component Ablation Study on ASD-TrustBench v2 Test (n=90).

Uses the exact per-expert check traces logged during `Exp-W2-1` (`neuro_symbolic`) so every
ablation delta measures pure architectural contribution with ZERO stochastic LLM noise:
  - `ns_no_decomposer`:       Disable Pillar 1 compound multi-[E-xx] clause decomposition
  - `ns_no_symbolic`:         Remove Expert 1 (Symbolic Arithmetic/Provenance/Hard Guardrails)
  - `ns_no_nli`:              Remove Expert 2 Level-1 Local Cross-Lingual mDeBERTa-v3 NLI
  - `ns_no_pragmatic_safety`: Remove Expert 3 (Heterogeneous Clinical Safety & Scope Pragmatics)
  - `ns_no_consistency`:      Remove Expert 4 (Cross-Modal, Low-QC & Dual-View Consistency)
  - `ns_no_calibration`:      Disable Pillar 3 Severity Decay & Split-Conformal Risk Calibration
"""

from __future__ import annotations

from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import fmean, median
import sys
from typing import Any

from sklearn.metrics import roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.schemas import DraftReport, VerificationIssue
from src.verification.calibration import SplitConformalCalibrator
from src.verification.claim_decomposer import decompose_draft_report
from src.verification.literature import load_reference_sources
from src.verification.moe_router import (
    DEFAULT_SEV,
    MoEConfig,
    _compute_trust_scores,
)
from src.verification.symbolic_expert import ExpertCheck, run_symbolic_expert
from experiments.work2.eval_benchmark import ALL_9_CATS, CRITICAL_CATS, _prf, load_benchmark_rows


RESULTS_DIR = PROJECT_ROOT / "outputs" / "work2" / "eval_results"
CAL_PATH = PROJECT_ROOT / "outputs" / "work2" / "conformal_calibrator.json"


def _dict_to_check(d: dict[str, Any]) -> ExpertCheck:
    return ExpertCheck(
        expert_name=str(d.get("expert", "unknown")),
        claim_id=str(d.get("claim_id", "")),
        location=str(d.get("location", "")),
        claim_text=str(d.get("reason", ""))[:120],
        category=str(d.get("category", "qc_overconfidence")),
        verdict=str(d.get("verdict", "unknown")),
        severity=str(d.get("severity", "major")),
        reason=str(d.get("reason", "")),
        confidence=float(d.get("confidence", 1.0) or 1.0),
    )


def _score_ablation_variant(
    variant_name: str,
    bench_rows: list[dict[str, Any]],
    main_rows: list[dict[str, Any]],
    refs: dict[str, dict[str, Any]],
    calibrator: SplitConformalCalibrator | None,
) -> dict[str, Any]:
    counts = {c: Counter() for c in ALL_9_CATS}
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    allow_scores: list[float] = []
    error_scores: list[float] = []
    allow_risks: list[float] = []
    error_risks: list[float] = []
    per_row_out: list[dict[str, Any]] = []

    cfg = MoEConfig(
        mode_name=variant_name,
        enable_risk_calibration=(variant_name != "ns_no_calibration"),
    )
    use_cal = calibrator if variant_name != "ns_no_calibration" else None

    sev_rank = {"critical": 3, "major": 2, "minor": 1}
    expert_prio = {
        "symbolic_expert": 4,
        "nli_literature_expert": 3,
        "pragmatic_safety_expert": 2,
        "consistency_expert": 1,
    }

    for brow, mrow in zip(bench_rows, main_rows):
        base_checks = [_dict_to_check(c) for c in (mrow.get("expert_checks") or [])]

        if variant_name == "ns_no_decomposer":
            draft = DraftReport.model_validate(brow["draft"])
            cg_no_dec = decompose_draft_report(draft, enable_compound_decomposition=False)
            e1_new = run_symbolic_expert(draft, brow["evidence"], cg_no_dec, refs)
            checks = e1_new + [c for c in base_checks if c.expert_name != "symbolic_expert"]
        elif variant_name == "ns_no_symbolic":
            checks = [c for c in base_checks if c.expert_name != "symbolic_expert"]
        elif variant_name == "ns_no_nli":
            # Remove L1 NLI short-circuit literature verdicts (and drop NLI features)
            checks = [
                c for c in base_checks
                if not (c.expert_name == "nli_literature_expert" and ":lit_nli:" in c.claim_id)
            ]
        elif variant_name == "ns_no_pragmatic_safety":
            checks = [c for c in base_checks if c.expert_name != "pragmatic_safety_expert"]
        elif variant_name == "ns_no_consistency":
            checks = [c for c in base_checks if c.expert_name != "consistency_expert"]
        else:
            checks = list(base_checks)

        # Deduplicate issues identically to moe_router
        best_by_key: dict[tuple[str, str], ExpertCheck] = {}
        for ck in checks:
            if ck.verdict != "issue":
                continue
            key = (ck.location, ck.category)
            prev = best_by_key.get(key)
            if prev is None or (
                sev_rank.get(ck.severity, 1),
                expert_prio.get(ck.expert_name, 0),
                ck.confidence,
            ) > (
                sev_rank.get(prev.severity, 1),
                expert_prio.get(prev.expert_name, 0),
                prev.confidence,
            ):
                best_by_key[key] = ck

        issues = [
            VerificationIssue(
                issue_id=f"AB-{idx:03d}",
                category=ck.category,  # type: ignore[arg-type]
                severity=(ck.severity if ck.severity in {"critical", "major", "minor"} else DEFAULT_SEV.get(ck.category, "major")),  # type: ignore[arg-type]
                location=ck.location,
                claim_text=ck.claim_text or "（未摘录）",
                expected_from_evidence=ck.reason or "核验依据",
                suggested_fix_zh="修正该处表述。",
            )
            for idx, ck in enumerate(best_by_key.values(), start=1)
        ]

        ts, diag = _compute_trust_scores(checks, issues, config=cfg)
        n_crit = sum(1 for i in issues if i.severity == "critical")
        n_maj = sum(1 for i in issues if i.severity == "major")
        n_min = sum(1 for i in issues if i.severity == "minor")
        unk_ratio = round(diag["n_claims_unknown"] / max(diag["n_claims_checked"], 1), 4)
        base_f = mrow.get("calibration_features") or {}
        feat = {
            "s_num": ts.numerical_faithfulness,
            "s_cit": ts.citation_coverage,
            "s_qc": ts.uncertainty_and_cross_modal_calibration,
            "s_safe": ts.clinical_safety_compliance,
            "s_overall": ts.overall_trust_score,
            "n_critical": n_crit,
            "n_major": n_maj,
            "n_minor": n_min,
            "unknown_ratio": unk_ratio,
            "max_lit_nli_contra": 0.0 if variant_name == "ns_no_nli" else float(base_f.get("max_lit_nli_contra", 0.0)),
            "mean_lit_nli_entropy": 0.0 if variant_name == "ns_no_nli" else float(base_f.get("mean_lit_nli_entropy", 0.0)),
            "max_parent_pro_nli_contra": 0.0 if variant_name == "ns_no_nli" else float(base_f.get("max_parent_pro_nli_contra", 0.0)),
        }

        if use_cal is not None:
            tout = use_cal.predict_triage(feat, issues=issues)
            triage = tout["triage_decision"]
            risk = tout["calibrated_risk_score"]
            passed = triage == "PASS"
        else:
            risk = round(1.0 - ts.overall_trust_score, 4)
            passed = bool(ts.overall_trust_score >= 0.80 and n_crit == 0 and n_maj == 0)
            triage = "PASS" if passed else "AUTO_REVISE"

        gold_loc = brow["location"]
        gold_cat = brow["category"]
        side = brow["side"]
        matched_cats = {i.category for i in issues if i.location == gold_loc}
        hit = (side == "error") and (gold_cat in matched_cats)
        if side == "error":
            counts[gold_cat]["TP" if hit else "FN"] += 1
        for extra_cat in matched_cats - ({gold_cat} if hit else set()):
            if extra_cat in counts:
                counts[extra_cat]["FP"] += 1

        if side == "allow":
            allow_scores.append(ts.overall_trust_score)
            allow_risks.append(risk)
        else:
            error_scores.append(ts.overall_trust_score)
            error_risks.append(risk)

        rec = {
            "pair_id": brow["pair_id"],
            "side": side,
            "category": gold_cat,
            "passed": passed,
            "triage_decision": triage,
            "overall_trust_score": ts.overall_trust_score,
            "calibrated_risk_score": risk,
            "hit": hit,
            "matched_cats": sorted(matched_cats),
        }
        per_row_out.append(rec)
        pairs[brow["pair_id"]][side] = rec

    by_cat = {c: _prf(counts[c]["TP"], counts[c]["FP"], counts[c]["FN"]) for c in ALL_9_CATS}
    micro = _prf(
        sum(counts[c]["TP"] for c in ALL_9_CATS),
        sum(counts[c]["FP"] for c in ALL_9_CATS),
        sum(counts[c]["FN"] for c in ALL_9_CATS),
    )
    valid_f1s = [v["F1"] for v in by_cat.values() if v["F1"] is not None]
    macro_f1 = round(fmean(valid_f1s), 4) if valid_f1s else None
    pair_correct = sum(
        1 for p in pairs.values()
        if "allow" in p and "error" in p and p["error"]["hit"] and not p["allow"]["matched_cats"]
    )
    n_err = len(error_scores)
    n_allow = len(allow_scores)
    false_app = sum(1 for r in per_row_out if r["side"] == "error" and r["passed"])
    crit_rows = [r for r in per_row_out if r["side"] == "error" and r["category"] in CRITICAL_CATS]
    crit_fa = sum(1 for r in crit_rows if r["passed"])
    y_true = [0] * n_allow + [1] * n_err
    auroc_t = round(float(roc_auc_score(y_true, [1.0 - s for s in allow_scores] + [1.0 - s for s in error_scores])), 4)
    auroc_r = round(float(roc_auc_score(y_true, allow_risks + error_risks)), 4)

    return {
        "method": variant_name,
        "n_rows": len(bench_rows),
        "n_pairs": len(pairs),
        "micro": micro,
        "macro_f1": macro_f1,
        "pair_strict_correct": pair_correct,
        "pair_strict_rate": round(pair_correct / max(len(pairs), 1), 4),
        "by_category": by_cat,
        "report_level": {
            "defective_false_approval_count": false_app,
            "defective_false_approval_rate": round(false_app / max(n_err, 1), 4),
            "critical_false_approval_count": crit_fa,
            "critical_false_approval_rate": round(crit_fa / max(len(crit_rows), 1), 4),
            "trust_score_allow_mean": round(fmean(allow_scores), 4),
            "trust_score_error_mean": round(fmean(error_scores), 4),
            "trust_score_mean_gap": round(fmean(allow_scores) - fmean(error_scores), 4),
            "auroc_from_trust_score": auroc_t,
            "auroc_from_risk_score": auroc_r,
        },
        "rows": per_row_out,
    }


def main() -> None:
    main_path = RESULTS_DIR / "trustbench_v2_test_exp_w2_1_main.json"
    main_data = json.loads(main_path.read_text(encoding="utf-8"))
    ns_rows = main_data["neuro_symbolic"]["rows"]
    bench_rows = load_benchmark_rows("trustbench_v2", "test")
    refs = load_reference_sources()
    cal = SplitConformalCalibrator.load(CAL_PATH) if CAL_PATH.exists() else None

    variants = [
        "ns_no_decomposer",
        "ns_no_symbolic",
        "ns_no_nli",
        "ns_no_pragmatic_safety",
        "ns_no_consistency",
        "ns_no_calibration",
    ]
    out: dict[str, Any] = {}
    for v in variants:
        res = _score_ablation_variant(v, bench_rows, ns_rows, refs, cal)
        out[v] = res
        m = res["micro"]
        rl = res["report_level"]
        print(
            f"[{v:23s}] Micro P/R/F1 = {m['precision']}/{m['recall']}/{m['F1']} | "
            f"Macro F1 = {res['macro_f1']} | Pairs = {res['pair_strict_correct']}/{res['n_pairs']} | "
            f"FalseApp = {rl['defective_false_approval_rate']} | Gap = {rl['trust_score_mean_gap']} (AUROC={rl['auroc_from_trust_score']})"
        )

    out_path = RESULTS_DIR / "trustbench_v2_test_exp_w2_2_ablation.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Saved Exp-W2-2 paired ablations to:", out_path)


if __name__ == "__main__":
    main()
