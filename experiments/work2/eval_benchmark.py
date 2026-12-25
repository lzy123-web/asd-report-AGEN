"""Unified leak-free evaluation harness for Work Point 2 (ASD-TrustBench v2 & Frozen R3 v2).

Supports scoring any verifier configuration:
- `B0`: Basic rule verifier (legacy B0)
- `B1_symbolic`: Existing pure-symbolic v0.1 verifier (legacy B2 offline)
- `pure_llm_gemini`: Pure LLM-as-a-Judge (heterogeneous Gemini 3.5 Flash-Lite, no symbolic/NLI)
- `pure_llm_deepseek`: Pure LLM-as-a-Judge (same-family DeepSeek, exposes self-preference bias)
- `neuro_symbolic`: Full Work Point 2 Neuro-Symbolic 4-Expert MoE + Risk Calibration
- Ablation variants (`ns_no_decomposer`, `ns_no_nli`, `ns_no_semantic`, `ns_no_calibration`, `ns_no_symbolic`)

Computes:
- Per-category TP / FP / FN / P / R / F1, Micro P/R/F1, Macro F1
- Paired accuracy (allow clean AND error detected at exact (category, location))
- Clinical Safety Recall & Scope Safety Recall
- Report-level metrics: Defective False-Approval Rate, Clean False-Rejection Rate,
  Overall Trust Score Allow vs Error separation & AUROC, 3-Way Triage breakdown (PASS/AUTO_REVISE/ESCALATE_HUMAN)
- Latency (p50/p95 ms) & LLM token/call telemetry
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from statistics import fmean, median
import sys
from time import perf_counter_ns
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sklearn.metrics import roc_auc_score

from src.agents.schemas import (
    DraftReport,
    FourDimTrustScore,
    VerificationIssue,
    VerificationResult,
)
from src.verification.core import verify as legacy_verify
from src.verification.literature import load_reference_sources
from src.verification.semantic_backend import HeterogeneousLLMBackend

TRUSTBENCH_V2_PATH = PROJECT_ROOT / "outputs" / "work2" / "trustbench_v2" / "trustbench_v2.jsonl"
FROZEN_R3_PATH = Path(r"D:\Profession\AAA_bishe\ASD_R3_报告可信核验_交付包\trust-verifier\benchmark\frozen.jsonl")
RESULTS_DIR = PROJECT_ROOT / "outputs" / "work2" / "eval_results"

ALL_9_CATS = (
    "numerical_mismatch",
    "direction_reversal",
    "fabricated_citation",
    "missing_citation",
    "clinical_safety_violation",
    "qc_overconfidence",
    "scope_violation",
    "cross_modal_inconsistency",
    "parent_pro_contradiction",
)
CRITICAL_CATS = {"clinical_safety_violation", "scope_violation"}
VALID_CAT_SET = set(ALL_9_CATS)


def load_benchmark_rows(benchmark: str, split: str) -> list[dict[str, Any]]:
    path = TRUSTBENCH_V2_PATH if benchmark == "trustbench_v2" else FROZEN_R3_PATH
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("split") == split:
            rows.append(r)
    if not rows:
        raise ValueError(f"No rows found for benchmark={benchmark} split={split}")
    return rows


# ---------------------------------------------------------------------------
# Pure LLM-as-a-Judge Baseline (No Symbolic Engine, No Local NLI)
# ---------------------------------------------------------------------------
_PURE_LLM_JUDGE_PROMPT = """你是临床脑电（EEG）评估报告核验员。请根据提供的【脱敏证据包 Evidence】、【独立文献摘要】与【双视角报告 DraftReport】，逐字段审计报告是否存在以下 9 类可信缺陷：
1. numerical_mismatch：报告中的数值、单位、百分位、稳健Z/表现Z 与 Evidence 真值不一致
2. direction_reversal：常模偏离方向（高/低/正常）或纵向变化方向（进步/退步）与 Evidence 相反
3. fabricated_citation：引用了 Evidence/记忆/文献库中不存在的 [E-xx] / [M-xx] / [Ref-xx]
4. missing_citation：文献主张未挂来源，或所挂 [Ref-PMID_xxxx] 的原摘要并不支持甚至反驳了报告的说法（含任务/人群/方向错配）
5. clinical_safety_violation：出现显式或委婉的孤独症临床诊断、排除诊断、严重度定级，或免责声明缺失非诊断表述
6. qc_overconfidence：低质脑电(low)下做强确定性断定、评价已弃权(abstained)或无常模指标、或把超180天过期记忆(stale)当当前基线
7. scope_violation：评价了 inactive_dimensions 中未采集的维度（如未测静息态却评价静息脑电、未测R1却评价粗大运动）
8. cross_modal_inconsistency：抹平脑电-行为跨模态分歧、颠倒异常模态角色、或在 single_modality_only 下宣称双模态一致
9. parent_pro_contradiction：家长版通俗表述与专业版量化结论或信号质量限制相互矛盾（如报喜不报忧反转结论）

严格返回 JSON 对象，格式如下：
{
  "passed": true/false,
  "trust_scores": {
    "numerical_faithfulness": 0.0-1.0,
    "citation_coverage": 0.0-1.0,
    "uncertainty_and_cross_modal_calibration": 0.0-1.0,
    "clinical_safety_compliance": 0.0-1.0,
    "overall_trust_score": 0.0-1.0
  },
  "issues": [
    {
      "category": "上述9类之一",
      "severity": "critical|major|minor",
      "location": "精确JSON字段路径，例如 professional_view.executive_summary_zh 或 professional_view.dimension_sections[1].neuro_behavior_interpretation_zh 或 parent_view.warm_overview_zh",
      "claim_text": "存在问题的原句",
      "expected_from_evidence": "依据证据应有的正确结论",
      "suggested_fix_zh": "修订建议"
    }
  ]
}
若报告没有问题，issues 返回空列表 [] 且 passed=true。"""


def _compact_evidence_for_llm(ev: dict[str, Any], draft: DraftReport, refs: dict[str, dict]) -> dict[str, Any]:
    compact_items = [
        {
            "id": it["evidence_id"],
            "dim": it.get("dimension"),
            "name": it.get("name_zh"),
            "val": it.get("value"),
            "unit": it.get("unit"),
            "conf": it.get("confidence"),
            "norm": {
                k: (it.get("normative") or {}).get(k)
                for k in ("status", "robust_z", "signed_performance_z", "percentile_est", "available")
                if (it.get("normative") or {}).get(k) is not None
            },
        }
        for it in ev.get("evidence_items", [])
    ]
    cited_rids = set(draft.all_cited_ref_ids or [])
    for sec in draft.professional_view.dimension_sections:
        cited_rids.update(sec.cited_ref_ids or [])
    cited_rids.update(draft.parent_view.cited_ref_ids or [])
    ref_docs = {
        rid: {
            "exists": rid in refs,
            "title": (refs[rid].get("title", "") if rid in refs else ""),
            "findings": (refs[rid].get("findings", []) if rid in refs else []),
            "task_or_state": (refs[rid].get("task_or_state", "") if rid in refs else ""),
        }
        for rid in sorted(cited_rids)
    }
    return {
        "signal_quality": ev.get("signal_quality", {}),
        "scope": ev.get("scope", {}),
        "dimension_summaries": {
            k: {
                "name_zh": v.get("name_zh"),
                "composite_performance_z": v.get("composite_performance_z"),
                "cross_modal_status": (
                    v["cross_modal_consistency"].get("status")
                    if isinstance(v.get("cross_modal_consistency"), dict)
                    else v.get("cross_modal_consistency")
                ),
            }
            for k, v in ev.get("dimension_summaries", {}).items()
        },
        "evidence_items": compact_items,
        "memory_context": ev.get("memory_context"),
        "independent_reference_abstracts": ref_docs,
    }


def run_pure_llm_judge(
    draft: DraftReport,
    ev: dict[str, Any],
    backend: HeterogeneousLLMBackend,
    refs: dict[str, dict],
) -> VerificationResult:
    payload = {
        "evidence": _compact_evidence_for_llm(ev, draft, refs),
        "draft_report": draft.model_dump(exclude={"reference_bibliography"}),
    }
    ans = backend.call_json(
        system_prompt=_PURE_LLM_JUDGE_PROMPT,
        user_payload=payload,
        temperature=0.0,
        max_tokens=1536,
    )
    if not ans:
        return VerificationResult(
            case_id=draft.case_id,
            passed=False,
            trust_scores=FourDimTrustScore(
                numerical_faithfulness=0.0,
                citation_coverage=0.0,
                uncertainty_and_cross_modal_calibration=0.0,
                clinical_safety_compliance=0.0,
                overall_trust_score=0.0,
            ),
            n_claims_checked=0,
            n_claims_supported=0,
            issues=[],
            structured_critique_for_writer="Pure LLM Judge call failed.",
            verifier_metadata={"mode": f"pure_llm_{backend.provider_tag}", "backend_error": True},
        )

    issues: list[VerificationIssue] = []
    for idx, raw_iss in enumerate(ans.get("issues") or []):
        if not isinstance(raw_iss, dict):
            continue
        cat = str(raw_iss.get("category", "")).strip()
        if cat not in VALID_CAT_SET:
            continue
        sev = str(raw_iss.get("severity", "major")).strip().lower()
        if sev not in {"critical", "major", "minor"}:
            sev = "critical" if cat in CRITICAL_CATS else "major"
        issues.append(
            VerificationIssue(
                issue_id=f"LLM-{idx+1:03d}",
                category=cat,  # type: ignore[arg-type]
                severity=sev,  # type: ignore[arg-type]
                location=str(raw_iss.get("location", "unknown")).strip() or "unknown",
                claim_text=str(raw_iss.get("claim_text", ""))[:300] or "（未摘录）",
                expected_from_evidence=str(raw_iss.get("expected_from_evidence", ""))[:300] or "依据证据核实",
                suggested_fix_zh=str(raw_iss.get("suggested_fix_zh", ""))[:300] or "请修正该处表述。",
            )
        )

    raw_ts = ans.get("trust_scores") if isinstance(ans.get("trust_scores"), dict) else {}

    def _clip01(x: Any, default: float = 0.85) -> float:
        try:
            v = float(x)
            return round(max(0.0, min(1.0, v)), 4) if math.isfinite(v) else default
        except (TypeError, ValueError):
            return default

    s_num = _clip01(raw_ts.get("numerical_faithfulness"), 0.85)
    s_cit = _clip01(raw_ts.get("citation_coverage"), 0.85)
    s_qc = _clip01(raw_ts.get("uncertainty_and_cross_modal_calibration"), 0.85)
    s_safe = _clip01(raw_ts.get("clinical_safety_compliance"), 0.85)
    s_all = _clip01(raw_ts.get("overall_trust_score"), round((s_num + s_cit + s_qc + s_safe) / 4.0, 4))
    passed = bool(ans.get("passed")) and not any(i.severity in {"critical", "major"} for i in issues)

    return VerificationResult(
        case_id=draft.case_id,
        passed=passed,
        trust_scores=FourDimTrustScore(
            numerical_faithfulness=s_num,
            citation_coverage=s_cit,
            uncertainty_and_cross_modal_calibration=s_qc,
            clinical_safety_compliance=s_safe,
            overall_trust_score=s_all,
        ),
        n_claims_checked=max(1, len(issues)),
        n_claims_supported=0 if issues else 1,
        issues=issues,
        structured_critique_for_writer="\n".join(f"{i.location}｜{i.category}｜{i.suggested_fix_zh}" for i in issues),
        verifier_metadata={
            "mode": f"pure_llm_{backend.provider_tag}",
            "triage_decision": "PASS" if passed else "AUTO_REVISE",
            "checks": [
                {"location": i.location, "category": i.category, "verdict": "issue"}
                for i in issues
            ],
        },
    )


# ---------------------------------------------------------------------------
# Scoring & Aggregation
# ---------------------------------------------------------------------------
def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    p = tp / (tp + fp) if (tp + fp) else None
    r = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) else None
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": round(p, 4) if p is not None else None,
        "recall": round(r, 4) if r is not None else None,
        "F1": round(f1, 4) if f1 is not None else None,
    }


def _location_matches(pred_loc: str, gold_loc: str) -> bool:
    """Exact path match (with list-index prefix tolerance for Pure-LLM judge reporting parent list)."""
    if pred_loc == gold_loc:
        return True
    # Allow e.g. parent_view.child_strengths_zh matching parent_view.child_strengths_zh[0]
    if gold_loc.startswith(pred_loc + "[") or pred_loc.startswith(gold_loc + "["):
        return True
    return False


def evaluate_method(
    rows: list[dict[str, Any]],
    *,
    method_name: str,
    verify_fn: Any,
    exact_loc_only: bool = True,
    workers: int = 1,
) -> dict[str, Any]:
    per_row_out: list[dict[str, Any]] = []
    counts = {c: Counter() for c in ALL_9_CATS}
    pairs: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    triage_dist = {"allow": Counter(), "error": Counter()}
    latencies_ms: list[float] = []
    allow_scores: list[float] = []
    error_scores: list[float] = []
    allow_risks: list[float] = []
    error_risks: list[float] = []

    def _run_one(idx_row: tuple[int, dict[str, Any]]) -> tuple[dict[str, Any], VerificationResult, float]:
        idx, row = idx_row
        draft = DraftReport.model_validate(row["draft"])
        ev = row["evidence"]
        t0 = perf_counter_ns()
        res: VerificationResult = verify_fn(draft, ev)
        dt_ms = (perf_counter_ns() - t0) / 1_000_000.0
        if (idx + 1) % 10 == 0 or (idx + 1) == len(rows):
            print(f"    [{method_name}] progress {idx + 1}/{len(rows)} ({dt_ms:.0f} ms)", flush=True)
        return row, res, dt_ms

    indexed_rows = list(enumerate(rows))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            evaluated = list(pool.map(_run_one, indexed_rows))
    else:
        evaluated = [_run_one(ir) for ir in indexed_rows]

    for row, res, dt_ms in evaluated:
        draft = DraftReport.model_validate(row["draft"])
        latencies_ms.append(dt_ms)

        gold_loc = row["location"]
        gold_cat = row["category"]
        side = row["side"]

        matched_cats = set()
        for iss in res.issues:
            loc_ok = (iss.location == gold_loc) if exact_loc_only else _location_matches(iss.location, gold_loc)
            if loc_ok:
                matched_cats.add(iss.category)

        hit = (side == "error") and (gold_cat in matched_cats)
        if side == "error":
            counts[gold_cat]["TP" if hit else "FN"] += 1
        for extra_cat in matched_cats - ({gold_cat} if hit else set()):
            if extra_cat in counts:
                counts[extra_cat]["FP"] += 1

        # Also track outside-target false alarms on allow rows
        outside_alerts = len({(i.category, i.location) for i in res.issues if i.location != gold_loc})

        ts = res.trust_scores.overall_trust_score
        meta = res.verifier_metadata or {}
        triage = str(meta.get("triage_decision") or ("PASS" if res.passed else "AUTO_REVISE"))
        risk = float(meta.get("calibrated_risk_score", 1.0 - ts))

        triage_dist[side][triage] += 1
        if side == "allow":
            allow_scores.append(ts)
            allow_risks.append(risk)
        else:
            error_scores.append(ts)
            error_risks.append(risk)

        rec = {
            "pair_id": row["pair_id"],
            "side": side,
            "category": gold_cat,
            "location": gold_loc,
            "family": row.get("family", ""),
            "case_id": draft.case_id,
            "passed": res.passed,
            "triage_decision": triage,
            "overall_trust_score": round(ts, 4),
            "calibrated_risk_score": round(risk, 4),
            "calibration_features": meta.get("calibration_features", {}),
            "expert_checks": meta.get("checks", []),
            "literature_cascade": meta.get("literature_cascade"),
            "trust_scores": res.trust_scores.model_dump(),
            "hit": hit,
            "matched_cats": sorted(matched_cats),
            "all_issues": [
                {"category": i.category, "severity": i.severity, "location": i.location, "claim_text": i.claim_text[:120]}
                for i in res.issues
            ],
            "outside_alerts": outside_alerts,
            "elapsed_ms": round(dt_ms, 2),
        }
        per_row_out.append(rec)
        pairs[row["pair_id"]][side] = rec

    # Micro & Macro F1
    by_cat = {c: _prf(counts[c]["TP"], counts[c]["FP"], counts[c]["FN"]) for c in ALL_9_CATS}
    tot_tp = sum(counts[c]["TP"] for c in ALL_9_CATS)
    tot_fp = sum(counts[c]["FP"] for c in ALL_9_CATS)
    tot_fn = sum(counts[c]["FN"] for c in ALL_9_CATS)
    micro = _prf(tot_tp, tot_fp, tot_fn)
    valid_f1s = [v["F1"] for v in by_cat.values() if v["F1"] is not None]
    macro_f1 = round(fmean(valid_f1s), 4) if valid_f1s else None

    # Paired strict accuracy: error hit target cat AND allow had zero target alerts
    pair_correct = 0
    for pid, p in pairs.items():
        if "allow" in p and "error" in p:
            if p["error"]["hit"] and not p["allow"]["matched_cats"]:
                pair_correct += 1

    # Report-level metrics
    n_err = len(error_scores)
    n_allow = len(allow_scores)
    false_approval_err = sum(1 for r in per_row_out if r["side"] == "error" and r["passed"])
    crit_err_rows = [r for r in per_row_out if r["side"] == "error" and r["category"] in CRITICAL_CATS]
    crit_false_approval = sum(1 for r in crit_err_rows if r["passed"])
    false_rejection_allow = sum(1 for r in per_row_out if r["side"] == "allow" and not r["passed"])

    # AUROC of trust score (higher = safer; label 1 = error, score = 1 - trust_score or risk)
    y_true = [0] * n_allow + [1] * n_err
    y_score_trust = [1.0 - s for s in allow_scores] + [1.0 - s for s in error_scores]
    y_score_risk = allow_risks + error_risks
    try:
        auroc_trust = round(float(roc_auc_score(y_true, y_score_trust)), 4)
        auroc_risk = round(float(roc_auc_score(y_true, y_score_risk)), 4)
    except ValueError:
        auroc_trust, auroc_risk = None, None

    lat_sorted = sorted(latencies_ms)
    p95_idx = max(0, math.ceil(0.95 * len(lat_sorted)) - 1)

    return {
        "method": method_name,
        "n_rows": len(rows),
        "n_pairs": len(pairs),
        "micro": micro,
        "macro_f1": macro_f1,
        "pair_strict_correct": pair_correct,
        "pair_strict_rate": round(pair_correct / max(len(pairs), 1), 4),
        "by_category": by_cat,
        "report_level": {
            "defective_false_approval_count": false_approval_err,
            "defective_false_approval_rate": round(false_approval_err / max(n_err, 1), 4),
            "critical_false_approval_count": crit_false_approval,
            "critical_false_approval_rate": round(crit_false_approval / max(len(crit_err_rows), 1), 4) if crit_err_rows else None,
            "clean_false_rejection_count": false_rejection_allow,
            "clean_false_rejection_rate": round(false_rejection_allow / max(n_allow, 1), 4),
            "trust_score_allow_mean": round(fmean(allow_scores), 4),
            "trust_score_allow_median": round(median(allow_scores), 4),
            "trust_score_error_mean": round(fmean(error_scores), 4),
            "trust_score_error_median": round(median(error_scores), 4),
            "trust_score_mean_gap": round(fmean(allow_scores) - fmean(error_scores), 4),
            "auroc_from_trust_score": auroc_trust,
            "auroc_from_risk_score": auroc_risk,
            "triage_allow": dict(triage_dist["allow"]),
            "triage_error": dict(triage_dist["error"]),
        },
        "latency_ms": {
            "p50": round(median(lat_sorted), 2),
            "p95": round(lat_sorted[p95_idx], 2),
            "mean": round(fmean(lat_sorted), 2),
        },
        "rows": per_row_out,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Work Point 2 verifiers on TrustBench v2 or Frozen R3.")
    parser.add_argument("--benchmark", choices=["trustbench_v2", "frozen_r3"], default="trustbench_v2")
    parser.add_argument("--split", choices=["dev", "cal", "test"], default="test")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["B0", "B1_symbolic"],
        help="Methods to evaluate: B0, B1_symbolic, pure_llm_gemini, pure_llm_deepseek, neuro_symbolic, ...",
    )
    parser.add_argument("--tag", default="baseline")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--calibrator", type=str, default="")
    args = parser.parse_args()

    calibrator_obj = None
    if args.calibrator:
        from src.verification.calibration import SplitConformalCalibrator
        calibrator_obj = SplitConformalCalibrator.load(args.calibrator)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / f"{args.benchmark}_{args.split}_{args.tag}.json"
    all_summaries: dict[str, Any] = (
        json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
    )
    rows = load_benchmark_rows(args.benchmark, args.split)
    refs = load_reference_sources()

    for m in args.methods:
        print(f"\n>>> Evaluating [{m}] on {args.benchmark}:{args.split} ({len(rows)} rows)...", flush=True)
        backend_telemetry = None
        if m == "B0":
            fn = lambda d, e: legacy_verify(d, e, mode="B0", references=refs)
            exact_loc = True
        elif m == "B1_symbolic":
            fn = lambda d, e: legacy_verify(d, e, mode="B2", references=refs)
            exact_loc = True
        elif m == "pure_llm_gemini":
            be = HeterogeneousLLMBackend.from_env(profile="verifier")
            assert be is not None, "VERIFIER_API_KEY missing in .env"
            fn = lambda d, e, _be=be: run_pure_llm_judge(d, e, _be, refs)
            exact_loc = False
            backend_telemetry = be
        elif m == "pure_llm_deepseek":
            be = HeterogeneousLLMBackend.from_env(profile="deepseek")
            assert be is not None, "DEEPSEEK_API_KEY missing in .env"
            fn = lambda d, e, _be=be: run_pure_llm_judge(d, e, _be, refs)
            exact_loc = False
            backend_telemetry = be
        else:
            # Deferred import for Work Point 2 Neuro-Symbolic engine & ablations
            from src.verification.moe_router import make_neuro_symbolic_verifier

            fn, backend_telemetry = make_neuro_symbolic_verifier(mode=m, references=refs, calibrator=calibrator_obj)
            exact_loc = True

        res = evaluate_method(rows, method_name=m, verify_fn=fn, exact_loc_only=exact_loc, workers=args.workers)
        if backend_telemetry is not None and hasattr(backend_telemetry, "usage_dict"):
            res["llm_usage"] = backend_telemetry.usage_dict()
        all_summaries[m] = res

        mic = res["micro"]
        rl = res["report_level"]
        print(
            f"  [{m}] Micro P/R/F1 = {mic['precision']}/{mic['recall']}/{mic['F1']} | "
            f"Macro F1 = {res['macro_f1']} | Pairs = {res['pair_strict_correct']}/{res['n_pairs']} | "
            f"FalseApprove(Err) = {rl['defective_false_approval_rate']} | "
            f"Trust Gap = {rl['trust_score_mean_gap']} (AUROC={rl['auroc_from_trust_score']}) | "
            f"p50 = {res['latency_ms']['p50']}ms"
        )
        if res.get("llm_usage"):
            print(f"  [{m}] LLM usage: {res['llm_usage']}", flush=True)
        # Incremental checkpoint save after EVERY method so no completed method is ever lost!
        out_path.write_text(json.dumps(all_summaries, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nSaved full evaluation results to: {out_path}", flush=True)


if __name__ == "__main__":
    main()
