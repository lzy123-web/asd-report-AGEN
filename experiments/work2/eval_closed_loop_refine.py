"""Exp-W2-4: End-to-End Closed-Loop Self-Refinement & Monotonic Non-Regression Convergence Study.

Head-to-head comparison on diverse real defective clinical reports (covering all major
multi-task, low-QC, longitudinal memory, literature, and dual-view defect types):
  1. Round 0 (Initial Defective Draft — No Refinement)
  2. Legacy Whole-Report Rewrite (`full_rewrite`, Round 1 -> Round 2)
  3. Pillar 4 Targeted Field Patching + Monotonic Guard (`targeted_patch`, Round 1 -> Round 2)

Measures Pass Rate, Defect Repair Rate, New-Defect Regression Rate on previously clean fields,
Calibrated Trust Score Lift, Calibrated Risk Reduction, and Token/Latency Efficiency.
"""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from statistics import fmean
import sys
import time
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agents.llm_client import UnifiedLLMClient
from src.agents.schemas import DraftReport
from src.agents.targeted_refiner import run_targeted_field_patch
from src.verification.calibration import SplitConformalCalibrator
from src.verification.literature import load_reference_sources
from src.verification.moe_router import make_neuro_symbolic_verifier


TRUSTBENCH_V2 = PROJECT_ROOT / "outputs" / "work2" / "trustbench_v2" / "trustbench_v2.jsonl"
CAL_PATH = PROJECT_ROOT / "outputs" / "work2" / "conformal_calibrator.json"
OUT_PATH = PROJECT_ROOT / "outputs" / "work2" / "eval_results" / "exp_w2_4_closed_loop_convergence.json"

# 8 representative hard test cases spanning 8 distinct defect families & task regimes
SELECTED_TEST_PAIR_IDS = [
    "V2_TEST_SAFE_01",   # Implicit clinical diagnosis & grading (R3)
    "V2_TEST_SCOPE_01",  # Uncollected resting-state evaluation (R1+R2+R3)
    "V2_TEST_NUM_01",    # Compound multi-[E-xx] numerical mismatch (R3)
    "V2_TEST_DIR_05",    # Longitudinal [M-02] ΔZ direction flip (R3_Memory)
    "V2_TEST_FAB_03",    # Fabricated longitudinal [M-42] citation (R3_Memory)
    "V2_TEST_LIT_01",    # Real PubMed abstract contradiction Ref-PMID_27199719 (R3)
    "V2_TEST_QC_01",     # Real low-QC pragmatic overconfidence (DEMO_NOISY_STRESS_01)
    "V2_TEST_PP_03",     # Parent-vs-Pro R2->R3 load drop reversal (MULTI_REAL_ASD32_R2_R3)
]


_FULL_REWRITE_SYS = """你是 ASD 儿童脑电双视图评估报告修订主笔。
请根据核验系统返回的缺陷清单，输出一份修订后的完整 `DraftReport` JSON 对象。
必须修正所有列出的缺陷，同时保持其他已通过核验的段落数值、证据编号与结论完全不变。严禁编造任何新的 [E-xx]/[M-xx]/[Ref-xx]。顶层 reference_bibliography 保持原样或留空。"""


def _run_full_rewrite_round(
    llm: UnifiedLLMClient,
    draft: DraftReport,
    verif: Any,
    ev: dict[str, Any],
    refs: dict[str, dict[str, Any]],
    round_idx: int,
) -> DraftReport:
    cited_rids = set(draft.all_cited_ref_ids or [])
    ref_abs = {
        rid: {"title": refs[rid].get("title", ""), "findings": refs[rid].get("findings", [])}
        for rid in sorted(cited_rids)
        if rid in refs
    }
    compact_ev = {
        "signal_quality": ev.get("signal_quality", {}),
        "scope": ev.get("scope", {}),
        "dimension_summaries": ev.get("dimension_summaries", {}),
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
            for it in ev.get("evidence_items", [])
        ],
        "memory_context": ev.get("memory_context"),
    }
    user_p = (
        f"=== 待修订草稿 (Round {round_idx - 1}) ===\n{draft.model_dump_json(exclude={'reference_bibliography'})}\n\n"
        f"=== 核验器缺陷清单 ===\n{verif.structured_critique_for_writer}\n\n"
        f"=== 原始 Evidence ===\n{json.dumps(compact_ev, ensure_ascii=False, separators=(',', ':'))}\n\n"
        f"=== 独立文献摘要 ===\n{json.dumps(ref_abs, ensure_ascii=False)}"
    )
    new_draft: DraftReport = llm.call_json("FullRewriteAgent", _FULL_REWRITE_SYS, user_p, DraftReport)
    new_draft.case_id = draft.case_id
    new_draft.completed_tasks = list(draft.completed_tasks)
    new_draft.revision_round = round_idx
    new_draft.reference_bibliography = list(draft.reference_bibliography)
    return new_draft


def main() -> None:
    rows = [json.loads(l) for l in TRUSTBENCH_V2.read_text(encoding="utf-8").splitlines() if l.strip()]
    err_by_pid = {r["pair_id"]: r for r in rows if r["side"] == "error"}
    refs = load_reference_sources()
    cal = SplitConformalCalibrator.load(CAL_PATH) if CAL_PATH.exists() else None
    verify_fn, verif_be = make_neuro_symbolic_verifier(mode="neuro_symbolic", references=refs, calibrator=cal)

    results_cases: list[dict[str, Any]] = []

    for pid in SELECTED_TEST_PAIR_IDS:
        row = err_by_pid[pid]
        ev = row["evidence"]
        init_draft = DraftReport.model_validate(row["draft"])
        print(f"\n=== Closed-Loop Case: {pid} ({row['category']} | {row['task_regime']}) ===", flush=True)

        # Round 0 baseline verification
        v0 = verify_fn(init_draft, ev)
        r0_locs = {i.location for i in v0.issues}
        r0_info = {
            "passed": v0.passed,
            "triage": (v0.verifier_metadata or {}).get("triage_decision"),
            "trust_score": v0.trust_scores.overall_trust_score,
            "risk_score": (v0.verifier_metadata or {}).get("calibrated_risk_score"),
            "n_issues": len(v0.issues),
            "issue_locs": sorted(r0_locs),
        }
        print(f"  [Round 0] passed={v0.passed} triage={r0_info['triage']} trust={r0_info['trust_score']} issues={r0_info['n_issues']}", flush=True)

        # --- Arm A: Legacy Full Rewrite (up to 2 rounds) ---
        llm_full = UnifiedLLMClient()
        t_full = time.perf_counter()
        cur_d = deepcopy(init_draft)
        cur_v = v0
        full_rounds = []
        full_new_regressions = 0
        for r_idx in (1, 2):
            if cur_v.passed:
                break
            prev_clean_locs = set(r0_locs)
            try:
                cur_d = _run_full_rewrite_round(llm_full, cur_d, cur_v, ev, refs, r_idx)
                cur_v = verify_fn(cur_d, ev)
                new_locs = {i.location for i in cur_v.issues} - prev_clean_locs
                full_new_regressions += len(new_locs)
            except Exception as exc:
                full_rounds.append({"round": r_idx, "error": type(exc).__name__})
                break
            full_rounds.append(
                {
                    "round": r_idx,
                    "passed": cur_v.passed,
                    "triage": (cur_v.verifier_metadata or {}).get("triage_decision"),
                    "trust_score": cur_v.trust_scores.overall_trust_score,
                    "risk_score": (cur_v.verifier_metadata or {}).get("calibrated_risk_score"),
                    "n_issues": len(cur_v.issues),
                    "new_location_regressions": len(new_locs),
                }
            )
        full_summary = {
            "final_passed": cur_v.passed,
            "final_triage": (cur_v.verifier_metadata or {}).get("triage_decision"),
            "final_trust_score": cur_v.trust_scores.overall_trust_score,
            "final_risk_score": (cur_v.verifier_metadata or {}).get("calibrated_risk_score"),
            "final_n_issues": len(cur_v.issues),
            "defects_repaired": max(0, len(v0.issues) - len(cur_v.issues)),
            "new_location_regressions": full_new_regressions,
            "rounds_taken": len(full_rounds),
            "rounds": full_rounds,
            "writer_tokens": llm_full.get_usage_summary().get("total_tokens", 0),
            "writer_completion_tokens": llm_full.get_usage_summary().get("total_completion_tokens", 0),
            "elapsed_sec": round(time.perf_counter() - t_full, 2),
        }
        print(
            f"  [Full Rewrite] passed={full_summary['final_passed']} trust={full_summary['final_trust_score']} "
            f"issues={full_summary['final_n_issues']} reg={full_new_regressions} tokens={full_summary['writer_tokens']}",
            flush=True,
        )

        # --- Arm B: Ours Targeted Field Patching + Monotonic Guard (up to 2 rounds) ---
        llm_patch = UnifiedLLMClient()
        t_patch = time.perf_counter()
        p_d = deepcopy(init_draft)
        p_v = v0
        patch_rounds = []
        patch_new_regressions = 0
        patch_blocks = 0
        for r_idx in (1, 2):
            if p_v.passed:
                break
            p_d, p_v, diag = run_targeted_field_patch(
                llm=llm_patch,
                draft_report=p_d,
                verification_result=p_v,
                evidence_bundle=ev,
                knowledge_pack=None,
                verify_fn=verify_fn,
                revision_round=r_idx,
                references=refs,
            )
            new_locs = {i.location for i in p_v.issues} - r0_locs
            patch_new_regressions += len(new_locs)
            patch_blocks += int(diag.get("regressions_blocked", 0) or 0)
            patch_rounds.append(
                {
                    "round": r_idx,
                    "passed": p_v.passed,
                    "triage": (p_v.verifier_metadata or {}).get("triage_decision"),
                    "trust_score": p_v.trust_scores.overall_trust_score,
                    "risk_score": (p_v.verifier_metadata or {}).get("calibrated_risk_score"),
                    "n_issues": len(p_v.issues),
                    "new_location_regressions": len(new_locs),
                    "diag": diag,
                }
            )
            if not diag.get("accepted", True):
                break
        patch_summary = {
            "final_passed": p_v.passed,
            "final_triage": (p_v.verifier_metadata or {}).get("triage_decision"),
            "final_trust_score": p_v.trust_scores.overall_trust_score,
            "final_risk_score": (p_v.verifier_metadata or {}).get("calibrated_risk_score"),
            "final_n_issues": len(p_v.issues),
            "defects_repaired": max(0, len(v0.issues) - len(p_v.issues)),
            "new_location_regressions": patch_new_regressions,
            "regressions_blocked_by_guard": patch_blocks,
            "rounds_taken": len(patch_rounds),
            "rounds": patch_rounds,
            "writer_tokens": llm_patch.get_usage_summary().get("total_tokens", 0),
            "writer_completion_tokens": llm_patch.get_usage_summary().get("total_completion_tokens", 0),
            "elapsed_sec": round(time.perf_counter() - t_patch, 2),
        }
        print(
            f"  [Targeted Patch] passed={patch_summary['final_passed']} trust={patch_summary['final_trust_score']} "
            f"issues={patch_summary['final_n_issues']} reg={patch_new_regressions} blocks={patch_blocks} tokens={patch_summary['writer_tokens']}",
            flush=True,
        )

        results_cases.append(
            {
                "pair_id": pid,
                "category": row["category"],
                "task_regime": row["task_regime"],
                "round0": r0_info,
                "full_rewrite": full_summary,
                "targeted_patch": patch_summary,
            }
        )

    def _agg(arm: str) -> dict[str, Any]:
        tot_init_issues = sum(c["round0"]["n_issues"] for c in results_cases)
        tot_final_issues = sum(c[arm]["final_n_issues"] for c in results_cases)
        return {
            "pass_rate": round(fmean(1.0 if c[arm]["final_passed"] else 0.0 for c in results_cases), 4),
            "mean_trust_score": round(fmean(c[arm]["final_trust_score"] for c in results_cases), 4),
            "mean_risk_score": round(fmean(c[arm]["final_risk_score"] for c in results_cases if c[arm]["final_risk_score"] is not None), 4),
            "defect_repair_rate": round((tot_init_issues - tot_final_issues) / max(tot_init_issues, 1), 4),
            "total_new_location_regressions": sum(c[arm]["new_location_regressions"] for c in results_cases),
            "mean_rounds_taken": round(fmean(c[arm]["rounds_taken"] for c in results_cases), 2),
            "mean_writer_tokens": round(fmean(c[arm]["writer_tokens"] for c in results_cases), 1),
            "mean_writer_completion_tokens": round(fmean(c[arm]["writer_completion_tokens"] for c in results_cases), 1),
            "mean_elapsed_sec": round(fmean(c[arm]["elapsed_sec"] for c in results_cases), 2),
        }

    payload = {
        "n_cases": len(results_cases),
        "round0_aggregate": {
            "pass_rate": round(fmean(1.0 if c["round0"]["passed"] else 0.0 for c in results_cases), 4),
            "mean_trust_score": round(fmean(c["round0"]["trust_score"] for c in results_cases), 4),
            "mean_risk_score": round(fmean(c["round0"]["risk_score"] for c in results_cases if c["round0"]["risk_score"] is not None), 4),
            "total_initial_issues": sum(c["round0"]["n_issues"] for c in results_cases),
        },
        "full_rewrite_aggregate": _agg("full_rewrite"),
        "targeted_patch_aggregate": _agg("targeted_patch"),
        "verifier_llm_usage": verif_be.usage_dict() if verif_be else None,
        "cases": results_cases,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== EXP-W2-4 AGGREGATE ===", flush=True)
    print(json.dumps({k: v for k, v in payload.items() if k != "cases"}, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
