"""Persistent 3-Tier Longitudinal Child Memory Store (L1 Episodic, L2 Profile, L3 Intervention)."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from src.agents.schemas import DraftReport, VerificationResult
from src.memory.schemas import (
    ChildLongitudinalProfile,
    EpisodicVisitRecord,
    InterventionFollowUpItem,
)


TRACKED_TASK_FEATURES = {
    "frontal_tbr",
    "frontal_theta_rel",
    "frontal_alpha_rel",
    "frontal_beta_rel",
    "occipital_alpha_rel",
    "occipital_theta_ers_pct",
    "p300_mean_amp_uv",
    "p300_latency_ms",
    "global_wpli_theta",
    "global_wpli_alpha",
    "accuracy",
    "paired_accuracy",
    "omission_rate",
    "commission_rate",
    "rt_median_sec",
    "rt_cv",
    "ies_sec",
    "rest_frontal_tbr",
    "rest_occipital_alpha_rel",
    "rest_global_wpli_theta",
    "c3_right_hand_mu_erd_pct",
    "c4_left_hand_mu_erd_pct",
    "motor_laterality_mu_index",
    "motor_laterality_beta_index",
}

_SAFE_UID_RE = re.compile(r"[^A-Za-z0-9_\-]")


def _sanitize_uid(child_uid: str) -> str:
    cleaned = _SAFE_UID_RE.sub("_", child_uid.strip())
    if not cleaned:
        raise ValueError("child_uid must be a non-empty anonymous identifier.")
    return cleaned


def _extract_task_features_from_bundle(evidence_bundle: dict[str, Any]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    for it in evidence_bundle.get("evidence_items", []):
        task = str(it.get("task", ""))
        fkey = str(it.get("feature_key", ""))
        if task in ("ALL", "") or "-" in task or fkey not in TRACKED_TASK_FEATURES:
            continue
        if it.get("confidence") == "abstained":
            continue
        val = it.get("value")
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            out.setdefault(task, {})[fkey] = float(val)
    return out


class ChildMemoryStore:
    """File-backed deterministic longitudinal memory store partitioned by anonymized `child_uid`."""

    def __init__(self, store_dir: str | Path) -> None:
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)

    def _child_dir(self, child_uid: str) -> Path:
        return self.store_dir / _sanitize_uid(child_uid)

    def _visits_path(self, child_uid: str) -> Path:
        return self._child_dir(child_uid) / "visits.json"

    def _profile_path(self, child_uid: str) -> Path:
        return self._child_dir(child_uid) / "profile.json"

    def _interventions_path(self, child_uid: str) -> Path:
        return self._child_dir(child_uid) / "interventions.json"

    def list_children(self) -> list[str]:
        if not self.store_dir.exists():
            return []
        return sorted(p.name for p in self.store_dir.iterdir() if p.is_dir() and (p / "visits.json").exists())

    def get_visits(self, child_uid: str) -> list[EpisodicVisitRecord]:
        vp = self._visits_path(child_uid)
        if not vp.exists():
            return []
        raw = json.loads(vp.read_text(encoding="utf-8"))
        visits = [EpisodicVisitRecord.model_validate(x) for x in raw]
        visits.sort(key=lambda v: (v.visit_date, v.visit_id))
        return visits

    def get_profile(self, child_uid: str) -> ChildLongitudinalProfile | None:
        pp = self._profile_path(child_uid)
        if not pp.exists():
            return None
        return ChildLongitudinalProfile.model_validate(json.loads(pp.read_text(encoding="utf-8")))

    def get_interventions(self, child_uid: str) -> list[InterventionFollowUpItem]:
        ip = self._interventions_path(child_uid)
        if not ip.exists():
            return []
        raw = json.loads(ip.read_text(encoding="utf-8"))
        return [InterventionFollowUpItem.model_validate(x) for x in raw]

    def delete_child(self, child_uid: str) -> None:
        cdir = self._child_dir(child_uid)
        if not cdir.exists():
            return
        for f in cdir.iterdir():
            if f.is_file():
                f.unlink()
        cdir.rmdir()

    def _rebuild_profile(self, child_uid: str, visits: list[EpisodicVisitRecord]) -> ChildLongitudinalProfile:
        """Deterministically recompute L2 profile solely from L1 visits (zero LLM drift)."""
        ordered = sorted(visits, key=lambda v: (v.visit_date, v.visit_id))
        task_counts: Counter[str] = Counter()
        latest_valid_task: dict[str, dict[str, Any]] = {}
        dim_traj: dict[str, list[dict[str, Any]]] = {}
        dim_discordant_cnt: Counter[str] = Counter()
        bad_ch_cnt: Counter[str] = Counter()
        fatigue_cnt = 0

        for v in ordered:
            for t in v.completed_tasks:
                task_counts[t] += 1
                t_grade = v.task_qc_grades.get(t, v.overall_reliability_grade)
                if t_grade in ("high", "moderate") and t in v.task_key_features:
                    latest_valid_task[t] = {
                        "visit_id": v.visit_id,
                        "visit_date": v.visit_date,
                        "qc_grade": t_grade,
                        "features": v.task_key_features[t],
                    }
            for dkey, zval in v.dimension_z_scores.items():
                cm = v.dimension_cross_modal.get(dkey, "")
                if cm.startswith("discordant"):
                    dim_discordant_cnt[dkey] += 1
                dim_traj.setdefault(dkey, []).append(
                    {
                        "visit_id": v.visit_id,
                        "visit_date": v.visit_date,
                        "composite_performance_z": zval,
                        "cross_modal_status": cm,
                        "qc_grade": v.overall_reliability_grade,
                        "completed_tasks": v.completed_tasks,
                    }
                )
            for ch in v.bad_channels:
                bad_ch_cnt[ch] += 1
            if any(p == "cognitive_fatigue" for p in v.intra_session_patterns.values()):
                fatigue_cnt += 1

        recurring_cm = [
            f"维度 {d} 在 {cnt}/{len(ordered)} 次历史评估中出现跨模态分歧（行为与脑电信号方向不一致）"
            for d, cnt in sorted(dim_discordant_cnt.items())
            if cnt >= 2
        ]

        op_notes: list[str] = []
        n_v = len(ordered)
        if n_v > 0:
            frequent_bad = [ch for ch, cnt in bad_ch_cnt.most_common(5) if cnt >= 2 or (n_v == 1 and cnt == 1)]
            if frequent_bad:
                op_notes.append(
                    f"历史采集记录显示电极 {frequent_bad} 曾出现接触不良/坏导，下次评估前建议重点检查阻抗与贴合度。"
                )
            if fatigue_cnt >= 1:
                op_notes.append(
                    f"历史同次重复测试中曾观测到 {fatigue_cnt} 次认知疲劳模式，建议单次连续任务控制在 3–5 分钟内并安排短暂休息。"
                )
            avg_dur = round(sum(v.duration_sec for v in ordered) / n_v, 1)
            op_notes.append(f"该儿童历史共完成 {n_v} 次记录，单次平均有效采集时长 {avg_dur} 秒。")

        return ChildLongitudinalProfile(
            child_uid=_sanitize_uid(child_uid),
            total_visits=n_v,
            first_visit_date=ordered[0].visit_date if ordered else None,
            latest_visit_date=ordered[-1].visit_date if ordered else None,
            completed_task_history=dict(sorted(task_counts.items())),
            latest_valid_task_visit=latest_valid_task,
            dimension_trajectories=dim_traj,
            recurring_cross_modal_patterns=recurring_cm,
            operational_notes_zh=op_notes,
        )

    def record_visit(
        self,
        child_uid: str,
        visit_date: str,
        evidence_bundle: dict[str, Any],
        draft_report: DraftReport | None = None,
        verification_result: VerificationResult | None = None,
        visit_id: str | None = None,
        allow_unverified_guidance: bool = False,
    ) -> EpisodicVisitRecord:
        """Persist a new visit to L1, deterministically rebuild L2 profile, and update L3 interventions."""
        uid = _sanitize_uid(child_uid)
        cdir = self._child_dir(uid)
        cdir.mkdir(parents=True, exist_ok=True)

        existing = self.get_visits(uid)
        meta = evidence_bundle["case_metadata"]
        sq = evidence_bundle["signal_quality"]
        dim_summaries = evidence_bundle.get("dimension_summaries", {})

        ver_passed = verification_result.passed if verification_result is not None else None
        vid = visit_id or f"VIS_{visit_date.replace('-', '')}_{len(existing) + 1:02d}"

        dim_z: dict[str, float | None] = {}
        dim_cm: dict[str, str] = {}
        focus_dims: list[str] = []
        for dkey, dinfo in dim_summaries.items():
            zval = dinfo.get("composite_performance_z")
            cm_raw = dinfo.get("cross_modal_consistency")
            cm_str = cm_raw.get("status", "") if isinstance(cm_raw, dict) else str(cm_raw or "")
            dim_z[dkey] = float(zval) if isinstance(zval, (int, float)) else None
            dim_cm[dkey] = cm_str
            if (dim_z[dkey] is not None and dim_z[dkey] <= -0.8) or "concern" in cm_str:
                focus_dims.append(dkey)

        per_task_qc = sq.get("per_task_qc", {})
        task_qc_grades = {
            t: str(per_task_qc[t].get("reliability_grade", sq["reliability_grade"]))
            for t in meta["completed_tasks"]
            if t in per_task_qc
        } or {t: sq["reliability_grade"] for t in meta["completed_tasks"]}

        intra_mr = evidence_bundle.get("intra_session_multi_run") or {}
        intra_patterns = {
            t: str(info.get("intra_session_trajectory", {}).get("intra_session_pattern", ""))
            for t, info in intra_mr.items()
            if info.get("intra_session_trajectory")
        }

        # Guardrail: only store LLM-generated recommendations in L3 if verified OR explicitly allowed
        can_store_guidance = draft_report is not None and (
            ver_passed is True or ver_passed is None or allow_unverified_guidance
        )
        rehab_recs = list(draft_report.professional_view.rehabilitation_recommendations_zh[:5]) if can_store_guidance else []
        home_tips = list(draft_report.parent_view.home_activity_tips_zh[:5]) if can_store_guidance else []

        rec = EpisodicVisitRecord(
            visit_id=vid,
            child_uid=uid,
            visit_date=visit_date,
            case_id=str(meta["anonymous_case_id"]),
            completed_tasks=list(meta["completed_tasks"]),
            task_run_counts=dict(meta.get("task_run_counts") or {t: 1 for t in meta["completed_tasks"]}),
            overall_reliability_grade=sq["reliability_grade"],
            overall_quality_score=float(sq["overall_quality_score"]),
            bad_channels=list(sq.get("bad_channels", [])),
            duration_sec=float(meta.get("duration_sec", 0.0)),
            verification_passed=ver_passed,
            dimension_z_scores=dim_z,
            dimension_cross_modal=dim_cm,
            task_key_features=_extract_task_features_from_bundle(evidence_bundle),
            task_qc_grades=task_qc_grades,
            intra_session_patterns=intra_patterns,
            focus_dimensions=focus_dims,
            rehab_recommendations_zh=rehab_recs,
            home_tips_zh=home_tips,
        )

        # Upsert by visit_id so re-running the same visit stays idempotent
        updated_visits = [v for v in existing if v.visit_id != vid] + [rec]
        updated_visits.sort(key=lambda v: (v.visit_date, v.visit_id))

        self._visits_path(uid).write_text(
            json.dumps([v.model_dump() for v in updated_visits], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        profile = self._rebuild_profile(uid, updated_visits)
        self._profile_path(uid).write_text(
            json.dumps(profile.model_dump(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        # Update L3 intervention tracker
        existing_interventions = [x for x in self.get_interventions(uid) if x.source_visit_id != vid]
        if rehab_recs or home_tips or focus_dims:
            existing_interventions.append(
                InterventionFollowUpItem(
                    source_visit_id=vid,
                    source_visit_date=visit_date,
                    target_dimensions=focus_dims,
                    rehab_recommendations_zh=rehab_recs,
                    home_tips_zh=home_tips,
                    status="pending_followup",
                )
            )
        existing_interventions.sort(key=lambda x: (x.source_visit_date, x.source_visit_id))
        self._interventions_path(uid).write_text(
            json.dumps([x.model_dump() for x in existing_interventions], ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return rec
