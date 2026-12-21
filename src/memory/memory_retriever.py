"""Deterministic Longitudinal Memory Retriever with Temporal Freshness Gating and [M-01..M-K] Namespace."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from src.memory.child_memory_store import ChildMemoryStore, _extract_task_features_from_bundle
from src.memory.schemas import ChildMemoryContext, EpisodicVisitRecord, MemoryEvidenceItem


DEFAULT_FRESH_MAX_DAYS = 30
DEFAULT_AGING_MAX_DAYS = 180
RCI_Z_THRESHOLD = 0.50  # 0.50 SD minimal clinically meaningful within-child change


def classify_freshness(
    days_ago: int,
    fresh_max_days: int = DEFAULT_FRESH_MAX_DAYS,
    aging_max_days: int = DEFAULT_AGING_MAX_DAYS,
) -> Literal["fresh", "aging", "stale"]:
    if days_ago <= fresh_max_days:
        return "fresh"
    if days_ago <= aging_max_days:
        return "aging"
    return "stale"


def _days_between(earlier_iso: str, current_iso: str) -> int:
    d1 = date.fromisoformat(earlier_iso)
    d2 = date.fromisoformat(current_iso)
    return (d2 - d1).days


class LongitudinalMemoryRetriever:
    """Retrieves compact, freshness-gated historical memory [M-xx] for an anonymized child's current visit."""

    def __init__(
        self,
        store: ChildMemoryStore,
        fresh_max_days: int = DEFAULT_FRESH_MAX_DAYS,
        aging_max_days: int = DEFAULT_AGING_MAX_DAYS,
        rci_z_threshold: float = RCI_Z_THRESHOLD,
    ) -> None:
        self.store = store
        self.fresh_max_days = fresh_max_days
        self.aging_max_days = aging_max_days
        self.rci_z_threshold = rci_z_threshold

    def build_memory_context(
        self,
        child_uid: str,
        current_visit_date: str,
        current_evidence_bundle: dict[str, Any],
        exclude_visit_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Build structured [M-xx] memory context from visits strictly prior to current_visit_date."""
        all_visits = self.store.get_visits(child_uid)
        prior_visits = [
            v
            for v in all_visits
            if v.visit_id != exclude_visit_id and _days_between(v.visit_date, current_visit_date) >= 0
            and (v.visit_date < current_visit_date or (v.visit_date == current_visit_date and v.case_id != current_evidence_bundle["case_metadata"]["anonymous_case_id"]))
        ]
        if not prior_visits:
            return None

        prior_visits.sort(key=lambda v: (v.visit_date, v.visit_id))
        latest_prior = prior_visits[-1]
        days_since_last = _days_between(latest_prior.visit_date, current_visit_date)

        curr_meta = current_evidence_bundle["case_metadata"]
        curr_tasks = list(curr_meta["completed_tasks"])
        curr_primary = curr_meta["primary_task"]
        curr_sq = current_evidence_bundle["signal_quality"]
        curr_dim_summaries = current_evidence_bundle.get("dimension_summaries", {})
        curr_task_feats = _extract_task_features_from_bundle(current_evidence_bundle)

        memory_items: list[MemoryEvidenceItem] = []
        guardrails: list[str] = []
        m_counter = 1

        def _next_mid() -> str:
            nonlocal m_counter
            mid = f"M-{m_counter:02d}"
            m_counter += 1
            return mid

        def _latest_valid_prior_for_task(task_name: str) -> tuple[EpisodicVisitRecord, int, Literal["fresh", "aging", "stale"]] | None:
            for v in reversed(prior_visits):
                if task_name in v.completed_tasks and v.task_qc_grades.get(task_name, v.overall_reliability_grade) in ("high", "moderate"):
                    if task_name in v.task_key_features:
                        d_ago = _days_between(v.visit_date, current_visit_date)
                        return v, d_ago, classify_freshness(d_ago, self.fresh_max_days, self.aging_max_days)
            return None

        # =====================================================================
        # 1. Cross-Visit Task Stitching (ONLY unlocked when freshness == 'fresh')
        # =====================================================================
        stitching: dict[str, Any] = {
            "cross_visit_difficulty_progression": None,
            "cross_visit_rest_calibration": None,
            "cross_visit_r1_motor_context": None,
            "blocked_stale_or_aging_stitches": [],
        }

        # 1A. Cross-visit R2 -> R3 progression (today has R3 without R2; prior fresh visit had R2)
        if "R3" in curr_tasks and "R2" not in curr_tasks:
            r2_hit = _latest_valid_prior_for_task("R2")
            if r2_hit is not None:
                v_r2, d_ago, tier = r2_hit
                if tier == "fresh":
                    r3_f = curr_task_feats.get("R3", {})
                    r2_f = v_r2.task_key_features.get("R2", {})
                    stitch_metrics: dict[str, Any] = {}
                    for mkey, fkey, label_zh, unit in [
                        ("cross_visit_delta_accuracy_r3_minus_r2", "accuracy", "跨次任务拼图正确率变化 (本次R3 - 历史R2)", "ratio"),
                        ("cross_visit_delta_rt_r3_minus_r2", "rt_median_sec", "跨次任务拼图中位反应时变化 (本次R3 - 历史R2)", "s"),
                        ("cross_visit_delta_tbr_r3_minus_r2", "frontal_tbr", "跨次任务拼图额中央 TBR 变化 (本次R3 - 历史R2)", "ratio"),
                    ]:
                        v3, v2 = r3_f.get(fkey), r2_f.get(fkey)
                        if v3 is not None and v2 is not None:
                            dv = round(float(v3 - v2), 4)
                            mid = _next_mid()
                            stitch_metrics[mkey] = {"memory_id": mid, "prior_r2": v2, "current_r3": v3, "delta": dv}
                            memory_items.append(
                                MemoryEvidenceItem(
                                    memory_id=mid,
                                    memory_type="cross_visit_task_stitch",
                                    source_visit_id=v_r2.visit_id,
                                    source_visit_date=v_r2.visit_date,
                                    days_ago=d_ago,
                                    freshness_tier=tier,
                                    task="R3-R2(cross_visit)",
                                    dimension="cognitive_motor_integration" if fkey != "frontal_tbr" else "sustained_attention",
                                    name_zh=label_zh,
                                    value=dv,
                                    prior_value=v2,
                                    current_value=v3,
                                    delta_value=dv,
                                    unit=unit,
                                    change_status="cross_visit_reference",
                                    summary_zh=(
                                        f"引用 {d_ago} 天前（{v_r2.visit_date}，{v_r2.visit_id}）的高/中质 R2 记录（{v2}）"
                                        f"与本次 R3（{v3}）跨次拼图对比，Δ={dv:+.4f}。"
                                    ),
                                )
                            )
                    if stitch_metrics:
                        acc_r2 = r2_f.get("accuracy")
                        acc_r3 = r3_f.get("accuracy")
                        d_acc_st = (acc_r3 - acc_r2) if (acc_r2 is not None and acc_r3 is not None) else None
                        if d_acc_st is not None and acc_r2 is not None and acc_r2 >= 0.70 and d_acc_st <= -0.20:
                            load_profile = "marked_load_drop_from_intact_r2"
                            load_insight = (
                                f"历史较低难度 R2 正确率达 {acc_r2:.1%}，提示孩子已掌握基本规则与两方向映射；"
                                f"本次切换至四方向高难度 R3 正确率降至 {acc_r3:.1%}（Δ={d_acc_st:+.1%}），"
                                "核心瓶颈在于多目标工作记忆与执行负荷陡增，而非基础规则理解缺陷或能力退步。"
                            )
                        elif d_acc_st is not None and d_acc_st >= -0.08:
                            load_profile = "resilient_cross_difficulty"
                            load_insight = (
                                f"由历史 R2（正确率 {acc_r2:.1%}）升级至本次高难度 R3（{acc_r3:.1%}，Δ={d_acc_st:+.1%}），"
                                "正确率保持韧性，提示规则泛化与难度适应能力较稳健。"
                            )
                        else:
                            load_profile = "mild_cross_difficulty_drop"
                            load_insight = (
                                "历史 R2 与本次高难度 R3 存在轻中度任务负荷落差，提示随规则复杂度提升需循序渐进增阶，不可简单视作能力退步。"
                            )
                        stitching["cross_visit_difficulty_progression"] = {
                            "source_visit_id": v_r2.visit_id,
                            "source_visit_date": v_r2.visit_date,
                            "days_ago": d_ago,
                            "freshness_tier": tier,
                            "adaptation_profile": load_profile,
                            "clinical_interpretation_zh": load_insight,
                            "metrics": stitch_metrics,
                        }
                        guardrails.append(
                            f"MEMORY_CROSS_DIFFICULTY_ATTRIBUTION: R2（{v_r2.visit_date}）与本次 R3 属于不同认知难度阶梯，严禁将正确率差值误判为“能力退步”，须结合 {load_profile} 客观阐释难度负荷效应。"
                        )
                else:
                    stitching["blocked_stale_or_aging_stitches"].append(
                        {
                            "task": "R2",
                            "source_visit_id": v_r2.visit_id,
                            "days_ago": d_ago,
                            "freshness_tier": tier,
                            "reason": f"历史 R2 距今 {d_ago} 天（{tier}，超过 {self.fresh_max_days} 天跨次拼图窗口），禁止替代本次 R2 难度拼图。",
                        }
                    )
                    guardrails.append(
                        f"MEMORY_STITCH_BLOCKED_R2: 历史 R2 记录（{v_r2.visit_date}）距今 {d_ago} 天，已超出 {self.fresh_max_days} 天窗口，严禁将其拼作本次当前难度对比基线。"
                    )

        # 1B. Cross-visit Rest baseline calibration (today has active task without Rest; prior fresh visit had Rest)
        if "Rest" not in curr_tasks and curr_primary in ("R1", "R2", "R3"):
            rest_hit = _latest_valid_prior_for_task("Rest")
            if rest_hit is not None:
                v_rest, d_ago, tier = rest_hit
                if tier == "fresh":
                    tf = curr_task_feats.get(curr_primary, {})
                    rf = v_rest.task_key_features.get("Rest", {})
                    cal_deltas: dict[str, Any] = {}
                    for mkey, tk, rk, label_zh in [
                        ("cross_visit_delta_tbr_task_minus_rest", "frontal_tbr", "rest_frontal_tbr", f"跨次静息校准额中央 TBR 变化 (本次{curr_primary} - 历史Rest)"),
                        ("cross_visit_delta_occ_alpha_task_minus_rest", "occipital_alpha_rel", "rest_occipital_alpha_rel", f"跨次静息校准枕顶 Alpha 变化 (本次{curr_primary} - 历史Rest)"),
                    ]:
                        tv, rv = tf.get(tk), rf.get(rk)
                        if tv is not None and rv is not None:
                            dv = round(float(tv - rv), 5)
                            mid = _next_mid()
                            cal_deltas[mkey] = {"memory_id": mid, "prior_rest": rv, "current_task": tv, "delta": dv}
                            memory_items.append(
                                MemoryEvidenceItem(
                                    memory_id=mid,
                                    memory_type="cross_visit_rest_baseline",
                                    source_visit_id=v_rest.visit_id,
                                    source_visit_date=v_rest.visit_date,
                                    days_ago=d_ago,
                                    freshness_tier=tier,
                                    task=f"{curr_primary}-Rest(cross_visit)",
                                    dimension="sustained_attention",
                                    name_zh=label_zh,
                                    value=dv,
                                    prior_value=rv,
                                    current_value=tv,
                                    delta_value=dv,
                                    unit="delta",
                                    change_status="cross_visit_reference",
                                    summary_zh=(
                                        f"引用 {d_ago} 天前（{v_rest.visit_date}）的静息基线（{rv}）校准本次 {curr_primary}（{tv}），Δ={dv:+.5f}。"
                                    ),
                                )
                            )
                    if cal_deltas:
                        stitching["cross_visit_rest_calibration"] = {
                            "source_visit_id": v_rest.visit_id,
                            "source_visit_date": v_rest.visit_date,
                            "days_ago": d_ago,
                            "freshness_tier": tier,
                            "deltas": cal_deltas,
                        }
                else:
                    stitching["blocked_stale_or_aging_stitches"].append(
                        {
                            "task": "Rest",
                            "source_visit_id": v_rest.visit_id,
                            "days_ago": d_ago,
                            "freshness_tier": tier,
                            "reason": f"历史静息态 Rest 距今 {d_ago} 天（{tier}），禁止替代本次静息基线。",
                        }
                    )
                    guardrails.append(
                        f"MEMORY_STALE_REST_BLOCKED: 历史 Rest 记录（{v_rest.visit_date}）距今 {d_ago} 天，已超过 {self.fresh_max_days} 天鲜活窗口，严禁当作当前静息基线使用。"
                    )

        # 1C. Cross-visit R1 Gross Motor Laterality context (today omitted R1; prior fresh visit had valid R1)
        if "R1" not in curr_tasks:
            r1_hit = _latest_valid_prior_for_task("R1")
            if r1_hit is not None:
                v_r1, d_ago, tier = r1_hit
                if tier == "fresh":
                    r1_f = v_r1.task_key_features.get("R1", {})
                    lat_mu = r1_f.get("motor_laterality_mu_index")
                    lat_be = r1_f.get("motor_laterality_beta_index")
                    c3_mu = r1_f.get("c3_right_hand_mu_erd_pct")
                    c4_mu = r1_f.get("c4_left_hand_mu_erd_pct")
                    tbr_r1 = r1_f.get("frontal_tbr")
                    mid = _next_mid()
                    detail_parts = []
                    if lat_mu is not None:
                        detail_parts.append(f"Mu 频段偏侧化指数={lat_mu}")
                    if lat_be is not None:
                        detail_parts.append(f"Beta 频段偏侧化指数={lat_be}")
                    if c3_mu is not None and c4_mu is not None:
                        detail_parts.append(f"右手C3 Mu ERD={c3_mu}% / 左手C4 Mu ERD={c4_mu}%")
                    if not detail_parts and tbr_r1 is not None:
                        detail_parts.append(f"R1 任务态额中央 TBR={tbr_r1}")
                    detail_str = "，".join(detail_parts) if detail_parts else "已完成有效粗大运动模仿脑电采集"
                    memory_items.append(
                        MemoryEvidenceItem(
                            memory_id=mid,
                            memory_type="cross_visit_task_stitch",
                            source_visit_id=v_r1.visit_id,
                            source_visit_date=v_r1.visit_date,
                            days_ago=d_ago,
                            freshness_tier=tier,
                            task="R1(cross_visit)",
                            dimension="gross_motor_laterality",
                            name_zh="跨次任务拼图：历史 R1 粗大运动模仿与皮层偏侧化参考",
                            value=lat_mu if lat_mu is not None else tbr_r1,
                            prior_value=lat_mu if lat_mu is not None else tbr_r1,
                            unit="index" if lat_mu is not None else "ratio",
                            change_status="cross_visit_reference",
                            summary_zh=(
                                f"本次未采集 R1，但 {d_ago} 天前（{v_r1.visit_date}，{v_r1.visit_id}）的 R1 粗大运动模仿记录有效（{detail_str}），"
                                "可作为近 30 天内跨次运动控制背景补充参考（须明确注明来源于历史记录，不冒充本次采集）。"
                            ),
                        )
                    )
                    stitching["cross_visit_r1_motor_context"] = {
                        "memory_id": mid,
                        "source_visit_id": v_r1.visit_id,
                        "source_visit_date": v_r1.visit_date,
                        "days_ago": d_ago,
                        "freshness_tier": tier,
                        "features": r1_f,
                    }
                else:
                    stitching["blocked_stale_or_aging_stitches"].append(
                        {
                            "task": "R1",
                            "source_visit_id": v_r1.visit_id,
                            "days_ago": d_ago,
                            "freshness_tier": tier,
                            "reason": f"历史 R1 距今 {d_ago} 天（{tier}），超出 {self.fresh_max_days} 天窗口，禁止作为当前运动背景拼图。",
                        }
                    )

        # =====================================================================
        # 2. Within-Child Longitudinal Dimension Trajectory & Reliable Change
        #    (Strictly requires overlapping primary task so difficulty step-up
        #     e.g. R2 -> R3 is NEVER confused with longitudinal regression!)
        # =====================================================================
        longitudinal_deltas: dict[str, Any] = {}
        stale_visits_referenced: set[str] = set()

        for dkey, dinfo in curr_dim_summaries.items():
            curr_z = dinfo.get("composite_performance_z")
            if curr_z is None:
                continue
            # Find latest prior visit that evaluated the SAME primary task and has a numeric Z-score
            prior_hit: EpisodicVisitRecord | None = None
            for v in reversed(prior_visits):
                if (
                    curr_primary in v.completed_tasks
                    and v.dimension_z_scores.get(dkey) is not None
                    and v.task_qc_grades.get(curr_primary, v.overall_reliability_grade) in ("high", "moderate")
                ):
                    prior_hit = v
                    break
            if prior_hit is None:
                continue

            prior_z = float(prior_hit.dimension_z_scores[dkey])  # type: ignore[arg-type]
            d_ago = _days_between(prior_hit.visit_date, current_visit_date)
            tier = classify_freshness(d_ago, self.fresh_max_days, self.aging_max_days)
            delta_z = round(float(curr_z) - prior_z, 3)

            if tier == "stale":
                status = "archived_stale"
                stale_visits_referenced.add(f"{prior_hit.visit_id}({prior_hit.visit_date},{d_ago}天前)")
                summary_zh = (
                    f"[远期归档参考] {dinfo['name_zh']} 距上次评估（{prior_hit.visit_date}，{d_ago} 天前）间隔已超过 {self.aging_max_days} 天："
                    f"历史综合 Z={prior_z:+.3f}，本次 Z={float(curr_z):+.3f}（ΔZ={delta_z:+.3f}），受儿童自然发育影响严禁当作短期疗效或当前基线。"
                )
            else:
                if delta_z >= self.rci_z_threshold:
                    status = "improved"
                    trend_zh = "较上次明显提升（达到可靠变化阈值）"
                elif delta_z <= -self.rci_z_threshold:
                    status = "declined"
                    trend_zh = "较上次有所回落（达到可靠变化阈值）"
                else:
                    status = "stable"
                    trend_zh = "较上次基本保持稳定"
                summary_zh = (
                    f"对比 {d_ago} 天前（{prior_hit.visit_date}，{prior_hit.visit_id}）的 {dinfo['name_zh']}："
                    f"综合表现 Z 分数由 {prior_z:+.3f} 变为 {float(curr_z):+.3f}（ΔZ={delta_z:+.3f}），判定为{trend_zh}。"
                )

            mid = _next_mid()
            memory_items.append(
                MemoryEvidenceItem(
                    memory_id=mid,
                    memory_type="longitudinal_delta",
                    source_visit_id=prior_hit.visit_id,
                    source_visit_date=prior_hit.visit_date,
                    days_ago=d_ago,
                    freshness_tier=tier,
                    task=curr_primary,
                    dimension=dkey,
                    name_zh=f"纵向维度变化：{dinfo['name_zh']} (ΔZ)",
                    value=delta_z,
                    prior_value=prior_z,
                    current_value=float(curr_z),
                    delta_value=delta_z,
                    unit="z_delta",
                    change_status=status,
                    summary_zh=summary_zh,
                )
            )
            longitudinal_deltas[dkey] = {
                "memory_id": mid,
                "dimension_name_zh": dinfo["name_zh"],
                "source_visit_id": prior_hit.visit_id,
                "source_visit_date": prior_hit.visit_date,
                "days_ago": d_ago,
                "freshness_tier": tier,
                "prior_z": prior_z,
                "current_z": float(curr_z),
                "delta_z": delta_z,
                "change_status": status,
            }

        # Also emit same-task raw behavioral/EEG longitudinal deltas (e.g., ASD_01 R3 on Nov 25 -> Nov 28)
        for tname in curr_tasks:
            prior_t_hit = _latest_valid_prior_for_task(tname)
            if prior_t_hit is None:
                continue
            v_prev, d_ago, tier = prior_t_hit
            cf = curr_task_feats.get(tname, {})
            pf = v_prev.task_key_features.get(tname, {})
            for fkey, dim_k, label_zh, unit in [
                ("accuracy", "cognitive_motor_integration", f"[{tname}] 跨次正确率变化", "ratio"),
                ("rt_median_sec", "perceptual_efficiency", f"[{tname}] 跨次中位反应时变化", "s"),
                ("frontal_tbr", "sustained_attention", f"[{tname}] 跨次额中央 TBR 变化", "ratio"),
            ]:
                cv, pv = cf.get(fkey), pf.get(fkey)
                if cv is None or pv is None:
                    continue
                dv = round(float(cv - pv), 4)
                mid = _next_mid()
                if tier == "stale":
                    stale_visits_referenced.add(f"{v_prev.visit_id}({v_prev.visit_date},{d_ago}天前)")
                memory_items.append(
                    MemoryEvidenceItem(
                        memory_id=mid,
                        memory_type="longitudinal_delta",
                        source_visit_id=v_prev.visit_id,
                        source_visit_date=v_prev.visit_date,
                        days_ago=d_ago,
                        freshness_tier=tier,
                        task=tname,
                        dimension=dim_k,
                        name_zh=label_zh,
                        value=dv,
                        prior_value=pv,
                        current_value=cv,
                        delta_value=dv,
                        unit=unit,
                        change_status="archived_stale" if tier == "stale" else "same_task_retest",
                        summary_zh=(
                            f"对比 {d_ago} 天前（{v_prev.visit_date}）的同任务 {tname}：{label_zh}由 {pv} 变为 {cv}（Δ={dv:+.4f}）"
                            + ("；注意该历史记录已超过 180 天，仅作远期参考。" if tier == "stale" else "。")
                        ),
                    )
                )

        # =====================================================================
        # 3. Longitudinal QC Cross-Check (when today's QC is low)
        # =====================================================================
        qc_cross_notes: list[str] = []
        if curr_sq["reliability_grade"] == "low":
            for tname in curr_tasks:
                prior_clean = _latest_valid_prior_for_task(tname)
                if prior_clean is not None:
                    v_clean, d_ago, tier = prior_clean
                    if tier in ("fresh", "aging"):
                        mid = _next_mid()
                        note = (
                            f"本次 {tname} 信号质量偏低（{curr_sq['overall_quality_score']}/100），"
                            f"但该儿童 {d_ago} 天前（{v_clean.visit_date}）曾取得 {v_clean.task_qc_grades.get(tname, v_clean.overall_reliability_grade)} 质 {tname} 记录，"
                            "提示本次脑电异常可能受单次伪迹干扰，建议结合历史基线谨慎区分并择机复测。"
                        )
                        qc_cross_notes.append(note)
                        memory_items.append(
                            MemoryEvidenceItem(
                                memory_id=mid,
                                memory_type="qc_cross_check",
                                source_visit_id=v_clean.visit_id,
                                source_visit_date=v_clean.visit_date,
                                days_ago=d_ago,
                                freshness_tier=tier,
                                task=tname,
                                dimension="signal_quality",
                                name_zh=f"[{tname}] 低质信号历史交叉校对",
                                value=v_clean.overall_quality_score,
                                prior_value=v_clean.overall_quality_score,
                                current_value=float(curr_sq["overall_quality_score"]),
                                unit="score_0_100",
                                change_status="prior_clean_available",
                                summary_zh=note,
                            )
                        )

        # =====================================================================
        # 4. Intervention Follow-Up (L3 Progressive Non-Repetitive Guidance)
        # =====================================================================
        interventions = [
            it
            for it in self.store.get_interventions(child_uid)
            if it.source_visit_id != exclude_visit_id and _days_between(it.source_visit_date, current_visit_date) >= 0
            and it.source_visit_date <= latest_prior.visit_date
        ]
        followup_pack: dict[str, Any] = {}
        if interventions:
            last_int = interventions[-1]
            d_ago = _days_between(last_int.source_visit_date, current_visit_date)
            tier = classify_freshness(d_ago, self.fresh_max_days, self.aging_max_days)
            if tier == "stale":
                stale_visits_referenced.add(f"{last_int.source_visit_id}({last_int.source_visit_date},{d_ago}天前)")
            else:
                dim_outcomes: dict[str, str] = {}
                for d in last_int.target_dimensions:
                    if d in longitudinal_deltas:
                        dim_outcomes[d] = longitudinal_deltas[d]["change_status"]
                    else:
                        dim_outcomes[d] = "not_retested_same_task_today"

                mid = _next_mid()
                outcome_txt = (
                    "，".join(f"{k}:{v}" for k, v in dim_outcomes.items()) if dim_outcomes else "无特定滞后维度"
                )
                memory_items.append(
                    MemoryEvidenceItem(
                        memory_id=mid,
                        memory_type="intervention_followup",
                        source_visit_id=last_int.source_visit_id,
                        source_visit_date=last_int.source_visit_date,
                        days_ago=d_ago,
                        freshness_tier=tier,
                        task="ALL",
                        dimension="intervention_followup",
                        name_zh="上次评估康复与家庭建议随访记录",
                        change_status="followup_ready",
                        summary_zh=(
                            f"上次评估（{last_int.source_visit_date}，{d_ago} 天前）重点关注维度：{last_int.target_dimensions}，"
                            f"本次对应进展状态：{outcome_txt}。请在此基础上给予正向复盘并提出进阶/调整后的新建议，禁止机械照搬上次原话。"
                        ),
                    )
                )
                followup_pack = {
                    "memory_id": mid,
                    "source_visit_id": last_int.source_visit_id,
                    "source_visit_date": last_int.source_visit_date,
                    "days_ago": d_ago,
                    "freshness_tier": tier,
                    "prior_target_dimensions": last_int.target_dimensions,
                    "dimension_outcomes_today": dim_outcomes,
                    "prior_rehab_recommendations_zh": last_int.rehab_recommendations_zh,
                    "prior_home_tips_zh": last_int.home_tips_zh,
                }

        # =====================================================================
        # 5. Operational Prep Hints from L2 Profile
        # =====================================================================
        profile = self.store.get_profile(child_uid)
        op_hints = list(profile.operational_notes_zh) if profile else []
        if op_hints:
            mid = _next_mid()
            tier_last = classify_freshness(days_since_last, self.fresh_max_days, self.aging_max_days)
            memory_items.append(
                MemoryEvidenceItem(
                    memory_id=mid,
                    memory_type="operational_prior",
                    source_visit_id=latest_prior.visit_id,
                    source_visit_date=latest_prior.visit_date,
                    days_ago=days_since_last,
                    freshness_tier=tier_last,
                    task="ALL",
                    dimension="signal_quality",
                    name_zh="历史采集与配合度操作先验",
                    change_status="operational_hint",
                    summary_zh=" ".join(op_hints),
                )
            )

        if days_since_last > self.aging_max_days:
            stale_visits_referenced.add(
                f"{latest_prior.visit_id}({latest_prior.visit_date},{days_since_last}天前)"
            )

        # Hard memory trust & isolation guardrails
        guardrails.insert(
            0,
            "MEMORY_NAMESPACE_ISOLATION: 历史记忆证据必须严格引用 [M-xx] 编号并注明日期/间隔天数，严禁将历史记录混写为本次实测 [E-xx]，严禁编造不存在的 [M-xx]。",
        )
        if stale_visits_referenced:
            guardrails.append(
                f"MEMORY_STALE_ABSTENTION: 以下历史记录距今已超过 {self.aging_max_days} 天（stale）：{sorted(stale_visits_referenced)}。"
                "严禁将其作为当前能力基线或短期疗效依据，必须在报告中明确声明“时间跨度超过半年，受自然发育影响仅供参考”。"
            )
        if followup_pack:
            guardrails.append(
                "MEMORY_PROGRESSIVE_GUIDANCE: 存在上次评估的干预随访记录，本次康复与家庭建议须先简要回应上次重点维度的变化，并给出进阶或调整后的差异化建议，避免机械复读。"
            )

        ctx = ChildMemoryContext(
            child_uid=child_uid,
            current_visit_date=current_visit_date,
            prior_visit_count=len(prior_visits),
            latest_prior_visit_date=latest_prior.visit_date,
            days_since_last_visit=days_since_last,
            freshness_policy={
                "fresh_max_days": self.fresh_max_days,
                "aging_max_days": self.aging_max_days,
            },
            cross_visit_stitching=stitching,
            longitudinal_dimension_deltas=longitudinal_deltas,
            qc_cross_check_notes=qc_cross_notes,
            intervention_followup=followup_pack,
            operational_prep_hints=op_hints,
            memory_items=memory_items,
            memory_guardrails=guardrails,
        )
        return ctx.model_dump()
