"""Markdown renderer for Dual-View DraftReport with embedded diagnostic plot references and PubMed bibliography."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.agents.schemas import DraftReport


def render_draft_report_markdown(
    draft: DraftReport,
    evidence_bundle: dict[str, Any],
    plot_dir_rel: str | None = None,
) -> str:
    """Render a DraftReport into a clean, readable Markdown document (Professional + Parent views)."""
    meta = evidence_bundle["case_metadata"]
    sq = evidence_bundle["signal_quality"]
    pro = draft.professional_view
    par = draft.parent_view

    lines: list[str] = [
        f"# {pro.title}",
        "",
        f"> **匿名案例编号**：`{draft.case_id}` ｜ **完成任务**：`{', '.join(draft.completed_tasks)}` ｜ **采集时长**：{meta['duration_sec']} s ｜ **信号可靠度**：`{sq['reliability_grade']}`（{sq['overall_quality_score']}/100） ｜ **生成模型**：`{draft.model_used}`",
        "",
        "---",
        "",
        "## 第一部分：专业评估视图（供康复师 / 研究者参考）",
        "",
        "### 1. 综合摘要",
        pro.executive_summary_zh,
        "",
        "### 2. 信号质量与评估边界声明",
        pro.signal_quality_and_scope_statement_zh,
        "",
        "### 3. 各激活维度双模态详细分析",
        "",
    ]

    for idx, sec in enumerate(pro.dimension_sections, start=1):
        lines.extend(
            [
                f"#### 3.{idx} {sec.dimension_name_zh}（置信度：`{sec.confidence_level}` ｜ 跨模态状态：`{sec.cross_modal_status}`）",
                f"- **量化摘要**：{sec.quantitative_summary_zh}",
                f"- **神经-行为综合解读**：{sec.neuro_behavior_interpretation_zh}",
                f"- **绑定数值证据**：`{', '.join(sec.cited_evidence_ids) if sec.cited_evidence_ids else '无'}` ｜ **绑定文献依据**：`{', '.join(sec.cited_ref_ids) if sec.cited_ref_ids else '无'}`",
                "",
            ]
        )

    if pro.cross_task_comparison_zh:
        lines.extend(
            [
                "### 3.B 跨任务难度适应性与个体基线校准分析",
                pro.cross_task_comparison_zh,
                "",
            ]
        )

    if getattr(pro, "intra_session_dynamics_zh", ""):
        lines.extend(
            [
                "### 3.C 同次评估多局重复游玩动态分析（质量救援 / 试次池化 / 热身与疲劳）",
                pro.intra_session_dynamics_zh,
                "",
            ]
        )

    if getattr(pro, "longitudinal_comparison_zh", ""):
        lines.extend(
            [
                "### 3.D 跨次纵向轨迹与儿童历史记忆对比分析",
                pro.longitudinal_comparison_zh,
                "",
            ]
        )

    lines.extend(
        [
            "### 4. 未采集维度与拒答指标说明",
            pro.inactive_or_abstained_disclosure_zh,
            "",
            "### 5. 康复与后续评估建议",
        ]
    )
    for rec in pro.rehabilitation_recommendations_zh:
        lines.append(f"- {rec}")

    if plot_dir_rel:
        cid = draft.case_id
        lines.extend(
            [
                "",
                "### 6. 诊断可视化图谱",
                f"- 实时注意投入与信号质量曲线：`{plot_dir_rel}/{cid}_realtime_attention.png`",
                f"- 双模态指标与 TD 常模对比图：`{plot_dir_rel}/{cid}_normative_zscore.png`",
                f"- 刺激锁时顶区 ERP (P300)：`{plot_dir_rel}/{cid}_parietal_erp.png`",
                f"- 任务态相对频带功率脑地形图：`{plot_dir_rel}/{cid}_band_topomaps.png`",
            ]
        )

    lines.extend(
        [
            "",
            f"> **免责声明**：{pro.non_diagnostic_disclaimer_zh}",
            "",
            "---",
            "",
            f"## 第二部分：{par.title}（供家长阅读）",
            "",
            par.warm_overview_zh,
            "",
            "### 孩子本次表现出的亮点",
        ]
    )
    for s in par.child_strengths_zh:
        lines.append(f"- {s}")

    lines.extend(["", "### 接下来可以温和关注的方向"])
    for g in par.gentle_focus_areas_zh:
        lines.append(f"- {g}")

    lines.extend(["", "### 日常家庭互动小建议"])
    for tip in par.home_activity_tips_zh:
        lines.append(f"- {tip}")

    lines.extend(["", f"> {par.parent_friendly_note_zh}", "", "---", "", "## 附：可追溯参考文献与指引列表", ""])
    if draft.reference_bibliography:
        lines.append("| 引用编号 | 类型 | 标题 | 出处 / DOI |")
        lines.append("|---|---|---|---|")
        for ref in draft.reference_bibliography:
            src_zh = "PubMed 学术文献" if ref.source_type == "pubmed_literature" else "家庭康复指引"
            lines.append(f"| `{ref.ref_id}` | {src_zh} | {ref.title} | {ref.citation_meta} |")
    else:
        lines.append("_暂无外部引用_")

    lines.append("")
    return "\n".join(lines)


def save_markdown_report(md_text: str, out_path: str | Path) -> None:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(md_text, encoding="utf-8")
