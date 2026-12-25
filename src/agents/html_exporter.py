"""Self-contained interactive HTML report exporter with clickable [E-xx]/[Ref-xx] popovers and print-to-PDF CSS."""

from __future__ import annotations

import base64
import html
import json
import re
from pathlib import Path
from typing import Any

from src.agents.parent_sanitizer import sanitize_parent_text
from src.agents.schemas import DraftReport


def _img_to_data_uri(img_path: str | Path) -> str | None:
    p = Path(img_path)
    if not p.exists():
        return None
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def _linkify_citations(text: str) -> str:
    """Convert inline [E-xx], [M-xx], and [Ref-xxx] markers into interactive clickable badges."""
    escaped = html.escape(text)
    escaped = re.sub(
        r"\[(E-\d+)\]",
        r'<button type="button" class="cite-chip cite-ev" data-cite="\1">[\1]</button>',
        escaped,
    )
    escaped = re.sub(
        r"\[(M-\d+)\]",
        r'<button type="button" class="cite-chip cite-mem" data-cite="\1">[\1]</button>',
        escaped,
    )
    escaped = re.sub(
        r"\[(Ref-[A-Za-z0-9_\-]+)\]",
        r'<button type="button" class="cite-chip cite-ref" data-cite="\1">[\1]</button>',
        escaped,
    )
    return escaped


def export_interactive_html_report(
    draft: DraftReport,
    evidence_bundle: dict[str, Any],
    plot_paths: dict[str, str] | None = None,
    verification_result: dict[str, Any] | None = None,
) -> str:
    """Render a standalone interactive HTML document (supports browser Print -> Save as PDF)."""
    meta = evidence_bundle["case_metadata"]
    sq = evidence_bundle["signal_quality"]
    pro = draft.professional_view
    par = draft.parent_view

    # Build lookup dictionary for clickable provenance modal/drawer
    ev_lookup: dict[str, Any] = {}
    for it in evidence_bundle.get("evidence_items", []):
        ev_lookup[it["evidence_id"]] = {
            "type": "evidence",
            "id": it["evidence_id"],
            "title": it["name_zh"],
            "modality": it["modality"],
            "dimension": it["dimension"],
            "value": it["value"],
            "unit": it["unit"],
            "confidence": it["confidence"],
            "confidence_reason": it["confidence_reason"],
            "normative": it.get("normative", {}),
        }
    for ref in draft.reference_bibliography:
        ev_lookup[ref.ref_id] = {
            "type": "reference",
            "id": ref.ref_id,
            "source_type": ref.source_type,
            "title": ref.title,
            "citation_meta": ref.citation_meta,
            "summary": ref.key_evidence_summary,
        }
    mem_ctx = evidence_bundle.get("memory_context") or {}
    for mem in mem_ctx.get("memory_items", []):
        ev_lookup[mem["memory_id"]] = {
            "type": "memory",
            "id": mem["memory_id"],
            "title": mem["name_zh"],
            "memory_type": mem["memory_type"],
            "source_visit_id": mem["source_visit_id"],
            "source_visit_date": mem["source_visit_date"],
            "days_ago": mem["days_ago"],
            "freshness_tier": mem["freshness_tier"],
            "prior_value": mem.get("prior_value"),
            "current_value": mem.get("current_value"),
            "delta_value": mem.get("delta_value"),
            "change_status": mem.get("change_status", ""),
            "summary": mem["summary_zh"],
        }

    # Build dimension cards HTML
    dim_cards_html: list[str] = []
    for idx, sec in enumerate(pro.dimension_sections, start=1):
        conf_cls = f"badge-{sec.confidence_level}"
        ev_chips = " ".join(_linkify_citations(f"[{e}]") for e in sec.cited_evidence_ids)
        ref_chips = " ".join(_linkify_citations(f"[{r}]") for r in sec.cited_ref_ids)
        dim_cards_html.append(
            f"""
            <div class="dim-card">
              <div class="dim-header">
                <h3>3.{idx} {html.escape(sec.dimension_name_zh)}</h3>
                <div class="dim-badges">
                  <span class="badge {conf_cls}">置信度: {html.escape(sec.confidence_level)}</span>
                  <span class="badge badge-neutral">跨模态: {html.escape(sec.cross_modal_status)}</span>
                </div>
              </div>
              <p><strong>量化摘要：</strong>{_linkify_citations(sec.quantitative_summary_zh)}</p>
              <p><strong>神经-行为综合解读：</strong>{_linkify_citations(sec.neuro_behavior_interpretation_zh)}</p>
              <div class="chip-row">
                <span class="chip-label">数值证据：</span>{ev_chips or '<span class="muted">无</span>'}
                &nbsp;&nbsp;|&nbsp;&nbsp;
                <span class="chip-label">文献依据：</span>{ref_chips or '<span class="muted">无</span>'}
              </div>
            </div>
            """
        )

    cross_task_html = ""
    if getattr(pro, "cross_task_comparison_zh", ""):
        cross_task_html += f"""
        <div class="section-box">
          <h2>跨任务难度适应性与个体基线校准</h2>
          <p>{_linkify_citations(pro.cross_task_comparison_zh)}</p>
        </div>
        """
    if getattr(pro, "intra_session_dynamics_zh", ""):
        cross_task_html += f"""
        <div class="section-box">
          <h2>同次评估多局重复游玩动态分析</h2>
          <p>{_linkify_citations(pro.intra_session_dynamics_zh)}</p>
        </div>
        """
    if getattr(pro, "longitudinal_comparison_zh", ""):
        cross_task_html += f"""
        <div class="section-box">
          <h2>跨次纵向轨迹与历史记忆对比（[M-xx] 可点击溯源）</h2>
          <p>{_linkify_citations(pro.longitudinal_comparison_zh)}</p>
        </div>
        """

    # Embed diagnostic plots as base64 data URIs
    plots_html = ""
    if plot_paths:
        plot_titles = {
            "realtime_attention": "实时注意投入与信号质量曲线",
            "normative_zscore": "双模态指标与 TD 常模对比图",
            "parietal_erp": "刺激锁时顶区 ERP (P300)",
            "band_topomaps": "任务态相对频带功率脑地形图",
        }
        items_html: list[str] = []
        for pkey, ptitle in plot_titles.items():
            uri = _img_to_data_uri(plot_paths[pkey]) if pkey in plot_paths else None
            if uri:
                items_html.append(
                    f'<figure class="plot-card"><img src="{uri}" alt="{html.escape(ptitle)}"/><figcaption>{html.escape(ptitle)}</figcaption></figure>'
                )
        if items_html:
            plots_html = f'<div class="section-box"><h2>诊断可视化图谱</h2><div class="plot-grid">{"".join(items_html)}</div></div>'

    # Optional Work Point 2 verification trust badge (with 3-Way Clinical Triage support)
    trust_banner = ""
    if verification_result:
        ts = verification_result.get("trust_scores", {})
        vmeta = verification_result.get("verifier_metadata") or {}
        overall = round(float(ts.get("overall_trust_score", 0.0)) * 100, 1)
        passed = verification_result.get("passed", False)
        triage = str(vmeta.get("triage_decision") or ("PASS" if passed else "AUTO_REVISE"))
        triage_label = {
            "PASS": "✅ PASS · 自动放行",
            "AUTO_REVISE": "🛠️ AUTO_REVISE · 需定向自修正",
            "ESCALATE_HUMAN": "🚨 ESCALATE_HUMAN · 升级临床人工复核",
        }.get(triage, triage)
        risk_str = (
            f" ｜ 校准风险值：<strong>{float(vmeta['calibrated_risk_score']):.3f}</strong>"
            if vmeta.get("calibrated_risk_score") is not None
            else ""
        )
        banner_cls = "trust-pass" if triage == "PASS" else "trust-warn"
        trust_banner = f"""
        <div class="trust-banner {banner_cls}">
          <strong>工作点二可信核验状态：</strong><strong>{html.escape(triage_label)}</strong>
          （模式：<code>{html.escape(str(vmeta.get('mode', 'B2')))}</code>）
          ｜ 综合可信分：<strong>{overall}%</strong>{risk_str}
          （数值事实 {round(float(ts.get('numerical_faithfulness', 0))*100,1)}% · 引用覆盖 {round(float(ts.get('citation_coverage', 0))*100,1)}% · 不确定性校准 {round(float(ts.get('uncertainty_and_cross_modal_calibration', 0))*100,1)}% · 临床合规 {round(float(ts.get('clinical_safety_compliance', 0))*100,1)}%）
        </div>
        """

    rehab_lis = "".join(f"<li>{_linkify_citations(r)}</li>" for r in pro.rehabilitation_recommendations_zh)
    # Parent view must NEVER expose [E-xx]/[M-xx]/[Ref-xx] developer codes or EEG jargon
    strength_lis = "".join(f"<li>{html.escape(sanitize_parent_text(s))}</li>" for s in par.child_strengths_zh)
    focus_lis = "".join(f"<li>{html.escape(sanitize_parent_text(g))}</li>" for g in par.gentle_focus_areas_zh)
    tip_lis = "".join(f"<li>{html.escape(sanitize_parent_text(t))}</li>" for t in par.home_activity_tips_zh)

    pubmed_refs = [r for r in draft.reference_bibliography if r.source_type == "pubmed_literature"]
    home_refs = [r for r in draft.reference_bibliography if r.source_type != "pubmed_literature"]

    pubmed_rows = "".join(
        f"<tr><td><code>{html.escape(r.ref_id)}</code></td>"
        f"<td>{html.escape(r.title)}</td><td>{html.escape(r.citation_meta)}</td></tr>"
        for r in pubmed_refs
    )
    home_rows = "".join(
        f"<tr><td><code>{html.escape(r.ref_id)}</code></td>"
        f"<td>{html.escape(r.title)}</td>"
        f"<td>{html.escape(r.citation_meta.replace('儿童发展与家庭康复通用指引', '系统内置家庭陪伴模板'))}</td></tr>"
        for r in home_refs
    )

    pubmed_section_html = (
        f"""<div class="section-box" style="margin-top:16px;">
      <h2>附 1：循证医学参考文献（PubMed 同行评议文献）</h2>
      <table><thead><tr><th style="width:170px;">引用编号</th><th>文献标题</th><th style="width:320px;">期刊 / 年份 / DOI</th></tr></thead><tbody>{pubmed_rows}</tbody></table>
    </div>"""
        if pubmed_refs
        else """<div class="section-box" style="margin-top:16px;">
      <h2>附 1：循证医学参考文献（PubMed 同行评议文献）</h2>
      <p style="color:var(--muted);margin:0;">本次报告未引用外部 PubMed 学术文献。</p>
    </div>"""
    )

    home_section_html = (
        f"""<div class="section-box" style="margin-top:14px;">
      <h2>附 2：配套家庭互动参考策略（系统内置陪伴模板，非临床诊疗处方）</h2>
      <table><thead><tr><th style="width:170px;">策略编号</th><th>主题</th><th style="width:320px;">适用维度与来源说明</th></tr></thead><tbody>{home_rows}</tbody></table>
    </div>"""
        if home_refs
        else ""
    )

    lookup_json = json.dumps(ev_lookup, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>{html.escape(pro.title)} - {html.escape(draft.case_id)}</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #64748b;
    --primary: #2563eb; --accent: #0d9488; --border: #e2e8f0;
  }}
  body {{ font-family: "Microsoft YaHei", "PingFang SC", sans-serif; background: var(--bg); color: var(--text); margin: 0; padding: 24px; line-height: 1.65; }}
  .container {{ max-width: 1080px; margin: 0 auto; }}
  .hero {{ background: linear-gradient(135deg, #1e3a8a, #2563eb); color: #fff; padding: 24px 28px; border-radius: 14px; margin-bottom: 18px; }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  .meta-bar {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; opacity: 0.94; }}
  .toolbar {{ display: flex; justify-content: space-between; align-items: center; margin-bottom: 16px; gap: 12px; flex-wrap: wrap; }}
  .tabs button {{ padding: 8px 18px; border-radius: 8px; border: 1px solid var(--border); background: #fff; cursor: pointer; font-weight: 600; margin-right: 6px; }}
  .tabs button.active {{ background: var(--primary); color: #fff; border-color: var(--primary); }}
  .print-btn {{ padding: 8px 16px; border-radius: 8px; border: none; background: var(--accent); color: #fff; cursor: pointer; font-weight: 600; }}
  .section-box, .dim-card {{ background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px 22px; margin-bottom: 14px; }}
  .section-box h2 {{ margin: 0 0 10px 0; font-size: 17px; color: #1e3a8a; border-left: 4px solid var(--primary); padding-left: 10px; }}
  .dim-header {{ display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 8px; margin-bottom: 8px; }}
  .dim-header h3 {{ margin: 0; font-size: 15.5px; color: #0f172a; }}
  .badge {{ display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; }}
  .badge-high {{ background: #dcfce7; color: #166534; }}
  .badge-moderate {{ background: #fef9c3; color: #854d0e; }}
  .badge-low {{ background: #fee2e2; color: #991b1b; }}
  .badge-neutral {{ background: #e0f2fe; color: #075985; }}
  .cite-chip {{ display: inline; border: none; border-radius: 5px; padding: 1px 6px; font-size: 12px; font-family: Consolas, monospace; cursor: pointer; margin: 0 2px; }}
  .cite-ev {{ background: #eff6ff; color: #1d4ed8; border: 1px solid #bfdbfe; }}
  .cite-mem {{ background: #f5f3ff; color: #6d28d9; border: 1px solid #ddd6fe; }}
  .cite-ref {{ background: #f0fdfa; color: #0f766e; border: 1px solid #99f6e4; }}
  .cite-chip:hover {{ filter: brightness(0.93); }}
  .chip-row {{ font-size: 12.5px; color: var(--muted); margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--border); }}
  .disclaimer {{ background: #fffbeb; border-left: 4px solid #f59e0b; padding: 12px 16px; border-radius: 8px; font-size: 13.5px; }}
  .trust-banner {{ padding: 12px 18px; border-radius: 10px; margin-bottom: 14px; font-size: 13.5px; }}
  .trust-pass {{ background: #ecfdf5; border: 1px solid #6ee7b7; color: #065f46; }}
  .trust-warn {{ background: #fef2f2; border: 1px solid #fca5a5; color: #991b1b; }}
  .plot-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 14px; }}
  .plot-card {{ margin: 0; border: 1px solid var(--border); border-radius: 10px; padding: 10px; background: #fff; text-align: center; }}
  .plot-card img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  .plot-card figcaption {{ font-size: 12.5px; color: var(--muted); margin-top: 6px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ border: 1px solid var(--border); padding: 8px 10px; text-align: left; }}
  th {{ background: #f1f5f9; }}
  .parent-box {{ background: #f0fdf4; border: 1px solid #bbf7d0; border-radius: 12px; padding: 20px 24px; margin-bottom: 14px; }}
  .hidden {{ display: none; }}
  #inspector {{ position: fixed; right: 20px; bottom: 20px; width: 380px; max-width: 92vw; background: #0f172a; color: #f8fafc; border-radius: 12px; padding: 16px 18px; box-shadow: 0 12px 32px rgba(15,23,42,0.35); z-index: 999; display: none; font-size: 13px; }}
  #inspector h4 {{ margin: 0 0 6px 0; color: #93c5fd; font-size: 14px; }}
  #inspector .close-btn {{ float: right; background: none; border: none; color: #cbd5e1; cursor: pointer; font-size: 16px; }}
  @media print {{
    body {{ background: #fff; padding: 0; }}
    .toolbar, #inspector {{ display: none !important; }}
    #view-pro, #view-parent {{ display: block !important; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>{html.escape(pro.title)}</h1>
    <div class="meta-bar">
      <span>匿名编号: <strong>{html.escape(draft.case_id)}</strong></span>
      <span>完成任务: <strong>{html.escape(', '.join(draft.completed_tasks))}</strong></span>
      <span>采集时长: <strong>{meta['duration_sec']} s</strong></span>
      <span>信号可靠度: <strong>{html.escape(sq['reliability_grade'])} ({sq['overall_quality_score']}/100)</strong></span>
      <span>生成模型: <strong>{html.escape(draft.model_used)}</strong></span>
    </div>
  </div>
  {trust_banner}
  <div class="toolbar">
    <div class="tabs">
      <button id="btn-pro" class="active" onclick="switchView('pro')">专业评估视图（康复师/研究者）</button>
      <button id="btn-parent" onclick="switchView('parent')">家长通俗视图（家庭支持）</button>
      <button id="btn-both" onclick="switchView('both')">双视图同屏</button>
    </div>
    <button class="print-btn" onclick="window.print()">打印 / 导出 PDF</button>
  </div>

  <div id="view-pro">
    <div class="section-box"><h2>1. 综合摘要</h2><p>{_linkify_citations(pro.executive_summary_zh)}</p></div>
    <div class="section-box"><h2>2. 信号质量与评估边界声明</h2><p>{_linkify_citations(pro.signal_quality_and_scope_statement_zh)}</p></div>
    <div class="section-box"><h2>3. 各激活维度双模态详细分析（点击任意 [E-xx] / [Ref-xx] 可溯源）</h2>{"".join(dim_cards_html)}</div>
    {cross_task_html}
    <div class="section-box"><h2>4. 未采集维度与拒答指标说明</h2><p>{_linkify_citations(pro.inactive_or_abstained_disclosure_zh)}</p></div>
    <div class="section-box"><h2>5. 康复与后续评估建议</h2><ul>{rehab_lis}</ul></div>
    {plots_html}
    <div class="disclaimer"><strong>非诊断声明：</strong>{html.escape(pro.non_diagnostic_disclaimer_zh)}</div>
  </div>

  <div id="view-parent" class="hidden" style="margin-top:16px;">
    <div class="parent-box">
      <h2 style="color:#166534;margin-top:0;">{html.escape(sanitize_parent_text(par.title))}</h2>
      <p>{html.escape(sanitize_parent_text(par.warm_overview_zh))}</p>
      <h3>孩子本次表现出的亮点</h3><ul>{strength_lis}</ul>
      <h3>接下来可以温和关注的方向</h3><ul>{focus_lis}</ul>
      <h3>日常家庭互动小建议</h3><ul>{tip_lis}</ul>
      <p style="color:#475569;font-size:13px;border-top:1px solid #bbf7d0;padding-top:10px;">{html.escape(sanitize_parent_text(par.parent_friendly_note_zh))}</p>
    </div>
  </div>

  <div id="bib-section">
    {pubmed_section_html}
    {home_section_html}
  </div>
</div>

<div id="inspector">
  <button class="close-btn" onclick="document.getElementById('inspector').style.display='none'">&times;</button>
  <h4 id="ins-title"></h4>
  <div id="ins-body"></div>
</div>

<script>
const EVIDENCE_MAP = {lookup_json};
function switchView(mode) {{
  document.getElementById('view-pro').classList.toggle('hidden', mode === 'parent');
  document.getElementById('view-parent').classList.toggle('hidden', mode === 'pro');
  var bib = document.getElementById('bib-section');
  if (bib) {{ bib.classList.toggle('hidden', mode === 'parent'); }}
  ['pro','parent','both'].forEach(m => document.getElementById('btn-' + m).classList.toggle('active', m === mode));
}}
document.addEventListener('click', (e) => {{
  const btn = e.target.closest('.cite-chip');
  if (!btn) return;
  const key = btn.getAttribute('data-cite');
  const item = EVIDENCE_MAP[key];
  const box = document.getElementById('inspector');
  if (!item) return;
  document.getElementById('ins-title').textContent = '[' + item.id + '] ' + item.title;
  if (item.type === 'evidence') {{
    const n = item.normative || {{}};
    const ref = n.td_reference ? ('中位数 ' + n.td_reference.median + ', IQR ' + JSON.stringify(n.td_reference.iqr_range)) : '无常模对照';
    document.getElementById('ins-body').innerHTML =
      '<p><strong>实测值：</strong>' + item.value + ' ' + item.unit + ' (' + item.modality + ')</p>' +
      '<p><strong>TD 常模参考：</strong>' + ref + '</p>' +
      '<p><strong>稳健 Z / 百分位：</strong>Z=' + n.robust_z + ', 百分位=' + n.percentile_est + '%, 状态=' + n.status + '</p>' +
      '<p><strong>置信度：</strong>' + item.confidence + ' (' + item.confidence_reason + ')</p>';
  }} else if (item.type === 'memory') {{
    document.getElementById('ins-body').innerHTML =
      '<p><strong>历史来访：</strong>' + item.source_visit_date + ' (' + item.source_visit_id + '，距今 ' + item.days_ago + ' 天)</p>' +
      '<p><strong>时效门控等级：</strong>' + item.freshness_tier + ' ｜ <strong>状态：</strong>' + item.change_status + '</p>' +
      '<p><strong>历史→本次变化：</strong>' + item.prior_value + ' → ' + item.current_value + ' (Δ=' + item.delta_value + ')</p>' +
      '<p><strong>纵向记忆摘要：</strong>' + item.summary + '</p>';
  }} else {{
    document.getElementById('ins-body').innerHTML =
      '<p><strong>出处：</strong>' + item.citation_meta + '</p>' +
      '<p><strong>摘要依据：</strong>' + item.summary + '</p>';
  }}
  box.style.display = 'block';
}});
</script>
</body>
</html>"""
