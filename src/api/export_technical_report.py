"""Generate standalone self-contained HTML and PDF technical progress report (zero external links/code dependency)."""

from __future__ import annotations

import base64
import html
import json
import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
FIGS_DIR = PROJECT_ROOT / "outputs" / "phase6" / "figures"
P1_PLOTS_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases" / "plots"
P2_REPORTS_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
OUT_DIR = PROJECT_ROOT / "docs"


def _b64_img(path: Path) -> str:
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{data}"


def _build_architecture_svg() -> str:
    return """
<svg viewBox="0 0 980 515" xmlns="http://www.w3.org/2000/svg" style="width:100%;height:auto;display:block;margin:8px 0;">
  <defs>
    <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#475569"/>
    </marker>
    <marker id="arrow-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
      <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626"/>
    </marker>
  </defs>

  <!-- Layer 1 -->
  <rect x="14" y="10" width="952" height="74" rx="10" fill="#EFF6FF" stroke="#93C5FD" stroke-width="1.5"/>
  <text x="28" y="30" font-size="12.5" font-weight="700" fill="#1E3A8A">1. 数据接入与可插拔范式层（任意新受试儿童 / Rest · R1 · R2 · R3 任意子集）</text>
  <rect x="28" y="40" width="290" height="34" rx="6" fill="#FFFFFF" stroke="#60A5FA"/>
  <text x="173" y="61" text-anchor="middle" font-size="11.5" fill="#0F172A">300 Hz EDF 实时流仿真 / 真机抽象接口</text>
  <rect x="342" y="40" width="295" height="34" rx="6" fill="#FFFFFF" stroke="#60A5FA"/>
  <text x="489" y="61" text-anchor="middle" font-size="11.5" fill="#0F172A">统一多格式加载器 (.edf + 连续/分段 .set)</text>
  <rect x="661" y="40" width="291" height="34" rx="6" fill="#FFFFFF" stroke="#60A5FA"/>
  <text x="806" y="61" text-anchor="middle" font-size="11.5" fill="#0F172A">动态范式注册中心 ParadigmRegistry</text>

  <!-- Layer 2 -->
  <rect x="14" y="102" width="952" height="92" rx="10" fill="#F0FDF4" stroke="#86EFAC" stroke-width="1.5"/>
  <text x="28" y="122" font-size="12.5" font-weight="700" fill="#166534">2. 本地确定性双速计算与脱敏层（100% 本地执行，原始脑电与身份零外泄）</text>
  <rect x="28" y="132" width="215" height="50" rx="6" fill="#FFFFFF" stroke="#4ADE80"/>
  <text x="135" y="152" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0F172A">快路径实时流处理</text>
  <text x="135" y="170" text-anchor="middle" font-size="10.2" fill="#475569">因果滤波/坏导/注意曲线 (P95 2.18ms)</text>

  <rect x="259" y="132" width="225" height="50" rx="6" fill="#FFFFFF" stroke="#4ADE80"/>
  <text x="371" y="152" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0F172A">慢路径 EEG + 行为解析</text>
  <text x="371" y="170" text-anchor="middle" font-size="10.2" fill="#475569">P300/TBR/ERD/dwPLI + 按键配对 (0.72s)</text>

  <rect x="500" y="132" width="215" height="50" rx="6" fill="#FFFFFF" stroke="#4ADE80"/>
  <text x="607" y="152" text-anchor="middle" font-size="11.5" font-weight="600" fill="#0F172A">任务独立 TD 常模与融合</text>
  <text x="607" y="170" text-anchor="middle" font-size="10.2" fill="#475569">R3(32项)/R2(24项) + 静息基线校准</text>

  <rect x="731" y="132" width="221" height="50" rx="6" fill="#DCFCE7" stroke="#22C55E" stroke-width="1.3"/>
  <text x="841" y="152" text-anchor="middle" font-size="11.5" font-weight="700" fill="#14532D">脱敏 Evidence JSON</text>
  <text x="841" y="170" text-anchor="middle" font-size="10.2" fill="#166534">唯一编号 [E-01..E-N] + 硬门控</text>

  <line x1="243" y1="157" x2="257" y2="157" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="484" y1="157" x2="498" y2="157" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="715" y1="157" x2="729" y2="157" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Layer 3 -->
  <rect x="14" y="214" width="952" height="96" rx="10" fill="#FEFCE8" stroke="#FDE047" stroke-width="1.5"/>
  <text x="28" y="234" font-size="12.5" font-weight="700" fill="#854D0E">3. 工作点一：范式感知 4-Agent 协作生成与混合循证 RAG（DeepSeek API / 可一键切换本地模型）</text>

  <rect x="28" y="245" width="210" height="54" rx="6" fill="#FFFFFF" stroke="#FACC15"/>
  <text x="133" y="266" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">Agent 1 · QC &amp; Scope</text>
  <text x="133" y="284" text-anchor="middle" font-size="10.2" fill="#475569">质量分级 · 试次门控 · 维度拒答</text>

  <rect x="256" y="245" width="210" height="54" rx="6" fill="#FFFFFF" stroke="#FACC15"/>
  <text x="361" y="266" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">Agent 2 · Analysis</text>
  <text x="361" y="284" text-anchor="middle" font-size="10.2" fill="#475569">双模态归因 · 跨模态初检 · Query</text>

  <rect x="484" y="245" width="225" height="54" rx="6" fill="#FFFFFF" stroke="#FACC15"/>
  <text x="596" y="266" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">Agent 3 · Hybrid RAG</text>
  <text x="596" y="284" text-anchor="middle" font-size="10.2" fill="#475569">噪声过滤+BM25/BGE+RRF+精排 (1135篇)</text>

  <rect x="727" y="245" width="225" height="54" rx="6" fill="#FEF9C3" stroke="#CA8A04" stroke-width="1.3"/>
  <text x="839" y="266" text-anchor="middle" font-size="11.5" font-weight="700" fill="#713F12">Agent 4 · Dual-View Writer</text>
  <text x="839" y="284" text-anchor="middle" font-size="10.2" fill="#854D0E">强绑定 [E-xx]/[Ref-xx] 专业+家长双视图</text>

  <line x1="238" y1="272" x2="254" y2="272" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="466" y1="272" x2="482" y2="272" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="709" y1="272" x2="725" y2="272" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Layer 4 -->
  <rect x="14" y="330" width="952" height="84" rx="10" fill="#FFF1F2" stroke="#FDA4AF" stroke-width="1.5"/>
  <text x="28" y="350" font-size="12.5" font-weight="700" fill="#9F1239">4. 工作点二：独立可信核验与闭环修订层（Trust Verifier · 冻结 Schema 解耦）</text>

  <rect x="28" y="360" width="590" height="44" rx="6" fill="#FFFFFF" stroke="#FB7185"/>
  <text x="323" y="379" text-anchor="middle" font-size="11.5" font-weight="700" fill="#0F172A">Agent 5 · Trust Verifier（B0 基础规则 / B1 维度×模态 / B2 单条主张级）</text>
  <text x="323" y="396" text-anchor="middle" font-size="10.2" fill="#475569">数值/方向核查 · 引文真伪与反查 · 跨模态一致性 · 低质过自信 · 临床安全与范围越界</text>

  <rect x="642" y="360" width="310" height="44" rx="6" fill="#FFE4E6" stroke="#E11D48"/>
  <text x="797" y="379" text-anchor="middle" font-size="11.5" font-weight="700" fill="#881337">VerificationResult 输出</text>
  <text x="797" y="396" text-anchor="middle" font-size="10.2" fill="#9F1239">四维可信分 + 缺陷清单 + 结构化 Critique</text>

  <line x1="618" y1="382" x2="640" y2="382" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>

  <!-- Layer 5 -->
  <rect x="14" y="434" width="952" height="68" rx="10" fill="#F8FAFC" stroke="#94A3B8" stroke-width="1.5"/>
  <text x="28" y="454" font-size="12.5" font-weight="700" fill="#1E293B">5. 交互式临床工作台与离线报告交付层</text>
  <rect x="28" y="463" width="300" height="30" rx="6" fill="#FFFFFF" stroke="#64748B"/>
  <text x="178" y="482" text-anchor="middle" font-size="11" fill="#0F172A">Streamlit 四标签页 5-Agent 实时工作台</text>
  <rect x="348" y="463" width="290" height="30" rx="6" fill="#FFFFFF" stroke="#64748B"/>
  <text x="493" y="482" text-anchor="middle" font-size="11" fill="#0F172A">FastAPI REST 服务 (/analyze · /generate · /verify)</text>
  <rect x="658" y="463" width="294" height="30" rx="6" fill="#FFFFFF" stroke="#64748B"/>
  <text x="805" y="482" text-anchor="middle" font-size="11" fill="#0F172A">离线可点击溯源双视图 HTML / PDF 报告</text>

  <!-- Vertical connectors -->
  <line x1="490" y1="84" x2="490" y2="100" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
  <line x1="841" y1="182" x2="841" y2="202" stroke="#475569" stroke-width="1.5"/>
  <line x1="841" y1="202" x2="133" y2="202" stroke="#475569" stroke-width="1.5"/>
  <line x1="133" y1="202" x2="133" y2="243" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <line x1="839" y1="299" x2="839" y2="320" stroke="#475569" stroke-width="1.5"/>
  <line x1="839" y1="320" x2="323" y2="320" stroke="#475569" stroke-width="1.5"/>
  <line x1="323" y1="320" x2="323" y2="358" stroke="#475569" stroke-width="1.5" marker-end="url(#arrow)"/>
  <!-- Feedback loop arrow -->
  <path d="M 920 360 L 920 315 L 880 315 L 880 301" fill="none" stroke="#DC2626" stroke-width="1.6" stroke-dasharray="4,3" marker-end="url(#arrow-red)"/>
  <text x="900" y="328" text-anchor="middle" font-size="9.5" font-weight="600" fill="#DC2626">Critique 修订闭环</text>
  <!-- To Layer 5 -->
  <line x1="797" y1="404" x2="797" y2="432" stroke="#475569" stroke-width="1.8" marker-end="url(#arrow)"/>
</svg>
"""


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load real generated report excerpt from DEMO_HOLDOUT_ASD_01 so readers without code can see real output!
    asd_draft = json.loads((P2_REPORTS_DIR / "DEMO_HOLDOUT_ASD_01_draft_report.json").read_text(encoding="utf-8"))
    pro = asd_draft["professional_view"]
    par = asd_draft["parent_view"]
    sec_perc = pro["dimension_sections"][1]  # perceptual_efficiency (concordant_concern)
    sec_mot = pro["dimension_sections"][2]   # cognitive_motor_integration (discordant)

    img_fig1 = _b64_img(FIGS_DIR / "fig1_holdout_dimension_validity.png")
    img_fig1b = _b64_img(FIGS_DIR / "fig1b_modality_ablation.png")
    img_fig2 = _b64_img(FIGS_DIR / "fig2_eeg_behavior_corr_heatmap.png")
    img_fig3 = _b64_img(FIGS_DIR / "fig3_realtime_latency_benchmark.png")
    img_fig4 = _b64_img(FIGS_DIR / "fig4_rag_ablation_comparison.png")
    img_fig4b = _b64_img(FIGS_DIR / "fig4b_rag_independent_ir_metrics.png")
    img_fig5 = _b64_img(FIGS_DIR / "fig5_stress_and_baseline_comparison.png")
    img_fig5b = _b64_img(FIGS_DIR / "fig5b_fair_4tier_generation_ablation.png")
    img_demo_z = _b64_img(P1_PLOTS_DIR / "DEMO_HOLDOUT_ASD_01_normative_zscore.png")

    html_doc = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ASD 儿童游戏脑电实时评估与可信多 Agent 报告生成系统 — 技术进展与实测结果报告</title>
<style>
  :root {{
    --bg: #f8fafc; --card: #ffffff; --text: #0f172a; --muted: #475569;
    --primary: #1d4ed8; --accent: #0f766e; --border: #e2e8f0;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    font-family: "Microsoft YaHei", "PingFang SC", "Noto Sans SC", sans-serif;
    background: var(--bg); color: var(--text); margin: 0; padding: 24px 18px;
    line-height: 1.68; font-size: 14px;
  }}
  .page {{ max-width: 1020px; margin: 0 auto; }}
  .hero {{
    background: linear-gradient(135deg, #1e3a8a 0%, #1d4ed8 60%, #0f766e 100%);
    color: #fff; padding: 26px 30px; border-radius: 14px; margin-bottom: 18px;
    display: flex; justify-content: space-between; align-items: flex-start; gap: 16px;
  }}
  .hero h1 {{ margin: 0 0 8px 0; font-size: 22px; line-height: 1.35; }}
  .hero p {{ margin: 0; font-size: 13px; opacity: 0.93; }}
  .print-btn {{
    background: rgba(255,255,255,0.18); color: #fff; border: 1px solid rgba(255,255,255,0.45);
    padding: 8px 14px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 12.5px;
    white-space: nowrap;
  }}
  .print-btn:hover {{ background: rgba(255,255,255,0.28); }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 18px; }}
  .kpi {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; text-align: center;
  }}
  .kpi .num {{ font-size: 22px; font-weight: 800; color: var(--primary); }}
  .kpi .lbl {{ font-size: 12px; color: var(--muted); margin-top: 4px; }}
  .card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 12px;
    padding: 20px 24px; margin-bottom: 16px;
  }}
  h2 {{
    margin: 0 0 12px 0; font-size: 17px; color: #1e3a8a;
    border-left: 4px solid var(--primary); padding-left: 10px;
  }}
  h3 {{ margin: 16px 0 8px 0; font-size: 14.5px; color: #0f172a; }}
  ul, ol {{ margin: 6px 0 10px 0; padding-left: 20px; }}
  li {{ margin-bottom: 5px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 10px 0 14px 0; font-size: 12.8px; }}
  th, td {{ border: 1px solid var(--border); padding: 7px 10px; text-align: left; vertical-align: top; }}
  th {{ background: #f1f5f9; color: #1e293b; font-weight: 700; }}
  td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .badge {{
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 11.5px; font-weight: 600;
  }}
  .b-ok {{ background: #dcfce7; color: #166534; }}
  .b-wip {{ background: #fef9c3; color: #854d0e; }}
  .callout {{
    background: #eff6ff; border-left: 4px solid #2563eb; padding: 11px 15px;
    border-radius: 8px; margin: 10px 0; font-size: 13px;
  }}
  .callout-warn {{
    background: #fffbeb; border-left: 4px solid #d97706; padding: 11px 15px;
    border-radius: 8px; margin: 10px 0; font-size: 13px;
  }}
  figure {{
    margin: 14px 0; padding: 10px; border: 1px solid var(--border);
    border-radius: 10px; background: #fff; text-align: center; break-inside: avoid;
  }}
  figure img {{ max-width: 100%; height: auto; border-radius: 6px; }}
  figcaption {{ font-size: 12px; color: var(--muted); margin-top: 6px; }}
  .sample-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 10px; }}
  .sample-box {{
    background: #f8fafc; border: 1px solid var(--border); border-radius: 10px;
    padding: 14px 16px; font-size: 12.8px; break-inside: avoid;
  }}
  .sample-box h4 {{ margin: 0 0 8px 0; font-size: 13.5px; color: #1e3a8a; }}
  code {{ background: #f1f5f9; padding: 1px 5px; border-radius: 4px; font-family: Consolas, monospace; font-size: 12px; }}
  @media print {{
    body {{ background: #fff; padding: 0; font-size: 12.5px; }}
    .page {{ max-width: 100%; }}
    .print-btn {{ display: none; }}
    .card {{ border: 1px solid #cbd5e1; break-inside: avoid-page; page-break-inside: avoid; }}
    .hero {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
    .kpi, .callout, .callout-warn, th, .badge {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
  }}
</style>
</head>
<body>
<div class="page">

  <div class="hero">
    <div>
      <h1>ASD 儿童游戏脑电实时评估与可信多 Agent 报告生成系统<br/>技术进展与实测结果报告</h1>
      <p>独立离线阅读版（内嵌架构图、全部 300 DPI 实验图谱与真实双视图报告样例，无需依赖源代码环境）</p>
    </div>
    <button class="print-btn" onclick="window.print()">打印 / 另存为 PDF</button>
  </div>

  <div class="kpi-grid">
    <div class="kpi"><div class="num">AUC = 0.950</div><div class="lbl">R3 独立留出集认知-运动整合效度<br/>(p = 0.00083，严格零泄漏)</div></div>
    <div class="kpi"><div class="num">P95 = 2.18 ms</div><div class="lbl">300 Hz 实时流单包处理延迟<br/>(22,792 包，仅占预算 0.87%)</div></div>
    <div class="kpi"><div class="num">31.5% → 0.0%</div><div class="lbl">混合 RAG 无关文献噪声误召回率<br/>(28 临床案例，相关性 +34.1%)</div></div>
    <div class="kpi"><div class="num">30/30 + 53/53</div><div class="lbl">全链路自动化回归测试通过<br/>(主系统 + 核验基准全绿)</div></div>
  </div>

  <!-- Section 1 -->
  <div class="card">
    <h2>一、系统解决的核心问题</h2>
    <p>本项目面向孤独症谱系障碍（ASD）儿童基于分级交互式游戏范式（<code>Rest</code> 静息态、<code>R1</code> 粗大运动举手模仿、<code>R2</code> 精细运动黄金矿工、<code>R3</code> 认知-运动整合打地鼠）的多模态脑电-行为评估场景，系统性解决以下五类关键问题：</p>
    <ol>
      <li><strong>单模态评估片面与儿童采集伪迹干扰</strong>：仅靠主观量表无法揭示神经加工机制，而传统离线 EEG 分析往往脱离毫秒级游戏行为真值，且儿童头动、电极脱落与有效试次不足易导致指标失真。</li>
      <li><strong>固定全套范式强绑定问题</strong>：临床与实验现场难以要求每名儿童完成全套游戏；固定模板硬打分会对未采集维度造成无依据外推。</li>
      <li><strong>“边玩边收”实时监控与事后分析割裂</strong>：传统人工离线清洗难以在游戏过程中实时监测通道质量、注意投入和试次正确率。</li>
      <li><strong>大语言模型医疗辅助报告的幻觉与安全风险</strong>：单 LLM 直接读特征写报告易出现数值篡改、方向反转、编造文献、忽视低质信号仍下强结论、越界给出“确诊孤独症”等医疗诊断表述，以及专业版与家长版结论矛盾。</li>
      <li><strong>临床循证检索噪声与数据隐私合规</strong>：单阶段关键词检索易将无关的睡眠 EEG、癫痫主病或非 ASD 疾病文献误引入报告；同时，直接向云端发送原始脑电与身份信息存在隐私外泄风险。</li>
    </ol>
  </div>

  <!-- Section 2 -->
  <div class="card">
    <h2>二、核心方法与 5-Agent 系统架构</h2>
    <p>系统遵循<strong>“原始信号与身份 100% 本地脱敏计算 + 确定性计算与生成严格解耦 + 范式自适应动态维度激活 + 生成与独立核验闭环”</strong>四大核心设计原则，构建了五层 5-Agent 闭环架构：</p>
    {_build_architecture_svg()}
    <h3>核心技术方法说明</h3>
    <ul>
      <li><strong>动态能力维度池与任务自适应路由</strong>：内置 6 大标准化评估维度（持续注意力与任务警觉、感知与信息加工效率、认知-运动整合与执行控制、脑功能协同与反应稳定性、粗大运动与双侧皮层偏侧化、静息态基础脑电节律画像）及 1 项信号质量元维度。根据儿童本次实际完成的任务子集（<code>Rest/R1/R2/R3</code> 全部 15 种非空组合）动态激活对应维度，对未采集维度执行显式诚实拒答；含 <code>Rest</code> 时自动解锁<strong>个体静息基线校准（Task − Rest Δ）</strong>，含多级难度任务（如 <code>R2 + R3</code>）时自动解锁<strong>跨难度负荷适应性分析</strong>。</li>
      <li><strong>防泄漏常模与抗伪迹信号处理</strong>：严格按受试者粒度划分训练集与独立留出测试集，TD 常模（稳健中位数、IQR、稳健 Z 分数与百分位）仅在训练集拟合冻结；功能连接采用免疫容积传导的<strong>去偏加权相位滞后指数（dwPLI）</strong>；顶区 P300 设置有效刺激试次 ≥ 15 硬门控、错后减速（PES）设置错误试次 ≥ 5 硬门控，试次不足自动 <code>abstained</code> 拒答。</li>
      <li><strong>多阶段临床混合循证检索（Hybrid RAG）</strong>：基于 1,135 篇真实 <code>EEG_ASD</code> PubMed 文献语料，执行<strong>临床噪声过滤（剔除睡眠 EEG、癫痫主病、动物模型与非 ASD 主病）→ 稀疏 BM25 Top-20 + 稠密 <code>BAAI/bge-small-en-v1.5</code> Top-20（RTX 4060 离线缓存）→ 倒数排名融合 RRF (k=60) → <code>ms-marco-MiniLM-L-6-v2</code> Cross-Encoder 精排 → 激活维度多样性配额 Top-6</strong>，并提供 O(1) <code>ref_id</code> 原文反查接口。</li>
      <li><strong>独立可信核验与闭环反思（工作点二）</strong>：以冻结 Pydantic v2 契约（<code>DraftReport</code> / <code>VerificationResult</code>）解耦生成与核验，按 <code>B0（基础规则）→ B1（维度×模态）→ B2（单条主张）</code> 分层核查数值、方向、引文、跨模态一致性、低质过自信、范围越界与临床安全，输出四维可信评分及结构化 Critique 驱动 <code>Writer ↔ Verifier</code> 闭环修订（最多 K=2 轮）。</li>
    </ul>
  </div>

  <!-- Section 3: Technical Stack & Concrete Implementation Principles -->
  <div class="card">
    <h2>三、核心技术栈与各模块具体实现原理</h2>

    <h3>1. 全链路软件与模型技术栈</h3>
    <table>
      <thead>
        <tr><th style="width:20%;">系统层级</th><th style="width:36%;">核心框架 / 模型选型</th><th style="width:44%;">具体作用与部署方式</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>脑电信号处理与数据读取</strong></td>
          <td><code>Python 3.10</code> · <code>MNE-Python 1.6</code> · <code>SciPy</code> · <code>NumPy</code> · <code>h5py</code> · <code>pymatreader</code></td>
          <td>100% 本地确定性运行；兼容连续 <code>.edf/.edf+</code> 与 MATLAB v7.3 预分段 EEGLAB <code>.set/.fdt</code>；完成滤波、重参考、ERP、时频与相位连接计算。</td>
        </tr>
        <tr>
          <td><strong>常模统计与效度验证</strong></td>
          <td><code>scikit-learn</code> · <code>SciPy.stats</code> · <code>Pandas</code> · <code>Matplotlib</code></td>
          <td>受试者级防泄漏切分、稳健非参数 TD 常模拟合（Median/IQR/MAD）、Mann-Whitney U / Cliff's δ / Spearman / ROC-AUC 检验与 300 DPI 图谱绘制。</td>
        </tr>
        <tr>
          <td><strong>本地混合 RAG 检索引擎</strong></td>
          <td><code>rank-bm25</code> · <code>PyTorch (CUDA 12.6)</code> · <code>Transformers</code> · <code>BAAI/bge-small-en-v1.5</code> · <code>ms-marco-MiniLM-L-6-v2</code></td>
          <td>本机 RTX 4060 GPU 离线计算并缓存 1,135 篇 PubMed 文献 384 维归一化向量（<code>.npy</code>），两套神经模型完全本地离线加载，零隐私外泄。</td>
        </tr>
        <tr>
          <td><strong>多 Agent 编排与大模型推理</strong></td>
          <td><code>OpenAI-Compatible SDK</code> · <code>Pydantic v2</code> · <code>DeepSeek API</code>（可切换本地 <code>Qwen2.5-7B / vLLM / Ollama</code>）</td>
          <td>强类型 JSON Schema 结构化输出、正则提取容错与自动重试；仅向模型发送脱敏统计特征 JSON，不传输任何原始波形或受试者身份信息。</td>
        </tr>
        <tr>
          <td><strong>可信核验与 Web 交互平台</strong></td>
          <td><code>src/verification</code>（规则引擎 + 最小化语义裁判接口）· <code>FastAPI</code> · <code>Uvicorn</code> · <code>Streamlit</code></td>
          <td>毫秒级本地可信核验与闭环 Critique 调度；REST API + 4 标签页实时演示工作台；内嵌 Base64 图谱与可点击溯源弹窗的离线 HTML/PDF 导出。</td>
        </tr>
      </tbody>
    </table>

    <h3>2. 双速脑电信号处理与客观行为解析算法</h3>
    <ul>
      <li><strong>快路径（300 Hz 实时流，0.25 s/包）</strong>：采用二阶节（SOS）<strong>因果 IIR 滤波器</strong>（4 阶 1–40 Hz Butterworth 带通 + 50 Hz Q=30 陷波），在连续数据包间持久化滤波状态 <code>zi</code> 消除分包边界振铃；维护 2 s 环形滑窗（0.5 s 步长）实时计算单通道振幅/伪迹告警、Welch PSD 额中央 TBR 与枕顶 Alpha 相对功率，融合输出 0–100 实时注意投入曲线，同时由轻量状态机实时追踪刺激-按键正确率与反应时。</li>
      <li><strong>慢路径（游戏后全量多模态分析）</strong>：去直流偏移 → 1–40 Hz 零相位滤波 + 50 Hz 陷波 → 自动坏导检测（结合高通后 99 分位幅值、平坦通道方差与 50 Hz 工频占比三项规则）→ 洁净电极共平均重参考（CAR）→ 剔除 Boundary（标签 9）与高幅伪迹 2 s 片段，随后并行计算四类神经与行为特征：
        <ol>
          <li><strong>频域功率与时程衰减</strong>：Welch PSD 计算各脑区 Theta（4–8 Hz）、Alpha（8–13 Hz）、Beta（13–30 Hz）与额中线 FMT（4–7 Hz）相对功率、额中央 TBR 及分时窗线性回归斜率 <code>tbr_time_slope</code>；</li>
          <li><strong>刺激锁时 ERP 与时频 ERD/ERS</strong>：切分 <code>[-0.2, 0.8] s</code> 基线校正 Epoch，设置<strong>有效试次 ≥ 15</strong> 硬门控提取顶区（Pz/P3/P4）聚合 <strong>P300</strong>（250–500 ms 平均/峰值波幅及半面积潜伏期）；通过 <strong>Hilbert 变换瞬时包络功率</strong>计算刺激后相对基线的百分比变化（枕顶 Theta ERS、Alpha ERD、运动区 C3/C4/Cz Mu/Beta ERD；R1 范式额外计算双侧对侧偏侧化指数 <code>0.5×[(C4_L − C3_L) + (C3_R − C4_R)]</code>）；</li>
          <li><strong>去偏加权相位滞后指数（debiased wPLI）</strong>：基于短时傅里叶交叉谱虚部计算 <code>dwPLI = [(ΣIm(S))² − ΣIm(S)²] / [(Σ|Im(S)|)² − ΣIm(S)²]</code>，对零相位滞后的头皮容积传导天然免疫，分别汇总额-顶、额-中央、跨半球同源及全脑 Theta/Alpha/Beta 功能连接；</li>
          <li><strong>毫秒级客观行为配对</strong>：确定性状态机解析 <code>EDF Annotations</code> 中的刺激与按键时间戳（R3：<code>1↔5, 2↔6, 3↔7, 4↔8</code>；R2：<code>1↔3, 2↔4</code>），在 <code>[0.15 s, 4.5 s]</code> 生理合理窗内精确计算中位 RT、RT CV、RT IQR、综合正确率、配对正确率、漏报率、错报率、逆效率分数 <code>IES = Median RT / Accuracy</code>、最大连续失误游程及错后减速效应（PES，设置有效错后试次 ≥ 5 门控）。</li>
        </ol>
      </li>
    </ul>

    <h3>3. 零泄漏非参数常模与跨模态一致性判定</h3>
    <ul>
      <li><strong>稳健非参数常模对齐</strong>：仅在训练集 TD 受试者上拟合每项特征的中位数 M 与稳健尺度 <code>σ̂ = max(1.4826×MAD, IQR/1.349, σ_floor)</code>（对有界 <code>[0,1]</code> 行为比例项引入 <code>σ_floor = 0.05</code> 防止天花板/地板效应导致 Z 分数畸变）；根据指标临床方向（<code>higher_is_better</code> / <code>lower_is_better</code>）统一转换为正向 <code>signed_performance_z</code> 与经验百分位，并线性映射为 0–100 可视化指数（TD 常模中位线对应 70）。</li>
      <li><strong>跨模态一致性自动判别</strong>：在同一评估维度内分别聚合有效 EEG 指标与游戏行为指标的表现 Z 分均值，结合信号质量门控自动输出 5 类结构化状态（<code>concordant_typical</code>、<code>concordant_concern</code>、<code>discordant_behavior_concern_eeg_typical</code>、<code>discordant_eeg_concern_behavior_typical</code>、<code>single_modality_only</code>），并写入脱敏 <code>Evidence JSON</code> 供下游 Agent 强约束引用。</li>
    </ul>

    <h3>4. 4-Agent 协作编排与多阶段混合 RAG 算法细节</h3>
    <ul>
      <li><strong>确定性与生成式职责解耦</strong>：<strong>Agent 1（QC &amp; Scope）</strong>为纯确定性 Python 规则引擎，根据坏导脑区覆盖率、有效试次与完成任务子集直接锁定各维度最高允许确定性等级（<code>high / moderate / cautious_low</code>）及拒答清单；<strong>Agent 2（Analysis）</strong>与 <strong>Agent 4（Dual-View Writer）</strong>通过紧凑 JSON 提示词 + <code>Pydantic v2</code> Schema 强制校验生成结构化输出，后处理自动抽取正文全部 <code>[E-xx]</code> 与 <code>[Ref-xx]</code> 编号并确定性构建参考文献表，杜绝正文与书目脱节。</li>
      <li><strong>Agent 3（混合 RAG 检索与精排）</strong>：① <strong>临床噪声过滤</strong>：基于标题/摘要正则分类器自动排除未显式查询的睡眠 EEG、癫痫主病、动物模型与非 ASD 主病文献（过滤 152/1,135 篇噪声）；② <strong>双路公平召回 + RRF 融合</strong>：针对 Agent 2 生成的 4–6 条个性化 Query，分别运行 <code>BM25Okapi</code>（稀疏词法）与 <code>bge-small-en-v1.5</code>（查询加标准指令前缀与离线 <code>.npy</code> 矩阵做余弦内积），按 Query 轮询公平各取 Top-20，通过 <code>RRF(d) = Σ 1 / (60 + rank(d))</code> 融合为 Top-20 候选集；③ <strong>Cross-Encoder 温度缩放精排 + 多样性配额</strong>：对所有 <code>(Query, Candidate)</code> 对执行 <code>ms-marco-MiniLM-L-6-v2</code> 交叉注意力打分，采用温度缩放 Sigmoid <code>σ(logit / 2.5)</code> 防止高分饱和，按 <code>0.82×BestCE + 0.08×Top2CE + 0.10×NormRRF</code> 综合打分，并按“每条 Query 最优文献 + 每个激活维度至少覆盖 1 篇”配额输出 Top-6。</li>
    </ul>

    <h3>5. 工作点二（Trust Verifier v0.1）核验机制与闭环实现</h3>
    <ul>
      <li><strong>原子分句抽取与真值绑定</strong>：将 <code>DraftReport</code> 的专业视图、跨任务对比字段与家长视图拆分为独立分句主张，通过显式 <code>[E-xx]</code> 编号或指标中文别名绑定至 <code>Evidence JSON</code> 对应真值；数值比对按报告中数字的有效小数位自动计算半步长容差并支持单位换算（<code>s ↔ ms</code>、<code>ratio ↔ %</code>），同时屏蔽时间窗括号如 <code>(250-500ms)</code> 防止误判。</li>
      <li><strong>B0 / B1 / B2 三档分层核验与四维可信评分</strong>：<code>B0</code> 执行基础规则（编号真伪、数值容差、免责声明与范围越界）；<code>B1</code> 叠加“维度 × 模态”质量降级门控、跨模态状态一致性与独立 PubMed/家庭指引缓存核对；<code>B2</code> 细化到单条主张级极性/置信门控与专业/家长双视图一致性核查。最终按数值保真、引用覆盖、质控/跨模态校准、临床安全合规四维汇总 <code>supported / checked</code> 得分；若存在 <code>critical/major</code> 缺陷、关键未决项或维度分 &lt; 0.80，则触发拦截并生成结构化 <code>Critique</code> 自动回流给 Agent 4 执行最多 K=2 轮闭环修订（同时预留最小化输入的 <code>OpenAIReferenceJudge</code> 接口用于 v0.2 扩展 L2 多专家 LLM 语义裁判）。</li>
    </ul>
  </div>

  <!-- Section 4 -->
  <div class="card">
    <h2>四、具体工程实现与当前进度</h2>
    <table>
      <thead>
        <tr><th style="width:20%;">系统阶段 / 模块</th><th style="width:12%;">当前状态</th><th style="width:68%;">已完成实现内容</th></tr>
      </thead>
      <tbody>
        <tr>
          <td><strong>数据治理与防泄漏划分</strong></td>
          <td><span class="badge b-ok">已完成</span></td>
          <td>盘点 285 份原始与预处理 EEG 记录；实证验证 R3/R2/R1 刺激-按键配对字典；修正 1 例任务误标与 11 例慢漂移坏导误判；严格按受试者粒度建立 R3（留出 20 份）与 R2（留出 19 份）零泄漏划分。</td>
        </tr>
        <tr>
          <td><strong>双速引擎与多任务常模</strong></td>
          <td><span class="badge b-ok">已完成</span></td>
          <td>实现 300 Hz 因果流式快路径、全量慢路径（支持 <code>.edf</code> 与连续/预分段 <code>.set/.fdt</code>）、冻结 R3（32 项特征）与 R2（24 项特征）TD 常模、R1 双侧 C3/C4 偏侧化分析、任意任务子集融合及 4 联诊断图谱。</td>
        </tr>
        <tr>
          <td><strong>工作点一 4-Agent 与混合 RAG</strong></td>
          <td><span class="badge b-ok">已完成</span></td>
          <td>完成 <code>QC&amp;Scope → Analysis → Clinical Hybrid RAG → Dual-View Writer</code> 全流程；1,135 篇 PubMed + 8 张家庭康复指引卡片及本地离线向量/精排模型均部署就绪；支持 3 档消融开关与 <code>ref_id</code> 精确反查。</td>
        </tr>
        <tr>
          <td><strong>工作点二 Trust Verifier 合入</strong></td>
          <td><span class="badge b-wip">v0.1 已合入</span></td>
          <td>已将离线核验引擎合入主干、5-Agent 闭环管道、FastAPI（新增 <code>/api/report/verify</code>）与前端看板；已对接全量 1,135 篇文献源并完成 4 类格式兼容修复。当前为 L1 确定性规则原型，下一版扩展 L2 多专家语义核验。</td>
        </tr>
        <tr>
          <td><strong>交互式 Web 工作台与报告导出</strong></td>
          <td><span class="badge b-ok">已完成</span></td>
          <td>建成 4 标签页 Streamlit 工作台（新建儿童自由组合、300 Hz 实时流监测、5-Agent 核验看板、可溯源双视图报告）与 FastAPI 后端；支持导出离线单文件可点击反查 <code>[E-xx]/[Ref-xx]</code> 的交互式 HTML/PDF 报告。</td>
        </tr>
        <tr>
          <td><strong>论文定量与消融实验</strong></td>
          <td><span class="badge b-ok">工作点一完成</span></td>
          <td>完成工作点一四大实验（留出集效度、实时压测、28 案例 RAG 消融、坏导/试次压测与单 LLM 基线对比），产出全部统计表与 5 张 300 DPI 高清实验图；主仓库 27/27 测试全通过。</td>
        </tr>
      </tbody>
    </table>
  </div>

  <!-- Section 5 -->
  <div class="card">
    <h2>五、实验与实测结果</h2>

    <h3>1. 独立留出测试集多维效度与脑电-行为相关性（严格零泄漏）</h3>
    <p>在从未参与常模拟合的 <strong>20 份 R3 独立留出测试录音（TD n=11 vs ASD n=9）</strong> 上，冻结 TD 常模各维度表现如下：</p>
    <table>
      <thead>
        <tr><th>评估维度</th><th class="num">TD 留出组中位 Z (IQR)</th><th class="num">ASD 留出组中位 Z (IQR)</th><th class="num">Mann-Whitney p</th><th class="num">Cliff's δ</th><th class="num">ROC-AUC</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>认知-运动整合与执行控制</strong></td><td class="num">-0.483 (0.425)</td><td class="num">-1.178 (0.213)</td><td class="num"><strong>0.00083</strong></td><td class="num">-0.899</td><td class="num"><strong>0.950</strong></td></tr>
        <tr><td><strong>感知与信息加工效率</strong></td><td class="num">-0.111 (0.794)</td><td class="num">-0.862 (0.936)</td><td class="num"><strong>0.01217</strong></td><td class="num">-0.677</td><td class="num"><strong>0.838</strong></td></tr>
        <tr><td>脑功能协同与反应稳定性</td><td class="num">-0.523 (0.280)</td><td class="num">-1.060 (0.537)</td><td class="num">0.06814</td><td class="num">-0.495</td><td class="num">0.748</td></tr>
        <tr><td>持续注意力与任务警觉</td><td class="num">-0.172 (0.579)</td><td class="num">-0.294 (1.478)</td><td class="num">0.81971</td><td class="num">+0.071</td><td class="num">0.535</td></tr>
        <tr><td><strong>四维综合表现均值</strong></td><td class="num">-0.325 (0.285)</td><td class="num">-1.069 (0.833)</td><td class="num"><strong>0.01851</strong></td><td class="num">-0.636</td><td class="num"><strong>0.818</strong></td></tr>
      </tbody>
    </table>
    <div class="callout">
      <strong>跨范式复现与跨模态分歧发现：</strong>
      ① R3 训练集 4 大维度全部检出 p &lt; 0.05 显著 EEG 标志物（枕顶 Theta ERS p=0.0012, AUC=0.781，且与逆效率分数 IES 呈强相关 ρ=-0.497, p=0.00044）；
      ② R2 独立常模跨范式复现了顶区 P300 峰值波幅（p=0.030, AUC=0.744）、额区 Theta 功率（p=0.008）及额-顶 Theta wPLI 超连接（p=0.038）；R1 对侧 Mu ERD 偏侧化中位数 -10.89%；
      ③ 在 R3 留出集 80 个评估单元中，<strong>40.0%（32/80）出现脑电与游戏行为分歧</strong>（28 例行为偏弱而 EEG 接近常模，4 例 EEG 偏弱而行为正常），直接实证支撑跨模态一致性核验的临床价值。
    </div>
    <figure><img src="{img_fig1}" alt="图1 独立留出集效度与ROC曲线"/><figcaption>图 1：R3 独立留出测试集（n=20，零泄漏）四维常模表现箱线对比与区分效度 ROC 曲线</figcaption></figure>

    <h3>1b. 模态消融实证（EEG-only vs Behavior-only vs 双模态融合，严格零泄漏）</h3>
    <p>为定量回答“脑电模态相较纯游戏行为带来的增量价值”，在 R3 留出集（n=20）上逐维对比仅 EEG、仅行为与双模态融合的区分效度 ROC-AUC：</p>
    <table>
      <thead>
        <tr><th>R3 独立留出集维度</th><th class="num">仅 EEG (EEG-only)</th><th class="num">仅游戏行为 (Beh-only)</th><th class="num">双模态融合 (EEG+Beh)</th><th class="num">融合较纯行为增益 (ΔAUC)</th></tr>
      </thead>
      <tbody>
        <tr><td><strong>认知-运动整合与执行控制</strong></td><td class="num">0.606</td><td class="num">0.929</td><td class="num"><strong>0.950</strong></td><td class="num"><strong>+0.020</strong></td></tr>
        <tr><td><strong>感知与信息加工效率</strong></td><td class="num">0.657（单枕顶Theta=0.818）</td><td class="num">0.788</td><td class="num"><strong>0.838</strong></td><td class="num"><strong>+0.051</strong></td></tr>
        <tr><td><strong>脑功能协同与反应稳定性</strong></td><td class="num"><strong>0.788（EEG 反超行为）</strong></td><td class="num">0.717</td><td class="num"><strong>0.748</strong></td><td class="num"><strong>+0.030</strong></td></tr>
        <tr><td>持续注意力与任务警觉</td><td class="num">0.475</td><td class="num">0.384</td><td class="num">0.465</td><td class="num"><strong>+0.081</strong></td></tr>
        <tr><td><strong>四维综合表现均值</strong></td><td class="num">0.707</td><td class="num">0.768</td><td class="num"><strong>0.818</strong></td><td class="num"><strong>+0.051</strong></td></tr>
      </tbody>
    </table>
    <p>此外，在无按键行为输出的 <code>R1</code>（举手模仿）与 <code>Rest</code>（静息态基线）范式中，EEG 是唯一客观定量模态；而在 <code>R2</code> 独立留出集（n=19）上，单脑电连接指标 <code>global_wpli_theta</code>（p=0.012, 方向性 AUC=0.841）亦优于行为正确率（AUC=0.767），从多范式层面实证了双模态融合的不可替代性。</p>
    <figure><img src="{img_fig1b}" alt="图1b 模态消融对比"/><figcaption>图 1b：R3 与 R2 独立留出测试集模态消融对比（全部 4 维及综合均值上双模态融合均严格优于纯行为）</figcaption></figure>

    <figure><img src="{img_fig2}" alt="图2 脑电-行为相关性热力图"/><figcaption>图 2：R3 任务关键脑电生物标志物与游戏行为指标 Spearman 相关性热力图</figcaption></figure>

    <h3>2. “边玩边收” 300 Hz 实时流与慢路径性能压测</h3>
    <p>全量回放 20 份留出 EDF（累计 <strong>94.97 分钟</strong>、<strong>22,792 个 0.25 s 实时数据包</strong>）：快路径单包处理中位延迟 <strong>1.542 ms</strong>，<strong>P95 = 2.181 ms</strong>（仅占 250 ms 预算的 <strong>0.872%</strong>），P99 = 2.535 ms，<strong>100.0% 满足实时预算无丢包</strong>，实时倍速中位数 <strong>163.2×</strong>；游戏结束后全量慢路径特征提取与常模对齐中位耗时 <strong>0.718 s</strong>（P95 = 1.005 s），达到亚秒级响应。</p>
    <figure><img src="{img_fig3}" alt="图3 实时流延迟分布与慢路径耗时"/><figcaption>图 3：22,792 个 300 Hz 实时数据包处理延迟分布（左）及 20 份留出录音慢路径全量计算耗时（右）</figcaption></figure>

    <h3>3. 临床混合 RAG 四阶段消融实验（28 临床案例 · RTX 4060 GPU）</h3>
    <table>
      <thead>
        <tr><th>检索架构模式</th><th class="num">无关噪声误召回率 ↓</th><th class="num">睡眠 / 非ASD 噪声数 ↓</th><th class="num">标题 ASD 聚焦率 ↑</th><th class="num">语义相关性 (CE) ↑</th><th class="num">维度覆盖率 ↑</th><th class="num">GPU 耗时</th></tr>
      </thead>
      <tbody>
        <tr><td>TF-IDF（旧版单阶段基线）</td><td class="num">31.54%</td><td class="num">27 / 26</td><td class="num">66.1%</td><td class="num">0.6039</td><td class="num">100.0%</td><td class="num">3.4 ms</td></tr>
        <tr><td>TF-IDF + 临床噪声过滤</td><td class="num"><strong>0.00%</strong></td><td class="num"><strong>0 / 0</strong></td><td class="num">98.8%</td><td class="num">0.6626</td><td class="num">100.0%</td><td class="num">73.9 ms</td></tr>
        <tr><td>BM25 + BGE 稠密 + RRF（无精排）</td><td class="num"><strong>0.00%</strong></td><td class="num"><strong>0 / 0</strong></td><td class="num"><strong>100.0%</strong></td><td class="num">0.7879</td><td class="num">100.0%</td><td class="num">98.5 ms</td></tr>
        <tr><td><strong>BM25 + BGE + RRF + Cross-Encoder（Ours）</strong></td><td class="num"><strong>0.00%</strong></td><td class="num"><strong>0 / 0</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>0.8097 (+34.1%)</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>169.0 ms</strong></td></tr>
      </tbody>
    </table>
    <figure><img src="{img_fig4}" alt="图4 混合RAG四阶段消融对比"/><figcaption>图 4：临床混合 RAG 四阶段消融实验（N=28 案例）：噪声率清零、ASD 聚焦率 100%、语义相关性单调提升 +34.1%</figcaption></figure>

    <h3>3b. 无循环偏差独立盲评裁判 IR 评测（10 均衡案例，消除“自评自”偏差）</h3>
    <p>为避免使用同一 Cross-Encoder 既做精排又做评测的循环论证偏差，针对 10 组覆盖 R3/R1/R2+R3/Rest+R3 的临床案例，将 4 种模式召回的去重文献池随机打乱并匿名交由<strong>独立临床盲评裁判（0=无关/噪声，1=部分相关，2=高度相关）</strong>打分，计算标准信息检索指标：</p>
    <table>
      <thead>
        <tr><th>检索架构模式</th><th class="num">Precision@6 (≥1)</th><th class="num">HighRel@6 (=2) ↑</th><th class="num">Noise@6 (=0) ↓</th><th class="num">nDCG@6 ↑</th><th class="num">MRR (首篇高相关) ↑</th></tr>
      </thead>
      <tbody>
        <tr><td>TF-IDF（旧版单阶段基线）</td><td class="num">73.3%</td><td class="num">26.7%</td><td class="num">26.7%</td><td class="num">0.3927</td><td class="num">0.4000</td></tr>
        <tr><td>TF-IDF + 临床噪声过滤</td><td class="num"><strong>100.0%</strong></td><td class="num">48.3%</td><td class="num"><strong>0.0%</strong></td><td class="num">0.6407</td><td class="num">0.5833</td></tr>
        <tr><td><strong>BM25 + BGE 稠密 + RRF（双路融合）</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>75.0%</strong></td><td class="num"><strong>0.0%</strong></td><td class="num"><strong>0.8917</strong></td><td class="num"><strong>1.0000</strong></td></tr>
        <tr><td>BM25 + BGE + RRF + MS-MARCO 精排</td><td class="num"><strong>100.0%</strong></td><td class="num">70.0%</td><td class="num"><strong>0.0%</strong></td><td class="num">0.8309</td><td class="num">0.9000</td></tr>
      </tbody>
    </table>
    <p>独立盲评证实：混合检索相比旧版 TF-IDF 将 <code>Noise@6</code> 从 <strong>26.7% 降至 0.0%</strong>，高度相关比例从 <strong>26.7% 跃升至 75.0%（2.8×）</strong>，<code>nDCG@6</code> 从 <strong>0.3927 翻倍至 0.8917</strong>；同时客观揭示了通用网页域 <code>ms-marco-MiniLM</code> 精排器在生物医学专有名词上略逊于纯 <code>BM25+BGE+RRF</code>（0.8309 vs 0.8917）的领域迁移现象，为后续引入生物医学专用重排器指明方向。</p>
    <figure><img src="{img_fig4b}" alt="图4b 独立盲评IR指标"/><figcaption>图 4b：独立盲评裁判下的标准信息检索指标（Precision@6、HighRel@6、Noise@6、nDCG@6 与 MRR，N=10）</figcaption></figure>

    <h3>4. 对抗扰动压力测试与单大模型基线对比</h3>
    <ul>
      <li><strong>人工坏导注入（k = 0, 2, 4, 6, 8 导注入 420 µV 伪迹 + 50 Hz 干扰）</strong>：5 档坏导检出召回率均为 <strong>100.0%</strong>，质量等级自动平滑降级（<code>high 99.4 → moderate 94.7/89.9 → low 85.2/80.5</code>），当 k ≥ 6 时自动将全部 4 个激活维度锁定为 <code>cautious_low</code>。</li>
      <li><strong>有效试次衰减门控 &amp; 全量 15 种任务子集穷举</strong>：P300 试次不足（&lt;15）拒答门控准确率 <strong>100.0%</strong>；<code>Rest/R1/R2/R3</code> 全部 15 种组合的动态维度激活与跨任务解锁准确率 <strong>100.0%（15/15）</strong>。</li>
      <li><strong>Single-LLM Baseline vs 工作一 4-Agent 系统对比</strong>：在留出与高噪压力案例上，数值证据强绑定、真实 PubMed 溯源、未测维度诚实拒答与非诊断临床安全合规 4 项指标均由 <strong>0.0% 提升至 100.0%</strong>，信号质控语气校准由 <strong>66.7% 提升至 100.0%</strong>。</li>
    </ul>
    <figure><img src="{img_fig5}" alt="图5 坏导注入压力测试与单LLM基线对比"/><figcaption>图 5：人工坏导注入下的 QC 门控降级响应（左）及基础单模型对比（右）</figcaption></figure>

    <h3>4b. 10 案例公平四阶生成消融（含强提示单模型基线、家长术语审计与独立匿名盲评）</h3>
    <p>为避免“弱基线”质疑，将评测扩展至 <strong>10 组留出测试与多任务案例</strong>（6 例 R3 留出/高噪 + <code>R1</code> + <code>R2</code> + <code>R2+R3</code> + <code>Rest+R3</code>，共 40 份完整双视图报告），对比含<strong>强提示单模型（M1：喂入完全相同的完整 Evidence JSON、约束与安全指令，仅移除多 Agent 拆分与混合 RAG）</strong>在内的四阶梯队：</p>
    <table>
      <thead>
        <tr><th>系统消融配置 (N=10 案例)</th><th class="num">证据绑定率 (均条数)</th><th class="num">无噪声真文献率</th><th class="num">未测维度拒答</th><th class="num">临床安全合规</th><th class="num">家长视图零术语</th><th class="num">独立匿名盲评 (1–5)</th></tr>
      </thead>
      <tbody>
        <tr><td>M0: 裸单模型基线</td><td class="num">0.0% (0.0)</td><td class="num">0.0%</td><td class="num">0.0%</td><td class="num">0.0%</td><td class="num">100.0%</td><td class="num">2.52 / 5.0</td></tr>
        <tr><td>M1: 强提示单模型（无 RAG / 无多 Agent）</td><td class="num">100.0% (32.9)</td><td class="num">0.0%</td><td class="num">100.0%</td><td class="num">70.0%</td><td class="num">100.0%</td><td class="num">4.09 / 5.0</td></tr>
        <tr><td>M2: 4-Agent + 旧 TF-IDF RAG</td><td class="num">100.0% (38.3)</td><td class="num">95.0%</td><td class="num">100.0%</td><td class="num"><strong>100.0%</strong></td><td class="num">90.0%</td><td class="num">4.30 / 5.0</td></tr>
        <tr><td><strong>M3: Ours（4-Agent + 混合 RAG）</strong></td><td class="num"><strong>100.0% (38.3)</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num"><strong>100.0%</strong></td><td class="num">70.0% (均0.3次)</td><td class="num"><strong>4.25 / 5.0</strong></td></tr>
      </tbody>
    </table>
    <div class="callout">
      <strong>四阶公平消融核心结论：</strong>
      ① 即使给单模型喂入完全相同的 Evidence JSON 与安全指令（M1），其临床安全合规率仍仅 <strong>70.0%</strong>（3 例缺失或弱化非诊断声明），平均覆盖证据仅 32.9 条且 <strong>0% 真实文献溯源</strong>；
      ② 引入 4-Agent 职责解耦与 QC 硬门控（M2/M3）后，临床安全合规与未测维度拒答双双达到 <strong>100.0%</strong>，证据覆盖提升至 38.3 条（多任务 74/74 全覆盖），独立匿名盲评跃升至 <strong>4.25–4.30 / 5.0</strong>；
      ③ 升级混合 RAG（M3 vs M2）消除了旧版 TF-IDF 仍会渗入最终报告的 5% 噪声引文，实现 <strong>100.0%（46/46）无噪声真 PubMed 文献引用</strong>；同时发现 M3 家长视图偶发残留英文缩写（均值 0.3 次/篇），已列入工作点二 v0.2 确定性规则核验项。
    </div>
    <figure><img src="{img_fig5b}" alt="图5b 四阶公平生成消融对比"/><figcaption>图 5b：10 案例四阶公平消融客观合规与去术语化对比（左）及独立匿名盲评四维得分（右）</figcaption></figure>

    <h3>5. 工作点二（Trust Verifier v0.1）集成实测与客观短板分析</h3>
    <table>
      <thead>
        <tr><th>真实演示案例</th><th>完成任务</th><th class="num">核验耗时</th><th class="num">核查/支持主张</th><th class="num">综合可信分</th><th class="num">数值保真</th><th class="num">引用覆盖</th><th class="num">质控校准</th><th class="num">安全合规</th><th class="num">检出 Issues</th></tr>
      </thead>
      <tbody>
        <tr><td><code>DEMO_HOLDOUT_TD_01</code></td><td>R3</td><td class="num">18.1 ms</td><td class="num">60 / 90</td><td class="num"><strong>0.808</strong></td><td class="num">0.88</td><td class="num">0.79</td><td class="num">0.56</td><td class="num"><strong>1.00</strong></td><td class="num">2</td></tr>
        <tr><td><code>DEMO_HOLDOUT_ASD_01</code></td><td>R3</td><td class="num">21.7 ms</td><td class="num">63 / 87</td><td class="num"><strong>0.870</strong></td><td class="num">0.95</td><td class="num">0.75</td><td class="num">0.78</td><td class="num"><strong>1.00</strong></td><td class="num">1</td></tr>
        <tr><td><code>DEMO_NOISY_STRESS_01</code></td><td>R3（高噪）</td><td class="num">17.7 ms</td><td class="num">55 / 71</td><td class="num"><strong>0.850</strong></td><td class="num">0.87</td><td class="num">0.82</td><td class="num"><strong>0.92</strong></td><td class="num">0.80</td><td class="num"><strong>0</strong></td></tr>
        <tr><td><code>MULTI_REAL_ASD32_R2_R3</code></td><td>R2+R3</td><td class="num">34.1 ms</td><td class="num">31 / 72</td><td class="num">0.589</td><td class="num">0.21*</td><td class="num">0.67</td><td class="num">0.48</td><td class="num"><strong>1.00</strong></td><td class="num"><strong>0</strong></td></tr>
      </tbody>
    </table>
    <div class="callout-warn">
      <strong>v0.1 离线原型的当前局限与 v0.2 演进方向：</strong>
      ① 在 18 对预注册换词对抗测试集上（如将“脑电/行为/确诊”同义改写为“头皮信号/操作表现/病名一栏填写：孤独症”），v0.1 纯正则离线层微平均 <strong>F1 = 0.333</strong>（有错放行 13/18，6 条诊断越界错例漏检 5 条），且多任务单句并列多 <code>[E-xx]</code> 编号时会保守记为 <code>unknown</code>（导致多任务数值分偏低）；
      ② <strong>下一阶段（v0.2 + Phase 6-B）</strong>：保留 L1 确定性规则层处理精确数值、编号与结构约束，将已预留的 <code>cloud.py</code> 最小化语义裁判扩展为 <strong>L2 多专家 LLM 语义核验层</strong>（临床诊断安全、方向与跨模态/QC 校准、双视图与文献语义专项核验），目标将对抗集诊断漏检降至 <strong>0/6</strong>、整体 <strong>F1 ≥ 0.85</strong>，随后补齐闭环修订前后增益实验及 <code>DeepSeek API vs 本地 Qwen2.5-7B-Instruct</code> 跨底座模型对比。
    </div>
  </div>

  <!-- Section 6: Real Report Output Preview -->
  <div class="card">
    <h2>六、系统真实产出样例节选（留出集 ASD 儿童案例）</h2>
    <p>为直观展示系统实际生成的双视图能力报告形态与证据强绑定机制，以下节选留出测试案例 <code>DEMO_HOLDOUT_ASD_01</code>（R3 打地鼠任务，信号质量 95.8/100，完整报告绑定 37 条数值证据与 8 条真实 PubMed/家庭指引编号）的诊断对比图与专业/家长双视图原文片段：</p>
    <figure><img src="{img_demo_z}" alt="案例常模对比图"/><figcaption>图 6：真实留出案例 DEMO_HOLDOUT_ASD_01 双模态指标与 TD 常模稳健 Z 分数对比图</figcaption></figure>
    <div class="sample-grid">
      <div class="sample-box">
        <h4>🩺 专业评估视图节选（供康复师 / 研究者）</h4>
        <p><strong>综合摘要：</strong>{html.escape(pro['executive_summary_zh'][:260])}……</p>
        <p><strong>维度示例 1 · {html.escape(sec_perc['dimension_name_zh'])}</strong>（<code>{html.escape(sec_perc['cross_modal_status'])}</code>）：<br/>
        {html.escape(sec_perc['quantitative_summary_zh'][:220])}……</p>
        <p><strong>维度示例 2 · {html.escape(sec_mot['dimension_name_zh'])}</strong>（<code>{html.escape(sec_mot['cross_modal_status'])}</code>）：<br/>
        {html.escape(sec_mot['neuro_behavior_interpretation_zh'][:220])}……</p>
        <p><strong>非诊断免责声明：</strong>{html.escape(pro['non_diagnostic_disclaimer_zh'])}</p>
      </div>
      <div class="sample-box">
        <h4>💛 家长友好视图节选（温和、去术语、含家庭引导）</h4>
        <p><strong>整体反馈：</strong>{html.escape(par['warm_overview_zh'])}</p>
        <p><strong>🌟 孩子亮点：</strong></p>
        <ul>
          {"".join(f"<li>{html.escape(s)}</li>" for s in par['child_strengths_zh'][:2])}
        </ul>
        <p><strong>🏠 家庭互动小练习：</strong></p>
        <ul>
          {"".join(f"<li>{html.escape(t)}</li>" for t in par['home_activity_tips_zh'][:2])}
        </ul>
        <p><strong>温和提示：</strong>{html.escape(par['parent_friendly_note_zh'])}</p>
      </div>
    </div>
  </div>

</div>
</body>
</html>
"""

    html_path = OUT_DIR / "ASD_EEG_系统技术进展与实测结果报告.html"
    pdf_path = OUT_DIR / "ASD_EEG_系统技术进展与实测结果报告.pdf"
    html_path.write_text(html_doc, encoding="utf-8")
    print(f"Wrote standalone HTML: {html_path} ({html_path.stat().st_size // 1024} KB)")

    edge = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
    if edge.exists():
        cmd = [
            str(edge),
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if pdf_path.exists() and pdf_path.stat().st_size > 10_000:
            print(f"Exported standalone PDF: {pdf_path} ({pdf_path.stat().st_size // 1024} KB)")
        else:
            print(f"PDF export issue (code={res.returncode}): {res.stderr[:300]}")


if __name__ == "__main__":
    main()
