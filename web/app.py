"""Streamlit Interactive Clinical & Thesis Defense Workbench for ASD EEG Multi-Agent Assessment."""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

# Ensure project root is on sys.path when launched via `streamlit run web/app.py`
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.agents.html_exporter import export_interactive_html_report
from src.agents.llm_client import UnifiedLLMClient
from src.agents.parent_sanitizer import sanitize_parent_text
from src.agents.pipeline import (
    run_five_agent_trustworthy_pipeline,
    run_four_agent_generation_pipeline,
    run_verifier_agent,
)
from src.agents.report_renderer import render_draft_report_markdown
from src.agents.schemas import DraftReport
from datetime import date
from src.data_io.paradigm_registry import ParadigmRegistry
from src.data_io.stream_source import EDFStreamSimulator
from src.knowledge_base.pubmed_rag import ClinicalKnowledgeRetriever
from src.memory import ChildMemoryStore, LongitudinalMemoryRetriever
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.normative.visualizer import (
    plot_band_topomaps,
    plot_normative_zscore_profile,
    plot_parietal_erp,
    plot_realtime_attention_curve,
)
from src.signal_processing.realtime_processor import FastPathProcessor
from src.signal_processing.slow_pipeline import analyze_file_slow_path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
R3_NORM_PATH = PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json"
R2_NORM_PATH = PROJECT_ROOT / "outputs" / "phase4" / "r2_td_normative_model.json"
CORPUS_PATH = PROJECT_ROOT / "outputs" / "phase2" / "asd_eeg_pubmed_corpus.jsonl"
P1_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase1" / "demo_cases"
P2_REPORT_DIR = PROJECT_ROOT / "outputs" / "phase2" / "reports"
P3_VER_DIR = PROJECT_ROOT / "outputs" / "phase3"
P4_DEMO_DIR = PROJECT_ROOT / "outputs" / "phase4" / "multitask_demos"
MEMORY_STORE_DIR = PROJECT_ROOT / "outputs" / "memory_store"


def load_normative_models() -> dict[str, dict[str, Any]]:
    models: dict[str, dict[str, Any]] = {}
    if R3_NORM_PATH.exists():
        models["R3"] = load_normative_model(R3_NORM_PATH)
    if R2_NORM_PATH.exists():
        models["R2"] = load_normative_model(R2_NORM_PATH)
    return models


def discover_demo_cases() -> list[dict[str, Any]]:
    """Discover all precomputed Phase 1 holdout/stress and Phase 4 multi-task demo cases."""
    cases: list[dict[str, Any]] = []
    for folder, category in [(P1_DEMO_DIR, "R3 留出测试/压力测试"), (P4_DEMO_DIR, "多任务/单任务自由组合")]:
        if not folder.exists():
            continue
        for ev_path in sorted(folder.glob("*_evidence.json")):
            cid = ev_path.name.replace("_evidence.json", "")
            draft_path = P2_REPORT_DIR / f"{cid}_draft_report.json"
            trace_path = P2_REPORT_DIR / f"{cid}_agent_trace.json"
            ver_path = P3_VER_DIR / f"{cid}_verification.json"
            plot_dir = P1_DEMO_DIR / "plots"
            plot_map = {
                "realtime_attention": str(plot_dir / f"{cid}_realtime_attention.png"),
                "normative_zscore": str(plot_dir / f"{cid}_normative_zscore.png"),
                "parietal_erp": str(plot_dir / f"{cid}_parietal_erp.png"),
                "band_topomaps": str(plot_dir / f"{cid}_band_topomaps.png"),
            }
            existing_plots = {k: v for k, v in plot_map.items() if Path(v).exists()}
            cases.append(
                {
                    "case_id": cid,
                    "category": category,
                    "evidence_path": str(ev_path),
                    "draft_path": str(draft_path) if draft_path.exists() else None,
                    "trace_path": str(trace_path) if trace_path.exists() else None,
                    "verification_path": str(ver_path) if ver_path.exists() else None,
                    "plot_paths": existing_plots,
                }
            )
    return cases


def discover_sample_edfs() -> list[tuple[str, str]]:
    """Locate a few real holdout/stress EDF files for live 300 Hz streaming replay demo."""
    candidates: list[tuple[str, str]] = []
    seen_paths: set[str] = set()
    manifest_p = PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv"
    splits_p = PROJECT_ROOT / "outputs" / "phase0" / "subject_splits.json"
    if manifest_p.exists() and splits_p.exists():
        df = pd.read_csv(manifest_p)
        splits = json.loads(splits_p.read_text(encoding="utf-8"))
        test_ids = set(splits.get("holdout_test_subjects") or splits.get("test_subjects") or [])
        task_col = "resolved_task" if "resolved_task" in df.columns else "task"
        path_col = "abs_path" if "abs_path" in df.columns else "file_path"
        name_col = "filename" if "filename" in df.columns else "file_name"

        if task_col in df.columns and path_col in df.columns:
            sub = df[(df[task_col] == "R3") & (df["subject_id"].isin(test_ids))]
            if "format" in df.columns:
                sub = sub[sub["format"].astype(str).str.lower() == "edf"]
            for _, row in sub.head(6).iterrows():
                fp = str(row[path_col])
                if fp not in seen_paths and fp.lower().endswith(".edf") and Path(fp).exists():
                    seen_paths.add(fp)
                    candidates.append((f"[{row['group']} 留出集] {row['subject_id']} ({Path(fp).name})", fp))
            if name_col in df.columns:
                noisy = df[df[name_col].astype(str).str.contains("241106-T9-R3", na=False)]
                for _, row in noisy.iterrows():
                    fp = str(row[path_col])
                    if fp not in seen_paths and fp.lower().endswith(".edf") and Path(fp).exists():
                        seen_paths.add(fp)
                        candidates.append((f"[高噪声压力测试] {row['subject_id']} ({Path(fp).name})", fp))
    return candidates


def run_lightweight_citation_and_scope_precheck(
    draft: DraftReport,
    evidence_bundle: dict[str, Any],
) -> dict[str, Any]:
    """Built-in deterministic pre-check preview (complements Work Point 2 full verifier)."""
    valid_eids = {it["evidence_id"] for it in evidence_bundle.get("evidence_items", [])}
    valid_mids = {m["memory_id"] for m in (evidence_bundle.get("memory_context") or {}).get("memory_items", [])}
    valid_refs = {r.ref_id for r in draft.reference_bibliography}
    active_dims = set(evidence_bundle.get("scope", {}).get("active_dimensions", [])) - {"signal_quality"}

    pro = draft.professional_view
    all_text = " ".join(
        [
            pro.executive_summary_zh,
            pro.signal_quality_and_scope_statement_zh,
            pro.cross_task_comparison_zh,
            getattr(pro, "intra_session_dynamics_zh", ""),
            getattr(pro, "longitudinal_comparison_zh", ""),
            pro.inactive_or_abstained_disclosure_zh,
            *pro.rehabilitation_recommendations_zh,
            *[s.quantitative_summary_zh + " " + s.neuro_behavior_interpretation_zh for s in pro.dimension_sections],
        ]
    )
    cited_eids_in_text = set(re.findall(r"\[(E-\d+)\]", all_text))
    cited_mids_in_text = set(re.findall(r"\[(M-\d+)\]", all_text))
    cited_refs_in_text = set(re.findall(r"\[(Ref-[A-Za-z0-9_\-]+)\]", all_text))
    for sec in pro.dimension_sections:
        cited_eids_in_text.update(sec.cited_evidence_ids)
        cited_refs_in_text.update(sec.cited_ref_ids)

    fabricated_eids = sorted(cited_eids_in_text - valid_eids)
    fabricated_mids = sorted(cited_mids_in_text - valid_mids)
    fabricated_refs = sorted(cited_refs_in_text - valid_refs)
    reported_dims = {s.dimension_key for s in pro.dimension_sections}
    out_of_scope_dims = sorted(reported_dims - active_dims)
    missing_active_dims = sorted(active_dims - reported_dims)

    # Check taboo absolute diagnostic wording in parent view
    par = draft.parent_view
    par_text = " ".join(
        [par.warm_overview_zh, *par.child_strengths_zh, *par.gentle_focus_areas_zh, *par.home_activity_tips_zh]
    )
    forbidden_terms = ["确诊自闭症", "确诊孤独症", "重度障碍", "不可逆脑损伤"]
    found_forbidden = [t for t in forbidden_terms if t in par_text]

    passed = not (fabricated_eids or fabricated_mids or fabricated_refs or out_of_scope_dims or found_forbidden)
    return {
        "passed": passed,
        "valid_evidence_cited_count": len(cited_eids_in_text & valid_eids),
        "total_evidence_available": len(valid_eids),
        "valid_memory_cited_count": len(cited_mids_in_text & valid_mids),
        "valid_refs_cited_count": len(cited_refs_in_text & valid_refs),
        "fabricated_eids": fabricated_eids,
        "fabricated_mids": fabricated_mids,
        "fabricated_refs": fabricated_refs,
        "out_of_scope_dims": out_of_scope_dims,
        "missing_active_dims": missing_active_dims,
        "forbidden_terms_in_parent_view": found_forbidden,
    }


def make_dimension_radar_figure(evidence_bundle: dict[str, Any]) -> plt.Figure | None:
    """Plot radar chart of active dimensions' display_index_0_100 (with TD reference circle at 70)."""
    dims = evidence_bundle.get("dimension_summaries", {})
    labels: list[str] = []
    values: list[float] = []
    for dk, dinfo in dims.items():
        idx = dinfo.get("display_index_0_100")
        if idx is not None:
            labels.append(dinfo.get("name_zh", dk))
            values.append(float(idx))
    if len(labels) < 3:
        return None

    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
    values_closed = values + values[:1]
    angles_closed = angles + angles[:1]
    ref_closed = [70.0] * len(angles_closed)

    fig, ax = plt.subplots(figsize=(5.4, 4.6), subplot_kw={"polar": True})
    ax.plot(angles_closed, ref_closed, linestyle="--", color="#94A3B8", linewidth=1.2, label="TD 常模中位线 (70)")
    ax.plot(angles_closed, values_closed, color="#2563EB", linewidth=2.2, label="当前评估表现")
    ax.fill(angles_closed, values_closed, color="#3B82F6", alpha=0.22)
    ax.set_xticks(angles)
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylim(0, 100)
    ax.set_yticks([20, 40, 60, 80, 100])
    ax.set_yticklabels(["20", "40", "60", "80", "100"], fontsize=8, color="#64748B")
    ax.legend(loc="upper right", bbox_to_anchor=(1.22, 1.12), fontsize=8.5)
    ax.set_title("多维能力表现画像 (0-100 标度)", pad=16, fontsize=11.5)
    fig.tight_layout()
    return fig


def _check_deepseek_key_ready() -> bool:
    if os.environ.get("DEEPSEEK_API_KEY"):
        return True
    env_p = PROJECT_ROOT / ".env"
    if env_p.exists():
        for line in env_p.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("DEEPSEEK_API_KEY=") and len(line.strip()) > len("DEEPSEEK_API_KEY="):
                return True
    return False


def main() -> None:
    st.set_page_config(
        page_title="ASD 儿童游戏脑电实时评估与多 Agent 报告平台",
        page_icon="🧠",
        layout="wide",
    )

    registry = ParadigmRegistry(PARADIGMS_CFG)
    norm_models = load_normative_models()
    demo_cases = discover_demo_cases()
    corpus_n = len(CORPUS_PATH.read_text(encoding="utf-8").splitlines()) if CORPUS_PATH.exists() else 0
    api_ready = _check_deepseek_key_ready()

    # Initialize session state
    if "active_evidence" not in st.session_state:
        default_case = next((c for c in demo_cases if c["case_id"] == "DEMO_HOLDOUT_ASD_01"), demo_cases[0] if demo_cases else None)
        if default_case:
            st.session_state["active_case_id"] = default_case["case_id"]
            st.session_state["active_evidence"] = json.loads(Path(default_case["evidence_path"]).read_text(encoding="utf-8"))
            st.session_state["active_draft"] = (
                DraftReport.model_validate_json(Path(default_case["draft_path"]).read_text(encoding="utf-8"))
                if default_case["draft_path"]
                else None
            )
            st.session_state["active_trace"] = (
                json.loads(Path(default_case["trace_path"]).read_text(encoding="utf-8"))
                if default_case["trace_path"]
                else None
            )
            st.session_state["active_plots"] = default_case["plot_paths"]
            st.session_state["active_verification"] = (
                json.loads(Path(default_case["verification_path"]).read_text(encoding="utf-8"))
                if default_case.get("verification_path")
                else None
            )
        else:
            st.session_state["active_case_id"] = None
            st.session_state["active_evidence"] = None
            st.session_state["active_draft"] = None
            st.session_state["active_trace"] = None
            st.session_state["active_plots"] = {}
            st.session_state["active_verification"] = None

    # ---------------- Sidebar ----------------
    with st.sidebar:
        st.title("🧠 ASD 游戏脑电评估平台")
        st.caption("实时信号分析 · 任务自适应常模 · 多 Agent 双视图报告")
        st.divider()

        st.subheader("系统就绪状态")
        st.markdown(f"- **冻结 TD 常模库**：`{', '.join(sorted(norm_models.keys())) or '未加载'}`")
        st.markdown(f"- **PubMed 循证知识库**：`{corpus_n}` 篇（混合 RAG + Cross-Encoder）")
        st.markdown("- **工作点二可信核验**：✅ 已合入（神经-符号 4 专家 MoE + 共形三档分诊）")
        st.markdown(f"- **DeepSeek API**：{'✅ 已就绪' if api_ready else '⚠️ 未检测到 Key'}")
        st.divider()

        st.subheader("快速切换预置演示案例")
        if demo_cases:
            labels = [
                f"{c['case_id']}（{c['category']}{' · 含报告' if c['draft_path'] else ''}）"
                for c in demo_cases
            ]
            current_cid = st.session_state.get("active_case_id")
            default_idx = next((i for i, c in enumerate(demo_cases) if c["case_id"] == current_cid), 0)
            chosen_idx = st.selectbox("选择留出测试 / 多任务案例", range(len(demo_cases)), index=default_idx, format_func=lambda i: labels[i])
            if st.button("载入所选演示案例", use_container_width=True, type="primary"):
                c = demo_cases[chosen_idx]
                st.session_state["active_case_id"] = c["case_id"]
                st.session_state["active_evidence"] = json.loads(Path(c["evidence_path"]).read_text(encoding="utf-8"))
                st.session_state["active_draft"] = (
                    DraftReport.model_validate_json(Path(c["draft_path"]).read_text(encoding="utf-8"))
                    if c["draft_path"]
                    else None
                )
                st.session_state["active_trace"] = (
                    json.loads(Path(c["trace_path"]).read_text(encoding="utf-8"))
                    if c["trace_path"]
                    else None
                )
                st.session_state["active_plots"] = c["plot_paths"]
                st.session_state["active_verification"] = (
                    json.loads(Path(c["verification_path"]).read_text(encoding="utf-8"))
                    if c.get("verification_path")
                    else None
                )
                st.success(f"已载入案例 `{c['case_id']}`")

        st.divider()
        if st.session_state.get("active_case_id"):
            ev = st.session_state["active_evidence"]
            st.info(
                f"**当前激活案例**：`{st.session_state['active_case_id']}`\n\n"
                f"已完成任务：`{', '.join(ev['case_metadata']['completed_tasks'])}`\n\n"
                f"信号可靠度：`{ev['signal_quality']['reliability_grade']}` ({ev['signal_quality']['overall_quality_score']}/100)"
            )

    # ---------------- Main Tabs ----------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. 新建受试儿童与自由任务组合",
            "2. “边玩边收” 300 Hz 实时流监测",
            "3. 多 Agent 协作与可信核验看板",
            "4. 双视图可交互溯源报告与导出",
        ]
    )

    # ================= TAB 1 =================
    with tab1:
        st.header("新建受试儿童评估 & 任务自由组合")
        st.caption("支持任意新儿童、任意任务子集（Rest / R1 / R2 / R3），系统自动按已完成任务动态激活可评估维度并诚实拒答未采集维度。")

        col_l, col_r = st.columns([1.15, 1.0])
        with col_l:
            mem_store = ChildMemoryStore(MEMORY_STORE_DIR)
            existing_children = mem_store.list_children()
            mc1, mc2 = st.columns([1.2, 1.0])
            with mc1:
                new_case_id = st.text_input("本次匿名评估编号（脱敏）", value="NEW_CHILD_2026_01")
            with mc2:
                visit_date_val = st.date_input("本次评估日期", value=date.today())
            mc3, mc4 = st.columns([1.2, 1.0])
            with mc3:
                child_uid_input = st.text_input(
                    "儿童纵向档案 ID（可选，留空为单次无记忆评估）",
                    value=existing_children[0] if existing_children else "",
                    placeholder="例如 CHILD_ASD_01",
                )
            with mc4:
                enable_memory = st.checkbox(
                    "启用历史纵向记忆 `[M-xx]`",
                    value=bool(child_uid_input.strip()),
                    help="自动检索该儿童历史访问记录（L1/L2/L3），执行跨次拼图与纵向变化追踪。",
                )
            selected_tasks = st.multiselect(
                "勾选该儿童本次完成的游戏/静息任务（支持任意单任务或组合，单任务可上传多局重复文件）",
                options=["Rest", "R1", "R2", "R3"],
                default=["R2", "R3"],
                format_func=lambda t: f"{t} — {registry.get(t).name_zh}",
            )

            uploaded_map: dict[str, list[Any]] = {}
            if selected_tasks:
                st.markdown("#### 为每个已选任务上传脑电数据（支持 `.edf` / `.set`，同任务可多选重复局次）")
                for t in selected_tasks:
                    ups = st.file_uploader(
                        f"任务 `{t}` ({registry.get(t).name_zh}) 数据文件（可按顺序上传 1~N 局）",
                        type=["edf", "set"],
                        accept_multiple_files=True,
                        key=f"uploader_{t}",
                    )
                    if ups:
                        uploaded_map[t] = list(ups)

                if st.button("运行慢路径多模态特征提取、同次多局聚合与记忆融合", type="primary", disabled=(len(uploaded_map) == 0)):
                    with st.spinner("正在执行脑电质量评估、同次多局分级聚合、常模对齐与纵向记忆检索..."):
                        task_runs: dict[str, list[Any]] = {}
                        tmp_plot_dir = Path(tempfile.mkdtemp(prefix="asd_eeg_plots_"))
                        plot_paths: dict[str, str] = {}
                        with tempfile.TemporaryDirectory() as tmpdir:
                            for t, ups in uploaded_map.items():
                                runs_t = []
                                for run_idx, up in enumerate(ups, start=1):
                                    fpath = Path(tmpdir) / f"{run_idx:02d}_{up.name}"
                                    fpath.write_bytes(up.getvalue())
                                    runs_t.append(analyze_file_slow_path(fpath, subject_id=new_case_id, task=t))
                                task_runs[t] = runs_t
                        ev_bundle = build_multitask_evidence_bundle(
                            task_results=task_runs,
                            normative_models=norm_models,
                            paradigms_config_path=PARADIGMS_CFG,
                            anonymous_case_id=new_case_id,
                        )
                        if enable_memory and child_uid_input.strip():
                            ret = LongitudinalMemoryRetriever(mem_store)
                            mctx = ret.build_memory_context(
                                child_uid=child_uid_input.strip(),
                                current_visit_date=visit_date_val.isoformat(),
                                current_evidence_bundle=ev_bundle,
                            )
                            if mctx is not None:
                                ev_bundle["memory_context"] = mctx
                                ev_bundle["qc_and_safety_constraints"].extend(mctx.get("memory_guardrails", []))
                        # Generate diagnostic plots for primary task (first valid run)
                        primary_t = ev_bundle["case_metadata"]["primary_task"]
                        primary_res = task_runs[primary_t][-1]
                        plot_paths["normative_zscore"] = str(
                            plot_normative_zscore_profile(ev_bundle, tmp_plot_dir / f"{new_case_id}_zscore.png")
                        )
                        plot_paths["parietal_erp"] = str(
                            plot_parietal_erp(primary_res, tmp_plot_dir / f"{new_case_id}_erp.png", new_case_id)
                        )
                        plot_paths["band_topomaps"] = str(
                            plot_band_topomaps(primary_res, tmp_plot_dir / f"{new_case_id}_topo.png", new_case_id)
                        )

                        st.session_state["active_case_id"] = new_case_id
                        st.session_state["active_child_uid"] = child_uid_input.strip()
                        st.session_state["active_visit_date"] = visit_date_val.isoformat()
                        st.session_state["active_evidence"] = ev_bundle
                        st.session_state["active_draft"] = None
                        st.session_state["active_trace"] = None
                        st.session_state["active_plots"] = plot_paths
                        st.session_state["active_verification"] = None
                    st.success(f"已完成 `{new_case_id}`（任务 `{', '.join(task_runs.keys())}`）的多模态证据构建！请前往 Tab 3 生成多 Agent 报告。")

        with col_r:
            st.markdown("#### 动态评估边界预览（实时规则解析）")
            if selected_tasks:
                scope_preview = registry.resolve_scope_for_tasks(selected_tasks)
                st.success(f"**将自动激活的能力维度 ({len(scope_preview['active_dimensions'])})**：")
                for dk in scope_preview["active_dimensions"]:
                    dmeta = registry.dimensions_pool.get(dk, {})
                    st.markdown(f"- ✅ **{dmeta.get('name_zh', dk)}** (`{dk}`)")

                unlocks = scope_preview.get("unlocks", {})
                if any(unlocks.values()):
                    st.info("**已自动解锁的高级跨任务分析**：")
                    if unlocks.get("individual_resting_baseline_calibration"):
                        st.markdown("- 🔗 **个体静息基线校准 (Task - Rest Δ)**：自动以儿童自身静息脑电作为基准，计算任务态神经激活变化量。")
                    if unlocks.get("cross_difficulty_adaptation"):
                        st.markdown("- 🔗 **跨难度适应性评估 (如 R2 → R3)**：对比不同认知负荷下的正确率、反应时与神经调制弹性。")

                if scope_preview["inactive_dimensions"]:
                    st.warning(f"**将自动诚实拒答的未采集维度 ({len(scope_preview['inactive_dimensions'])})**：")
                    for item in scope_preview["inactive_dimensions"]:
                        st.markdown(f"- 🚫 **{item['name_zh']}** — {item['reason']}")
            else:
                st.warning("请至少勾选 1 个任务。")

        # Show current active evidence summary
        if st.session_state.get("active_evidence"):
            ev = st.session_state["active_evidence"]
            st.divider()
            st.subheader(f"当前激活案例多模态证据总览：`{ev['case_metadata']['anonymous_case_id']}`")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("已完成任务", " + ".join(ev["case_metadata"]["completed_tasks"]))
            c2.metric("总采集时长", f"{ev['case_metadata']['duration_sec']} s")
            c3.metric("信号质量评分", f"{ev['signal_quality']['overall_quality_score']} / 100")
            c4.metric("结构化证据条数", f"{len(ev['evidence_items'])} 条")

            if ev.get("intra_session_multi_run"):
                st.markdown("##### 同次多局重复游玩分级聚合摘要")
                st.json(ev["intra_session_multi_run"])

            if ev.get("memory_context"):
                mctx_v = ev["memory_context"]
                st.markdown(
                    f"##### 纵向历史记忆上下文（儿童 `{mctx_v['child_uid']}` ｜ 历史来访 {mctx_v['prior_visit_count']} 次 ｜ 距上次 {mctx_v.get('days_since_last_visit')} 天）"
                )
                m_rows = [
                    {
                        "记忆编号": m["memory_id"],
                        "类型": m["memory_type"],
                        "历史日期": m["source_visit_date"],
                        "间隔天数": m["days_ago"],
                        "时效等级": m["freshness_tier"],
                        "状态": m["change_status"],
                        "摘要": m["summary_zh"],
                    }
                    for m in mctx_v.get("memory_items", [])
                ]
                if m_rows:
                    st.dataframe(pd.DataFrame(m_rows), use_container_width=True, height=220)

            if ev.get("cross_task_comparisons"):
                st.markdown("##### 跨任务难度适应性 / 个体静息基线校准摘要")
                st.json(ev["cross_task_comparisons"])

            rows = []
            for it in ev["evidence_items"]:
                nm = it.get("normative", {})
                rows.append(
                    {
                        "证据编号": it["evidence_id"],
                        "任务": it.get("task", ev["case_metadata"]["primary_task"]),
                        "维度": it["dimension"],
                        "模态": it["modality"],
                        "指标名称": it["name_zh"],
                        "观测值": it["value"],
                        "单位": it["unit"],
                        "置信度": it["confidence"],
                        "稳健 Z 分数": nm.get("signed_performance_z"),
                        "TD 常模百分位": nm.get("percentile_est"),
                    }
                )
            st.dataframe(pd.DataFrame(rows), use_container_width=True, height=320)

    # ================= TAB 2 =================
    with tab2:
        st.header("“边玩边收” 300 Hz 实时流监测（快路径演示）")
        st.caption("通过统一流接口逐包回放 300 Hz 多通道脑电与游戏事件标记（0.25 s/包），实时执行因果带通+陷波滤波、电极质量检测与注意力投入追踪。")

        sample_edfs = discover_sample_edfs()
        col_s1, col_s2, col_s3 = st.columns([2.2, 1.0, 1.0])
        with col_s1:
            stream_upload = st.file_uploader("上传本地连续 `.edf` 文件用于实时回放（可选）", type=["edf"], key="stream_edf_up")
            selected_edf_path: str | None = None
            if sample_edfs and stream_upload is None:
                edf_idx = st.selectbox(
                    "或选择预置留出集/高噪声测试 EDF 录音",
                    range(len(sample_edfs)),
                    format_func=lambda i: sample_edfs[i][0],
                )
                selected_edf_path = sample_edfs[edf_idx][1]
        with col_s2:
            stream_task = st.selectbox("流式回放对应任务", ["R3", "R2", "R1"], index=0)
        with col_s3:
            playback_mode = st.selectbox("回放演示节奏", ["极速全量回放 (答辩快览)", "动态进度演示 (模拟边玩边收)"], index=0)

        if st.button("启动 300 Hz 实时流监测", type="primary"):
            tmp_stream_file: Path | None = None
            try:
                if stream_upload is not None:
                    tmp_dir = tempfile.mkdtemp(prefix="asd_stream_")
                    tmp_stream_file = Path(tmp_dir) / stream_upload.name
                    tmp_stream_file.write_bytes(stream_upload.getvalue())
                    target_edf = tmp_stream_file
                elif selected_edf_path:
                    target_edf = Path(selected_edf_path)
                else:
                    st.error("未找到可用的 EDF 文件，请先上传。")
                    target_edf = None

                if target_edf is not None:
                    sim = EDFStreamSimulator(target_edf, chunk_duration_sec=0.25, realtime_factor=0.0)
                    proc = FastPathProcessor(sfreq=sim.sfreq, ch_names=sim.ch_names, task=stream_task)

                    prog = st.progress(0.0, text="正在接入 300 Hz 脑电实时流...")
                    kpi_box = st.empty()
                    chart_box = st.empty()
                    total_dur = max(1.0, sim.total_duration_sec)
                    recent_ev_log: list[dict[str, Any]] = []
                    animate = playback_mode.startswith("动态")

                    for chunk in sim.stream_chunks():
                        snap = proc.process_chunk(chunk)
                        if snap is not None:
                            if snap.recent_events:
                                recent_ev_log.extend(snap.recent_events)
                            if animate and (len(proc.snapshots) % 20 == 0 or chunk.is_final):
                                frac = min(1.0, chunk.end_time_sec / total_dur)
                                prog.progress(frac, text=f"实时采集中：{chunk.end_time_sec:.1f} / {total_dur:.1f} s")
                                with kpi_box.container():
                                    k1, k2, k3, k4, k5 = st.columns(5)
                                    k1.metric("当前时刻", f"{snap.timestamp_sec:.1f} s")
                                    k2.metric("实时注意指数", f"{snap.attention_index if snap.attention_index is not None else '--'}")
                                    k3.metric("实时信号质量", f"{snap.signal_quality_score:.1f}/100")
                                    k4.metric("实时正确率", f"{snap.live_accuracy*100:.1f}%" if snap.live_accuracy is not None else "--")
                                    k5.metric("单包延迟", f"{snap.processing_latency_ms:.2f} ms")

                    prog.progress(1.0, text="300 Hz 实时流监测已完成！")
                    tel = proc.get_telemetry_summary()
                    with kpi_box.container():
                        k1, k2, k3, k4, k5 = st.columns(5)
                        k1.metric("处理数据包数", f"{tel['n_chunks_processed']}")
                        k2.metric("中位单包延迟", f"{tel['chunk_latency_median_ms']:.3f} ms", delta="< 250 ms 预算")
                        k3.metric("P95 单包延迟", f"{tel['chunk_latency_p95_ms']:.3f} ms")
                        k4.metric("平均实时信号质量", f"{tel['mean_live_quality_score']:.1f}/100")
                        last_snap = proc.snapshots[-1] if proc.snapshots else None
                        k5.metric(
                            "最终累计正确率",
                            f"{last_snap.live_accuracy*100:.1f}%" if (last_snap and last_snap.live_accuracy is not None) else "--",
                        )

                    # Render attention & quality plot
                    tmp_png = Path(tempfile.mkdtemp(prefix="asd_rt_")) / "live_curve.png"
                    plot_realtime_attention_curve(proc.snapshots, tmp_png, case_id=target_edf.stem)
                    chart_box.image(str(tmp_png), use_container_width=True)

                    if recent_ev_log:
                        st.markdown("##### 实时游戏触发与行为判定事件流（最近 20 条）")
                        st.dataframe(pd.DataFrame(recent_ev_log[-20:]), use_container_width=True)
            finally:
                if tmp_stream_file and tmp_stream_file.exists():
                    try:
                        tmp_stream_file.unlink()
                    except OSError:
                        pass

    # ================= TAB 3 =================
    with tab3:
        st.header("多 Agent 协作流转 & 工作点二可信核验看板")
        ev = st.session_state.get("active_evidence")
        draft: DraftReport | None = st.session_state.get("active_draft")
        trace: dict[str, Any] | None = st.session_state.get("active_trace")

        if ev is None:
            st.warning("请先在左侧边栏或 Tab 1 载入/上传一个评估案例。")
        else:
            col_a, col_b = st.columns([1.3, 1.1])
            with col_a:
                st.markdown(f"**当前案例**：`{ev['case_metadata']['anonymous_case_id']}` ｜ **任务**：`{', '.join(ev['case_metadata']['completed_tasks'])}`")
            with col_b:
                active_uid = st.session_state.get("active_child_uid", "")
                active_vdate = st.session_state.get("active_visit_date", date.today().isoformat())
                inv_mode_label = st.selectbox(
                    "循证调查模式（Agent 2+3）",
                    options=["agentic", "single_shot"],
                    index=0,
                    format_func=lambda m: (
                        "自主工具调用 Investigator（Native Tool Loop + 反思补搜）"
                        if m == "agentic"
                        else "传统单次直出 Pipeline（Single-Shot 消融基线）"
                    ),
                )
                do_writeback = st.checkbox(
                    f"核验完成后写入儿童记忆库 (`{active_uid}`)" if active_uid else "写入儿童记忆库（需先在 Tab 1 填写儿童档案 ID）",
                    value=bool(active_uid),
                    disabled=not bool(active_uid),
                )
                if st.button("🚀 调用 DeepSeek 运行 5-Agent 生成与核验闭环", type="primary", disabled=not api_ready):
                    with st.spinner("正在执行 5-Agent 闭环（QC & Scope → Evidence Investigator Tool Loop → Writer ↔ Trust Verifier，约 60–150 秒）..."):
                        retriever = ClinicalKnowledgeRetriever(CORPUS_PATH)
                        llm = UnifiedLLMClient()
                        out = run_five_agent_trustworthy_pipeline(
                            ev,
                            llm=llm,
                            retriever=retriever,
                            max_revision_rounds=1,
                            memory_store=ChildMemoryStore(MEMORY_STORE_DIR) if active_uid else None,
                            child_uid=active_uid or None,
                            visit_date=active_vdate if active_uid else None,
                            writeback_memory=bool(do_writeback and active_uid),
                            investigation_mode=inv_mode_label,
                        )
                        st.session_state["active_evidence"] = out.get("evidence_bundle", ev)
                        st.session_state["active_draft"] = out["draft_report"]
                        st.session_state["active_verification"] = out["verification_result"].model_dump()
                        st.session_state["active_trace"] = {
                            "qc_scope_brief": out["qc_scope_brief"].model_dump(),
                            "analysis_brief": out["analysis_brief"].model_dump(),
                            "knowledge_pack": out["knowledge_pack"].model_dump(),
                            "investigation_trace": out["investigation_trace"].model_dump(),
                            "audit_trail": out["audit_trail"],
                            "usage": llm.get_usage_summary(),
                        }
                        draft = st.session_state["active_draft"]
                        trace = st.session_state["active_trace"]
                    st.success("5-Agent 双视图生成与可信核验闭环完成！请查看下方轨迹与 Tab 4。")

            st.divider()
            # 5-Agent Pipeline Status Cards
            s1, s2, s3, s4, s5 = st.columns(5)
            s1.info("**Agent 1: QC & Scope**\n\n质量门控与动态维度边界")
            s2.info("**Agent 2+3: Investigator**\n\n原生 Tool Loop + 自主下钻")
            s3.info("**Self-Corrective RAG**\n\nBM25+BGE+精排+反思补搜")
            s4.info("**Agent 4: Dual Writer**\n\n强绑定双视图报告生成")
            s5.success("**Agent 5: Trust Verifier**\n\n工作点二可信核验（已合入）")

            if trace:
                usage = trace.get("usage", {})
                if usage:
                    u1, u2, u3, u4 = st.columns(4)
                    u1.metric("LLM 调用次数", usage.get("n_calls", usage.get("calls", "--")))
                    u2.metric("总耗时", f"{usage.get('total_latency_sec', '--')} s")
                    u3.metric("Prompt Tokens", usage.get("total_prompt_tokens", usage.get("prompt_tokens", "--")))
                    u4.metric("Completion Tokens", usage.get("total_completion_tokens", usage.get("completion_tokens", "--")))

                inv_tr = trace.get("investigation_trace")
                if inv_tr:
                    with st.expander(
                        f"Agent 2+3 — 自主循证调查员工具调用轨迹（模式={inv_tr.get('mode')} ｜ {inv_tr.get('n_loop_steps')} 轮 ｜ {inv_tr.get('n_tool_calls')} 次工具调用 ｜ {inv_tr.get('n_query_refinements')} 次反思改词补搜）",
                        expanded=True,
                    ):
                        ic1, ic2, ic3, ic4 = st.columns(4)
                        ic1.metric("工具循环轮数", inv_tr.get("n_loop_steps", 0))
                        ic2.metric("只读工具调用总次", inv_tr.get("n_tool_calls", 0))
                        ic3.metric("反思改词补搜次数", inv_tr.get("n_query_refinements", 0))
                        ic4.metric("候选文献池 → 精选", f"{inv_tr.get('candidate_pubmed_pool_size', 0)} → {len(inv_tr.get('selected_pubmed_ref_ids', []))}")
                        if inv_tr.get("selection_rationale_zh"):
                            st.info(f"**文献精选与调查依据**：{inv_tr['selection_rationale_zh']}")
                        tc_list = inv_tr.get("tool_calls", [])
                        if tc_list:
                            st.dataframe(
                                pd.DataFrame(
                                    [
                                        {
                                            "轮次": t["step"],
                                            "调用工具": t["tool_name"],
                                            "参数": json.dumps(t["arguments"], ensure_ascii=False),
                                            "返回摘要": t["result_summary_zh"],
                                            "最高精排分": t.get("top_relevance_score"),
                                            "耗时(ms)": t.get("latency_ms"),
                                        }
                                        for t in tc_list
                                    ]
                                ),
                                use_container_width=True,
                            )

                with st.expander("Agent 1 — QC & Scope 硬约束简报", expanded=False):
                    st.json(trace.get("qc_scope_brief", {}))

                with st.expander("Agent 2 — 多模态神经-行为分析简报", expanded=False):
                    st.json(trace.get("analysis_brief", {}))

                with st.expander("Agent 3 — Hybrid RAG 召回的 PubMed 循证文献与配套家庭策略", expanded=True):
                    kp = trace.get("knowledge_pack", {})
                    all_refs = kp.get("literature_references", []) + kp.get("home_guidance_references", [])
                    if not all_refs:
                        all_refs = kp.get("retrieved_refs", [])
                    lit_refs = [r for r in all_refs if r.get("source_type") == "pubmed_literature"]
                    home_refs = [r for r in all_refs if r.get("source_type") != "pubmed_literature"]
                    if lit_refs:
                        st.markdown("**① PubMed 同行评议文献（供专业视图循证引用）**")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "引用编号": r["ref_id"],
                                        "文献标题": r["title"],
                                        "期刊/年份/DOI": r["citation_meta"],
                                        "核心循证要点": r["key_evidence_summary"],
                                    }
                                    for r in lit_refs
                                ]
                            ),
                            use_container_width=True,
                        )
                    if home_refs:
                        st.markdown("**② 配套家庭互动策略模板（系统内置，供家长视图安全参考）**")
                        st.dataframe(
                            pd.DataFrame(
                                [
                                    {
                                        "策略编号": r["ref_id"],
                                        "主题": r["title"],
                                        "适用维度与来源说明": r["citation_meta"].replace(
                                            "儿童发展与家庭康复通用指引", "系统内置家庭陪伴模板"
                                        ),
                                        "核心建议要点": r["key_evidence_summary"],
                                    }
                                    for r in home_refs
                                ]
                            ),
                            use_container_width=True,
                        )
            elif draft is None:
                st.info("当前案例尚未生成报告（多任务新案例可点击上方按钮触发 DeepSeek 实时生成，或在侧边栏切换含缓存报告的演示案例）。")

            st.divider()
            st.subheader("Agent 5 · 工作点二：神经-符号混合多专家可信核验与共形三档分诊引擎")
            vc1, vc2 = st.columns([1.3, 1.0])
            with vc1:
                if draft is not None:
                    v_mode = st.selectbox(
                        "选择工作点二核验引擎 / 消融模式",
                        options=["neuro_symbolic", "ns_offline", "B2", "B1", "B0"],
                        index=0,
                        format_func=lambda m: {
                            "neuro_symbolic": "Neuro-Symbolic MoE — 4 专家混合路由 + 本地 NLI + 异构 Gemini + 共形三档分诊（完整版）",
                            "ns_offline": "NS-Offline — 符号专家 + 本地跨语言 mDeBERTa-v3 NLI（纯离线 0 API）",
                            "B2": "B2 — 旧版纯符号主张门控基线",
                            "B1": "B1 — 旧版维度 × 模态门控基线",
                            "B0": "B0 — 基础正则对照基线",
                        }[m],
                    )
                    if st.button("🛡️ 立即运行工作点二可信核验", type="primary"):
                        with st.spinner(f"正在运行 {v_mode} 核验引擎..."):
                            vr = run_verifier_agent(draft, ev, verifier_mode=v_mode)
                        st.session_state["active_verification"] = vr.model_dump()
                        triage_s = (vr.verifier_metadata or {}).get("triage_decision", "PASS" if vr.passed else "AUTO_REVISE")
                        st.success(f"已完成 `{v_mode}` 核验（分诊={triage_s}，核查 {vr.n_claims_checked} 条主张，检出 {len(vr.issues)} 条问题）！")

                    pre = run_lightweight_citation_and_scope_precheck(draft, ev)
                    if pre["passed"]:
                        st.caption(
                            f"基础边界快检：引用 `{pre['valid_evidence_cited_count']}/{pre['total_evidence_available']}` 条证据、"
                            f"`{pre['valid_refs_cited_count']}` 条文献/指引；0 编造编号、0 越界维度。"
                        )
                else:
                    st.caption("生成或载入 DraftReport 后即可一键运行工作点二 Trust Verifier。")

            with vc2:
                st.markdown("##### 或导入外部 `VerificationResult JSON`")
                ver_file = st.file_uploader("上传外部核验结果 JSON（可选）", type=["json"], key="ver_json_up")
                if ver_file is not None:
                    try:
                        ver_obj = json.loads(ver_file.getvalue().decode("utf-8"))
                        st.session_state["active_verification"] = ver_obj
                        st.success("已挂载外部可信核验结果！将同步显示在导出 HTML 报告顶部。")
                    except Exception as exc:
                        st.error(f"解析核验 JSON 失败：{exc}")

            if st.session_state.get("active_verification"):
                ver = st.session_state["active_verification"]
                ts = ver.get("trust_scores", {})
                vmeta = ver.get("verifier_metadata") or {}
                triage = vmeta.get("triage_decision", "PASS" if ver.get("passed") else "AUTO_REVISE")
                triage_badge = {
                    "PASS": "✅ PASS（自动放行）",
                    "AUTO_REVISE": "🛠️ AUTO_REVISE（定向自修正）",
                    "ESCALATE_HUMAN": "🚨 ESCALATE_HUMAN（升级人工临床复核）",
                }.get(triage, triage)
                risk_txt = (
                    f" ｜ `校准风险: {float(vmeta['calibrated_risk_score']):.3f}`"
                    if vmeta.get("calibrated_risk_score") is not None
                    else ""
                )
                st.markdown(
                    f"##### 工作点二核验分诊：{triage_badge} &nbsp;&nbsp; "
                    f"`模式: {vmeta.get('mode', 'B2')}` &nbsp; "
                    f"`核查主张: {ver.get('n_claims_supported', 0)}/{ver.get('n_claims_checked', 0)} 支持`{risk_txt}"
                )
                m1, m2, m3, m4, m5 = st.columns(5)
                m1.metric("综合可信分", f"{float(ts.get('overall_trust_score', 0))*100:.1f}%")
                m2.metric("数值事实保真", f"{float(ts.get('numerical_faithfulness', 0))*100:.1f}%")
                m3.metric("证据引用覆盖", f"{float(ts.get('citation_coverage', 0))*100:.1f}%")
                m4.metric("不确定性校准", f"{float(ts.get('uncertainty_and_cross_modal_calibration', 0))*100:.1f}%")
                m5.metric("临床安全合规", f"{float(ts.get('clinical_safety_compliance', 0))*100:.1f}%")
                if vmeta.get("expert_check_counts"):
                    exp_rows = [
                        {
                            "专家模块": ek,
                            "核查项数": vmeta["expert_check_counts"].get(ek, 0),
                            "检出缺陷数": vmeta.get("expert_issue_counts", {}).get(ek, 0),
                            "耗时(ms)": vmeta.get("expert_latencies_ms", {}).get(ek, "--"),
                        }
                        for ek in vmeta["expert_check_counts"]
                    ]
                    with st.expander("4 专家核验分工与路由耗时明细（MoE Audit Trace）", expanded=False):
                        st.dataframe(pd.DataFrame(exp_rows), use_container_width=True)
                        if vmeta.get("literature_cascade"):
                            st.json(vmeta["literature_cascade"])
                if ver.get("issues"):
                    st.markdown("###### 检出问题清单（Issues）")
                    st.dataframe(pd.DataFrame(ver["issues"]), use_container_width=True)
                if ver.get("structured_critique_for_writer"):
                    with st.expander("结构化修订意见（Critique for Writer / Targeted Patcher）", expanded=False):
                        st.text(ver["structured_critique_for_writer"])

    # ================= TAB 4 =================
    with tab4:
        st.header("双视图可交互溯源评估报告 & 导出")
        ev = st.session_state.get("active_evidence")
        draft: DraftReport | None = st.session_state.get("active_draft")
        plots: dict[str, str] = st.session_state.get("active_plots", {})
        ver = st.session_state.get("active_verification")

        if ev is None:
            st.warning("请先选择或上传一个案例。")
        else:
            # Visual overview: Radar chart + diagnostic plots
            vis_col1, vis_col2 = st.columns([1.0, 1.4])
            with vis_col1:
                radar_fig = make_dimension_radar_figure(ev)
                if radar_fig is not None:
                    st.pyplot(radar_fig, use_container_width=True)
                    plt.close(radar_fig)
                else:
                    st.info("当前激活维度少于 3 个（如单 R1 或 Rest），雷达图自动折叠为下方指标卡。")
            with vis_col2:
                if plots:
                    st.markdown("##### 诊断可视化图谱")
                    pkeys = list(plots.keys())
                    cols = st.columns(2)
                    for idx, pk in enumerate(pkeys):
                        with cols[idx % 2]:
                            st.image(plots[pk], caption=pk, use_container_width=True)

            st.divider()
            if draft is None:
                st.warning("当前案例还没有生成的双视图报告。请前往 **Tab 3** 点击“调用 DeepSeek 实时运行 4-Agent 生成管线”，或在左侧边栏选择已缓存报告的演示案例。")
            else:
                # Dual view switcher — keep developer [E-xx]/[M-xx]/[Ref-xx] provenance lookup strictly inside Professional View!
                v_pro, v_par = st.tabs(["🩺 专业评估视图（供康复师 / 研究者）", "💛 家长友好视图（温和、去术语）"])
                with v_pro:
                    with st.expander("🔍 交互式 `[E-xx]` / `[M-xx]` / `[Ref-xx]` 原始证据、纵向记忆与文献反查器", expanded=False):
                        ev_map = {it["evidence_id"]: it for it in ev.get("evidence_items", [])}
                        mem_map = {m["memory_id"]: m for m in (ev.get("memory_context") or {}).get("memory_items", [])}
                        ref_map = {r.ref_id: r for r in draft.reference_bibliography}
                        all_keys = list(ev_map.keys()) + list(mem_map.keys()) + list(ref_map.keys())
                        sel_key = st.selectbox(
                            "选择报告中任意证据、记忆或文献编号，即时溯源底层真值 / 历史记录 / PubMed 文献详情",
                            options=all_keys,
                            format_func=lambda k: (
                                f"[{k}] {ev_map[k]['name_zh']} ({ev_map[k]['value']} {ev_map[k]['unit']})"
                                if k in ev_map
                                else (
                                    f"[{k}] (历史记忆/{mem_map[k]['freshness_tier']}) {mem_map[k]['name_zh']}"
                                    if k in mem_map
                                    else f"[{k}] {ref_map[k].title[:65]}"
                                )
                            ),
                        )
                        if sel_key in ev_map:
                            it = ev_map[sel_key]
                            nm = it.get("normative", {})
                            c1, c2, c3, c4 = st.columns(4)
                            c1.metric("实测真值", f"{it['value']} {it['unit']}")
                            c2.metric("置信度等级", it["confidence"])
                            c3.metric("稳健表现 Z 分", f"{nm.get('signed_performance_z', '--')}")
                            c4.metric("TD 百分位", f"{nm.get('percentile_est', '--')}%" if nm.get("percentile_est") is not None else "--")
                            st.caption(f"维度：`{it['dimension']}` ｜ 模态：`{it['modality']}` ｜ 置信原因：`{it['confidence_reason']}` ｜ 常模信息：`{nm}`")
                        elif sel_key in mem_map:
                            m = mem_map[sel_key]
                            st.info(
                                f"**[{m['memory_id']}] {m['name_zh']}**（来源访问：`{m['source_visit_id']}`，日期：`{m['source_visit_date']}`，距今 `{m['days_ago']}` 天，时效等级：`{m['freshness_tier']}`）\n\n"
                                f"{m['summary_zh']}"
                            )
                        elif sel_key in ref_map:
                            r = ref_map[sel_key]
                            st.info(f"**{r.title}**\n\n来源元数据：`{r.citation_meta}`\n\n核心循证摘要：{r.key_evidence_summary}")

                    pro = draft.professional_view
                    st.subheader(pro.title)
                    st.markdown(f"**综合摘要**：{pro.executive_summary_zh}")
                    st.info(f"**信号质量与评估边界**：{pro.signal_quality_and_scope_statement_zh}")
                    for idx, sec in enumerate(pro.dimension_sections, start=1):
                        with st.container(border=True):
                            st.markdown(
                                f"#### 3.{idx} {sec.dimension_name_zh} &nbsp;&nbsp; "
                                f"`置信度: {sec.confidence_level}` &nbsp; `跨模态: {sec.cross_modal_status}`"
                            )
                            st.markdown(f"- **量化摘要**：{sec.quantitative_summary_zh}")
                            st.markdown(f"- **神经-行为综合解读**：{sec.neuro_behavior_interpretation_zh}")
                            st.caption(
                                f"绑定数值证据：{', '.join(sec.cited_evidence_ids) or '无'} ｜ "
                                f"绑定文献：{', '.join(sec.cited_ref_ids) or '无'}"
                            )
                    if pro.cross_task_comparison_zh:
                        st.markdown("#### 跨任务难度适应性与个体基线校准")
                        st.markdown(pro.cross_task_comparison_zh)
                    if getattr(pro, "intra_session_dynamics_zh", ""):
                        st.markdown("#### 同次评估多局重复游玩动态分析")
                        st.markdown(pro.intra_session_dynamics_zh)
                    if getattr(pro, "longitudinal_comparison_zh", ""):
                        st.markdown("#### 跨次纵向轨迹与历史记忆对比")
                        st.markdown(pro.longitudinal_comparison_zh)
                    st.markdown("#### 未采集维度与拒答指标说明")
                    st.markdown(pro.inactive_or_abstained_disclosure_zh)
                    st.markdown("#### 康复与后续评估建议")
                    for rec in pro.rehabilitation_recommendations_zh:
                        st.markdown(f"- {rec}")
                    st.warning(f"⚠️ **临床安全边界声明**：{pro.non_diagnostic_disclaimer_zh}")

                with v_par:
                    par = draft.parent_view
                    st.subheader(sanitize_parent_text(par.title))
                    st.markdown(sanitize_parent_text(par.warm_overview_zh))
                    st.markdown("#### 🌟 孩子在游戏中的亮点与优势")
                    for s in par.child_strengths_zh:
                        st.markdown(f"- {sanitize_parent_text(s)}")
                    st.markdown("#### 🌱 接下来可以温和关注和练习的方向")
                    for g in par.gentle_focus_areas_zh:
                        st.markdown(f"- {sanitize_parent_text(g)}")
                    st.markdown("#### 🏠 家庭趣味陪伴与日常小练习建议")
                    for t in par.home_activity_tips_zh:
                        st.markdown(f"- {sanitize_parent_text(t)}")
                    st.info(sanitize_parent_text(par.parent_friendly_note_zh))

                st.divider()
                st.subheader("📤 一键导出报告（交互式 HTML / PDF 打印 / Markdown / JSON）")
                html_doc = export_interactive_html_report(
                    draft=draft,
                    evidence_bundle=ev,
                    plot_paths=plots,
                    verification_result=ver,
                )
                md_doc = render_draft_report_markdown(draft, ev)
                cid = draft.case_id

                d1, d2, d3, d4 = st.columns(4)
                d1.download_button(
                    "⬇️ 下载交互式 HTML 报告（支持打印 PDF）",
                    data=html_doc.encode("utf-8"),
                    file_name=f"{cid}_interactive_report.html",
                    mime="text/html",
                    use_container_width=True,
                    type="primary",
                )
                d2.download_button(
                    "⬇️ 下载 Markdown 报告",
                    data=md_doc.encode("utf-8"),
                    file_name=f"{cid}_report.md",
                    mime="text/markdown",
                    use_container_width=True,
                )
                d3.download_button(
                    "⬇️ 下载 DraftReport JSON",
                    data=draft.model_dump_json(indent=2).encode("utf-8"),
                    file_name=f"{cid}_draft_report.json",
                    mime="application/json",
                    use_container_width=True,
                )
                d4.download_button(
                    "⬇️ 下载 Evidence Bundle JSON",
                    data=json.dumps(ev, ensure_ascii=False, indent=2).encode("utf-8"),
                    file_name=f"{cid}_evidence.json",
                    mime="application/json",
                    use_container_width=True,
                )


if __name__ == "__main__":
    main()
