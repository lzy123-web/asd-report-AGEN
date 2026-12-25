"""Generate 4 publication-grade 300 DPI thesis figures for Work Point 2 (fig8 ~ fig11).

Outputs saved to `outputs/phase6/figures/`:
- fig8_work2_main_comparison.png:     Exp-W2-1 Main comparison + 9-category F1 heatmap
- fig9_work2_module_ablation.png:     Exp-W2-2 Component ablation study
- fig10_work2_calibration_triage.png: Exp-W2-3 Trust score separation, Split-Conformal Risk-Coverage & 3-Way Triage
- fig11_work2_closed_loop_convergence.png: Exp-W2-4 Round 0 -> Full Rewrite vs Targeted Field Patching convergence
"""

from __future__ import annotations

import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.verification.calibration import compute_risk_coverage_curve

RESULTS_DIR = PROJECT_ROOT / "outputs" / "work2" / "eval_results"
FIG_DIR = PROJECT_ROOT / "outputs" / "phase6" / "figures"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

CAT_ORDER = [
    "clinical_safety_violation",
    "scope_violation",
    "numerical_mismatch",
    "direction_reversal",
    "fabricated_citation",
    "missing_citation",
    "qc_overconfidence",
    "cross_modal_inconsistency",
    "parent_pro_contradiction",
]
CAT_LABELS_ZH = [
    "临床诊断安全",
    "未测维度越界",
    "数值/复合句误差",
    "方向/纵向反转",
    "编造证据/文献",
    "文献摘要错配",
    "低质/弃权过自信",
    "跨模态不一致",
    "家长-专业矛盾",
]


def _load_json(name: str) -> dict:
    p = RESULTS_DIR / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def plot_fig8_main_comparison() -> None:
    tb_sym = _load_json("trustbench_v2_test_symbolic_baselines.json")
    tb_main = _load_json("trustbench_v2_test_exp_w2_1_main.json")
    tb_dp = _load_json("trustbench_v2_test_exp_w2_1_deepseek.json")
    r3_sym = _load_json("frozen_r3_test_symbolic_baselines.json")
    r3_main = _load_json("frozen_r3_test_exp_w2_1_main.json")
    r3_dp = _load_json("frozen_r3_test_exp_w2_1_deepseek.json")

    tb = {**tb_sym, **tb_dp, **tb_main}
    r3 = {**r3_sym, **r3_dp, **r3_main}

    method_keys = [
        ("B0", "B0 正则基线"),
        ("B1_symbolic", "B1 纯符号 v0.1"),
        ("ns_offline", "NS-Offline\n(符号+本地NLI)"),
        ("pure_llm_deepseek", "Pure LLM\n(DeepSeek 同源)"),
        ("pure_llm_gemini", "Pure LLM\n(Gemini 异源)"),
        ("neuro_symbolic", "Ours 神经-符号\n4专家 MoE"),
    ]
    present = [(k, lbl) for k, lbl in method_keys if k in tb]
    if not present:
        print("Skip fig8: missing main results.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.2), gridspec_kw={"width_ratios": [1.15, 1.05]})
    fig.suptitle("Exp-W2-1：神经-符号混合多专家可信核验主对比（ASD-TrustBench v2 锁定测试集 n=90 & 外部冻结 R3 集 n=36）", fontsize=13.5, fontweight="bold", y=0.98)

    # Panel A: Grouped bars on TrustBench v2 Test (Micro F1, Macro F1, Clinical Safety Recall, Frozen R3 Micro F1)
    x = np.arange(len(present))
    w = 0.20
    micro_f1 = [tb[k]["micro"]["F1"] or 0.0 for k, _ in present]
    macro_f1 = [tb[k]["macro_f1"] or 0.0 for k, _ in present]
    safe_rec = [tb[k]["by_category"]["clinical_safety_violation"]["recall"] or 0.0 for k, _ in present]
    r3_f1 = [(r3[k]["micro"]["F1"] or 0.0) if k in r3 else 0.0 for k, _ in present]

    b1 = ax1.bar(x - 1.5 * w, micro_f1, w, label="TrustBench v2 Micro F1", color="#2563eb")
    b2 = ax1.bar(x - 0.5 * w, macro_f1, w, label="TrustBench v2 Macro F1", color="#0d9488")
    b3 = ax1.bar(x + 0.5 * w, safe_rec, w, label="临床诊断安全 Recall", color="#dc2626")
    b4 = ax1.bar(x + 1.5 * w, r3_f1, w, label="外部冻结 R3 集 Micro F1", color="#7c3aed")

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            if h > 0.01:
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.8)
    ax1.set_ylim(0, 1.14)
    ax1.set_ylabel("得分 (0–1)", fontsize=10)
    ax1.set_title("(A) 总体检测 F1、临床安全召回与外部冻结集跨集泛化", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper left", fontsize=8.5, ncol=2)

    # Panel B: 9-category F1 Heatmap on TrustBench v2 Test
    mat = np.zeros((len(CAT_ORDER), len(present)))
    for j, (k, _) in enumerate(present):
        for i, cat in enumerate(CAT_ORDER):
            val = tb[k]["by_category"].get(cat, {}).get("F1")
            mat[i, j] = float(val) if val is not None else 0.0

    im = ax2.imshow(mat, cmap="YlGnBu", vmin=0.0, vmax=1.0, aspect="auto")
    ax2.set_xticks(np.arange(len(present)))
    ax2.set_xticklabels([lbl.replace("\n", " ") for _, lbl in present], rotation=22, ha="right", fontsize=8.2)
    ax2.set_yticks(np.arange(len(CAT_ORDER)))
    ax2.set_yticklabels(CAT_LABELS_ZH, fontsize=9)
    ax2.set_title("(B) 9 大临床缺陷细粒度类别 F1 热力图（TrustBench v2 Test）", fontsize=11, fontweight="bold")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax2.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8.5, color="white" if v >= 0.62 else "#0f172a", fontweight="bold" if j == len(present) - 1 else "normal")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.045, pad=0.03)
    cbar.set_label("类别 F1", fontsize=9)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig8_work2_main_comparison.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def plot_fig9_ablation() -> None:
    tb_main = _load_json("trustbench_v2_test_exp_w2_1_main.json")
    tb_abl = _load_json("trustbench_v2_test_exp_w2_2_ablation.json")
    all_m = {**tb_main, **tb_abl}

    variants = [
        ("neuro_symbolic", "完整框架\n(Full MoE)"),
        ("ns_no_decomposer", "- 支柱一\n复合句拆解"),
        ("ns_no_symbolic", "- Expert 1\n符号算术专家"),
        ("ns_no_nli", "- Expert 2 L1\n本地 NLI 过滤"),
        ("ns_no_pragmatic_safety", "- Expert 3\n语用安全专家"),
        ("ns_no_consistency", "- Expert 4\n三元一致专家"),
        ("ns_no_calibration", "- 支柱三\n风险衰减评分"),
    ]
    present = [(k, lbl) for k, lbl in variants if k in all_m]
    if len(present) < 2:
        print("Skip fig9: missing ablation results.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.4))
    fig.suptitle("Exp-W2-2：工作点二各核心组件消融实证（ASD-TrustBench v2 Test, n=90）", fontsize=13, fontweight="bold", y=0.98)

    x = np.arange(len(present))
    w = 0.28
    mf1 = [all_m[k]["micro"]["F1"] or 0.0 for k, _ in present]
    rec = [all_m[k]["micro"]["recall"] or 0.0 for k, _ in present]
    auroc = [all_m[k]["report_level"]["auroc_from_trust_score"] or 0.0 for k, _ in present]

    b1 = ax1.bar(x - w, mf1, w, label="Micro F1", color="#2563eb")
    b2 = ax1.bar(x, rec, w, label="Micro Recall", color="#10b981")
    b3 = ax1.bar(x + w, auroc, w, label="Trust Score AUROC", color="#f59e0b")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in present], fontsize=8.2)
    ax1.set_ylim(0, 1.14)
    ax1.set_ylabel("得分 (0–1)")
    ax1.set_title("(A) 移除各组件后的检测性能与校准判别力变化", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)

    # Panel B: False-Approval Rate & Trust Gap
    fa = [all_m[k]["report_level"]["defective_false_approval_rate"] for k, _ in present]
    gap = [all_m[k]["report_level"]["trust_score_mean_gap"] for k, _ in present]
    w2 = 0.34
    b4 = ax2.bar(x - w2 / 2, fa, w2, label="缺陷报告误放率 (越低越好)", color="#ef4444")
    b5 = ax2.bar(x + w2 / 2, gap, w2, label="合法-缺陷可信分均值差 (越高越好)", color="#6366f1")
    for bars in (b4, b5):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl in present], fontsize=8.2)
    ax2.set_ylim(0, max(max(fa + gap) + 0.14, 0.65))
    ax2.set_ylabel("比率 / 分差")
    ax2.set_title("(B) 缺陷误放风险与评分分离度退化分析", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig9_work2_module_ablation.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def plot_fig10_calibration_triage() -> None:
    tb_sym = _load_json("trustbench_v2_test_symbolic_baselines.json")
    tb_main = _load_json("trustbench_v2_test_exp_w2_1_main.json")
    if "B1_symbolic" not in tb_sym or "neuro_symbolic" not in tb_main:
        print("Skip fig10: missing baseline or main test results.")
        return

    b1_rows = tb_sym["B1_symbolic"]["rows"]
    ns_rows = tb_main["neuro_symbolic"]["rows"]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(16.0, 5.1))
    fig.suptitle("Exp-W2-3：风险感知可信度校准与 Split-Conformal 三档临床分诊实证（TrustBench v2 Test, n=90）", fontsize=13, fontweight="bold", y=0.98)

    # Panel A: Trust Score Separation Box/Violin Comparison (B1_symbolic vs Ours)
    b1_allow = [r["overall_trust_score"] for r in b1_rows if r["side"] == "allow"]
    b1_err = [r["overall_trust_score"] for r in b1_rows if r["side"] == "error"]
    ns_allow = [r["overall_trust_score"] for r in ns_rows if r["side"] == "allow"]
    ns_err = [r["overall_trust_score"] for r in ns_rows if r["side"] == "error"]

    bp = ax1.boxplot(
        [b1_allow, b1_err, ns_allow, ns_err],
        tick_labels=["旧版 B1\n合法侧", "旧版 B1\n缺陷侧", "Ours\n合法侧", "Ours\n缺陷侧"],
        patch_artist=True,
        widths=0.52,
    )
    colors = ["#93c5fd", "#fca5a5", "#10b981", "#dc2626"]
    for patch, c in zip(bp["boxes"], colors):
        patch.set_facecolor(c)
        patch.set_alpha(0.78)
    ax1.set_ylim(0.0, 1.08)
    ax1.set_ylabel("综合可信分 (Overall Trust Score)")
    ax1.set_title(
        f"(A) 评分区分度跃升\n旧版 AUROC={tb_sym['B1_symbolic']['report_level']['auroc_from_trust_score']:.3f} → Ours AUROC={tb_main['neuro_symbolic']['report_level']['auroc_from_trust_score']:.3f}",
        fontsize=10, fontweight="bold",
    )
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Risk-Coverage Curve (B1 vs Ours)
    y_b1 = [1 if r["side"] == "error" else 0 for r in b1_rows]
    r_b1 = [1.0 - r["overall_trust_score"] for r in b1_rows]
    y_ns = [1 if r["side"] == "error" else 0 for r in ns_rows]
    r_ns = [r["calibrated_risk_score"] for r in ns_rows]

    rc_b1 = compute_risk_coverage_curve(y_b1, r_b1)
    rc_ns = compute_risk_coverage_curve(y_ns, r_ns)

    ax2.plot([p["coverage"] for p in rc_b1], [p["selective_risk"] for p in rc_b1], "--o", color="#94a3b8", markersize=3.5, label="旧版纯符号 B1 (平权评分)")
    ax2.plot([p["coverage"] for p in rc_ns], [p["selective_risk"] for p in rc_ns], "-s", color="#2563eb", markersize=4.5, linewidth=2.2, label="Ours (Split-Conformal 校准风险)")
    ax2.axhline(0.05, color="#dc2626", linestyle=":", linewidth=1.6, label="目标高危误放风险界 δ = 0.05")
    ax2.set_xlabel("自动放行覆盖率 (Coverage)")
    ax2.set_ylabel("放行样本中的缺陷风险 (Selective Risk)")
    ax2.set_title("(B) 选择性分类 Risk-Coverage 曲线", fontsize=10, fontweight="bold")
    ax2.set_xlim(0.0, 1.02)
    ax2.set_ylim(-0.02, 0.58)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper left", fontsize=8.3)

    # Panel C: 3-Way Clinical Triage Breakdown (Clean vs Repairable Major Error vs High-Risk Critical Error)
    from src.verification.calibration import SplitConformalCalibrator
    from src.agents.schemas import VerificationIssue
    cal_path = PROJECT_ROOT / "outputs" / "work2" / "conformal_calibrator.json"
    cal_obj = SplitConformalCalibrator.load(cal_path) if cal_path.exists() else None

    def _triage_of(r: dict) -> str:
        if cal_obj is not None and r.get("calibration_features"):
            iss_objs = [
                type("_I", (), {"category": i["category"], "severity": i["severity"]})()
                for i in (r.get("all_issues") or [])
            ]
            return cal_obj.predict_triage(r["calibration_features"], issues=iss_objs)["triage_decision"]
        return r["triage_decision"]

    crit_cats = {"clinical_safety_violation", "scope_violation", "fabricated_citation"}
    groups = [
        ("合法合规报告\n(Allow, n=45)", [r for r in ns_rows if r["side"] == "allow"]),
        ("局部可修缺陷\n(Major Err, n=30)", [r for r in ns_rows if r["side"] == "error" and r["category"] not in crit_cats]),
        ("高危红线缺陷\n(Critical Err, n=15)", [r for r in ns_rows if r["side"] == "error" and r["category"] in crit_cats]),
    ]
    triage_cats = [("PASS", "PASS 自动放行", "#10b981"), ("AUTO_REVISE", "AUTO_REVISE 定向修补", "#f59e0b"), ("ESCALATE_HUMAN", "ESCALATE_HUMAN 人工复核", "#dc2626")]
    gx = np.arange(len(groups))
    bottom = np.zeros(len(groups))
    for tk, tlbl, col in triage_cats:
        vals = [sum(1 for r in g_rows if _triage_of(r) == tk) / max(len(g_rows), 1) * 100.0 for _, g_rows in groups]
        bars = ax3.bar(gx, vals, bottom=bottom, width=0.52, label=tlbl, color=col, alpha=0.88)
        for idx_b, v in enumerate(vals):
            if v >= 6.0:
                ax3.text(gx[idx_b], bottom[idx_b] + v / 2, f"{v:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += np.asarray(vals)

    ax3.set_xticks(gx)
    ax3.set_xticklabels([g[0] for g in groups], fontsize=8.5)
    ax3.set_ylim(0, 125)
    ax3.set_ylabel("分诊决策占比 (%)")
    ax3.set_title("(C) Split-Conformal 三档临床分诊矩阵", fontsize=10, fontweight="bold")
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=7.6, ncol=1)

    plt.tight_layout(rect=[0, 0, 1, 0.93])
    out = FIG_DIR / "fig10_work2_calibration_triage.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def plot_fig11_closed_loop() -> None:
    cl = _load_json("exp_w2_4_closed_loop_convergence.json")
    if not cl:
        print("Skip fig11: missing closed-loop results.")
        return

    r0 = cl["round0_aggregate"]
    fr = cl["full_rewrite_aggregate"]
    tp = cl["targeted_patch_aggregate"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.8, 5.2))
    fig.suptitle(f"Exp-W2-4：核验驱动闭环自修正实证对比（n={cl['n_cases']} 例涵盖多任务/低质/记忆/文献缺陷）", fontsize=13, fontweight="bold", y=0.98)

    # Panel A: Pass Rate, Defect Repair Rate, Trust Score
    metrics = ["核验通过率\n(Pass Rate)", "缺陷自动修复率\n(Repair Rate)", "综合可信分\n(Mean Trust)"]
    x = np.arange(len(metrics))
    w = 0.25
    v_r0 = [r0["pass_rate"], 0.0, r0["mean_trust_score"]]
    v_fr = [fr["pass_rate"], fr["defect_repair_rate"], fr["mean_trust_score"]]
    v_tp = [tp["pass_rate"], tp["defect_repair_rate"], tp["mean_trust_score"]]

    b1 = ax1.bar(x - w, v_r0, w, label="Round 0 (初始缺陷草稿)", color="#94a3b8")
    b2 = ax1.bar(x, v_fr, w, label="Full Rewrite (传统全篇重写)", color="#f59e0b")
    b3 = ax1.bar(x + w, v_tp, w, label="Targeted Patch + Guard (Ours)", color="#10b981")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"{h:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(metrics, fontsize=9.5)
    ax1.set_ylim(0, 1.28)
    ax1.set_ylabel("得分 / 比率 (0–1)")
    ax1.set_title("(A) 闭环修补质量与通过率对比", fontsize=10.5, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.legend(loc="upper center", fontsize=8.0, ncol=1)

    # Panel B: Efficiency & Safety (New Regressions, Completion Tokens, Elapsed Sec)
    ax2_twin = ax2.twinx()
    arms = ["Full Rewrite\n(全篇盲重写)", "Targeted Patch\n+ 单调守卫 (Ours)"]
    ax_x = np.arange(len(arms))
    comp_toks = [fr["mean_writer_completion_tokens"], tp["mean_writer_completion_tokens"]]
    elap_sec = [fr["mean_elapsed_sec"], tp["mean_elapsed_sec"]]
    regs = [fr["total_new_location_regressions"], tp["total_new_location_regressions"]]

    bars_tok = ax2.bar(ax_x - 0.16, comp_toks, 0.30, color="#2563eb", alpha=0.85, label="平均生成 Completion Tokens")
    bars_sec = ax2_twin.bar(ax_x + 0.16, elap_sec, 0.30, color="#7c3aed", alpha=0.78, label="平均修订耗时 (s)")

    for i, bar in enumerate(bars_tok):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + max(comp_toks) * 0.02, f"{int(h)} tok\n(新回归={regs[i]})", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#1e3a8a")
    for bar in bars_sec:
        h = bar.get_height()
        ax2_twin.text(bar.get_x() + bar.get_width() / 2, h + max(elap_sec) * 0.02, f"{h:.1f}s", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color="#5b21b6")

    ax2.set_xticks(ax_x)
    ax2.set_xticklabels(arms, fontsize=9.5)
    ax2.set_ylabel("平均生成 Tokens", color="#1e3a8a")
    ax2_twin.set_ylabel("平均修订耗时 (秒)", color="#5b21b6")
    ax2.set_ylim(0, max(comp_toks) * 1.28 + 50)
    ax2_twin.set_ylim(0, max(elap_sec) * 1.28 + 5)
    ax2.set_title("(B) 修订开销对比与新缺陷回归数统计", fontsize=10.5, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2_twin.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8.5)

    plt.tight_layout(rect=[0, 0, 1, 0.94])
    out = FIG_DIR / "fig11_work2_closed_loop_convergence.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    print("Saved:", out)


def main() -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plot_fig8_main_comparison()
    plot_fig9_ablation()
    plot_fig10_calibration_triage()
    plot_fig11_closed_loop()


if __name__ == "__main__":
    main()
