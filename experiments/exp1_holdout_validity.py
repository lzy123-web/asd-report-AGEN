"""Phase 6-A Experiment 1: Strictly Unseen Holdout Validity (R3 + R2) & EEG-Behavior Correlation Analysis."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.slow_pipeline import analyze_file_slow_path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"
RAW_EV_DIR = OUT_ROOT / "raw" / "r3_holdout_evidence"


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size Cliff's delta in [-1, 1] (positive means a > b)."""
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    diffs = a[:, None] - b[None, :]
    return float((np.sum(diffs > 0) - np.sum(diffs < 0)) / (len(a) * len(b)))


def _eval_group_diff(td_vals: np.ndarray, asd_vals: np.ndarray) -> dict[str, Any]:
    td_v = td_vals[np.isfinite(td_vals)]
    asd_v = asd_vals[np.isfinite(asd_vals)]
    if len(td_v) < 3 or len(asd_v) < 3:
        return {"n_td": len(td_v), "n_asd": len(asd_v), "p_value": np.nan, "auc": np.nan, "cliffs_delta": np.nan}
    _, pval = mannwhitneyu(td_v, asd_v, alternative="two-sided")
    y_true = np.concatenate([np.zeros(len(td_v)), np.ones(len(asd_v))])
    y_score = np.concatenate([td_v, asd_v])
    raw_auc = float(roc_auc_score(y_true, y_score))
    auc = max(raw_auc, 1.0 - raw_auc)
    return {
        "n_td": int(len(td_v)),
        "n_asd": int(len(asd_v)),
        "td_median": round(float(np.median(td_v)), 4),
        "td_iqr": round(float(np.percentile(td_v, 75) - np.percentile(td_v, 25)), 4),
        "asd_median": round(float(np.median(asd_v)), 4),
        "asd_iqr": round(float(np.percentile(asd_v, 75) - np.percentile(asd_v, 25)), 4),
        "p_value": round(float(pval), 5),
        "cliffs_delta_asd_minus_td": round(_cliffs_delta(asd_v, td_v), 4),
        "auc": round(auc, 4),
    }


def run_exp1() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)
    RAW_EV_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv")
    splits = json.loads((PROJECT_ROOT / "outputs" / "phase0" / "subject_splits.json").read_text(encoding="utf-8"))
    r3_norm = load_normative_model(PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json")
    r2_norm = load_normative_model(PROJECT_ROOT / "outputs" / "phase4" / "r2_td_normative_model.json")

    test_records = splits["holdout_test_records"]
    path_lookup = dict(zip(manifest["record_id"], manifest["abs_path"]))

    print(f"[Exp 1] Running slow-path + frozen normative scoring on {len(test_records)} unseen R3 holdout files ...")
    dim_rows: list[dict[str, Any]] = []
    feat_rows: list[dict[str, Any]] = []
    cross_modal_counts: dict[str, int] = {}

    for i, rec in enumerate(test_records, start=1):
        rid = rec["record_id"]
        sid = rec["subject_id"]
        grp = rec["group"]
        fpath = Path(path_lookup[rid])
        case_id = f"HOLDOUT_R3_{grp}_{i:02d}"

        res = analyze_file_slow_path(fpath, subject_id=sid, task="R3")
        ev = build_multitask_evidence_bundle(
            task_results={"R3": res},
            normative_models={"R3": r3_norm},
            paradigms_config_path=PARADIGMS_CFG,
            anonymous_case_id=case_id,
        )
        # Save clean evidence bundle for downstream Exp 3 & Exp 4 reuse
        (RAW_EV_DIR / f"{case_id}_evidence.json").write_text(
            json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        ds = ev["dimension_summaries"]
        row_d: dict[str, Any] = {
            "case_id": case_id,
            "subject_id": sid,
            "group": grp,
            "qc_grade": ev["signal_quality"]["reliability_grade"],
            "qc_score": ev["signal_quality"]["overall_quality_score"],
            "n_bad_channels": len(ev["signal_quality"]["bad_channels"]),
        }
        z_list = []
        for dk in ("sustained_attention", "perceptual_efficiency", "cognitive_motor_integration", "functional_coordination"):
            z = ds[dk].get("composite_performance_z")
            idx = ds[dk].get("display_index_0_100")
            cm = ds[dk]["cross_modal_consistency"]["status"]
            row_d[f"{dk}_z"] = z
            row_d[f"{dk}_idx"] = idx
            row_d[f"{dk}_cm"] = cm
            cross_modal_counts[cm] = cross_modal_counts.get(cm, 0) + 1
            if z is not None:
                z_list.append(float(z))
        row_d["global_mean_z"] = round(float(np.mean(z_list)), 4) if z_list else np.nan
        dim_rows.append(row_d)

        row_f = {"case_id": case_id, "subject_id": sid, "group": grp, "qc_grade": res.qc["reliability_grade"]}
        row_f.update(res.eeg_features)
        row_f.update(res.behavioral_features)
        feat_rows.append(row_f)

    df_dim = pd.DataFrame(dim_rows)
    df_feat = pd.DataFrame(feat_rows)
    df_dim.to_csv(TABLES_DIR / "exp1_r3_holdout_subject_dimensions.csv", index=False, encoding="utf-8-sig")
    df_feat.to_csv(TABLES_DIR / "exp1_r3_holdout_subject_features.csv", index=False, encoding="utf-8-sig")

    # 1. Dimension-level statistical summary on R3 holdout
    dim_stats_rows: list[dict[str, Any]] = []
    dim_labels_zh = {
        "sustained_attention": "持续注意力与任务警觉",
        "perceptual_efficiency": "感知与信息加工效率",
        "cognitive_motor_integration": "认知-运动整合与执行控制",
        "functional_coordination": "脑功能协同与反应稳定性",
        "global_mean": "四维综合表现均值",
    }
    for dk in ("sustained_attention", "perceptual_efficiency", "cognitive_motor_integration", "functional_coordination", "global_mean"):
        col = f"{dk}_z"
        td_v = df_dim.loc[df_dim["group"] == "TD", col].astype(float).to_numpy()
        asd_v = df_dim.loc[df_dim["group"] == "ASD", col].astype(float).to_numpy()
        st = _eval_group_diff(td_v, asd_v)
        dim_stats_rows.append({"dimension_key": dk, "dimension_zh": dim_labels_zh[dk], **st})
    df_dim_stats = pd.DataFrame(dim_stats_rows)
    df_dim_stats.to_csv(TABLES_DIR / "exp1_r3_holdout_dimension_stats.csv", index=False, encoding="utf-8-sig")

    # 2. Feature-level holdout statistical summary on R3
    key_r3_feats = [
        "accuracy", "paired_accuracy", "ies_sec", "rt_median_sec", "commission_rate", "omission_rate",
        "rt_cv", "max_consecutive_errors", "occipital_theta_ers_pct", "occipital_alpha_rel",
        "fmt_event_ers_pct", "p300_peak_amp_uv", "p300_latency_ms", "global_wpli_theta",
        "frontoparietal_wpli_theta", "frontal_tbr", "tbr_time_slope", "motor_mu_erd_pct",
    ]
    r3_feat_stats = []
    for fk in key_r3_feats:
        if fk not in df_feat.columns:
            continue
        td_v = pd.to_numeric(df_feat.loc[df_feat["group"] == "TD", fk], errors="coerce").to_numpy()
        asd_v = pd.to_numeric(df_feat.loc[df_feat["group"] == "ASD", fk], errors="coerce").to_numpy()
        r3_feat_stats.append({"feature": fk, **_eval_group_diff(td_v, asd_v)})
    df_r3_fstats = pd.DataFrame(r3_feat_stats).sort_values("auc", ascending=False)
    df_r3_fstats.to_csv(TABLES_DIR / "exp1_r3_holdout_feature_stats.csv", index=False, encoding="utf-8-sig")

    # 3. R2 Holdout validation (strictly unseen 19 subjects)
    r2_all = pd.read_csv(PROJECT_ROOT / "outputs" / "phase4" / "r2_all_features.csv")
    r2_splits = json.loads((PROJECT_ROOT / "outputs" / "phase4" / "r2_subject_splits.json").read_text(encoding="utf-8"))
    r2_test_subjs = set(r2_splits["test_subjects"])
    df_r2_hold = r2_all[(~r2_all["is_bad_name"]) & (r2_all["subject_id"].isin(r2_test_subjs))].copy()
    r2_feats = [
        "p300_peak_amp_uv", "p300_mean_amp_uv", "frontal_theta_rel", "frontoparietal_wpli_theta",
        "global_wpli_theta", "occipital_alpha_rel", "frontal_tbr", "accuracy", "commission_rate",
    ]
    r2_stats = []
    for fk in r2_feats:
        if fk not in df_r2_hold.columns:
            continue
        td_v = pd.to_numeric(df_r2_hold.loc[df_r2_hold["group"] == "TD", fk], errors="coerce").to_numpy()
        asd_v = pd.to_numeric(df_r2_hold.loc[df_r2_hold["group"] == "ASD", fk], errors="coerce").to_numpy()
        r2_stats.append({"feature": fk, **_eval_group_diff(td_v, asd_v)})
    df_r2_stats = pd.DataFrame(r2_stats).sort_values("auc", ascending=False)
    df_r2_stats.to_csv(TABLES_DIR / "exp1_r2_holdout_feature_stats.csv", index=False, encoding="utf-8-sig")

    # 4. Full R3 cohort (train + holdout) EEG x Behavior Spearman correlation heatmap data
    df_train_f = pd.read_csv(PROJECT_ROOT / "outputs" / "phase1" / "train_features.csv")
    common_cols = [c for c in df_feat.columns if c in df_train_f.columns]
    df_full_r3 = pd.concat([df_train_f[common_cols], df_feat[common_cols]], ignore_index=True)

    eeg_cols = [
        ("occipital_theta_ers_pct", "枕顶 Theta ERS"),
        ("occipital_alpha_rel", "枕顶 Alpha 功率"),
        ("fmt_event_ers_pct", "额中线 Theta ERS"),
        ("p300_peak_amp_uv", "顶区 P300 峰值"),
        ("global_wpli_theta", "全脑 Theta dwPLI"),
        ("frontal_tbr", "额中央 TBR"),
        ("tbr_time_slope", "TBR 时间斜率"),
    ]
    beh_cols = [
        ("accuracy", "综合正确率"),
        ("ies_sec", "逆效率分数 IES"),
        ("rt_median_sec", "中位反应时"),
        ("commission_rate", "错报率"),
        ("omission_rate", "漏报率"),
        ("rt_cv", "反应时 CV"),
    ]
    rho_mat = np.zeros((len(eeg_cols), len(beh_cols)))
    pval_mat = np.ones((len(eeg_cols), len(beh_cols)))
    corr_rows = []
    for i, (ec, elab) in enumerate(eeg_cols):
        for j, (bc, blab) in enumerate(beh_cols):
            sub = df_full_r3[[ec, bc]].apply(pd.to_numeric, errors="coerce").dropna()
            if len(sub) >= 10:
                rho, pv = spearmanr(sub[ec], sub[bc])
                rho_mat[i, j] = float(rho)
                pval_mat[i, j] = float(pv)
                corr_rows.append({"eeg_feature": ec, "behavior_feature": bc, "n": len(sub), "spearman_rho": round(float(rho), 4), "p_value": round(float(pv), 5)})
    pd.DataFrame(corr_rows).to_csv(TABLES_DIR / "exp1_full_r3_eeg_behavior_corr.csv", index=False, encoding="utf-8-sig")

    # ---- Figure 1: Holdout 4-Dimension Validity Boxplots + ROC Curves (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]})
    dims_plot = ["sustained_attention", "perceptual_efficiency", "cognitive_motor_integration", "functional_coordination"]
    short_names = ["持续注意力", "感知加工效率", "认知-运动整合", "脑功能协同"]
    positions = np.arange(len(dims_plot))
    width = 0.34

    td_data = [df_dim.loc[df_dim["group"] == "TD", f"{d}_z"].dropna().to_numpy() for d in dims_plot]
    asd_data = [df_dim.loc[df_dim["group"] == "ASD", f"{d}_z"].dropna().to_numpy() for d in dims_plot]

    bp_td = ax1.boxplot(td_data, positions=positions - width / 2, widths=0.28, patch_artist=True, showfliers=False)
    bp_asd = ax1.boxplot(asd_data, positions=positions + width / 2, widths=0.28, patch_artist=True, showfliers=False)
    for b in bp_td["boxes"]:
        b.set(facecolor="#BFDBFE", edgecolor="#1D4ED8", linewidth=1.3)
    for b in bp_asd["boxes"]:
        b.set(facecolor="#FECACA", edgecolor="#B91C1C", linewidth=1.3)
    for med in bp_td["medians"]:
        med.set(color="#1E3A8A", linewidth=1.8)
    for med in bp_asd["medians"]:
        med.set(color="#7F1D1D", linewidth=1.8)

    rng = np.random.default_rng(42)
    for idx in range(len(dims_plot)):
        ax1.scatter(positions[idx] - width / 2 + rng.uniform(-0.07, 0.07, len(td_data[idx])), td_data[idx], color="#2563EB", s=26, alpha=0.85, zorder=3, label="TD 留出组 (n=11)" if idx == 0 else "")
        ax1.scatter(positions[idx] + width / 2 + rng.uniform(-0.07, 0.07, len(asd_data[idx])), asd_data[idx], color="#DC2626", s=26, alpha=0.85, zorder=3, label="ASD 留出组 (n=9)" if idx == 0 else "")
        st_row = df_dim_stats[df_dim_stats["dimension_key"] == dims_plot[idx]].iloc[0]
        p_txt = f"p={st_row['p_value']:.3f}\nAUC={st_row['auc']:.2f}"
        ax1.text(positions[idx], 1.55, p_txt, ha="center", va="bottom", fontsize=8.5, color="#334155")

    ax1.axhline(0.0, color="#64748B", linestyle="--", linewidth=1.0, alpha=0.7)
    ax1.axhline(-1.5, color="#F59E0B", linestyle=":", linewidth=1.0, alpha=0.8, label="显著偏离参考线 (Z=-1.5)")
    ax1.set_xticks(positions)
    ax1.set_xticklabels(short_names, fontsize=10)
    ax1.set_ylim(-4.6, 2.35)
    ax1.set_ylabel("稳健常模复合表现 Z 分数（越高越优）", fontsize=10.5)
    ax1.set_title("(a) 独立留出测试集四维能力常模对比 (TD vs ASD)", fontsize=11.5, fontweight="bold")
    ax1.grid(axis="y", alpha=0.25, linestyle="--")
    ax1.legend(loc="lower left", fontsize=8.5, frameon=True)

    # Panel B: ROC curves on unseen holdout test set
    y_true = (df_dim["group"] == "ASD").astype(int).to_numpy()
    roc_specs = [
        ("cognitive_motor_integration_z", "认知-运动整合", "#DC2626"),
        ("perceptual_efficiency_z", "感知加工效率", "#2563EB"),
        ("functional_coordination_z", "脑功能协同", "#0D9488"),
        ("sustained_attention_z", "持续注意力", "#D97706"),
        ("global_mean_z", "四维综合均值", "#1E293B"),
    ]
    for col, lbl, clr in roc_specs:
        vals = df_dim[col].astype(float).to_numpy()
        valid = np.isfinite(vals)
        # Lower performance Z indicates higher ASD difficulty -> negate score
        fpr, tpr, _ = roc_curve(y_true[valid], -vals[valid])
        auc_v = roc_auc_score(y_true[valid], -vals[valid])
        lw = 2.5 if col == "global_mean_z" else 1.7
        ls = "-" if col == "global_mean_z" else "--"
        ax2.plot(fpr, tpr, color=clr, linewidth=lw, linestyle=ls, label=f"{lbl} (AUC={auc_v:.3f})")

    ax2.plot([0, 1], [0, 1], color="#94A3B8", linestyle=":", linewidth=1.1)
    ax2.set_xlabel("假阳性率 (1 - Specificity)", fontsize=10.5)
    ax2.set_ylabel("真阳性率 (Sensitivity)", fontsize=10.5)
    ax2.set_title("(b) 独立留出测试集维度区分效度 ROC 曲线", fontsize=11.5, fontweight="bold")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right", fontsize=8.5, frameon=True)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig1_holdout_dimension_validity.png", dpi=300)
    plt.close(fig)

    # ---- Figure 2: EEG x Behavior Spearman Correlation Heatmap (300 DPI) ----
    fig, ax = plt.subplots(figsize=(8.6, 5.4))
    im = ax.imshow(rho_mat, cmap="RdBu_r", vmin=-0.6, vmax=0.6, aspect="auto")
    ax.set_xticks(range(len(beh_cols)))
    ax.set_xticklabels([b[1] for b in beh_cols], rotation=20, ha="right", fontsize=9.5)
    ax.set_yticks(range(len(eeg_cols)))
    ax.set_yticklabels([e[1] for e in eeg_cols], fontsize=9.5)
    for i in range(len(eeg_cols)):
        for j in range(len(beh_cols)):
            r = rho_mat[i, j]
            p = pval_mat[i, j]
            stars = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
            txt_clr = "white" if abs(r) > 0.36 else "#0F172A"
            ax.text(j, i, f"{r:+.2f}{stars}", ha="center", va="center", fontsize=9, color=txt_clr, fontweight="bold" if stars else "normal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Spearman 相关系数 ρ", fontsize=10)
    ax.set_title(f"R3 任务脑电特征与游戏行为指标相关性热力图 (n={len(df_full_r3)}; *p<0.05, **p<0.01, ***p<0.001)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig2_eeg_behavior_corr_heatmap.png", dpi=300)
    plt.close(fig)

    summary = {
        "r3_holdout_n_files": len(df_dim),
        "r3_holdout_n_td": int((df_dim["group"] == "TD").sum()),
        "r3_holdout_n_asd": int((df_dim["group"] == "ASD").sum()),
        "r2_holdout_n_files": len(df_r2_hold),
        "cross_modal_status_distribution": cross_modal_counts,
        "r3_holdout_dimension_stats": dim_stats_rows,
        "r3_holdout_top_features": df_r3_fstats.head(8).to_dict(orient="records"),
        "r2_holdout_top_features": df_r2_stats.head(6).to_dict(orient="records"),
    }
    (TABLES_DIR / "exp1_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[Exp 1] Completed! Key Holdout Dimension Stats:")
    for r in dim_stats_rows:
        print(f"  - {r['dimension_zh']:14s}: TD med={r['td_median']:+.2f}, ASD med={r['asd_median']:+.2f}, p={r['p_value']:.4f}, AUC={r['auc']:.3f}")
    return summary


if __name__ == "__main__":
    run_exp1()
