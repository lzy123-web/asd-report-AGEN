"""Diagnostic visualization generator for real-time curve, parietal ERP, scalp topomaps, and Z-profile."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np

from src.signal_processing.realtime_processor import RealtimeSnapshot
from src.signal_processing.slow_pipeline import SlowPathResult


# Configure clean Chinese + fallback font stack on Windows
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

RENAME_1020_TO_1010 = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def plot_realtime_attention_curve(
    snapshots: list[RealtimeSnapshot],
    out_path: str | Path,
    case_id: str,
) -> Path:
    """Plot fast-path live attention proxy and signal quality over game duration."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    times = [s.timestamp_sec for s in snapshots]
    attn = [s.attention_index if s.attention_index is not None else np.nan for s in snapshots]
    qual = [s.signal_quality_score for s in snapshots]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [2.2, 1.0]})
    ax1.plot(times, attn, color="#2563EB", linewidth=1.8, label="实时注意投入指数 (0-100)")
    ax1.fill_between(times, attn, alpha=0.14, color="#2563EB")
    ax1.set_ylim(0, 105)
    ax1.set_ylabel("注意指数")
    ax1.set_title(f"{case_id} — 游戏过程实时注意力监测与信号质量曲线 (快路径)")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right")

    ax2.plot(times, qual, color="#10B981", linewidth=1.4, label="实时信号质量 (0-100)")
    ax2.axhline(60.0, color="#EF4444", linestyle=":", linewidth=1.1, label="伪迹警戒线 (60)")
    ax2.set_ylim(0, 105)
    ax2.set_xlabel("游戏时间 (秒)")
    ax2.set_ylabel("质量分")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.legend(loc="lower right")

    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_parietal_erp(
    slow_result: SlowPathResult,
    out_path: str | Path,
    case_id: str,
) -> Path:
    """Plot stimulus-locked parietal ERP (P300) or clean abstention panel if gated out."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    payload = slow_result.plot_payload
    if "erp_times_ms" in payload and "parietal_erp_uv" in payload:
        t = np.array(payload["erp_times_ms"], dtype=float)
        erp = np.array(payload["parietal_erp_uv"], dtype=float)
        sem = np.array(payload["parietal_erp_sem_uv"], dtype=float)

        ax.axvspan(250, 500, color="#FEF08A", alpha=0.35, label="P300 分析窗 (250–500 ms)")
        ax.axvline(0, color="#64748B", linestyle="--", linewidth=1.0, label="刺激出现 (0 ms)")
        ax.axhline(0, color="#94A3B8", linestyle="-", linewidth=0.8)
        ax.plot(t, erp, color="#7C3AED", linewidth=2.0, label=f"顶区 ERP (n={payload['n_clean_stim_epochs']} 试次)")
        ax.fill_between(t, erp - sem, erp + sem, color="#7C3AED", alpha=0.18)

        lat = slow_result.eeg_features.get("p300_latency_ms")
        amp = slow_result.eeg_features.get("p300_mean_amp_uv")
        ax.set_title(f"{case_id} — 刺激锁时顶区 ERP (P300 均幅={amp} µV, 半面积潜伏期={lat} ms)")
        ax.set_xlabel("相对刺激出现时间 (ms)")
        ax.set_ylabel("电位幅值 (µV)")
        ax.legend(loc="upper right")
        ax.grid(alpha=0.25, linestyle="--")
    else:
        gate = slow_result.feature_gates.get("p300", "abstained")
        ax.text(
            0.5,
            0.5,
            f"P300 自动拒答（门控触发）\n原因: {gate}",
            ha="center",
            va="center",
            fontsize=13,
            color="#B91C1C",
            transform=ax.transAxes,
        )
        ax.set_title(f"{case_id} — 刺激锁时顶区 ERP（未通过质量门控）")
        ax.set_axis_off()

    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_band_topomaps(
    slow_result: SlowPathResult,
    out_path: str | Path,
    case_id: str,
) -> Path:
    """Plot Theta, Alpha, and Beta relative power scalp topomaps on standard_1020 montage."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    band_map = slow_result.plot_payload.get("band_rel_per_channel", {})
    good_chs = slow_result.plot_payload.get("good_channels", [])
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.8))

    if not band_map or len(good_chs) < 5:
        for ax in axes:
            ax.set_axis_off()
        fig.suptitle(f"{case_id} — 有效通道不足，跳过脑地形图绘制", color="#B91C1C")
        fig.savefig(p, dpi=150)
        plt.close(fig)
        return p

    renamed = [RENAME_1020_TO_1010.get(c, c) for c in good_chs]
    info = mne.create_info(ch_names=renamed, sfreq=slow_result.sfreq, ch_types="eeg")
    montage = mne.channels.make_standard_montage("standard_1020")
    info.set_montage(montage, on_missing="ignore")

    panels = [
        ("theta", "Theta (4–8 Hz) 相对功率"),
        ("alpha", "Alpha (8–13 Hz) 相对功率"),
        ("beta", "Beta (13–30 Hz) 相对功率"),
    ]
    for ax, (bkey, title) in zip(axes, panels):
        vals = np.array([band_map.get(bkey, {}).get(c, 0.0) for c in good_chs], dtype=float)
        im, _ = mne.viz.plot_topomap(vals, info, axes=ax, show=False, cmap="RdBu_r", contours=4)
        ax.set_title(title, fontsize=10.5)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f"{case_id} — 任务态相对频带功率脑地形图 (坏导已剔除: {slow_result.qc['bad_channels']})", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def plot_normative_zscore_profile(
    evidence_bundle: dict[str, Any],
    out_path: str | Path,
) -> Path:
    """Plot horizontal bar chart of signed performance Z-scores vs TD normative reference band."""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)

    case_id = evidence_bundle["case_metadata"]["anonymous_case_id"]
    items = [
        it
        for it in evidence_bundle["evidence_items"]
        if it["modality"] in ("eeg", "behavior")
        and it["normative"].get("signed_performance_z") is not None
    ]

    fig, ax = plt.subplots(figsize=(10.5, max(4.8, 0.36 * len(items))))
    if not items:
        ax.text(0.5, 0.5, "无可绘制的常模对齐指标", ha="center", va="center", transform=ax.transAxes)
        ax.set_axis_off()
        fig.savefig(p, dpi=150)
        plt.close(fig)
        return p

    labels = [f"[{it['evidence_id']}] {it['name_zh']} ({'EEG' if it['modality']=='eeg' else '行为'})" for it in items]
    zs = [float(it["normative"]["signed_performance_z"]) for it in items]
    colors = [
        "#DC2626" if z <= -1.65 else ("#F59E0B" if z <= -1.0 else ("#2563EB" if it["modality"] == "eeg" else "#059669"))
        for z, it in zip(zs, items)
    ]

    y = np.arange(len(items))
    ax.axvspan(-1.0, 1.0, color="#DCFCE7", alpha=0.55, label="TD 常模典型区间 [-1.0, +1.0] Z")
    ax.axvline(0.0, color="#475569", linewidth=1.0)
    ax.axvline(-1.65, color="#DC2626", linestyle="--", linewidth=1.0, label="显著偏低阈值 (-1.65 Z)")
    ax.barh(y, zs, color=colors, height=0.62, alpha=0.88)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.8)
    ax.invert_yaxis()
    ax.set_xlim(-5.2, 3.2)
    ax.set_xlabel("相对 TD 常模的方向对齐稳健 Z 分数（越负表示越低于 TD 常模参考）")
    ax.set_title(f"{case_id} — 双模态指标与 TD 常模对比图谱")
    ax.legend(loc="lower left", fontsize=8.8)
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    fig.tight_layout()
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def generate_case_diagnostic_plots(
    case_id: str,
    snapshots: list[RealtimeSnapshot],
    slow_result: SlowPathResult,
    evidence_bundle: dict[str, Any],
    out_dir: str | Path,
) -> dict[str, str]:
    """Generate the complete 4-plot diagnostic suite for a single assessment case."""
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    paths = {
        "realtime_attention": str(plot_realtime_attention_curve(snapshots, d / f"{case_id}_realtime_attention.png", case_id)),
        "parietal_erp": str(plot_parietal_erp(slow_result, d / f"{case_id}_parietal_erp.png", case_id)),
        "band_topomaps": str(plot_band_topomaps(slow_result, d / f"{case_id}_band_topomaps.png", case_id)),
        "normative_zscore": str(plot_normative_zscore_profile(evidence_bundle, d / f"{case_id}_normative_zscore.png")),
    }
    return paths
