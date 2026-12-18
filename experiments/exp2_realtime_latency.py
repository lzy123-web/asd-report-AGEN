"""Phase 6-A Experiment 2: 300 Hz Real-Time Streaming Latency & End-to-End Pipeline Throughput Benchmark."""

from __future__ import annotations

import json
import sys
import time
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

from src.data_io.stream_source import EDFStreamSimulator
from src.normative.multi_task_aggregator import build_multitask_evidence_bundle
from src.normative.normative_model import load_normative_model
from src.signal_processing.realtime_processor import FastPathProcessor
from src.signal_processing.slow_pipeline import analyze_file_slow_path

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

PARADIGMS_CFG = PROJECT_ROOT / "configs" / "paradigms.yaml"
OUT_ROOT = PROJECT_ROOT / "outputs" / "phase6"
TABLES_DIR = OUT_ROOT / "tables"
FIGS_DIR = OUT_ROOT / "figures"


def run_exp2() -> dict[str, Any]:
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(PROJECT_ROOT / "outputs" / "phase0" / "dataset_manifest.csv")
    splits = json.loads((PROJECT_ROOT / "outputs" / "phase0" / "subject_splits.json").read_text(encoding="utf-8"))
    r3_norm = load_normative_model(PROJECT_ROOT / "outputs" / "phase1" / "r3_td_normative_model.json")
    path_lookup = dict(zip(manifest["record_id"], manifest["abs_path"]))

    test_records = splits["holdout_test_records"]
    print(f"[Exp 2] Benchmarking 300 Hz fast-path streaming + slow-path timing across {len(test_records)} holdout EDFs ...")

    all_chunk_latencies: list[float] = []
    per_subject_rows: list[dict[str, Any]] = []

    for rec in test_records:
        rid = rec["record_id"]
        fpath = Path(path_lookup[rid])
        sim = EDFStreamSimulator(fpath, chunk_duration_sec=0.25, realtime_factor=0.0)
        proc = FastPathProcessor(sfreq=sim.sfreq, ch_names=sim.ch_names, task="R3")

        t_fast0 = time.perf_counter()
        for chunk in sim.stream_chunks():
            proc.process_chunk(chunk)
        fast_wall_sec = time.perf_counter() - t_fast0
        tel = proc.get_telemetry_summary()
        all_chunk_latencies.extend(proc.chunk_latencies_ms)

        t_slow0 = time.perf_counter()
        res = analyze_file_slow_path(fpath, subject_id=rec["subject_id"], task="R3")
        _ = build_multitask_evidence_bundle(
            task_results={"R3": res},
            normative_models={"R3": r3_norm},
            paradigms_config_path=PARADIGMS_CFG,
            anonymous_case_id=rec["subject_id"],
        )
        slow_wall_sec = time.perf_counter() - t_slow0

        per_subject_rows.append(
            {
                "subject_id": rec["subject_id"],
                "group": rec["group"],
                "duration_sec": round(sim.total_duration_sec, 1),
                "n_chunks": tel["n_chunks_processed"],
                "chunk_median_ms": tel["chunk_latency_median_ms"],
                "chunk_p95_ms": tel["chunk_latency_p95_ms"],
                "chunk_max_ms": tel["chunk_latency_max_ms"],
                "fast_wall_sec": round(fast_wall_sec, 3),
                "realtime_speedup_x": round(sim.total_duration_sec / max(fast_wall_sec, 1e-6), 1),
                "slow_path_sec": round(slow_wall_sec, 3),
                "mean_live_qc": tel["mean_live_quality_score"],
                "artifact_window_ratio": tel["artifact_window_ratio"],
            }
        )

    df_sub = pd.DataFrame(per_subject_rows)
    df_sub.to_csv(TABLES_DIR / "exp2_streaming_per_subject.csv", index=False, encoding="utf-8-sig")

    lat_arr = np.asarray(all_chunk_latencies, dtype=float)
    budget_ms = 250.0
    summary = {
        "n_holdout_recordings": len(df_sub),
        "total_audio_eeg_minutes": round(float(df_sub["duration_sec"].sum()) / 60.0, 2),
        "total_chunks_benchmarked": int(lat_arr.size),
        "chunk_budget_ms": budget_ms,
        "chunk_latency_mean_ms": round(float(np.mean(lat_arr)), 3),
        "chunk_latency_median_ms": round(float(np.median(lat_arr)), 3),
        "chunk_latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "chunk_latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
        "chunk_latency_max_ms": round(float(np.max(lat_arr)), 3),
        "budget_utilization_p95_pct": round(float(np.percentile(lat_arr, 95)) / budget_ms * 100.0, 3),
        "pct_chunks_under_5ms": round(float(np.mean(lat_arr < 5.0)) * 100.0, 3),
        "pct_chunks_under_budget": round(float(np.mean(lat_arr < budget_ms)) * 100.0, 4),
        "slow_path_median_sec": round(float(df_sub["slow_path_sec"].median()), 3),
        "slow_path_p95_sec": round(float(np.percentile(df_sub["slow_path_sec"], 95)), 3),
        "realtime_speedup_median_x": round(float(df_sub["realtime_speedup_x"].median()), 1),
    }
    (TABLES_DIR / "exp2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---- Figure 3: Fast-Path Latency Distribution + End-to-End Stage Timing (300 DPI) ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.8))
    clipped = np.clip(lat_arr, 0, 10.0)
    ax1.hist(clipped, bins=45, color="#3B82F6", alpha=0.72, edgecolor="white", density=True, label="单包处理耗时分布")
    ax1.axvline(summary["chunk_latency_median_ms"], color="#1E3A8A", linestyle="--", linewidth=1.8, label=f"中位数 = {summary['chunk_latency_median_ms']:.2f} ms")
    ax1.axvline(summary["chunk_latency_p95_ms"], color="#DC2626", linestyle="-.", linewidth=1.8, label=f"P95 = {summary['chunk_latency_p95_ms']:.2f} ms")
    ax1.axvline(summary["chunk_latency_p99_ms"], color="#D97706", linestyle=":", linewidth=1.8, label=f"P99 = {summary['chunk_latency_p99_ms']:.2f} ms")
    ax1.set_xlabel("单个 0.25 s 数据包 (300 Hz × 21 导) 处理延迟 (ms)", fontsize=10)
    ax1.set_ylabel("概率密度", fontsize=10)
    ax1.set_title(f"(a) 快路径实时流分包延迟分布 (N={lat_arr.size:,} 包，预算 250 ms)", fontsize=11, fontweight="bold")
    ax1.grid(alpha=0.25, linestyle="--")
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.text(
        0.52, 0.56,
        f"P95 仅占实时预算 {summary['budget_utilization_p95_pct']:.2f}%\n{summary['pct_chunks_under_5ms']:.2f}% 数据包 < 5 ms\n实时倍速中位数：{summary['realtime_speedup_median_x']}×",
        transform=ax1.transAxes,
        bbox=dict(boxstyle="round,pad=0.45", facecolor="#EFF6FF", edgecolor="#93C5FD"),
        fontsize=9,
    )

    # Panel B: Per-subject slow-path time distribution (seconds)
    x_idx = np.arange(len(df_sub))
    colors = ["#2563EB" if g == "TD" else "#EF4444" for g in df_sub["group"]]
    ax2.bar(x_idx, df_sub["slow_path_sec"], color=colors, alpha=0.82, edgecolor="white")
    ax2.axhline(summary["slow_path_median_sec"], color="#0F172A", linestyle="--", linewidth=1.5, label=f"慢路径中位耗时 = {summary['slow_path_median_sec']:.2f} s")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels([f"S{i+1}" for i in x_idx], fontsize=8)
    ax2.set_xlabel("独立留出测试儿童录音编号 (蓝=TD, 红=ASD)", fontsize=10)
    ax2.set_ylabel("游戏后全量多模态慢路径计算耗时 (s)", fontsize=10)
    ax2.set_title("(b) 游戏结束慢路径特征提取与常模对齐耗时", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", alpha=0.25, linestyle="--")
    ax2.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "fig3_realtime_latency_benchmark.png", dpi=300)
    plt.close(fig)

    print(
        f"[Exp 2] Completed! {lat_arr.size:,} chunks | Median={summary['chunk_latency_median_ms']} ms | "
        f"P95={summary['chunk_latency_p95_ms']} ms ({summary['budget_utilization_p95_pct']}% of 250ms budget) | "
        f"Slow-path median={summary['slow_path_median_sec']} s"
    )
    return summary


if __name__ == "__main__":
    run_exp2()
