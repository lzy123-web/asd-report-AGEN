"""Train-only empirical feature screening and frozen TD Normative Reference Model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, norm, spearmanr
from sklearn.metrics import roc_auc_score

from src.normative.feature_catalog import FEATURE_CATALOG, FEATURE_SPEC_MAP


def _cliffs_delta(x_asd: np.ndarray, x_td: np.ndarray) -> float:
    """Non-parametric effect size Cliff's delta in [-1, 1] (positive means ASD > TD)."""
    diff = x_asd[:, None] - x_td[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / (len(x_asd) * len(x_td)))


def screen_features_on_train(train_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run TD vs ASD group tests and EEG-behavior Spearman correlations strictly on training split."""
    td_df = train_df[train_df["group"] == "TD"]
    asd_df = train_df[train_df["group"] == "ASD"]

    screening_rows: list[dict[str, Any]] = []
    for spec in FEATURE_CATALOG:
        if spec.key not in train_df.columns:
            continue
        td_vals = td_df[spec.key].dropna().to_numpy(dtype=float)
        asd_vals = asd_df[spec.key].dropna().to_numpy(dtype=float)

        p_val: float | None = None
        delta: float | None = None
        auc: float | None = None
        if len(td_vals) >= 5 and len(asd_vals) >= 5:
            _, p = mannwhitneyu(td_vals, asd_vals, alternative="two-sided")
            p_val = round(float(p), 6)
            delta = round(_cliffs_delta(asd_vals, td_vals), 4)
            y_true = np.concatenate([np.zeros(len(td_vals)), np.ones(len(asd_vals))])
            y_score = np.concatenate([td_vals, asd_vals])
            raw_auc = float(roc_auc_score(y_true, y_score))
            auc = round(max(raw_auc, 1.0 - raw_auc), 4)

        screening_rows.append(
            {
                "feature": spec.key,
                "name_zh": spec.name_zh,
                "dimension": spec.dimension,
                "modality": spec.modality,
                "direction": spec.direction,
                "td_n": int(len(td_vals)),
                "td_median": round(float(np.median(td_vals)), 4) if len(td_vals) else None,
                "td_iqr": round(float(np.percentile(td_vals, 75) - np.percentile(td_vals, 25)), 4) if len(td_vals) else None,
                "asd_n": int(len(asd_vals)),
                "asd_median": round(float(np.median(asd_vals)), 4) if len(asd_vals) else None,
                "asd_iqr": round(float(np.percentile(asd_vals, 75) - np.percentile(asd_vals, 25)), 4) if len(asd_vals) else None,
                "mannwhitney_p": p_val,
                "cliffs_delta_asd_vs_td": delta,
                "univariate_auc": auc,
            }
        )

    screening_df = pd.DataFrame(screening_rows)

    # EEG x Behavior Spearman correlations on training split
    eeg_keys = [s.key for s in FEATURE_CATALOG if s.modality == "eeg" and s.key in train_df.columns]
    beh_keys = ["accuracy", "omission_rate", "commission_rate", "rt_median_sec", "ies_sec"]
    corr_rows: list[dict[str, Any]] = []
    for ek in eeg_keys:
        for bk in beh_keys:
            if bk not in train_df.columns:
                continue
            pair = train_df[[ek, bk]].dropna()
            if len(pair) < 10:
                continue
            rho, p = spearmanr(pair[ek], pair[bk])
            if np.isfinite(rho):
                corr_rows.append(
                    {
                        "eeg_feature": ek,
                        "behavior_feature": bk,
                        "n": int(len(pair)),
                        "spearman_rho": round(float(rho), 4),
                        "p_value": round(float(p), 6),
                    }
                )
    corr_df = pd.DataFrame(corr_rows)
    if not corr_df.empty:
        corr_df = corr_df.sort_values("p_value", ascending=True).reset_index(drop=True)

    return screening_df, corr_df


def fit_td_normative_model(
    train_td_df: pd.DataFrame,
    task: str = "R3",
    version: str = "1.0.0",
) -> dict[str, Any]:
    """Fit a frozen robust normative reference model using ONLY training TD recordings."""
    stats: dict[str, Any] = {}
    for spec in FEATURE_CATALOG:
        if spec.key not in train_td_df.columns:
            continue
        vals = train_td_df[spec.key].dropna().to_numpy(dtype=float)
        if len(vals) < 5:
            continue
        q05, q25, q50, q75, q95 = np.percentile(vals, [5, 25, 50, 75, 95])
        iqr = float(q75 - q25)
        mean = float(np.mean(vals))
        std = float(np.std(vals, ddof=1)) if len(vals) >= 2 else 0.0
        # Robust sigma floor protects against degenerate ceiling/floor IQR==0
        # (e.g., TD accuracy near 1.0 or commission_rate near 0.0 where 1-2 trials should not be -4 Z)
        sigma_floor = 0.05 if spec.key in {"accuracy", "paired_accuracy", "omission_rate", "commission_rate"} else 1e-4
        robust_sigma = max(iqr / 1.3489795, std * 0.5, sigma_floor)

        stats[spec.key] = {
            "name_zh": spec.name_zh,
            "dimension": spec.dimension,
            "modality": spec.modality,
            "unit": spec.unit,
            "direction": spec.direction,
            "n_td": int(len(vals)),
            "median": round(float(q50), 5),
            "iqr": round(iqr, 5),
            "mean": round(mean, 5),
            "std": round(std, 5),
            "robust_sigma": round(float(robust_sigma), 5),
            "p05": round(float(q05), 5),
            "p25": round(float(q25), 5),
            "p75": round(float(q75), 5),
            "p95": round(float(q95), 5),
        }

    return {
        "model_type": "TD_Normative_Reference",
        "task": task,
        "version": version,
        "n_td_recordings": int(len(train_td_df)),
        "n_td_subjects": int(train_td_df["subject_id"].nunique()) if "subject_id" in train_td_df.columns else None,
        "features": stats,
    }


def score_feature_against_normative(
    key: str,
    value: float | None,
    normative_model: dict[str, Any],
) -> dict[str, Any]:
    """Compare a single subject's feature value against the frozen TD normative distribution."""
    feat_stats = normative_model.get("features", {}).get(key)
    spec = FEATURE_SPEC_MAP.get(key)
    if value is None or feat_stats is None or spec is None:
        return {
            "available": False,
            "robust_z": None,
            "signed_performance_z": None,
            "percentile_est": None,
            "status": "not_evaluated",
        }

    median = float(feat_stats["median"])
    sigma = float(feat_stats["robust_sigma"])
    raw_z = (float(value) - median) / sigma
    # Clamp extreme outlier Z for display stability while preserving raw value
    clamped_z = float(np.clip(raw_z, -5.0, 5.0))
    pct = float(norm.cdf(clamped_z) * 100.0)

    # Signed performance Z: positive = better/more typical performance, negative = poorer performance
    if spec.direction == "higher_is_better":
        perf_z = clamped_z
        if perf_z <= -1.65:
            status = "notable_below_td"
        elif perf_z <= -1.0:
            status = "mild_below_td"
        elif perf_z >= 1.0:
            status = "above_td_median"
        else:
            status = "within_td_typical"
    elif spec.direction == "lower_is_better":
        perf_z = -clamped_z
        if perf_z <= -1.65:
            status = "notable_below_td"
        elif perf_z <= -1.0:
            status = "mild_below_td"
        elif perf_z >= 1.0:
            status = "above_td_median"
        else:
            status = "within_td_typical"
    else:
        perf_z = -abs(clamped_z)
        if abs(clamped_z) >= 1.65:
            status = "notable_atypical_high" if clamped_z > 0 else "notable_atypical_low"
        elif abs(clamped_z) >= 1.0:
            status = "mild_atypical_high" if clamped_z > 0 else "mild_atypical_low"
        else:
            status = "within_td_typical"

    return {
        "available": True,
        "robust_z": round(clamped_z, 3),
        "signed_performance_z": round(perf_z, 3),
        "percentile_est": round(pct, 1),
        "status": status,
        "td_reference": {
            "median": feat_stats["median"],
            "iqr_range": [feat_stats["p25"], feat_stats["p75"]],
            "p05_p95_range": [feat_stats["p05"], feat_stats["p95"]],
        },
    }


def save_normative_model(model: dict[str, Any], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(model, ensure_ascii=False, indent=2), encoding="utf-8")


def load_normative_model(path: str | Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))
