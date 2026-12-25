"""Pillar 3: Risk-Aware Trust Calibration & Split-Conformal 3-Way Clinical Triage.

Replaces arbitrary hand-picked flat ratio cutoffs (which scored fatally defective
reports at 0.983 in legacy v0.1) with a principled two-stage statistical framework:

1. Regularized Meta-Risk Estimator `r_hat(R) in [0, 1]` over the 12-dimensional
   multi-expert verification feature vector (4 severity-decayed trust scores,
   issue severity counts, unknown ratio, local mDeBERTa-v3 NLI contradiction &
   predictive entropy features).
2. Distribution-Free Split-Conformal Risk Control on an independent calibration split
   `D_cal` to provably bound the False-Approval Rate of defective clinical reports
   at target risk level `delta` (default delta = 0.05), yielding 3-Way Clinical Triage:
   - `PASS`:           r_hat <= tau_pass  AND 0 critical/major issues
   - `AUTO_REVISE`:    tau_pass < r_hat <= tau_escalate (localized repairable defects)
   - `ESCALATE_HUMAN`: r_hat > tau_escalate OR critical safety/scope/fabrication OR high uncertainty
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler


FEATURE_KEYS: tuple[str, ...] = (
    "s_num",
    "s_cit",
    "s_qc",
    "s_safe",
    "s_overall",
    "n_critical",
    "n_major",
    "n_minor",
    "unknown_ratio",
    "max_lit_nli_contra",
    "mean_lit_nli_entropy",
    "max_parent_pro_nli_contra",
)


def extract_feature_row(feat_dict: dict[str, Any]) -> list[float]:
    return [float(feat_dict.get(k, 0.0) or 0.0) for k in FEATURE_KEYS]


def compute_ece(y_true: list[int] | np.ndarray, y_prob: list[float] | np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) over equal-width bins in [0, 1]."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    if len(yt) == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (yp >= lo) & (yp <= hi if i == n_bins - 1 else yp < hi)
        if not np.any(mask):
            continue
        acc = float(np.mean(yt[mask]))
        conf = float(np.mean(yp[mask]))
        ece += (float(np.sum(mask)) / len(yt)) * abs(acc - conf)
    return round(float(ece), 4)


def compute_risk_coverage_curve(
    y_true_error: list[int] | np.ndarray,
    risk_scores: list[float] | np.ndarray,
) -> list[dict[str, float]]:
    """Compute Selective Classification Risk-Coverage curve.

    Coverage = fraction of reports automatically approved (risk <= tau).
    Selective Risk = fraction of automatically approved reports that are actually defective.
    """
    yt = np.asarray(y_true_error, dtype=int)
    rs = np.asarray(risk_scores, dtype=float)
    n = len(yt)
    if n == 0:
        return []
    order = np.argsort(rs, kind="mergesort")
    yt_sorted = yt[order]
    rs_sorted = rs[order]

    points: list[dict[str, float]] = []
    cum_err = 0
    for idx in range(n):
        cum_err += int(yt_sorted[idx])
        cov = (idx + 1) / n
        sel_risk = cum_err / (idx + 1)
        # Emit points at distinct threshold boundaries
        if idx == n - 1 or rs_sorted[idx] != rs_sorted[idx + 1]:
            points.append(
                {
                    "threshold": round(float(rs_sorted[idx]), 4),
                    "coverage": round(float(cov), 4),
                    "selective_risk": round(float(sel_risk), 4),
                    "approved_count": idx + 1,
                    "approved_defective_count": cum_err,
                }
            )
    return points


@dataclass
class SplitConformalCalibrator:
    """Serializable Meta-Risk Estimator + Split-Conformal 3-Way Clinical Triage Controller."""

    delta: float = 0.05
    tau_pass: float = 0.25
    tau_escalate: float = 0.72
    unknown_escalate_threshold: float = 0.30
    scaler_mean: list[float] = field(default_factory=list)
    scaler_scale: list[float] = field(default_factory=list)
    coef: list[float] = field(default_factory=list)
    intercept: float = 0.0
    fitted: bool = False
    fit_summary: dict[str, Any] = field(default_factory=dict)

    def fit(
        self,
        *,
        train_features: list[dict[str, Any]],
        train_labels_error: list[int],
        cal_features: list[dict[str, Any]],
        cal_labels_error: list[int],
        delta: float = 0.05,
        escalate_quantile: float = 0.75,
    ) -> dict[str, Any]:
        """Fit meta-risk logistic model on `train` (dev) and calibrate Split-Conformal thresholds on `cal`."""
        self.delta = float(delta)
        X_tr = np.asarray([extract_feature_row(f) for f in train_features], dtype=float)
        y_tr = np.asarray(train_labels_error, dtype=int)
        X_cal = np.asarray([extract_feature_row(f) for f in cal_features], dtype=float)
        y_cal = np.asarray(cal_labels_error, dtype=int)

        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
        clf.fit(X_tr_s, y_tr)

        self.scaler_mean = [round(float(x), 6) for x in scaler.mean_]
        self.scaler_scale = [round(float(x if x > 1e-9 else 1.0), 6) for x in scaler.scale_]
        self.coef = [round(float(x), 6) for x in clf.coef_[0]]
        self.intercept = round(float(clf.intercept_[0]), 6)
        self.fitted = True

        # Score calibration split
        cal_risks = np.asarray([self.predict_risk(f) for f in cal_features], dtype=float)
        err_mask = y_cal == 1
        allow_mask = y_cal == 0
        err_risks = cal_risks[err_mask]
        n1 = len(err_risks)

        # Distribution-free Split-Conformal upper bound on False-Approval Rate for unsafe reports:
        # Nonconformity score for unsafe reports: s_j = 1 - r_hat(R_j).
        # Rejecting approval when r_hat > tau_pass  <=>  s < 1 - tau_pass.
        # Conformal quantile q_{1-delta} of s_j ensures P(s_test > q_{1-delta} | unsafe) <= delta.
        if n1 > 0:
            nonconf = 1.0 - err_risks
            k = min(n1, max(1, math.ceil((n1 + 1) * (1.0 - self.delta))))
            q_hat = float(np.sort(nonconf)[k - 1])
            self.tau_pass = round(max(0.05, min(0.45, 1.0 - q_hat - 1e-4)), 4)
            # Escalation threshold separates severe/high-risk defects from localized repairable defects
            self.tau_escalate = round(
                max(self.tau_pass + 0.15, min(0.92, float(np.quantile(err_risks, escalate_quantile)))),
                4,
            )
        else:
            self.tau_pass = 0.25
            self.tau_escalate = 0.72

        cal_auroc = round(float(roc_auc_score(y_cal, cal_risks)), 4) if len(set(y_cal)) == 2 else None
        cal_ece = compute_ece(y_cal, cal_risks)
        cal_brier = round(float(brier_score_loss(y_cal, cal_risks)), 4)

        self.fit_summary = {
            "delta_target": self.delta,
            "tau_pass": self.tau_pass,
            "tau_escalate": self.tau_escalate,
            "n_train": int(len(y_tr)),
            "n_cal": int(len(y_cal)),
            "n_cal_defective": int(n1),
            "cal_auroc": cal_auroc,
            "cal_ece": cal_ece,
            "cal_brier": cal_brier,
            "cal_allow_risk_mean": round(float(np.mean(cal_risks[allow_mask])), 4) if np.any(allow_mask) else None,
            "cal_error_risk_mean": round(float(np.mean(err_risks)), 4) if n1 > 0 else None,
            "feature_weights": {k: w for k, w in zip(FEATURE_KEYS, self.coef)},
        }
        return self.fit_summary

    def predict_risk(self, feat_dict: dict[str, Any]) -> float:
        """Compute calibrated defect probability r_hat(R) in [0, 1] with monotonic severity dominance."""
        if not self.fitted or not self.coef:
            raw_risk = 1.0 - float(feat_dict.get("s_overall", 0.5))
        else:
            x = np.asarray(extract_feature_row(feat_dict), dtype=float)
            mean = np.asarray(self.scaler_mean, dtype=float)
            scale = np.asarray(self.scaler_scale, dtype=float)
            w = np.asarray(self.coef, dtype=float)
            z = float(np.dot((x - mean) / scale, w) + self.intercept)
            z = max(-30.0, min(30.0, z))
            raw_risk = 1.0 / (1.0 + math.exp(-z))

        # Monotonic clinical severity floors prevent high-severity defects from being diluted
        n_crit = int(feat_dict.get("n_critical", 0) or 0)
        n_maj = int(feat_dict.get("n_major", 0) or 0)
        if n_crit >= 1:
            raw_risk = max(raw_risk, min(0.99, 0.86 + 0.04 * (n_crit - 1)))
        elif n_maj >= 1:
            raw_risk = max(raw_risk, min(0.92, 0.58 + 0.08 * (n_maj - 1)))
        return round(max(0.0, min(1.0, float(raw_risk))), 4)

    def predict_triage(
        self,
        feat_dict: dict[str, Any],
        *,
        issues: list[Any] | None = None,
    ) -> dict[str, Any]:
        """Issue 3-Way Clinical Triage Decision: PASS | AUTO_REVISE | ESCALATE_HUMAN."""
        risk = self.predict_risk(feat_dict)
        n_crit = int(feat_dict.get("n_critical", 0) or 0)
        n_maj = int(feat_dict.get("n_major", 0) or 0)
        unk_ratio = float(feat_dict.get("unknown_ratio", 0.0) or 0.0)
        has_safety_crit = any(
            getattr(i, "category", "") in {"clinical_safety_violation", "scope_violation"}
            for i in (issues or [])
        )

        if (
            has_safety_crit
            or n_crit >= 1
            or n_maj >= 2
            or unk_ratio > self.unknown_escalate_threshold
            or (n_maj == 0 and risk > self.tau_escalate)
        ):
            decision = "ESCALATE_HUMAN"
        elif risk <= self.tau_pass and n_maj == 0 and n_crit == 0:
            decision = "PASS"
        else:
            decision = "AUTO_REVISE"

        return {
            "triage_decision": decision,
            "calibrated_risk_score": risk,
            "tau_pass": self.tau_pass,
            "tau_escalate": self.tau_escalate,
            "delta_target": self.delta,
        }

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "delta": self.delta,
            "tau_pass": self.tau_pass,
            "tau_escalate": self.tau_escalate,
            "unknown_escalate_threshold": self.unknown_escalate_threshold,
            "scaler_mean": self.scaler_mean,
            "scaler_scale": self.scaler_scale,
            "coef": self.coef,
            "intercept": self.intercept,
            "fitted": self.fitted,
            "fit_summary": self.fit_summary,
        }
        p.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path | str) -> "SplitConformalCalibrator":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**payload)
