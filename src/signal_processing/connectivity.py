"""Volume-conduction-immune EEG functional connectivity using Debiased wPLI (Vinck et al., 2011)."""

from __future__ import annotations

from typing import Iterable

import numpy as np


FRONTAL_SET = ("F3", "Fz", "F4")
CENTRAL_SET = ("C3", "Cz", "C4")
PARIETAL_SET = ("P3", "Pz", "P4")
HOMOLOGOUS_PAIRS = (("F3", "F4"), ("C3", "C4"), ("P3", "P4"), ("O1", "O2"))


def compute_debiased_wpli_matrix(
    epochs: np.ndarray,
    sfreq: float,
    fmin: float,
    fmax: float,
) -> np.ndarray:
    """Compute pairwise debiased wPLI across channels averaged over [fmin, fmax].

    Parameters
    ----------
    epochs : ndarray, shape (n_epochs, n_channels, n_times)
        Clean EEG segments (e.g., 2s windows). Requires at least 4 epochs for stability.
    sfreq : float
        Sampling frequency in Hz.
    fmin, fmax : float
        Frequency band limits in Hz.

    Returns
    -------
    wpli : ndarray, shape (n_channels, n_channels)
        Symmetric matrix in [0, 1] with zeros on the diagonal.
    """
    n_epochs, n_ch, n_times = epochs.shape
    if n_epochs < 4 or n_times < 16:
        return np.full((n_ch, n_ch), np.nan, dtype=np.float64)

    window = np.hanning(n_times)[None, None, :]
    x = (epochs - np.mean(epochs, axis=2, keepdims=True)) * window
    fft_x = np.fft.rfft(x, axis=2)  # (n_epochs, n_ch, n_freqs)
    freqs = np.fft.rfftfreq(n_times, d=1.0 / sfreq)
    fmask = (freqs >= fmin) & (freqs <= fmax)
    if not np.any(fmask):
        return np.full((n_ch, n_ch), np.nan, dtype=np.float64)

    xf = fft_x[:, :, fmask]  # (n_epochs, n_ch, n_f)
    # Cross-spectrum imaginary part: Im(X_i * conj(X_j))
    # Shape: (n_epochs, n_ch, n_ch, n_f)
    im_s = np.imag(xf[:, :, None, :] * np.conj(xf[:, None, :, :]))

    sum_im = np.sum(im_s, axis=0)
    sum_abs = np.sum(np.abs(im_s), axis=0)
    sum_sq = np.sum(im_s * im_s, axis=0)

    num = (sum_im * sum_im) - sum_sq
    den = (sum_abs * sum_abs) - sum_sq

    with np.errstate(divide="ignore", invalid="ignore"):
        dwpli_f = np.where(den > 1e-20, num / den, np.nan)

    # Clip small negative debiased fluctuations to [0, 1] before band averaging
    dwpli_f = np.clip(dwpli_f, 0.0, 1.0)
    # Zero diagonal prior to nanmean to avoid empty-slice warnings on self-pairs
    idx = np.arange(n_ch)
    dwpli_f[idx, idx, :] = 0.0
    valid_counts = np.sum(np.isfinite(dwpli_f), axis=-1)
    mat = np.where(valid_counts > 0, np.nansum(dwpli_f, axis=-1) / np.maximum(valid_counts, 1), np.nan)
    np.fill_diagonal(mat, 0.0)
    return mat


def _mean_between_sets(
    mat: np.ndarray,
    ch_to_idx: dict[str, int],
    set_a: Iterable[str],
    set_b: Iterable[str],
) -> float | None:
    vals: list[float] = []
    for ca in set_a:
        if ca not in ch_to_idx:
            continue
        ia = ch_to_idx[ca]
        for cb in set_b:
            if cb not in ch_to_idx or ca == cb:
                continue
            ib = ch_to_idx[cb]
            v = mat[ia, ib]
            if np.isfinite(v):
                vals.append(float(v))
    return round(float(np.mean(vals)), 5) if vals else None


def _mean_pairs(
    mat: np.ndarray,
    ch_to_idx: dict[str, int],
    pairs: Iterable[tuple[str, str]],
) -> float | None:
    vals: list[float] = []
    for ca, cb in pairs:
        if ca in ch_to_idx and cb in ch_to_idx:
            v = mat[ch_to_idx[ca], ch_to_idx[cb]]
            if np.isfinite(v):
                vals.append(float(v))
    return round(float(np.mean(vals)), 5) if vals else None


def compute_regional_wpli_features(
    clean_epochs: np.ndarray,
    good_ch_names: list[str],
    sfreq: float,
) -> dict[str, float | None]:
    """Compute key ASD-relevant regional debiased wPLI connectivity features."""
    if clean_epochs.shape[0] < 6 or len(good_ch_names) < 6:
        return {
            "frontoparietal_wpli_theta": None,
            "frontoparietal_wpli_alpha": None,
            "frontocentral_wpli_beta": None,
            "interhemispheric_wpli_alpha": None,
            "global_wpli_theta": None,
            "global_wpli_alpha": None,
        }

    ch_to_idx = {c: i for i, c in enumerate(good_ch_names)}
    mat_theta = compute_debiased_wpli_matrix(clean_epochs, sfreq, 4.0, 8.0)
    mat_alpha = compute_debiased_wpli_matrix(clean_epochs, sfreq, 8.0, 13.0)
    mat_beta = compute_debiased_wpli_matrix(clean_epochs, sfreq, 13.0, 30.0)

    tri = np.triu_indices(len(good_ch_names), k=1)
    g_theta = float(np.nanmean(mat_theta[tri])) if np.any(np.isfinite(mat_theta[tri])) else None
    g_alpha = float(np.nanmean(mat_alpha[tri])) if np.any(np.isfinite(mat_alpha[tri])) else None

    return {
        "frontoparietal_wpli_theta": _mean_between_sets(mat_theta, ch_to_idx, FRONTAL_SET, PARIETAL_SET),
        "frontoparietal_wpli_alpha": _mean_between_sets(mat_alpha, ch_to_idx, FRONTAL_SET, PARIETAL_SET),
        "frontocentral_wpli_beta": _mean_between_sets(mat_beta, ch_to_idx, FRONTAL_SET, CENTRAL_SET),
        "interhemispheric_wpli_alpha": _mean_pairs(mat_alpha, ch_to_idx, HOMOLOGOUS_PAIRS),
        "global_wpli_theta": round(g_theta, 5) if g_theta is not None else None,
        "global_wpli_alpha": round(g_alpha, 5) if g_alpha is not None else None,
    }
