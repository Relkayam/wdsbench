"""
Synthetic weekly demand generation with Skewed Gaussian Distribution (SGD)
components, following Elkayam (2026), Water Resources Management 40:42,
https://doi.org/10.1007/s11269-025-04428-8 and the published code
(water-demand-decomposition-sgd, MIT licence).

D(t) = C_base + sum_i f(t; A_i, mu_i, sigma_i, alpha_i)
f(t)  = A * exp(-(t-mu)^2 / (2 sigma^2)) * (1 + erf(alpha (t-mu) / (sqrt(2) sigma)))

Differences from the original weekly-construction script, documented here:
* evaluation on a 15-min grid instead of hourly;
* each component is evaluated on the continuous weekly time axis with cyclic
  wrap-around, so evening peaks that extend past midnight carry into the next
  day instead of being truncated;
* every profile is rescaled to a prescribed mean demand, so profiles with
  different shapes have equal weekly volume.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import numpy as np
from scipy.special import erf

from .system import DT_H, STEPS_PER_WEEK, Tariff, day_type


def skewed_gaussian(x, A, mu, sigma, alpha):
    """Skewed Gaussian function (identical to skewed_gaussian.py of the SGD code)."""
    norm_gaussian = np.exp(-(x - mu) ** 2 / (2 * sigma ** 2))
    skew = 1 + erf(alpha * (x - mu) / (np.sqrt(2) * sigma))
    return A * norm_gaussian * skew


@dataclass
class DayParams:
    C_base: float
    mu: np.ndarray
    A: np.ndarray
    sigma: np.ndarray
    alpha: np.ndarray

    def copy(self):
        return copy.deepcopy(self)


def _dp(C, mu, A, s, a):
    return DayParams(float(C), np.array(mu, float), np.array(A, float),
                     np.array(s, float), np.array(a, float))


# Base weekly parameters: plot_synthetic_weekly.py of the SGD repository
BASE_RESIDENTIAL = {
    "weekday": _dp(2.0, [7, 12, 19], [15.0, 12.0, 15.0], [3, 4.0, 2.0], [0.1, -0.3, 0.5]),
    "friday": _dp(2.0, [8, 17, 20], [15.0, 12.0, 20.0], [3, 3.0, 2.0], [0.5, -0.3, 0.7]),
    "saturday": _dp(2.0, [9, 17, 21], [8.0, 16.0, 10.0], [3, 5.0, 3.0], [0.5, -0.2, 0.5]),
}


def _same(d: DayParams):
    return {"weekday": d.copy(), "friday": d.copy(), "saturday": d.copy()}


ARCHETYPES = {
    "Conventional residential": BASE_RESIDENTIAL,
    "Dense residential": {
        "weekday": _dp(8.0, [7, 13, 20], [10, 7, 10], [3.0, 4.0, 3.0], [0.2, 0.0, 0.3]),
        "friday": _dp(8.0, [8, 14, 20], [10, 8, 11], [3.0, 4.0, 3.0], [0.3, 0.0, 0.3]),
        "saturday": _dp(8.0, [9, 15, 20], [8, 9, 9], [3.5, 4.0, 3.0], [0.3, 0.0, 0.3]),
    },
    "Commercial / offices": {
        "weekday": _dp(2.0, [9, 13, 16], [12, 14, 10], [2.0, 2.5, 2.0], [0.3, 0.0, -0.3]),
        "friday": _dp(2.0, [9, 12, 19], [6, 5, 2], [2.0, 2.0, 2.0], [0.3, 0.0, 0.0]),
        "saturday": _dp(2.0, [11, 15, 19], [2, 2, 2], [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]),
    },
    "Industrial (two shifts)": {
        "weekday": _dp(10.0, [7, 15, 22], [6, 6, 3], [4.0, 4.0, 2.0], [0.0, 0.0, 0.0]),
        "friday": _dp(7.0, [7, 12, 22], [4, 2, 1], [3.0, 3.0, 2.0], [0.0, 0.0, 0.0]),
        "saturday": _dp(6.0, [8, 14, 20], [1, 1, 1], [3.0, 3.0, 3.0], [0.0, 0.0, 0.0]),
    },
    "Agricultural (irrigation)": _same(_dp(1.0, [3, 12, 21], [20, 3, 15], [1.5, 3.0, 1.5], [0.0, 0.0, 0.0])),
    "Tourism / hospitality": {
        "weekday": _dp(2.0, [8, 13, 20], [9, 7, 10], [3.0, 4.0, 2.5], [0.3, -0.2, 0.5]),
        "friday": _dp(3.0, [9, 15, 20], [16, 15, 22], [3.0, 4.0, 2.5], [0.5, -0.2, 0.6]),
        "saturday": _dp(3.0, [10, 16, 20], [18, 16, 18], [3.0, 4.0, 3.0], [0.5, -0.2, 0.5]),
    },
    "Mixed urban": {
        "weekday": _dp(4.0, [7, 12, 19], [13, 13, 12], [3.0, 3.5, 2.5], [0.2, -0.1, 0.4]),
        "friday": _dp(3.0, [8, 15, 20], [12, 9, 15], [3.0, 3.5, 2.0], [0.4, -0.2, 0.6]),
        "saturday": _dp(2.5, [9, 16, 21], [7, 11, 8], [3.0, 4.5, 3.0], [0.4, -0.2, 0.5]),
    },
    "High-transfer": _same(_dp(12.0, [7, 12, 19], [7, 12, 7], [3.0, 3.0, 2.0], [0.1, 0.0, 0.5])),
}


def weekly_profile(params: dict, Qbar: float = 500.0, n_weeks: int = 1) -> np.ndarray:
    """Weekly demand [m3/h] on the 15-min grid (Sunday 00:00 start), scaled to mean Qbar.

    `params` maps 'weekday' / 'friday' / 'saturday' -> DayParams.
    """
    n = STEPS_PER_WEEK
    t = np.arange(n) * DT_H                  # hours since Sunday 00:00
    week_h = 168.0
    D = np.zeros(n)
    base = np.zeros(n)
    for d in range(7):
        p = params[day_type(d)]
        in_day = (t >= 24 * d) & (t < 24 * (d + 1))
        base[in_day] = p.C_base
        for i in range(len(p.mu)):
            mu_abs = 24 * d + p.mu[i]
            for shift in (-week_h, 0.0, week_h):     # cyclic wrap
                D += skewed_gaussian(t, p.A[i], mu_abs + shift, p.sigma[i], p.alpha[i])
    D = D + base
    D = np.maximum(D, 0.0)
    D = D * (Qbar / D.mean())
    if n_weeks > 1:
        D = np.tile(D, n_weeks)
    return D


# ---------------------------------------------------------------------------
# Controlled modifications (applied to every day type)
# ---------------------------------------------------------------------------
def modify(params: dict, amp_factor: float = 1.0, evening_shift_h: float = 0.0,
           sigma_factor: float = 1.0, alpha_value: float | None = None,
           evening_index: int = 2) -> dict:
    out = {}
    for k, p in params.items():
        q = p.copy()
        q.A = q.A * amp_factor          # baseline C_base unchanged: changes the peak-to-baseline ratio
        q.mu = q.mu.copy()
        q.mu[evening_index] = q.mu[evening_index] + evening_shift_h
        q.sigma = q.sigma * sigma_factor
        if alpha_value is not None:
            q.alpha = np.full_like(q.alpha, alpha_value)
        out[k] = q
    return out


def random_params(rng: np.random.Generator) -> dict:
    """Random three-peak weekly SGD parameter set within the ranges reported in
    Table 2 of Elkayam (2026) (sigma 0.5-4.5 h, alpha -3..+3)."""
    def day(weekend_scale=1.0, shift=0.0):
        mu = np.array([rng.uniform(5, 10), rng.uniform(11, 16), rng.uniform(16, 23)]) + shift
        A = rng.uniform(0.3, 1.5, 3) * weekend_scale
        s = rng.uniform(0.75, 4.5, 3)
        a = rng.uniform(-3, 3, 3)
        C = rng.uniform(0.0, 0.8)
        return DayParams(C, mu, A, s, a)
    wk = day()
    fr = wk.copy(); fr.mu = fr.mu + rng.uniform(0, 1.5); fr.A = fr.A * rng.uniform(0.7, 1.3)
    sa = wk.copy(); sa.mu = sa.mu + rng.uniform(0.5, 2.0); sa.A = sa.A * rng.uniform(0.6, 1.4)
    return {"weekday": wk, "friday": fr, "saturday": sa}


# ---------------------------------------------------------------------------
# Demand descriptors
# ---------------------------------------------------------------------------
def descriptors(D: np.ndarray, tariff: Tariff) -> dict:
    """Interpretable, dimensionless descriptors of a demand profile relative to a tariff."""
    Qbar = D.mean()
    daily_vol = 24.0 * Qbar
    n_days = len(D) // (24 * int(1 / DT_H))
    spd = 24 * int(1 / DT_H)
    peak_vols = []
    for d in range(n_days):
        sl = slice(d * spd, (d + 1) * spd)
        peak_vols.append((D[sl] * tariff.is_peak[sl]).sum() * DT_H)
    peak_vols = np.array(peak_vols)
    hourly = D.reshape(-1, int(1 / DT_H)).mean(axis=1)
    return {
        "PAR": float(hourly.max() / Qbar),                     # peak-to-average (hourly)
        "CV": float(hourly.std() / Qbar),
        "phi_peak": float((D * tariff.is_peak).sum() / D.sum()) if tariff.is_peak.any() else 0.0,
        "Dpk_max_days": float(peak_vols.max() / daily_vol),    # largest peak-window volume [days]
        "Dpk_mean_days": float(peak_vols[peak_vols > 0].mean() / daily_vol) if (peak_vols > 0).any() else 0.0,
        "peak_window_intensity": float((D[tariff.is_peak].mean() / Qbar)) if tariff.is_peak.any() else 0.0,
        "night_fraction": float(D[(np.arange(len(D)) * DT_H % 24) < 6].sum() / D.sum()),
    }
