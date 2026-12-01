"""
Fit a skewed-Gaussian (SGD) decomposition to an observed daily demand pattern.

The procedure follows Elkayam (2026, Water Resources Management 40:42):
  1. peak detection from sign changes of the first difference, with end-point checks
     and plateaus (>= 2 equal hours) counted as peaks;
  2. objective = mean squared error + 0.01 sum (sigma_i - 2)^2 + 0.01 sum alpha_i^2;
  3. bounds: C_base in [0, 10th percentile], A in [0, 1.2 max], sigma in [0.1, 10] h,
     alpha in [-5, 5]; multi-start over sigma in {1, 2, 3} and alpha in {-1, 0, 1};
  4. L-BFGS-B (SciPy).
One deliberate difference: each component is evaluated with daily wrap-around
(contributions at t - 24 h and t + 24 h are added), because the fitted pattern is used
for consecutive days and must be continuous across midnight. The pattern is normalised by
its mean before fitting, so the regularisation weights act on a common scale.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

from .demand import skewed_gaussian, DayParams


def detect_peaks(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, float)
    n = len(y)
    d = np.diff(y)
    peaks = []
    if y[0] > y[1]:
        peaks.append(0)
    for i in range(1, n - 1):
        if d[i - 1] > 0 and d[i] < 0:
            peaks.append(i)
    if y[-1] > y[-2]:
        peaks.append(n - 1)
    # plateaus: runs of >= 2 equal values preceded by a rise
    i = 1
    while i < n - 1:
        if d[i - 1] > 0 and abs(d[i]) < 1e-12:
            j = i
            while j < n - 1 and abs(d[j]) < 1e-12:
                j += 1
            if j - i + 1 >= 2 and not any(i <= p <= j for p in peaks):
                peaks.append(i)
            i = j
        i += 1
    return np.array(sorted(set(peaks)), int)


def _model(x, C, mu, A, s, a, period=24.0):
    out = np.full(len(x), C, float)
    for i in range(len(mu)):
        for shift in (-period, 0.0, period):
            out += skewed_gaussian(x, A[i], mu[i] + shift, s[i], a[i])
    return out


def fit_sgd(y_hourly, hours=None, r2_target=0.98, max_peaks=9) -> dict:
    """Fit an SGD decomposition to an hourly daily pattern (24 values, any flow unit).

    Peaks from detect_peaks are fitted first; if R2 < r2_target, a component is added at the
    hour of the largest positive residual and the fit is repeated (up to max_peaks components),
    which reproduces the 3-9 components per day reported by Elkayam (2026).
    Returns dict with DayParams (in the original units), the fitted curve, R2 and RMSE."""
    y = np.asarray(y_hourly, float)
    x = np.arange(len(y), dtype=float) if hours is None else np.asarray(hours, float)
    scale = y.mean()
    z = y / scale
    mu = x[detect_peaks(z)]
    while True:
        out = _fit_fixed_peaks(x, y, z, scale, mu)
        if out["r2"] >= r2_target or len(mu) >= max_peaks:
            return out
        resid = z - out["fit"] / scale
        resid[np.isin(x, mu)] = -np.inf           # one component per hour
        cand = int(np.argmax(resid))
        if not np.isfinite(resid[cand]) or resid[cand] <= 0:
            return out
        mu = np.sort(np.r_[mu, x[cand]])


def _fit_fixed_peaks(x, y, z, scale, mu):
    n = len(mu)
    best = None
    for s0 in (1.0, 2.0, 3.0):
        for a0 in (-1.0, 0.0, 1.0):
            C0 = float(np.percentile(z, 10)) * 0.5
            A0 = [max(0.05, z[int(m)] - C0) for m in mu]
            p0 = np.r_[C0, A0, [s0] * n, [a0] * n]
            bounds = [(0, np.percentile(z, 10))] + [(0, 1.2 * z.max())] * n + [(0.1, 10)] * n + [(-5, 5)] * n

            def obj(p):
                C, A, s, a = p[0], p[1:n + 1], p[n + 1:2 * n + 1], p[2 * n + 1:]
                r = _model(x, C, mu, A, s, a) - z
                return np.mean(r ** 2) + 0.01 * np.sum((s - 2.0) ** 2) + 0.01 * np.sum(a ** 2)

            res = minimize(obj, p0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 3000})
            if best is None or res.fun < best.fun:
                best = res
    p = best.x
    C, A, s, a = p[0], p[1:n + 1], p[n + 1:2 * n + 1], p[2 * n + 1:]
    fit = _model(x, C, mu, A, s, a) * scale
    ss_res = np.sum((y - fit) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return {
        "params": DayParams(C * scale, mu.copy(), A * scale, s.copy(), a.copy()),
        "fit": fit, "r2": float(1 - ss_res / ss_tot), "rmse": float(np.sqrt(ss_res / len(y))),
        "rmse_pct": float(100 * np.sqrt(ss_res / len(y)) / y.mean()), "n_peaks": n,
    }


def weekly_from_daily(day: DayParams) -> dict:
    """Same SGD parameters for every day type (a pattern observed on one typical day)."""
    return {"weekday": day.copy(), "friday": day.copy(), "saturday": day.copy()}


def hourly_to_steps(y_hourly, steps_per_hour=4, n_days=7):
    """Observed hourly means repeated as a piecewise-constant 15-min series over n_days."""
    y = np.asarray(y_hourly, float)
    return np.tile(np.repeat(y, steps_per_hour), n_days)
