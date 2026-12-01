"""A-priori storage descriptors computed from the demand profile, the tariff
calendar and the pumping capacity only (no optimisation).

Sequent-peak storage S(Q): the smallest usable volume that allows the weekly
demand to be served when the station can pump at any rate up to Q during
off-peak periods and not at all during peak periods (cyclic week). It is the
maximum, over all cyclic intervals, of the net deficit
    integral (D(t) - Q * 1_off(t)) dt,
computed with the sequent-peak algorithm on two concatenated cycles.
If Q * T_off < weekly volume, no finite storage suffices (returns inf).

For ample capacity S(Qmax) reduces to the largest peak-window demand volume
D_pk; with limited capacity it also includes the volume needed to cover
off-peak demand in excess of Qmax and to refill before the next peak.
"""
from __future__ import annotations
import numpy as np
from .system import DT_H


def sequent_peak(D: np.ndarray, is_peak: np.ndarray, Q: float) -> float:
    inflow = np.where(is_peak, 0.0, Q)
    if (inflow.sum() - D.sum()) * DT_H < -1e-9:
        return np.inf
    net = np.tile(D - inflow, 2) * DT_H      # deficit per step, two cycles
    k, kmax = 0.0, 0.0
    for x in net:
        k = max(0.0, k + x)
        kmax = max(kmax, k)
    return float(kmax)


def storage_descriptors(D, is_peak, Q_levels) -> dict:
    """Return S(Q) / mean daily demand (days) for every station flow level in Q_levels."""
    day = 24.0 * D.mean()
    return {f"S_{int(round(q))}": sequent_peak(D, is_peak, q) / day for q in Q_levels}


# ---------------------------------------------------------------------------
# Closed-form peak-window demand from SGD parameters
# ---------------------------------------------------------------------------
def sgd_window_volume(A, mu, sigma, alpha, a, b):
    """Integral of one SGD component over [a, b] (hours).

    A exp(-z^2/2) (1 + erf(alpha z / sqrt 2)) = A sqrt(2 pi) sigma * skewnorm.pdf(t; alpha, mu, sigma),
    so the integral is A sqrt(2 pi) sigma [F(b) - F(a)], with F the skew-normal CDF
    (expressible with Owen's T function). The full-day volume of the component is A sqrt(2 pi) sigma.
    """
    from scipy.stats import skewnorm
    F = skewnorm.cdf
    return A * np.sqrt(2 * np.pi) * sigma * (F(b, alpha, loc=mu, scale=sigma) - F(a, alpha, loc=mu, scale=sigma))


def analytic_peak_volumes(params: dict, peak_hours: dict, day_type_fn) -> dict:
    """Closed-form demand volume in every peak window of the week, in days of mean demand.

    params      : {'weekday'|'friday'|'saturday': DayParams}
    peak_hours  : {'weekday'|'friday'|'saturday': (start_h, end_h) or None}
    Components are placed on the cyclic weekly axis exactly as in demand.weekly_profile,
    so the result equals the numerical value up to the 15-min discretisation.
    """
    week = 168.0
    comps, total = [], 0.0
    for d in range(7):
        p = params[day_type_fn(d)]
        total += p.C_base * 24
        for i in range(len(p.mu)):
            comps.append((p.A[i], 24 * d + p.mu[i], p.sigma[i], p.alpha[i]))
            total += p.A[i] * np.sqrt(2 * np.pi) * p.sigma[i]
    mean_daily = total / 7.0
    out = {}
    for d in range(7):
        w = peak_hours[day_type_fn(d)]
        if w is None:
            continue
        a, b = 24 * d + w[0], 24 * d + w[1]
        vol = params[day_type_fn(d)].C_base * (b - a)
        for A, mu, s, al in comps:
            for shift in (-week, 0.0, week):
                vol += sgd_window_volume(A, mu + shift, s, al, a, b)
        out[d] = vol / mean_daily
    return out
