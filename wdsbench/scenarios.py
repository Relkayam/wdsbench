"""Scenario construction helpers shared by the experiment scripts."""
from __future__ import annotations

import numpy as np

from .system import (Scenario, Reservoir, PumpStation, REFERENCE_STATION, make_tariff,
                     STEPS_PER_HOUR, DT_H)
from .demand import weekly_profile, BASE_RESIDENTIAL

SEASON_WEEKS = {"summer": 4 * 52 / 12, "winter": 3 * 52 / 12, "transition": 5 * 52 / 12}


def realisation(D: np.ndarray, sigma: float, seed: int, rho: float = 0.7) -> np.ndarray:
    """Stochastic demand realisation: hourly multiplicative AR(1) noise around the
    SGD profile, rescaled to preserve the weekly volume exactly. sigma=0 returns D."""
    if sigma <= 0:
        return D.copy()
    rng = np.random.default_rng(seed)
    nh = len(D) // STEPS_PER_HOUR
    e = np.zeros(nh)
    x = 0.0
    for i in range(nh):
        x = rho * x + np.sqrt(1 - rho ** 2) * sigma * rng.standard_normal()
        e[i] = x
    out = np.maximum(D * np.repeat(1 + e, STEPS_PER_HOUR), 0.0)
    return out * (D.sum() / out.sum())


def make_scenario(D, RV, tariff=None, station: PumpStation = REFERENCE_STATION,
                  V0_frac=1.0, **meta) -> Scenario:
    tariff = tariff or make_tariff("summer", n_weeks=len(D) // 672)
    Qbar = D.mean()
    res = Reservoir(V_usable=RV * 24 * Qbar)
    return Scenario(D, tariff, station, res, V0=res.Vmin + V0_frac * res.V_usable,
                    meta=dict(RV=RV, PCR=station.Qmax / Qbar, **meta))


def reference_costs(scn: Scenario) -> dict:
    """Method-independent reference costs used to normalise savings.

    C_RT : real-time supply (pumped flow = demand at every step) at the best
           specific energy of the station: cost without any storage shifting
           and without efficiency losses.
    C_LB : every m3 pumped in the cheapest tariff period at the best specific
           energy (unconstrained lower bound for the week's demand volume).
    C_LB_RV : storage-deficit lower bound for the actual usable storage: in each
           peak window, demand exceeding the usable storage must be pumped at the
           peak price (valid because water supplied during a window comes either
           from storage, at most V_usable, or from pumping in that window).
    """
    e = scn.station.e_min
    D, p = scn.demand, scn.tariff.price
    Vtot = D.sum() * DT_H
    C_RT = float((D * DT_H * p).sum() * e)
    p_off = float(p.min())
    C_LB = e * p_off * Vtot
    # storage-deficit bound
    pk = scn.tariff.is_peak
    n = len(D)
    Vu = scn.reservoir.V_usable
    must_peak = 0.0
    peak_cost = 0.0
    s = 0
    while s < n:
        if pk[s]:
            e_ = s
            while e_ < n and pk[e_]:
                e_ += 1
            vol = D[s:e_].sum() * DT_H
            deficit = max(0.0, vol - Vu)
            must_peak += deficit
            peak_cost += deficit * float(p[s:e_].mean())
            s = e_
        else:
            s += 1
    C_LB_RV = e * (peak_cost + p_off * (Vtot - must_peak))
    return {"C_RT": C_RT, "C_LB": C_LB, "C_LB_RV": C_LB_RV, "V_week": Vtot}
