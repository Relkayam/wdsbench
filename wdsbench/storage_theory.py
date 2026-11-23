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
