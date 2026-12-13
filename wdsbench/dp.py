"""
Exact-structure optimisation of the single-reservoir pump schedule by
dynamic programming (DP).

The optimisation problem is the same as the MILP in controllers.solve_schedule:
choice of the pump combination k in {0..K} for every decision interval of
`ctrl_steps` simulation steps (1 = every 15 min, as used for OPT), storage bounds at
every 15-min step, energy cost + start-up cost, and a terminal condition. Because
the system has a single state variable (stored volume) plus the previous
combination, the problem can be solved by backward DP on a fine volume grid
with linear interpolation of the cost-to-go. This is much faster than
branch-and-bound for thousands of weekly instances; agreement with the MILP
(HiGHS) is verified in experiments/00_verify.py.

Terminal treatment: water missing at the end of the horizon relative to
V_target is charged at `terminal_value` NIS/m3 (the cheapest possible
replacement cost: e_min * lowest tariff). The same valuation is used for the
adjusted cost of every method, so DP minimises exactly the evaluation metric.
"""
from __future__ import annotations

import time
import numpy as np

from .system import DT_H, STEPS_PER_HOUR

BIG = 1e9


def dp_schedule(D, price, Q, P, Vmin, Vmax, V0, V_target=None, terminal_value=0.0,
                ctrl_steps=STEPS_PER_HOUR, start_cost=1.0, k_init=0, n_grid=1201):
    """Return the optimal combination per simulation step (open-loop), using a
    forward pass that re-evaluates each decision with the exact volume and the
    interpolated cost-to-go."""
    t0 = time.time()
    Q = np.asarray(Q, float); P = np.asarray(P, float)
    K = len(Q) - 1
    n = len(D)
    H = int(np.ceil(n / ctrl_steps))
    if V_target is None:
        V_target = V0
    grid = np.linspace(Vmin, Vmax, n_grid)
    seg = [slice(h * ctrl_steps, min((h + 1) * ctrl_steps, n)) for h in range(H)]
    deficit = np.maximum(V_target - grid, 0.0)
    Js = [None] * (H + 1)
    Js[H] = np.tile(terminal_value * deficit, (K + 1, 1))
    pre = []
    for h in range(H):
        sl = seg[h]
        Dh = D[sl]; ph = price[sl]; m = len(Dh)
        cumD = np.cumsum(Dh) * DT_H
        incs = [Q[k] * DT_H * np.arange(1, m + 1) - cumD for k in range(K + 1)]
        ecost = [P[k] * DT_H * ph.sum() for k in range(K + 1)]
        pre.append((incs, ecost))
    for h in range(H - 1, -1, -1):
        incs, ecost = pre[h]
        Jn_all = Js[h + 1]
        best = np.full((K + 1, n_grid), np.inf)
        for k in range(K + 1):
            inc = incs[k]
            feas = (grid + inc.min() >= Vmin - 1e-6) & (grid + inc.max() <= Vmax + 1e-6)
            Vend = np.clip(grid + inc[-1], Vmin, Vmax)
            base = np.where(feas, ecost[k] + np.interp(Vend, grid, Jn_all[k]), BIG)
            for kp in range(K + 1):
                best[kp] = np.minimum(best[kp], base + start_cost * max(k - kp, 0))
        Js[h] = best
    # forward pass with exact volumes
    V = V0
    kp = k_init
    k_out = np.zeros(n, int)
    for h in range(H):
        incs, ecost = pre[h]
        best_val, best_k = np.inf, None
        for k in range(K + 1):
            inc = incs[k]
            if V + inc.min() < Vmin - 1e-6 or V + inc.max() > Vmax + 1e-6:
                continue
            val = ecost[k] + start_cost * max(k - kp, 0) + np.interp(min(max(V + inc[-1], Vmin), Vmax), grid, Js[h + 1][k])
            if val < best_val - 1e-9:
                best_val, best_k = val, k
        if best_k is None:
            # no feasible action: choose the one that minimises the violation
            viol = []
            for k in range(K + 1):
                inc = incs[k]
                viol.append(max(Vmin - (V + inc.min()), 0) + max(V + inc.max() - Vmax, 0))
            best_k = int(np.argmin(viol))
        k_out[seg[h]] = best_k
        V = min(max(V + incs[best_k][-1], Vmin), Vmax)
        kp = best_k
    info = {"time": time.time() - t0, "J0": float(Js[0][k_init][np.searchsorted(grid, V0) if V0 < Vmax else -1])}
    return k_out, info
