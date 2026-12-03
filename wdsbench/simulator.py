"""
Mass-balance simulator shared by every control method.

V[s+1] = V[s] + (Q_k[s] - D[s]) * dt

The simulator applies the same protection layer to every controller:
* high-level cut-off: if the requested combination would overfill the
  reservoir, the largest combination that keeps V <= Vmax is used;
* low-level protection: if the requested combination would draw the
  reservoir below Vmin, the smallest combination that keeps V >= Vmin is used;
  if even the full station is insufficient the shortfall is recorded as unmet
  demand (a constraint violation, reported separately - never hidden in cost).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict
import numpy as np

from .system import DT_H, Scenario

EPS = 1e-6


@dataclass
class Result:
    method: str
    cost: float                 # NIS, energy charge only
    cost_adj: float             # NIS, cost + terminal-volume correction
    energy_kWh: float
    pumped_m3: float
    peak_energy_share: float    # share of kWh drawn in peak periods
    specific_energy: float      # kWh/m3 pumped
    pump_starts: int            # number of individual pump starts
    switches: int               # number of combination changes
    unmet_m3: float             # demand not supplied (constraint violation)
    unmet_h: float              # duration with unmet demand (h)
    overrides_high: int         # protection-layer interventions (overfill)
    overrides_low: int          # protection-layer interventions (underflow)
    V_final: float
    V0: float
    min_level_frac: float       # minimum (V - Vmin) / V_usable over the run
    time_near_min: float        # share of time with level < 5% of usable storage
    time_near_max: float        # share of time with level > 95% of usable storage
    mean_level_frac: float
    solve_time_s: float = 0.0
    extra: dict | None = None

    def row(self) -> dict:
        d = asdict(self)
        d.pop("extra", None)
        if self.extra:
            d.update(self.extra)
        return d


def simulate(scn: Scenario, policy, method: str | None = None, record: bool = False):
    st = scn.station
    Q = np.asarray(st.Q, float)
    P = np.asarray(st.P, float)
    Vmin, Vmax = scn.reservoir.Vmin, scn.reservoir.Vmax
    n = scn.n
    D = scn.demand
    price = scn.tariff.price
    V = np.empty(n + 1)
    V[0] = scn.V0
    k_used = np.zeros(n, int)
    k_req = np.zeros(n, int)          # combination requested by the controller (before protection)
    hi_cut = np.zeros(n, bool)        # step where the high-level cut-off reduced the request
    unmet = 0.0
    unmet_steps = 0
    o_hi = o_lo = 0
    policy.reset(scn)
    k_prev = 0
    for s in range(n):
        k = int(policy.act(s, V[s], k_prev))
        k = min(max(k, 0), st.K)
        k_req[s] = k
        Vn = V[s] + (Q[k] - D[s]) * DT_H
        if Vn > Vmax + EPS:
            o_hi += 1
            hi_cut[s] = True
            kk = k
            while kk > 0 and V[s] + (Q[kk] - D[s]) * DT_H > Vmax + EPS:
                kk -= 1
            k = kk
            Vn = V[s] + (Q[k] - D[s]) * DT_H
            Vn = min(Vn, Vmax)   # k=0 can never overfill; numerical guard
        if Vn < Vmin - EPS:
            o_lo += 1
            kk = k
            while kk < st.K and V[s] + (Q[kk] - D[s]) * DT_H < Vmin - EPS:
                kk += 1
            k = kk
            Vn = V[s] + (Q[k] - D[s]) * DT_H
            if Vn < Vmin - EPS:
                unmet += (Vmin - Vn)
                unmet_steps += 1
                Vn = Vmin
        V[s + 1] = Vn
        k_used[s] = k
        policy.observe(s, k)
        k_prev = k

    power = P[k_used]
    energy = power * DT_H
    cost = float((energy * price).sum())
    pumped = float((Q[k_used] * DT_H).sum())
    kprev = np.r_[0, k_used[:-1]]
    starts = int(np.maximum(k_used - kprev, 0).sum())
    switches = int((k_used != kprev).sum())
    Vu = Vmax - Vmin
    lvl = (V - Vmin) / Vu
    terminal_value = st.e_min * float(scn.tariff.price.min())   # NIS per m3
    cost_adj = cost + (scn.V0 - V[-1]) * terminal_value
    peak_share = float(energy[scn.tariff.is_peak].sum() / energy.sum()) if energy.sum() > 0 else 0.0
    res = Result(
        method=method or getattr(policy, "name", "policy"),
        cost=cost, cost_adj=cost_adj, energy_kWh=float(energy.sum()), pumped_m3=pumped,
        peak_energy_share=peak_share,
        specific_energy=float(energy.sum() / pumped) if pumped > 0 else 0.0,
        pump_starts=starts, switches=switches, unmet_m3=float(unmet), unmet_h=unmet_steps * DT_H,
        overrides_high=o_hi, overrides_low=o_lo, V_final=float(V[-1]), V0=float(scn.V0),
        min_level_frac=float(lvl.min()), time_near_min=float((lvl < 0.05).mean()),
        time_near_max=float((lvl > 0.95).mean()), mean_level_frac=float(lvl.mean()),
        solve_time_s=float(getattr(policy, "solve_time", 0.0)),
    )
    if record:
        return res, {"V": V, "k": k_used, "k_req": k_req, "hi_cut": hi_cut, "D": D, "price": price, "is_peak": scn.tariff.is_peak}
    return res
