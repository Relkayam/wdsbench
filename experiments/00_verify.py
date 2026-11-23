"""Stage A - verification of the simulator, demand generator and optimiser.

1. Mass balance: pumped - demand = change in storage (+ unmet), for every method.
2. Equal weekly volume of controlled demand variants.
3. Tariff calendar: peak hours per week for each season.
4. DP optimum vs MILP (HiGHS branch-and-bound) on identical instances.
"""
import json, time, sys
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from wdsbench.system import make_tariff, MEKOROT_STATION, DT_H
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, modify, ARCHETYPES
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.controllers import (TriangleFixed, TriangleVariable, TriangleLinear,
                                  OptimalDP, RollingDP, solve_schedule)
from wdsbench.dp import dp_schedule

out = {}
# 1. mass balance --------------------------------------------------------
D = weekly_profile(BASE_RESIDENTIAL, 500.0)
worst = 0.0
for RV in [0.05, 0.2, 0.6]:
    scn = make_scenario(realisation(D, 0.05, 1), RV)
    for pol in [TriangleFixed(), TriangleVariable(), TriangleLinear(), OptimalDP(), RollingDP(sigma=0.1)]:
        r, tr = simulate(scn, pol, record=True)
        Q = np.asarray(scn.station.Q)
        lhs = (Q[tr["k"]] - scn.demand).sum() * DT_H + r.unmet_m3
        rhs = tr["V"][-1] - tr["V"][0]
        worst = max(worst, abs(lhs - rhs))
        assert tr["V"].min() >= scn.reservoir.Vmin - 1e-6 and tr["V"].max() <= scn.reservoir.Vmax + 1e-6
out["mass_balance_max_residual_m3"] = worst
print("mass-balance residual (max, m3):", worst)

# 2. equal weekly volume ---------------------------------------------------
vols = []
for kw in [dict(amp_factor=0.5), dict(amp_factor=3), dict(evening_shift_h=-6), dict(sigma_factor=2),
           dict(alpha_value=-3), dict(alpha_value=3)]:
    vols.append(weekly_profile(modify(BASE_RESIDENTIAL, **kw), 500.0).sum() * DT_H)
for name, p in ARCHETYPES.items():
    vols.append(weekly_profile(p, 500.0).sum() * DT_H)
out["weekly_volume_range_m3"] = [float(min(vols)), float(max(vols))]
print("weekly volumes:", min(vols), max(vols))

# 3. tariff calendar -------------------------------------------------------
for season in ["summer", "winter", "transition"]:
    t = make_tariff(season)
    out[f"peak_hours_per_week_{season}"] = float(t.is_peak.sum() * DT_H)
    print(season, "peak h/week", t.is_peak.sum() * DT_H, "prices", t.p_peak, t.p_off)

# 4. DP vs MILP --------------------------------------------------------------
rows = []
st = MEKOROT_STATION
for i, (RV, shape) in enumerate([(0.1, {}), (0.2, {}), (0.3, {}), (0.15, dict(evening_shift_h=-4)),
                                  (0.25, dict(amp_factor=2.0)), (0.12, dict(alpha_value=-2))]):
    Dw = realisation(weekly_profile(modify(BASE_RESIDENTIAL, **shape), 500.0), 0.05, 10 + i)
    tar = make_tariff("summer")
    # 48-hour instances (Sunday-Monday) so that branch-and-bound can close the gap
    n = 48 * 4
    Dh, ph = Dw[:n], tar.price[:n]
    Vu = RV * 24 * Dw.mean()
    tv = st.e_min * float(tar.price.min())
    t0 = time.time()
    V0 = 0.5 * Vu          # start half full, end at least half full (hard in MILP, stiff penalty in DP)
    k_dp, info = dp_schedule(Dh, ph, st.Q, st.P, 0.0, Vu, V0, V_target=V0, terminal_value=1e3,
                             start_cost=1.0, n_grid=2001)
    t_dp = time.time() - t0
    k_ml, inf2 = solve_schedule(Dh, ph, st.Q, st.P, 0.0, Vu, V0, terminal="hard", start_cost=1.0,
                                time_limit=300, gap=1e-6)

    def cost(k):
        Q = np.asarray(st.Q); P = np.asarray(st.P)
        V = V0 + np.cumsum((Q[k] - Dh) * DT_H)
        starts = np.maximum(np.diff(np.r_[0, k]), 0).sum()
        return float((P[k] * DT_H * ph).sum() + starts), float(V.min()), float(V.max()), float(V[-1])
    c_dp = cost(k_dp); c_ml = cost(k_ml)
    rows.append(dict(instance=i, RV=RV, shape=json.dumps(shape), cost_DP=c_dp[0], cost_MILP=c_ml[0],
                     rel_diff=(c_dp[0] - c_ml[0]) / c_ml[0], DP_Vend=c_dp[3], MILP_Vend=c_ml[3],
                     DP_Vmin=c_dp[1], DP_Vmax=c_dp[2], Vu=Vu, t_DP=t_dp, t_MILP=inf2["time"],
                     MILP_status=inf2["status"], MILP_gap=inf2["gap"]))
    print(rows[-1], flush=True)
df = pd.DataFrame(rows)
df.to_csv("results/verify_dp_vs_milp.csv", index=False)
out["dp_vs_milp_max_rel_diff"] = float(df.rel_diff.max())
out["dp_vs_milp_mean_rel_diff"] = float(df.rel_diff.mean())
json.dump(out, open("results/verify_summary.json", "w"), indent=2)
print(json.dumps(out, indent=2))
