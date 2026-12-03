"""Stage A - verification: mass balance, equal weekly volume, tariff calendar,
DP optimum vs MILP (HiGHS via SciPy), closed-form SGD window volume vs numerical integration."""
import json, time
from common import *
import pandas as pd
from wdsbench.system import make_tariff, DT_H, IEC_2023_PEAK_HOURS, day_type
from wdsbench.demand import weekly_profile, descriptors
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy
from wdsbench.controllers import solve_schedule
from wdsbench.dp import dp_schedule
from wdsbench.storage_theory import analytic_peak_volumes


def main():
    out = {}
    D = weekly_profile(BASE_RESIDENTIAL, QBAR_BASE)
    worst = 0.0
    for RV in [0.05, 0.2, 0.6]:
        scn = make_scenario(realisation(D, 0.05, 1), RV)
        for m in CORE:
            r, tr = simulate(scn, make_policy(m, pattern=D), method=m, record=True)
            assert r.unmet_m3 >= 0
            Q = np.asarray(scn.station.Q)
            lhs = (Q[tr["k"]] - scn.demand).sum() * DT_H + r.unmet_m3
            worst = max(worst, abs(lhs - (tr["V"][-1] - tr["V"][0])))
            assert tr["V"].min() >= scn.reservoir.Vmin - 1e-6 and tr["V"].max() <= scn.reservoir.Vmax + 1e-6
    out["mass_balance_max_residual_m3"] = worst
    vols = [weekly_profile(modify(BASE_RESIDENTIAL, **kw), QBAR_BASE).sum() * DT_H for _, _, kw in SHAPE_VARIANTS]
    vols += [weekly_profile(p, QBAR_BASE).sum() * DT_H for p in ARCHETYPES.values()]
    out["weekly_volume_range_m3"] = [float(min(vols)), float(max(vols))]
    for season in ["summer", "winter", "transition"]:
        out[f"peak_hours_per_week_{season}"] = float(make_tariff(season).is_peak.sum() * DT_H)

    st = REFERENCE_STATION
    rows = []
    for i, (RV, shape) in enumerate([(0.1, {}), (0.2, {}), (0.3, {}), (0.15, dict(evening_shift_h=-4)),
                                      (0.25, dict(amp_factor=2.0)), (0.12, dict(alpha_value=-2))]):
        Dw = realisation(weekly_profile(modify(BASE_RESIDENTIAL, **shape), QBAR_BASE), 0.05, 10 + i)
        tar = make_tariff("summer")
        n = 48 * 4
        Dh, ph = Dw[:n], tar.price[:n]
        Vu = RV * 24 * Dw.mean()
        V0 = 0.5 * Vu
        t0 = time.time()
        k_dp, _ = dp_schedule(Dh, ph, st.Q, st.P, 0.0, Vu, V0, V_target=V0, terminal_value=1e3,
                              start_cost=1.0, n_grid=2001)
        t_dp = time.time() - t0
        k_ml, inf = solve_schedule(Dh, ph, st.Q, st.P, 0.0, Vu, V0, terminal="hard", start_cost=1.0,
                                   time_limit=300, gap=1e-6)

        def cost(k):
            Q = np.asarray(st.Q); P = np.asarray(st.P)
            return float((P[k] * DT_H * ph).sum() + np.maximum(np.diff(np.r_[0, k]), 0).sum())
        rows.append(dict(instance=i, RV=RV, shape=json.dumps(shape), cost_DP=cost(k_dp), cost_MILP=cost(k_ml),
                         rel_diff=(cost(k_dp) - cost(k_ml)) / cost(k_ml), t_DP=t_dp, t_MILP=inf["time"],
                         MILP_gap=inf["gap"]))
        print(rows[-1], flush=True)
    df = pd.DataFrame(rows); df.to_csv("results/A_dp_vs_milp.csv", index=False)
    out["dp_vs_milp_max_rel_diff"] = float(df.rel_diff.abs().max())
    out["dp_vs_milp_n_identical"] = int((df.rel_diff.abs() < 1e-9).sum())
    out["t_DP_s"] = [float(df.t_DP.min()), float(df.t_DP.max())]
    out["t_MILP_s"] = [float(df.t_MILP.min()), float(df.t_MILP.max())]

    # closed-form peak-window volume vs numerical integration on the 15-min grid
    tar = make_tariff("summer")
    diffs = []
    sets = list(ARCHETYPES.values()) + random_set(40, seed=3)
    for P in sets:
        an = analytic_peak_volumes(P, IEC_2023_PEAK_HOURS["summer"], day_type)
        Dw = weekly_profile(P, QBAR_BASE)
        nu = descriptors(Dw, tar)["Dpk_max_days"]
        diffs.append(max(an.values()) - nu)
    out["closed_form_vs_numeric_days"] = {"mean_abs": float(np.mean(np.abs(diffs))),
                                          "max_abs": float(np.max(np.abs(diffs))), "n": len(diffs)}
    # DP volume-grid convergence and start-cost sensitivity of the optimum; PRL curve convergence
    from wdsbench.controllers import OptimalDP, peak_ready_curve
    rows = []
    for name in ["Conventional residential", "Commercial / offices", "Agricultural (irrigation)"]:
        pat = weekly_profile(ARCHETYPES[name], QBAR_BASE)
        for RV in [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]:
            scn = make_scenario(realisation(pat, 0.05, 0), RV)
            base = None
            for g in [301, 601, 1201, 2401, 4801]:
                r = simulate(scn, OptimalDP(ctrl_steps=1, n_grid=g))
                rows.append(dict(kind="grid", profile=name, RV=RV, value=g, cost=r.cost_adj, energy_cost=r.cost,
                                 starts=r.pump_starts))
            for sc in [0.0, 1.0, 5.0]:
                r = simulate(scn, OptimalDP(ctrl_steps=1, start_cost=sc))
                rows.append(dict(kind="start_cost", profile=name, RV=RV, value=sc, cost=r.cost_adj, energy_cost=r.cost,
                                 starts=r.pump_starts))
    G = pd.DataFrame(rows); G.to_csv("results/A_grid_startcost.csv", index=False)
    g = G[G.kind == "grid"].pivot_table(index=["profile", "RV"], columns="value", values="cost")
    out["grid_max_rel_diff_vs_4801"] = {str(c): float(((g[c] - g[4801]) / g[4801]).abs().max()) for c in g.columns}
    sc = G[G.kind == "start_cost"].pivot_table(index=["profile", "RV"], columns="value", values="cost")
    st_ = G[G.kind == "start_cost"].pivot_table(index=["profile", "RV"], columns="value", values="starts")
    out["start_cost_rel_diff_vs_0"] = {str(c): float(((sc[c] - sc[0.0]) / sc[0.0]).abs().max()) for c in sc.columns}
    out["start_cost_mean_starts"] = {str(c): float(st_[c].mean()) for c in st_.columns}
    tar = make_tariff("summer"); passes, resid = [], []
    for P in list(ARCHETYPES.values()) + random_set(150):
        pat = weekly_profile(P, QBAR_BASE)
        for RV in RV_GRID:
            Vu = RV * 24 * QBAR_BASE
            _, inf = peak_ready_curve(pat, tar.is_peak, REFERENCE_STATION.Q[1], 0.0, Vu, 0.05 * Vu, 0.10,
                                      return_info=True)
            passes.append(inf["passes"]); resid.append(inf["residual_m3"])
    out["prl_curve_passes"] = {"max": int(max(passes)), "median": float(np.median(passes)),
                               "max_residual_m3": float(max(resid)), "n": len(passes)}
    json.dump(out, open("results/A_verify.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
