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
    json.dump(out, open("results/A_verify.json", "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
