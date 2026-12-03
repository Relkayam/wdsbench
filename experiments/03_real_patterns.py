"""Stage D - six published demand patterns (Elkayam 2026, Table 1): fit SGD, compute the
closed-form storage requirement, and control the observed demand with PRL built from the SGD fit."""
import json
from common import *
import pandas as pd
from wdsbench.sgd_fit import fit_sgd, weekly_from_daily, hourly_to_steps
from wdsbench.demand import weekly_profile
from wdsbench.system import IEC_2023_PEAK_HOURS, day_type
from wdsbench.storage_theory import analytic_peak_volumes
from wdsbench.runner import run_grid


def main():
    raw = pd.read_excel("data/published_patterns.xlsx")
    fits, cases = [], []
    for col in raw.columns[1:]:
        name = col.split()[0]
        y = raw[col].values.astype(float)
        f = fit_sgd(y)
        P = weekly_from_daily(f["params"])
        obs = hourly_to_steps(y)                          # observed hourly means, 15-min steps
        obs = obs * QBAR_BASE / obs.mean()
        sgd = weekly_profile(P, QBAR_BASE)                # SGD reconstruction, same weekly volume
        an = analytic_peak_volumes(P, IEC_2023_PEAK_HOURS["summer"], day_type)
        fits.append(dict(pattern=name, n_components=f["n_peaks"], r2=f["r2"], rmse_pct=f["rmse_pct"],
                         Dpk_closed_form=max(an.values()),
                         mu=list(np.round(f["params"].mu, 2)), sigma=list(np.round(f["params"].sigma, 2)),
                         alpha=list(np.round(f["params"].alpha, 2))))
        for RV in RV_GRID:
            for r in range(N_REAL):
                cases.append(dict(profile=name, demand=obs, expected=sgd, Qbar=QBAR_BASE, RV=RV,
                                  season="summer", seed=r, real_sigma=0.05,
                                  methods=(WITH_MPC if r < 2 else CORE) + ["PRLobs"]))
    pd.DataFrame(fits).to_csv("results/D_sgd_fits.csv", index=False)
    run_grid(cases, "results/D_real_patterns.csv", processes=procs())
    print(pd.DataFrame(fits)[["pattern", "n_components", "r2", "rmse_pct", "Dpk_closed_form"]])


if __name__ == "__main__":
    main()
