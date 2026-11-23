"""Stage F - information and horizon robustness:
(a) forecast error and look-ahead horizon of the rolling optimiser (MPC);
(b) 28-day runs (four consecutive stochastic weeks) versus one-week runs;
(c) 15-min versus hourly decision interval for the optimum."""
from common import *
from wdsbench.runner import run_grid
import sys
proc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
part = sys.argv[2] if len(sys.argv) > 2 else "all"
if part in ("all", "mpc"):
    mpcs = [f"MPC_s{s}_h{h}" for s in [0.0, 0.05, 0.1, 0.2] for h in [24, 48]]
    cases = []
    for RV in [0.1, 0.15, 0.2, 0.3, 0.5]:
        for r in range(N_REAL):
            cases.append(dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE,
                              RV=RV, season="summer", seed=r, real_sigma=0.05, methods=["OPT"] + mpcs))
    run_grid(cases, "results/F_mpc.csv", processes=proc, chunks=1)
if part in ("all", "month"):
    cases = []
    for name in ["Conventional residential", "Commercial / offices", "Tourism / hospitality"]:
        for RV in [0.1, 0.2, 0.3, 0.5, 1.0]:
            for r in range(3):
                cases.append(dict(profile=name, params=ARCHETYPES[name], Qbar=QBAR_BASE, RV=RV, season="summer",
                                  seed=r, real_sigma=0.05, n_weeks=4, methods=["TF", "TV", "TL", "OPT", "MPC"]))
    run_grid(cases, "results/F_month.csv", processes=proc, chunks=1)
if part in ("all", "ctrl15"):
    cases = []
    for RV in RV_GRID:
        for r in range(3):
            cases.append(dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE,
                              RV=RV, season="summer", seed=r, real_sigma=0.05, methods=["OPT", "OPT1h"]))
    run_grid(cases, "results/F_ctrl15.csv", processes=proc, chunks=2)
