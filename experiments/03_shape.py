"""Stage C - demand-shape experiments: controlled one-factor variants (equal weekly
volume), eight archetypes, and a random multivariate set (held out from DDQN training)."""
from common import *
from wdsbench.runner import run_grid
import sys
proc = int(sys.argv[1]) if len(sys.argv) > 1 else 2
part = sys.argv[2] if len(sys.argv) > 2 else "all"
if part in ("all", "controlled", "amplitude"):
    cases = []
    for factor, level, kw in SHAPE_VARIANTS:
        if part == "amplitude" and factor != "amplitude":
            continue
        P = modify(BASE_RESIDENTIAL, **kw)
        for RV in RV_GRID:
            for r in range(N_REAL):
                cases.append(dict(profile=f"{factor}={level}", factor=factor, level=level, params=P,
                                  Qbar=QBAR_BASE, RV=RV, season="summer", seed=r, real_sigma=0.05,
                                  methods=["TF", "TV", "TL", "OPT", "MPC", "DDQN"]))
    if part == "amplitude":
        import pandas as pd
        new = run_grid(cases, "results/C_shape_amplitude.csv", processes=proc)
        old = pd.read_csv("results/C_shape_controlled.csv")
        pd.concat([old[old.factor != "amplitude"], new]).to_csv("results/C_shape_controlled.csv", index=False)
    else:
        run_grid(cases, "results/C_shape_controlled.csv", processes=proc)
if part in ("all", "archetypes"):
    cases = []
    for name, P in ARCHETYPES.items():
        for RV in RV_GRID:
            for r in range(N_REAL):
                cases.append(dict(profile=name, params=P, Qbar=QBAR_BASE, RV=RV, season="summer",
                                  seed=r, real_sigma=0.05, methods=["TF", "TV", "TL", "OPT", "MPC", "DDQN"]))
    run_grid(cases, "results/C_shape_archetypes.csv", processes=proc)
if part in ("all", "random"):
    rng = np.random.default_rng(7)          # different stream from DDQN training (seed 2026)
    cases = []
    for i in range(150):
        P = random_params(rng)
        for RV in RV_GRID:
            cases.append(dict(profile=f"random_{i:03d}", params=P, Qbar=QBAR_BASE, RV=RV, season="summer",
                              seed=i, real_sigma=0.05, methods=["TF", "TV", "TL", "OPT", "DDQN"]))
    run_grid(cases, "results/C_shape_random.csv", processes=proc, chunks=16)
