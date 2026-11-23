"""Stage B - storage sweep for the base residential profile (all methods)."""
from common import *
from wdsbench.runner import run_grid
import sys
cases = []
for RV in RV_GRID:
    for r in range(N_REAL):
        cases.append(dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE,
                          RV=RV, season="summer", seed=r, real_sigma=0.05, methods=ALL_METHODS))
df = run_grid(cases, "results/B_storage_sweep.csv", processes=int(sys.argv[1]) if len(sys.argv) > 1 else 2)
print(df.groupby(["method", "RV"]).cost_adj.mean().unstack(0).round(0))
