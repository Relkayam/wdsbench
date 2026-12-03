"""Stage B - storage sweep for the base residential profile."""
from common import *
from wdsbench.runner import run_grid


def main():
    cases = [dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE, RV=RV,
                  season="summer", seed=r, real_sigma=0.05, methods=WITH_MPC + ["MPC", "OPT1h", "PRL_on1_off1", "PRLflow"])
             for RV in RV_GRID for r in range(10)]
    df = run_grid(cases, "results/B_storage_sweep.csv", processes=procs())
    print(df.groupby(["method", "RV"]).cost_adj.mean().unstack(0).round(0))


if __name__ == "__main__":
    main()
