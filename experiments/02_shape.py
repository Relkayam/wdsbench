"""Stage C - demand shape: controlled one-factor variants (equal weekly volume), eight archetypes,
and 150 random SGD profiles."""
from common import *
from wdsbench.runner import run_grid


def main():
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    if part in ("all", "controlled"):
        cases = [dict(profile=f"{f}={lv}", factor=f, level=lv, params=modify(BASE_RESIDENTIAL, **kw),
                      Qbar=QBAR_BASE, RV=RV, season="summer", seed=r, real_sigma=0.05, methods=CORE)
                 for f, lv, kw in SHAPE_VARIANTS for RV in RV_GRID for r in range(N_REAL)]
        run_grid(cases, "results/C_controlled.csv", processes=procs())
    if part in ("all", "archetypes"):
        cases = [dict(profile=name, params=P, Qbar=QBAR_BASE, RV=RV, season="summer", seed=r,
                      real_sigma=0.05, methods=WITH_MPC if r < 2 else CORE)
                 for name, P in ARCHETYPES.items() for RV in RV_GRID for r in range(N_REAL)]
        run_grid(cases, "results/C_archetypes.csv", processes=procs())
    if part in ("all", "random"):
        cases = [dict(profile=f"random_{i:03d}", idx=i, params=P, Qbar=QBAR_BASE, RV=RV, season="summer",
                      seed=i, real_sigma=0.05, methods=CORE)
                 for i, P in enumerate(random_set()) for RV in RV_GRID]
        run_grid(cases, "results/C_random.csv", processes=procs(), chunks=8)


if __name__ == "__main__":
    main()
