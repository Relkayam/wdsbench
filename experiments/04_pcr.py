"""Stage E - interaction of pumping capacity with storage and demand shape."""
from common import *
from wdsbench.runner import run_grid


def main():
    cases = [dict(profile=name, params=ARCHETYPES[name], Qbar=REFERENCE_STATION.Qmax / pcr, PCR_nom=pcr, RV=RV,
                  season="summer", seed=r, real_sigma=0.05, methods=["LC", "PRL", "OPT"])
             for name in ["Conventional residential", "Dense residential", "Commercial / offices",
                          "Agricultural (irrigation)"]
             for pcr in [1.5, 2.0, 2.8, 3.5, 4.5] for RV in RV_GRID for r in range(3)]
    run_grid(cases, "results/E_pcr.csv", processes=procs(), chunks=8)


if __name__ == "__main__":
    main()
