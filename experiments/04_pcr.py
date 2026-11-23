"""Stage D - interaction of pumping capacity with storage and demand shape."""
from common import *
from wdsbench.runner import run_grid
import sys
cases = []
for name in ["Conventional residential", "Dense residential", "Commercial / offices", "Agricultural (irrigation)"]:
    P = ARCHETYPES[name]
    for PCR in [1.5, 2.0, 2.8, 3.5, 4.5]:
        for RV in RV_GRID:
            for r in range(3):
                cases.append(dict(profile=name, params=P, Qbar=MEKOROT_STATION.Qmax / PCR, PCR_nom=PCR,
                                  RV=RV, season="summer", seed=r, real_sigma=0.05,
                                  methods=["TF", "TV", "TL", "OPT"]))
run_grid(cases, "results/D_pcr.csv", processes=int(sys.argv[1]) if len(sys.argv) > 1 else 2, chunks=8)
