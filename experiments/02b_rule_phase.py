"""Stage B (supplement) - rule-based controllers are tariff-blind or only partly
tariff-aware, so their weekly cost depends on the phase of their fill/draw cycles
relative to the tariff calendar. 30 additional stochastic realisations quantify
this variability for the base profile."""
from common import *
from wdsbench.runner import run_grid
import sys
cases = []
for RV in RV_GRID:
    for r in range(5, 35):
        cases.append(dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE,
                          RV=RV, season="summer", seed=r, real_sigma=0.05,
                          methods=["TF", "TF50", "TV", "TL", "OPT"]))
run_grid(cases, "results/B_rule_phase.csv", processes=int(sys.argv[1]) if len(sys.argv) > 1 else 2, chunks=8)
