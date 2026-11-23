"""Stage E - tariff dependence: published seasons, flat tariff and peak/off-peak ratio sweep."""
from common import *
from wdsbench.runner import run_grid
import sys
cases = []
specs = [("summer", dict(season="summer")), ("winter", dict(season="winter")),
         ("transition", dict(season="transition")), ("flat (summer mean)", dict(season="summer", flat=True))]
for ratio in [1.0, 1.5, 2.0, 3.0, 4.0, 6.0]:
    specs.append((f"ratio={ratio}", dict(season="summer", off_price=32.58, peak_price=32.58 * ratio, ratio=ratio)))
for label, spec in specs:
    for RV in RV_GRID:
        for r in range(3):
            c = dict(profile="Conventional residential", tariff_case=label, params=BASE_RESIDENTIAL,
                     Qbar=QBAR_BASE, RV=RV, seed=r, real_sigma=0.05, methods=["TF", "TV", "TL", "OPT"])
            c.update(spec)
            cases.append(c)
run_grid(cases, "results/E_tariff.csv", processes=int(sys.argv[1]) if len(sys.argv) > 1 else 2, chunks=8)
