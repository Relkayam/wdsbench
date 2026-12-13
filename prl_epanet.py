"""
Run the Peak-Ready Level (PRL) rule in an EPANET network.

What it does
  1. Runs the network for one week as it is (its own controls and rules) and records the tank
     level, pump flows, pump power and cost under a time-of-use tariff.
  2. From that run it derives the expected outflow of the tank zone every 15 min (pumped inflow
     minus change in stored volume), or reads it from a CSV file; optionally smoothed with an SGD
     (skewed Gaussian) fit.
  3. Measures the flow of 1, 2, ... K pumps, computes the 672-value peak-ready curve and writes
     it to CSV (stored volume and water level for every 15 min of the week).
  4. Removes the controls and rules of the selected pumps and runs the same week again with PRL
     deciding, every 15 min, how many pumps run, from the simulated tank level.
  5. Prints a comparison (energy, cost, peak-hour energy, pump starts, lowest level and
     pressure) and saves a figure of both runs.

Without --inp it runs on the bundled example network (examples/example_network.inp: a station
of three pumps filling an elevated tank that supplies a small residential zone), so

  python prl_epanet.py

works out of the box. For your own network:

  python prl_epanet.py --inp my_network.inp --tank T1 --pumps PU1 PU2 --season winter --out my_prl
  python prl_epanet.py --inp my_network.inp --tank T1 --pumps PU1 --outflow-csv outflow.csv --tariff-csv tariff.csv

CSV formats: outflow 96 (one day) or 672 (one week) rows, column 'outflow_m3h';
tariff 168 (hourly) or 672 (15-min) rows, columns 'price' (currency per kWh) and 'peak' (0/1).
See wdsbench/epanet_tool.py for the assumptions (one tank fed by the selected pumps).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from wdsbench.system import STEPS_PER_WEEK
from wdsbench.controllers import PeakReadyLevel
from wdsbench import epanet_tool as et


def expected_outflow(a, D):
    if a.outflow_csv:
        x = pd.read_csv(a.outflow_csv)["outflow_m3h"].to_numpy(float)
        x = np.tile(x, 7) if len(x) == 96 else x
        if len(x) != STEPS_PER_WEEK:
            raise SystemExit("outflow CSV must have 96 or 672 rows")
        return x
    if a.sgd:
        from wdsbench.sgd_fit import fit_sgd
        hourly = D.reshape(7, 24, 4).mean(axis=2)
        out = np.empty_like(hourly)
        for g in ([0, 1, 2, 3, 4], [5], [6]):                       # Sun-Thu, Fri, Sat (from start day)
            out[g] = np.clip(fit_sgd(hourly[g].mean(axis=0))["fit"], 0, None)
        print("SGD fit applied to the derived outflow (three day types)")
        return np.repeat(out.ravel(), 4)
    return D


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    et.add_common_args(ap, "prl_epanet_results")
    ap.add_argument("--outflow-csv", help="expected outflow of the tank zone: 96 or 672 rows, column outflow_m3h")
    ap.add_argument("--sgd", action="store_true", help="smooth the derived outflow with an SGD fit")
    ap.add_argument("--margin", type=float, default=0.10, help="PRL margin on expected peak demand")
    ap.add_argument("--floor", type=float, default=0.05, help="PRL floor, fraction of usable storage")
    ap.add_argument("--band", type=float, default=1.0,
                    help="PRL refill band above the curve, fraction of usable storage (1 = fill the tank)")
    a = ap.parse_args(argv)
    ctx = et.prepare(a)
    D = expected_outflow(a, ctx.D)
    prl = PeakReadyLevel(pattern=D, margin=a.margin, floor_frac=a.floor, band=a.band, min_run_h=a.min_run)
    prl.reset(et.scenario(ctx, D))
    L = prl.L[:STEPS_PER_WEEK]
    pd.DataFrame(dict(step=np.arange(STEPS_PER_WEEK), time=et.time_labels(a), peak=ctx.pk.astype(int),
                      expected_outflow_m3h=D, curve_volume_m3=L, curve_level_m=ctx.h["hmin"] + L / ctx.h["A"])
                 ).to_csv(os.path.join(a.out, "peak_ready_curve.csv"), index=False)
    if (L >= ctx.Vu - 1e-6).any():
        print("note: the curve reaches the top of the tank - storage is too small to avoid all peak pumping")
    run, h2 = et.run_rule(ctx, prl)
    et.report(ctx, [(ctx.base_name, ctx.base, ctx.h), ("PRL", run, h2)],
              {"PRL": [("peak-ready curve", L / ctx.Vu, "--")]}, "prl_vs_baseline.png")
    et.cleanup(ctx)


if __name__ == "__main__":
    main()
