"""
Run triangle control with converging thresholds (TRI) in an EPANET network.

TRI needs no demand forecast. Its start and stop levels change within each tariff period and
converge, at the end of the period, on the level wanted for the next one: off-peak the start
level rises in a straight line ("diagonal") to the stop level, so the tank is full when a peak
window begins; in the peak the stop level falls to the start level, so a pump that has to run
stores only about what the rest of the window needs. Pumps are added and removed one at a time
with delays, after a check of the measured level trend ("consumption sense"); a fast fall of
the level adds a pump earlier; each tariff period has its own maximum number of pumps, which
applies at once when the period begins. See wdsbench/controllers.py (TriangleControl) and Online
Resource 1 of the paper for the full rule.

What it does
  1. Runs the network for one week as it is (its own controls and rules) under a time-of-use
     tariff, and takes the mean outflow of the tank zone from that run (or from --mean-outflow).
  2. Measures the flow of 1, 2, ... K pumps and writes the start and stop levels for every
     15 min of the week to CSV (fraction of usable storage and water level in m).
  3. Removes the controls and rules of the selected pumps and runs the same week again with TRI
     deciding, every 15 min, how many pumps run, from the simulated tank level.
  4. Prints a comparison (energy, cost, peak-hour energy, pump starts, lowest level and
     pressure) and saves a figure of both runs.

Without --inp it runs on the bundled example network (examples/example_network.inp), so

  python tri_epanet.py

works out of the box. For your own network:

  python tri_epanet.py --inp my_network.inp --tank T1 --pumps PU1 PU2 --season winter --out my_tri
  python tri_epanet.py --inp my_network.inp --tank T1 --pumps PU1 --start-off 0.4 --stop-peak 0.3

See wdsbench/epanet_tool.py for the assumptions (one tank fed by the selected pumps).
"""
from __future__ import annotations

import argparse
import os

import numpy as np
import pandas as pd

from wdsbench.system import STEPS_PER_WEEK
from wdsbench.controllers import TriangleControl
from wdsbench import epanet_tool as et


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    et.add_common_args(ap, "tri_epanet_results")
    ap.add_argument("--mean-outflow", type=float, help="mean outflow of the tank zone, m3/h (default: from the baseline run)")
    ap.add_argument("--stop-off", type=float, default=0.97, help="off-peak stop level = target before a peak (fraction)")
    ap.add_argument("--start-off", type=float, default=0.30, help="off-peak start level before the diagonal (fraction)")
    ap.add_argument("--ramp-factor", type=float, default=3.0,
                    help="diagonal length as a multiple of the lead pump's filling time from start-off to stop-off")
    ap.add_argument("--start-peak", type=float, default=0.05, help="start level in peak windows (fraction)")
    ap.add_argument("--stop-peak", type=float, default=0.20, help="stop level at the start of a peak window (fraction)")
    ap.add_argument("--delay-up", type=float, default=0.5, help="delay between adding units (h)")
    ap.add_argument("--delay-down", type=float, default=0.25, help="delay between removing units (h)")
    ap.add_argument("--crit-rate", type=float, default=0.5, help="critical rate of fall, fraction of usable storage per hour")
    ap.add_argument("--max-units-peak", type=int, default=1, help="maximum number of pumps in a peak window")
    a = ap.parse_args(argv)
    ctx = et.prepare(a)
    D = np.full(STEPS_PER_WEEK, a.mean_outflow) if a.mean_outflow else ctx.D
    tri = TriangleControl(stop_off=a.stop_off, start_off=a.start_off, ramp_factor=a.ramp_factor,
                          start_peak=a.start_peak, stop_peak=a.stop_peak, delay_up_h=a.delay_up,
                          delay_down_h=a.delay_down, crit_rate=a.crit_rate, min_run_h=a.min_run,
                          max_units_peak=a.max_units_peak)
    tri.reset(et.scenario(ctx, D))       # uses only the mean outflow (diagonal length) and the high-level cut-off
    lv = lambda f: ctx.h["hmin"] + f * ctx.Vu / ctx.h["A"]
    pd.DataFrame(dict(step=np.arange(STEPS_PER_WEEK), time=et.time_labels(a), peak=ctx.pk.astype(int),
                      start_level_frac=tri.lo, stop_level_frac=tri.hi, start_level_m=lv(tri.lo), stop_level_m=lv(tri.hi))
                 ).to_csv(os.path.join(a.out, "tri_thresholds.csv"), index=False)
    print(f"TRI diagonal: {tri.ramp:.1f} h before each peak window")
    run, h2 = et.run_rule(ctx, tri)
    et.report(ctx, [(ctx.base_name, ctx.base, ctx.h), ("TRI", run, h2)],
              {"TRI": [("start level", tri.lo, "--"), ("stop level", tri.hi, ":")]}, "tri_vs_baseline.png")
    et.cleanup(ctx)


if __name__ == "__main__":
    main()
