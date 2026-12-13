"""
Complete worked example: TRI and PRL in the bundled EPANET network, no files of your own needed.

    python examples/run_example.py            (from the repository root)

The network (examples/example_network.inp): three equal pumps lift water from a source
reservoir through a 2 km rising main into an elevated tank (usable volume about 1,270 m3,
about 10 hours of mean demand) that supplies six junctions with a residential daily pattern.
The network's own controls are simple level controls (lead pump on below 2.0 m, off above 5.3 m).

The script runs the same summer week three times, with the IEC 2023 time-of-use tariff:
  1. the network's own controls (baseline);
  2. TRI, triangle control with converging thresholds (no demand forecast);
  3. PRL, the Peak-Ready Level rule (expected outflow derived from the baseline run).
It writes examples/output/comparison.csv, timeseries.csv, tri_thresholds.csv,
peak_ready_curve.csv and example_week.png. The same steps for your own network are done by
prl_epanet.py and tri_epanet.py (see their --help).
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wdsbench.system import STEPS_PER_WEEK                     # noqa: E402
from wdsbench.controllers import TriangleControl, PeakReadyLevel  # noqa: E402
from wdsbench import epanet_tool as et                         # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")


def main():
    a = SimpleNamespace(inp=None, tank=None, pumps=None, season="summer", tariff_csv=None, start_day=0,
                        min_run=2.0, baseline_level=None, out=OUT)
    ctx = et.prepare(a)
    tri = TriangleControl(min_run_h=a.min_run)
    tri.reset(et.scenario(ctx, ctx.D))
    prl = PeakReadyLevel(pattern=ctx.D, min_run_h=a.min_run)
    prl.reset(et.scenario(ctx, ctx.D))
    lv = lambda f: ctx.h["hmin"] + f * ctx.Vu / ctx.h["A"]
    pd.DataFrame(dict(step=np.arange(STEPS_PER_WEEK), time=et.time_labels(a), peak=ctx.pk.astype(int),
                      start_level_m=lv(tri.lo), stop_level_m=lv(tri.hi))).to_csv(os.path.join(OUT, "tri_thresholds.csv"), index=False)
    L = prl.L[:STEPS_PER_WEEK]
    pd.DataFrame(dict(step=np.arange(STEPS_PER_WEEK), time=et.time_labels(a), peak=ctx.pk.astype(int),
                      expected_outflow_m3h=ctx.D, curve_level_m=ctx.h["hmin"] + L / ctx.h["A"])
                 ).to_csv(os.path.join(OUT, "peak_ready_curve.csv"), index=False)
    r_tri, h_tri = et.run_rule(ctx, tri)
    r_prl, h_prl = et.run_rule(ctx, prl)
    et.report(ctx, [(ctx.base_name, ctx.base, ctx.h), ("TRI", r_tri, h_tri), ("PRL", r_prl, h_prl)],
              {"TRI": [("start level", tri.lo, "--"), ("stop level", tri.hi, ":")],
               "PRL": [("peak-ready curve", L / ctx.Vu, "--")]}, "example_week.png")
    et.cleanup(ctx)


if __name__ == "__main__":
    main()
