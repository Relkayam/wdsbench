"""Smoke test: level reached at the end of each filling period, and maximum-level exceedances.

Definitions (level = (V - Vmin) / V_usable, so 0 = absolute minimum, 1 = absolute maximum):
  * filling period : a run of consecutive 15-min steps in which the stored volume rises
                     (pumped flow > demand); it ends at the first step where the volume
                     stops rising.
  * end-of-fill level : the level at the end of a filling period.
  * exceedance      : level > 1 (V > Vmax). The shared protection layer should make
                     this impossible, so the count must be 0.
  * high-level cut-off : a step where the controller asked for a combination that would
                     have overfilled the reservoir, and the protection layer reduced it.
                     This counts how often a strategy *would* have exceeded the maximum
                     without the level switch.

Usage (from the repository root):
    python experiments/smoke_fill_levels.py
    python experiments/smoke_fill_levels.py --rv 0.1 0.2 0.5 --seeds 5 --methods TRI PRL OPT MPC15
"""
import argparse
import sys

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy
from wdsbench.system import REFERENCE_STATION

FULL = 0.99      # an end-of-fill level >= this counts as "filled to the maximum"


def fill_ends(level):
    """Return the end-of-fill levels of all filling periods in a level series."""
    rising = np.diff(level) > 1e-9
    ends = []
    for s in range(len(rising)):
        if rising[s] and (s == len(rising) - 1 or not rising[s + 1]):
            ends.append(level[s + 1])
    return np.array(ends)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rv", type=float, nargs="+", default=[0.1, 0.2, 0.3, 0.5])
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--methods", nargs="+", default=["TRI", "PRL", "OPT", "MPC15"])
    ap.add_argument("--out", default="figures/smoke_fill_levels.png")
    a = ap.parse_args()

    D0 = weekly_profile(BASE_RESIDENTIAL, REFERENCE_STATION.Qmax / 2.8)
    rows, samples = [], {}
    for RV in a.rv:
        for seed in range(a.seeds):
            scn = make_scenario(realisation(D0, 0.05, seed), RV)
            for m in a.methods:
                r, tr = simulate(scn, make_policy(m, seed=seed, pattern=D0), method=m, record=True)
                lvl = (tr["V"] - scn.reservoir.Vmin) / scn.reservoir.V_usable
                ends = fill_ends(lvl)
                samples.setdefault((m, RV), []).extend(ends.tolist())
                rows.append(dict(method=m, RV=RV, seed=seed, n_fills=len(ends),
                                 exceed_steps=int((lvl > 1 + 1e-9).sum()),
                                 max_level=float(lvl.max()),
                                 high_cutoffs=int(tr["hi_cut"].sum())))
    df = pd.DataFrame(rows)

    summary = []
    for (m, RV), v in samples.items():
        v = np.array(v)
        g = df[(df.method == m) & (df.RV == RV)]
        summary.append(dict(
            method=m, RV=RV,
            fills_per_week=len(v) / a.seeds,
            p10=np.percentile(v, 10) if len(v) else np.nan,
            median=np.median(v) if len(v) else np.nan,
            p90=np.percentile(v, 90) if len(v) else np.nan,
            share_filled_to_max=(v >= FULL).mean() if len(v) else np.nan,
            max_level=g.max_level.max(),
            exceedances=int(g.exceed_steps.sum()),
            high_cutoffs_per_week=g.high_cutoffs.mean(),
        ))
    S = pd.DataFrame(summary).sort_values(["RV", "method"])
    pd.set_option("display.width", 160)
    print("\nEnd-of-fill level (0 = Vmin, 1 = Vmax), base profile, summer tariff, PCR = 2.8, reference station")
    print(S.round(3).to_string(index=False))
    tot = int(S.exceedances.sum())
    print(f"\nSteps with level above the maximum (all runs): {tot}"
          + ("  -> OK, the protection layer works" if tot == 0 else "  -> CHECK: should be 0"))
    print("high_cutoffs_per_week = how often per week a strategy asked for more pumping than the "
          "reservoir could take (would have exceeded the maximum without the level switch)")

    # histogram grid: rows = storage levels, columns = methods
    fig, axs = plt.subplots(len(a.rv), len(a.methods), figsize=(2.2 * len(a.methods), 1.8 * len(a.rv)),
                            sharex=True, squeeze=False)
    bins = np.linspace(0, 1, 21)
    for i, RV in enumerate(a.rv):
        for j, m in enumerate(a.methods):
            ax = axs[i, j]
            v = np.array(samples.get((m, RV), []))
            ax.hist(v, bins=bins, color="#2a78d6", edgecolor="white")
            ax.axvline(1.0, color="#e34948", lw=1)
            ax.set_yticks([])
            if i == 0:
                ax.set_title(m, fontsize=9)
            if j == 0:
                ax.set_ylabel(f"R_V = {RV}", fontsize=8)
            if len(v):
                ax.text(0.03, 0.85, f"n={len(v)}\nfull {100 * (v >= FULL).mean():.0f}%",
                        transform=ax.transAxes, fontsize=7, va="top")
    for ax in axs[-1]:
        ax.set_xlabel("end-of-fill level", fontsize=8)
    fig.suptitle("Level at the end of each filling period (red line = maximum level)", fontsize=10)
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(f"\nhistograms saved to {a.out}")


if __name__ == "__main__":
    main()
