"""
Apply the framework to your own pumping station and reservoir.

Steps
  1. Decompose a typical daily demand pattern (24 hourly values) with skewed Gaussian
     components (SGD).
  2. Compute the storage needed to avoid pumping in peak-tariff hours:
       - closed form from the SGD parameters (largest peak-window demand, D_pk);
       - sequent-peak storage S* including your pumping capacity.
  3. Build the Peak-Ready Level (PRL) curve for your reservoir and export it as a table
     (time of week -> minimum level) that can be loaded into a local controller.
  4. Benchmark conventional level control, PRL and the perfect-information optimum on your
     system over a range of storage volumes.

Inputs are given on the command line or in a small JSON file, e.g.

    python apply_to_your_system.py --demand my_pattern.csv --column flow \
        --pumps "500:183,950:385,1400:650" --usable 2000 --season summer --out my_results

    --demand   CSV or XLSX with 24 hourly demand values (m3/h) for a typical day
    --pumps    pump combinations "flow_m3h:power_kW,..." for 1, 2, 3 ... pumps running
    --usable   current usable storage (m3) between the minimum and maximum operating levels
    --season   summer | winter | transition (IEC 2023 time-of-use calendar), or use
               --peak "17-23" --days "0,1,2,3,4" --price "1.30:0.33" for your own tariff

Run without arguments to process an example (pattern P3a from data/published_patterns.xlsx).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from wdsbench.system import PumpStation, Tariff, make_tariff, Scenario, Reservoir, DT_H, STEPS_PER_WEEK, \
    IEC_2023_PEAK_HOURS, day_type
from wdsbench.sgd_fit import fit_sgd, weekly_from_daily
from wdsbench.demand import weekly_profile
from wdsbench.storage_theory import analytic_peak_volumes, sequent_peak
from wdsbench.controllers import (StagedLevelControl, TimeOfUseLevelControl, PeakReadyLevel, OptimalDP,
                                  peak_ready_curve)
from wdsbench.simulator import simulate
from wdsbench.scenarios import realisation, reference_costs


def custom_tariff(peak, days, price):
    a, b = [float(x) for x in peak.split("-")]
    dset = {int(x) for x in days.split(",")}
    pk, off = [float(x) for x in price.split(":")]
    is_peak = np.zeros(STEPS_PER_WEEK, bool)
    for s in range(STEPS_PER_WEEK):
        h = s * DT_H
        if int(h // 24) in dset and a <= h % 24 < b:
            is_peak[s] = True
    return Tariff(price=np.where(is_peak, pk, off), is_peak=is_peak, name="custom", p_peak=pk, p_off=off), \
        {"weekday": (a, b), "friday": (a, b) if 5 in dset else None, "saturday": (a, b) if 6 in dset else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demand", default="data/published_patterns.xlsx")
    ap.add_argument("--column", default="P3a (m³/h)")
    ap.add_argument("--pumps", default=None, help="default: reference station scaled to PCR = 2.8")
    ap.add_argument("--usable", type=float, default=None, help="usable storage, m3")
    ap.add_argument("--season", default="summer")
    ap.add_argument("--peak", default=None); ap.add_argument("--days", default="0,1,2,3,4")
    ap.add_argument("--price", default=None)
    ap.add_argument("--margin", type=float, default=0.10)
    ap.add_argument("--out", default="my_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # 1. SGD decomposition ------------------------------------------------------------
    df = pd.read_excel(a.demand) if a.demand.endswith(("xlsx", "xls")) else pd.read_csv(a.demand)
    y = df[a.column].values.astype(float)[:24]
    fit = fit_sgd(y)
    p = fit["params"]
    pd.DataFrame({"mu_h": p.mu, "A": p.A, "sigma_h": p.sigma, "alpha": p.alpha}).assign(C_base=p.C_base) \
        .to_csv(f"{a.out}/sgd_parameters.csv", index=False)
    print(f"SGD decomposition: {fit['n_peaks']} components, R2 = {fit['r2']:.3f}, RMSE = {fit['rmse_pct']:.1f}% of mean")

    # station, tariff, demand ---------------------------------------------------------
    if a.pumps:
        Q, P = [0.0], [0.0]
        for item in a.pumps.split(","):
            q, w = item.split(":"); Q.append(float(q)); P.append(float(w))
        station = PumpStation(Q=tuple(Q), P=tuple(P))
    else:   # reference station (three Net1 pumps) scaled so that Qmax = 2.8 x mean demand
        ref = PumpStation(); f = 2.8 * y.mean() / ref.Qmax
        station = PumpStation(Q=tuple(q * f for q in ref.Q), P=tuple(w * f for w in ref.P))
    if a.peak and a.price:
        tariff, windows = custom_tariff(a.peak, a.days, a.price)
    else:
        tariff, windows = make_tariff(a.season), IEC_2023_PEAK_HOURS[a.season]
    Wp = weekly_from_daily(p)
    Qbar = float(y.mean())
    expected = weekly_profile(Wp, Qbar)
    if station.Qmax * (~tariff.is_peak).sum() * DT_H < expected.sum() * DT_H:
        sys.exit("The station cannot pump the weekly demand in off-peak hours alone.")

    # 2. storage requirement ------------------------------------------------------------
    vols = analytic_peak_volumes(Wp, windows, day_type)
    Dpk = max(vols.values()) if vols else 0.0
    Sstar = sequent_peak(expected, tariff.is_peak, station.Qmax) / (24 * Qbar)
    req = {"mean_demand_m3h": Qbar, "PCR": station.Qmax / Qbar,
           "Dpk_closed_form_days": Dpk, "Dpk_closed_form_m3": Dpk * 24 * Qbar,
           "S_star_days": Sstar, "S_star_m3": Sstar * 24 * Qbar}
    json.dump(req, open(f"{a.out}/storage_requirement.json", "w"), indent=2)
    print(f"Storage to avoid peak-tariff pumping: S* = {req['S_star_m3']:.0f} m3 "
          f"({Sstar:.3f} days of mean demand); closed form D_pk = {req['Dpk_closed_form_m3']:.0f} m3")

    # 3. PRL curve for the current reservoir -------------------------------------------------
    Vu = a.usable if a.usable else req["S_star_m3"]
    floor = 0.05 * Vu
    L = peak_ready_curve(expected, tariff.is_peak, station.Q[1], 0.0, Vu, floor, a.margin)
    t = np.arange(STEPS_PER_WEEK) * DT_H
    pd.DataFrame({"day": (t // 24).astype(int), "hour": t % 24, "peak_tariff": tariff.is_peak,
                  "min_level_m3": L[:-1], "min_level_fraction": L[:-1] / Vu}) \
        .to_csv(f"{a.out}/prl_curve.csv", index=False)
    print(f"PRL curve for usable storage {Vu:.0f} m3 written to {a.out}/prl_curve.csv")

    # 4. benchmark -------------------------------------------------------------------------------
    rows = []
    for RV in sorted(set([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, round(Vu / (24 * Qbar), 3)])):
        for seed in range(3):
            D = realisation(np.tile(np.repeat(y, 4), 7), 0.05, seed)
            scn = Scenario(D, tariff, station, Reservoir(RV * 24 * Qbar))
            for name, pol in [("SLC", StagedLevelControl()), ("TLC", TimeOfUseLevelControl()),
                              ("PRL", PeakReadyLevel(pattern=expected, margin=a.margin)),
                              ("OPT", OptimalDP(ctrl_steps=1))]:
                r = simulate(scn, pol, method=name)
                rows.append(dict(RV=RV, usable_m3=RV * 24 * Qbar, seed=seed, method=name, weekly_cost=r.cost_adj,
                                 pump_starts=r.pump_starts, unmet_m3=r.unmet_m3))
    B = pd.DataFrame(rows)
    T = B.groupby(["usable_m3", "method"]).weekly_cost.mean().unstack()
    T.round(1).to_csv(f"{a.out}/benchmark.csv")
    print(T.round(0).to_string())
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for m, c, lab in [("SLC", "#6250d6", "staged level"), ("TLC", "#eda100", "TOU level"), ("PRL", "#eb6834", "PRL"),
                      ("OPT", "#2a78d6", "optimum")]:
        ax.plot(T.index, T[m], marker="o", ms=3, color=c, label=lab)
    ax.axvline(req["S_star_m3"], color="k", ls=":", lw=0.8); ax.text(req["S_star_m3"], ax.get_ylim()[1], " S*", va="top")
    ax.set_xlabel("usable storage (m³)"); ax.set_ylabel("weekly energy cost"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(f"{a.out}/benchmark.png", dpi=200)
    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.plot(np.arange(24), y, "o", label="observed"); ax.plot(np.arange(24), fit["fit"], label="SGD fit")
    ax.set_xlabel("hour"); ax.set_ylabel("demand"); ax.legend(frameon=False); fig.tight_layout()
    fig.savefig(f"{a.out}/sgd_fit.png", dpi=200)
    print(f"Results in {a.out}/")


if __name__ == "__main__":
    main()
