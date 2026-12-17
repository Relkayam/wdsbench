"""Method codes, single-case runs and parallel execution of scenario grids.

make_policy(code)  turns a short method code (used in the experiment scripts and result files)
                   into a policy object (controllers.py).
run_case(case)     builds one scenario (demand realisation, tariff, reservoir) and simulates
                   every requested method on it; returns one result row per method.
run_grid(cases)    runs many cases in parallel (Windows-safe 'spawn' start method) and writes CSV.
"""
from __future__ import annotations

import os
import multiprocessing as mp
import numpy as np
import pandas as pd

from .system import make_tariff, REFERENCE_STATION
from .demand import weekly_profile, descriptors
from .scenarios import make_scenario, realisation, reference_costs
from .simulator import simulate
from .controllers import (LevelControl, TriangleControl,
                          PeakReadyLevel, OptimalDP, RollingDP)


def make_policy(m: str, seed: int = 0, pattern=None, pattern_obs=None):
    """Return the policy for a method code. `pattern` is the expected demand given to PRL,
    `pattern_obs` the observed (noise-free) pattern used by PRLobs.

    Method codes:
    LC                      simple level control, all pumps start at 10 % and stop at the maximum level
    TRI                     triangle control with converging thresholds (no forecast)
    TRI_{parts}             TRI variants, parts joined by "_": nodiag, nosense, nodelay, nocrit, notrans,
                            nocap (feature removed), basic (all removed), so{x} off-peak start level,
                            st{x} off-peak stop level, sp{x} peak stop level at the window start,
                            np{x} peak start level, rf{x} diagonal factor, rh{h} diagonal length (h),
                            rm{h} longest diagonal, du{h}/dd{h} delays up/down, dl{x} delays as level change, dlh{x} level or time, cr{x} critical rate,
                            run{h} lead-pump minimum run, mp{n} maximum units in a peak window (mpK = all)
    PRL                     Peak-Ready Level rule, level sensor + clock (expected demand from the pattern)
    PRLflow                 PRL using a measured outflow instead of the pattern
    PRLobs                  PRL built from the noise-free observed pattern instead of the SGD fit
    PRLbasic                PRL without the switching features (first-draft rule: 25 % refill band,
                            short rescue, no minimum run, no lag sag, no no-peak band)
    PRL_{parts}             PRL variants, parts joined by "_":  m{x} margin, b{x} refill band,
                            run{h} minimum run of the lead pump, runlag{h} of lag pumps, ls{x} lag sag, lh{h} no sag within h hours of a peak, rd{f} no-peak band start level
                            (rd0 = off), rc0 short rescue, rcap{x} rescue cap above the floor, fs0 no full stop
    OPT, OPT1h              optimum, 15-min / hourly decisions;  OPT_g{n}: grid points; OPT_sc{c}: start cost
    MPC15                   rolling optimisation re-planned every 15 min (sigma 10 %, 24 h look-ahead)
    MPC                     rolling optimisation re-planned hourly (sigma 10 %, 48 h look-ahead)
    MPC_s{x}_h{H}[_d{steps}] rolling optimisation variants
    """
    if m == "LC":
        return LevelControl(beta_min=0.10)
    if m == "TRI":
        return TriangleControl()
    if m.startswith("TRI_"):
        kw = {}
        for part in m.split("_")[1:]:
            if part == "nodiag":
                kw["diagonals"] = False
            elif part == "nosense":
                kw["sense"] = False
            elif part == "nodelay":
                kw["delay_up_h"] = kw["delay_down_h"] = 0.0
            elif part == "nocrit":
                kw["crit_rate"] = None
            elif part == "critold":
                kw["crit_override"] = False
            elif part == "notrans":
                kw["transitions"] = False
            elif part == "nocap":
                kw["ramp_units"] = 3
            elif part == "basic":
                kw.update(diagonals=False, sense=False, delay_up_h=0.0, delay_down_h=0.0,
                          crit_rate=None, transitions=False, ramp_units=3)
            elif part.startswith("mp"):
                kw["max_units_peak"] = None if part == "mpK" else int(part[2:])
            elif part.startswith("so"):
                kw["start_off"] = float(part[2:])
            elif part.startswith("st"):
                kw["stop_off"] = float(part[2:])
            elif part.startswith("sp"):
                kw["stop_peak"] = float(part[2:])
            elif part.startswith("np"):
                kw["start_peak"] = float(part[2:])
            elif part.startswith("rf"):
                kw["ramp_factor"] = float(part[2:])
            elif part.startswith("rm"):
                kw["ramp_max_h"] = float(part[2:])
            elif part.startswith("rh"):
                kw["ramp_h"] = float(part[2:])
            elif part.startswith("dlh"):
                kw["delay_level"], kw["delay_hybrid"] = float(part[3:]), True
            elif part.startswith("dl"):
                kw["delay_level"] = float(part[2:])
            elif part.startswith("du"):
                kw["delay_up_h"] = float(part[2:])
            elif part.startswith("dd"):
                kw["delay_down_h"] = float(part[2:])
            elif part.startswith("cr"):
                kw["crit_rate"] = float(part[2:])
            elif part.startswith("run"):
                kw["min_run_h"] = float(part[3:])
            else:
                raise ValueError(m)
        p = TriangleControl(**kw); p.name = m; return p
    if m == "PRLobs":
        p = PeakReadyLevel(pattern=pattern_obs); p.name = m; return p
    if m == "PRLflow":
        p = PeakReadyLevel(pattern=pattern, use_flow=True); p.name = m; return p
    if m == "PRLbasic":
        p = PeakReadyLevel(pattern=pattern, band=0.25, min_run_h=0.0, lag_sag=0.0, ready_frac=None,
                           rescue_to_curve=False, full_stop=False)
        p.name = m; return p
    if m.startswith("PRL_"):
        kw = {}
        for part in m.split("_")[1:]:
            if part.startswith("m"):
                kw["margin"] = float(part[1:])
            elif part.startswith("b"):
                kw["band"] = float(part[1:])
            elif part.startswith("runlag"):
                kw["lag_min_run_h"] = float(part[6:])
            elif part.startswith("run"):
                kw["min_run_h"] = float(part[3:])
            elif part.startswith("ls"):
                kw["lag_sag"] = float(part[2:])
            elif part.startswith("lh"):
                kw["lag_sag_h"] = float(part[2:])
            elif part.startswith("rd"):
                kw["ready_frac"] = float(part[2:]) or None
            elif part.startswith("rcap"):
                kw["rescue_cap"] = float(part[4:])
            elif part == "rc0":
                kw["rescue_to_curve"] = False
            elif part == "fs0":
                kw["full_stop"] = False
            else:
                raise ValueError(m)
        p = PeakReadyLevel(pattern=pattern, **kw); p.name = m; return p
    if m == "PRL":
        return PeakReadyLevel(pattern=pattern)
    if m == "OPT":
        return OptimalDP(ctrl_steps=1)
    if m == "OPT1h":
        p = OptimalDP(ctrl_steps=4); p.name = m; return p
    if m.startswith("OPT_g"):
        p = OptimalDP(ctrl_steps=1, n_grid=int(m[5:])); p.name = m; return p
    if m.startswith("OPT_sc"):
        p = OptimalDP(ctrl_steps=1, start_cost=float(m[6:])); p.name = m; return p
    if m == "MPC15":
        p = RollingDP(horizon_h=24, sigma=0.10, seed=seed, decision_steps=1, n_grid=101); p.name = m; return p
    if m.startswith("MPC"):
        sigma, H, d = 0.10, 48, 4
        for part in m.split("_")[1:]:
            if part.startswith("s"):
                sigma = float(part[1:])
            elif part.startswith("h"):
                H = int(part[1:])
            elif part.startswith("d"):
                d = int(part[1:])
        p = RollingDP(horizon_h=H, sigma=sigma, seed=seed, decision_steps=d, n_grid=401 if d == 4 else 101)
        p.name = m; return p
    raise ValueError(m)


def run_case(case: dict) -> list[dict]:
    """case keys: params (SGD dict) or demand (array, m3/h, 15-min), Qbar, RV, season, flat,
    peak_price, off_price, real_sigma, seed, methods, n_weeks; optional 'expected' (the
    pattern given to PRL; default = the noise-free profile) and labels copied to the output."""
    n_weeks = case.get("n_weeks", 1)
    if "demand" in case:
        D0 = np.asarray(case["demand"], float)
    else:
        D0 = weekly_profile(case["params"], case["Qbar"])
    if n_weeks > 1:
        D = np.concatenate([realisation(D0, case.get("real_sigma", 0.05), case["seed"] * 100 + w)
                            for w in range(n_weeks)])
        pattern0 = np.tile(D0, n_weeks)
    else:
        D = realisation(D0, case.get("real_sigma", 0.05), case["seed"])
        pattern0 = D0
    expected = case.get("expected")
    pattern = np.tile(np.asarray(expected, float), n_weeks) if expected is not None else pattern0
    tar = make_tariff(case.get("season", "summer"), n_weeks=n_weeks, flat=case.get("flat", False),
                      peak_price=case.get("peak_price"), off_price=case.get("off_price"))
    station = case.get("station", REFERENCE_STATION)
    scn = make_scenario(D, case["RV"], tar, station=station)
    desc = descriptors(D, tar if tar.is_peak.any() else make_tariff("summer", n_weeks=n_weeks))
    refs = reference_costs(scn)
    labels = {k: v for k, v in case.items() if k not in ("params", "methods", "station", "demand", "expected")}
    rows = []
    for m in case["methods"]:
        pol = make_policy(m, seed=case["seed"], pattern=pattern, pattern_obs=pattern0)
        r = simulate(scn, pol, method=m)
        row = r.row()
        row.update(labels)
        row.update(desc)
        row.update(refs)
        row["PCR"] = scn.PCR
        rows.append(row)
    return rows


def run_grid(cases: list[dict], out_csv: str, processes: int | None = None, chunks: int = 4):
    """Run all cases (in parallel unless processes == 1), write the rows to out_csv, return them."""
    processes = processes or max(1, (os.cpu_count() or 2))
    rows = []
    if processes == 1:
        for c in cases:
            rows.extend(run_case(c))
    else:
        with mp.get_context("spawn").Pool(processes) as pool:
            for res in pool.imap_unordered(run_case, cases, chunksize=chunks):
                rows.extend(res)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df
