"""Parallel execution of scenario grids (Windows-safe: uses the 'spawn' start method)."""
from __future__ import annotations

import os
import multiprocessing as mp
import numpy as np
import pandas as pd

from .system import make_tariff, REFERENCE_STATION
from .demand import weekly_profile, descriptors
from .scenarios import make_scenario, realisation, reference_costs
from .simulator import simulate
from .controllers import (LevelControl, StagedLevelControl, TimeOfUseLevelControl, PeakReadyLevel,
                          OptimalDP, RollingDP)


def make_policy(m: str, seed: int = 0, pattern=None, pattern_obs=None):
    """Method codes:
    LC                      level control, all pumps start at 10 % and stop at the maximum level
    SLC                     staged (cascade) level control: lead/lag start levels 35/20/10 %
    TLC                     time-of-use level control: staged, high off-peak start levels, peak lock-out
    PRL                     Peak-Ready Level rule, level sensor + clock (expected demand from the pattern)
    PRLflow                 PRL using a measured outflow instead of the pattern
    PRLobs                  PRL built from the noise-free observed pattern instead of the SGD fit
    PRL_m{x}_b{x}_on{h}_off{h}   PRL variants: margin, refill band, minimum run / stop time (h)
    OPT, OPT1h              optimum, 15-min / hourly decisions;  OPT_g{n}: grid points; OPT_sc{c}: start cost
    MPC15                   rolling optimisation re-planned every 15 min (sigma 10 %, 24 h look-ahead)
    MPC                     rolling optimisation re-planned hourly (sigma 10 %, 48 h look-ahead)
    MPC_s{x}_h{H}[_d{steps}] rolling optimisation variants
    """
    if m == "LC":
        return LevelControl(beta_min=0.10)
    if m == "SLC":
        return StagedLevelControl()
    if m == "TLC":
        return TimeOfUseLevelControl()
    if m == "PRLobs":
        p = PeakReadyLevel(pattern=pattern_obs); p.name = m; return p
    if m == "PRLflow":
        p = PeakReadyLevel(pattern=pattern, use_flow=True); p.name = m; return p
    if m.startswith("PRL"):
        kw = {}
        for part in m.split("_")[1:]:
            if part.startswith("m"):
                kw["margin"] = float(part[1:])
            elif part.startswith("b"):
                kw["band"] = float(part[1:])
            elif part.startswith("on"):
                kw["min_on_h"] = float(part[2:])
            elif part.startswith("off"):
                kw["min_off_h"] = float(part[3:])
        p = PeakReadyLevel(pattern=pattern, **kw); p.name = m; return p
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
