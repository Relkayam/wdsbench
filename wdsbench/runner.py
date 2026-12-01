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
from .controllers import LevelControl, PeakReadyLevel, OptimalDP, RollingDP


def make_policy(m: str, seed: int = 0, pattern=None, pattern_obs=None):
    """Method codes:
    LC                         conventional level control
    PRL, PRL_m{margin}_b{band} Peak-Ready Level rule (expected pattern from the case)
    PRLobs                     PRL given the noise-free observed pattern instead of the SGD fit
    OPT / OPT1h                perfect-information optimum, 15-min / hourly decisions
    MPC, MPC_s{sigma}_h{H}     rolling-horizon optimisation with forecast error sigma, horizon H
    """
    if m == "LC":
        return LevelControl(beta_min=0.10)
    if m == "PRLobs":
        p = PeakReadyLevel(pattern=pattern_obs); p.name = m; return p
    if m.startswith("PRL"):
        kw = {}
        for part in m.split("_")[1:]:
            if part.startswith("m"):
                kw["margin"] = float(part[1:])
            if part.startswith("b"):
                kw["band"] = float(part[1:])
        p = PeakReadyLevel(pattern=pattern, **kw); p.name = m; return p
    if m == "OPT":
        return OptimalDP(ctrl_steps=1)
    if m == "OPT1h":
        p = OptimalDP(ctrl_steps=4); p.name = "OPT1h"; return p
    if m.startswith("MPC"):
        sigma, H = 0.10, 48
        for part in m.split("_")[1:]:
            if part.startswith("s"):
                sigma = float(part[1:])
            if part.startswith("h"):
                H = int(part[1:])
        p = RollingDP(horizon_h=H, sigma=sigma, seed=seed); p.name = m; return p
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
