"""Parallel execution of scenario grids."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from multiprocessing import Pool

from .system import make_tariff, MEKOROT_STATION, PumpStation
from .demand import weekly_profile, descriptors
from .scenarios import make_scenario, realisation, reference_costs
from .simulator import simulate
from .controllers import TriangleFixed, TriangleVariable, TriangleLinear, OptimalDP, RollingDP

_AGENT = None
AGENT_PATH = "results/ddqn_agent.npz"


def _agent():
    global _AGENT
    if _AGENT is None:
        from .ddqn import DDQNAgent
        _AGENT = DDQNAgent()
        _AGENT.load(AGENT_PATH)
    return _AGENT


def make_policy(m: str, seed: int = 0):
    if m == "TF":
        return TriangleFixed(beta_min=0.10)
    if m == "TF50":
        p = TriangleFixed(beta_min=0.50); p.name = "TF50"; return p
    if m == "TV":
        return TriangleVariable()
    if m == "TL":
        return TriangleLinear()
    if m == "OPT":
        # perfect-information optimum at the 15-min simulation resolution: a true
        # lower bound for every controller evaluated by the simulator
        return OptimalDP(ctrl_steps=1)
    if m == "OPT1h":
        p = OptimalDP(ctrl_steps=4); p.name = "OPT1h"; return p
    if m.startswith("MPC"):
        # MPC, MPC_s{sigma}_h{H}
        sigma, H = 0.10, 48
        if "_" in m:
            for part in m.split("_")[1:]:
                if part.startswith("s"):
                    sigma = float(part[1:])
                if part.startswith("h"):
                    H = int(part[1:])
        p = RollingDP(horizon_h=H, sigma=sigma, seed=seed); p.name = m; return p
    if m == "DDQN":
        from .ddqn import DDQNPolicy
        return DDQNPolicy(_agent(), forecast_sigma=0.10, seed=seed)
    raise ValueError(m)


def run_case(case: dict) -> list[dict]:
    """case keys: params (SGD dict), Qbar, RV, season, flat, peak_price, off_price,
    real_sigma, seed, methods, n_weeks, plus any labels (copied to output)."""
    D0 = weekly_profile(case["params"], case["Qbar"])
    n_weeks = case.get("n_weeks", 1)
    if n_weeks > 1:
        D = np.concatenate([realisation(D0, case.get("real_sigma", 0.05), case["seed"] * 100 + w)
                            for w in range(n_weeks)])
    else:
        D = realisation(D0, case.get("real_sigma", 0.05), case["seed"])
    tar = make_tariff(case.get("season", "summer"), n_weeks=n_weeks, flat=case.get("flat", False),
                      peak_price=case.get("peak_price"), off_price=case.get("off_price"))
    station = case.get("station", MEKOROT_STATION)
    scn = make_scenario(D, case["RV"], tar, station=station)
    desc = descriptors(D, tar if tar.is_peak.any() else make_tariff("summer", n_weeks=n_weeks))
    refs = reference_costs(scn)
    labels = {k: v for k, v in case.items() if k not in ("params", "methods", "station")}
    rows = []
    for m in case["methods"]:
        pol = make_policy(m, seed=case["seed"])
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
        for i, c in enumerate(cases):
            rows.extend(run_case(c))
    else:
        with Pool(processes) as pool:
            for res in pool.imap_unordered(run_case, cases, chunksize=chunks):
                rows.extend(res)
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    return df
