"""
EPANET co-simulation of the operating strategies (EPyT toolkit wrapper).

Network: EPANET Net1 (Rossman et al. 2020) in SI units, with the single pump replaced by
three identical parallel pumps (original head curve, 75 % wire-to-water efficiency) and
the original simple controls removed (file data/Net1_threepump_SI.inp). For each run:
  * every junction with demand follows one weekly 15-min pattern (multipliers, mean 1);
  * the demand multiplier sets the mean demand;
  * the tank diameter sets the usable volume (levels and elevation unchanged).
Every 15 min the controller under test reads the EPANET tank level, chooses a pump
combination through the same protection layer as the aggregated simulator, and the pump
statuses are set. Energy is integrated from EPANET pump flows and heads.
"""
from __future__ import annotations

import os
import re
import tempfile
import numpy as np

from .system import DT_H, STEPS_PER_WEEK, Scenario

HERE = os.path.dirname(os.path.abspath(__file__))
BASE_INP = os.path.join(HERE, "..", "data", "Net1_threepump_SI.inp")
PUMPS = ["P1", "P2", "P3"]
TANK = "2"
EFF = 0.75
TANK_MIN, TANK_MAX = 30.48, 45.72          # m, Net1 tank levels
TANK_INIT = 36.576


def _epanet(path):
    from epyt import epanet
    try:
        return epanet(path, display_msg=False, display_warnings=False)
    except TypeError:
        return epanet(path)


def write_network(path, diameter, multiplier, pattern):
    txt = open(BASE_INP).read()
    # tank diameter
    txt = re.sub(r"(\n\s*2\s+259\.08\s+36\.576\s+30\.48\s+45\.72\s+)([0-9.]+)",
                 lambda m: m.group(1) + f"{diameter:.4f}", txt)
    # demand pattern of all junctions -> SGD
    def junc(m):
        lines = m.group(0).split("\n")
        out = []
        for ln in lines:
            parts = ln.split()
            if len(parts) >= 4 and parts[0][0].isdigit() and parts[3] == "1":
                parts[3] = "SGD"
                ln = " " + "  ".join(parts[:4]) + "  ;"
            out.append(ln)
        return "\n".join(out)
    txt = re.sub(r"\[JUNCTIONS\][\s\S]*?\n\[", junc, txt, count=1)
    pat_lines = []
    for i in range(0, len(pattern), 6):
        pat_lines.append("SGD " + " ".join(f"{v:.6f}" for v in pattern[i:i + 6]))
    txt = txt.replace("[CURVES]", "\n".join(pat_lines) + "\n\n[CURVES]")
    txt = re.sub(r"PATTERN TIMESTEP\s+\S+", "PATTERN TIMESTEP     00:15:00", txt)
    txt = re.sub(r"DEMAND MULTIPLIER\s+\S+", f"DEMAND MULTIPLIER    {multiplier:.6f}", txt)
    txt = re.sub(r"QUALITY\s+Chlorine mg/L", "QUALITY              NONE", txt)
    open(path, "w").write(txt)


def base_demand_m3h():
    """Total base demand of Net1 junctions (m3/h) before the multiplier."""
    txt = open(BASE_INP).read()
    sec = re.search(r"\[JUNCTIONS\]([\s\S]*?)\n\[", txt).group(1)
    tot = 0.0
    for ln in sec.split("\n"):
        p = ln.split()
        if len(p) >= 3 and p[0][0].isdigit():
            tot += float(p[2])
    return tot


def characterise(levels_frac=(0.05, 0.275, 0.5, 0.725, 0.95)):
    """Steady-state flow, head and power of 1, 2 and 3 pumps at several tank levels."""
    rows = []
    tmpdir = tempfile.mkdtemp()
    for k in (1, 2, 3):
        for f in levels_frac:
            lvl = TANK_MIN + f * (TANK_MAX - TANK_MIN)
            path = os.path.join(tmpdir, f"char_{k}_{f}.inp")
            write_network(path, 15.3924, 1.0, np.ones(672))
            txt = open(path).read()
            txt = re.sub(r"(\n\s*2\s+259\.08\s+)36\.576", lambda m: m.group(1) + f"{lvl:.4f}", txt)
            txt = re.sub(r"DURATION\s+\S+", "DURATION             00:00:00", txt)
            status = "\n".join(f"{p}  {'Open' if i < k else 'Closed'}" for i, p in enumerate(PUMPS))
            txt = re.sub(r"\[STATUS\][\s\S]*?\n\[", "[STATUS]\n" + status + "\n\n[", txt, count=1)
            open(path, "w").write(txt)
            d = _epanet(path)
            d.openHydraulicAnalysis(); d.initializeHydraulicAnalysis(0); d.runHydraulicAnalysis()
            q = sum(d.getLinkFlows(d.getLinkIndex(p)) for p in PUMPS[:k])          # m3/h
            h = -d.getLinkHeadloss(d.getLinkIndex(PUMPS[0]))                          # m
            d.closeHydraulicAnalysis(); d.unload()
            rows.append(dict(k=k, level=lvl, Q_m3h=q, head_m=h, P_kW=9.81 * (q / 3600) * h / EFF))
    return rows


class Cosim:
    def __init__(self, scn: Scenario, reserve_frac=0.03):
        """scn: aggregated scenario (its usable volume is what the controllers see)."""
        self.scn = scn
        Vu = scn.reservoir.V_usable
        self.Vphys = Vu / (1 - reserve_frac)
        self.reserve = reserve_frac * self.Vphys
        self.A = self.Vphys / (TANK_MAX - TANK_MIN)
        self.diameter = float(np.sqrt(4 * self.A / np.pi))
        self.mult = scn.Qbar / base_demand_m3h()
        self.pattern = scn.demand / scn.Qbar

    def V0(self):
        return (TANK_INIT - TANK_MIN) * self.A - self.reserve

    def _protect(self, k, V, s):
        Q = np.asarray(self.scn.station.Q, float)
        D = self.scn.demand[s]
        r = self.scn.reservoir
        K = len(Q) - 1
        while k > 0 and V + (Q[k] - D) * DT_H > r.Vmax:
            k -= 1
        while k < K and V + (Q[k] - D) * DT_H < r.Vmin:
            k += 1
        return k

    def run(self, policy):
        tmpdir = tempfile.mkdtemp()
        path = os.path.join(tmpdir, "run.inp")
        write_network(path, self.diameter, self.mult, self.pattern)
        d = _epanet(path)
        pidx = [d.getLinkIndex(p) for p in PUMPS]
        tidx = d.getNodeIndex(TANK)
        jidx = [i for i in range(1, d.getNodeCount() + 1) if d.getNodeType(i) == "JUNCTION"
                and d.getNodeBaseDemands()[1][i - 1] > 0]
        elev = d.getNodeElevations(tidx)
        n = STEPS_PER_WEEK
        policy.reset(self.scn)
        d.openHydraulicAnalysis(); d.initializeHydraulicAnalysis(0)
        k_prev, s, t_next = 0, 0, 0
        energy = cost = 0.0
        pmin, bad = np.inf, 0
        ks, Vs = [], []
        while True:
            t = d.runHydraulicAnalysis()
            if t >= t_next and s < n:
                lvl = d.getNodeHydraulicHead(tidx) - elev
                V = (lvl - TANK_MIN) * self.A - self.reserve
                k = self._protect(int(policy.act(s, V, k_prev)), V, s)
                for i, li in enumerate(pidx):
                    d.setLinkStatus(li, 1 if i < k else 0)
                t = d.runHydraulicAnalysis()
                policy.observe(s, k)
                ks.append(k); Vs.append(V)
                k_prev = k; t_next += 900; s += 1
            if t < n * 900:
                p = np.atleast_1d(d.getNodePressure(jidx))
                if p.min() < 0:
                    bad += 1
                else:
                    pmin = min(pmin, float(p.min()))
            kW = 0.0
            for li in pidx:
                q = d.getLinkFlows(li) / 3600.0
                if q > 1e-9:
                    kW += 9.81 * q * (-d.getLinkHeadloss(li)) / EFF
            price = self.scn.tariff.price[min(int(t // 900), n - 1)]
            tstep = d.nextHydraulicAnalysisStep()
            if t < n * 900:
                dt = min(tstep, n * 900 - t) if tstep > 0 else 0
                energy += kW * dt / 3600.0
                cost += kW * dt / 3600.0 * price
            if tstep <= 0:
                break
        lvl = d.getNodeHydraulicHead(tidx) - elev
        V_end = (lvl - TANK_MIN) * self.A - self.reserve
        d.closeHydraulicAnalysis(); d.unload()
        ks = np.array(ks)
        tv = self.scn.station.e_min * float(self.scn.tariff.price.min())
        return dict(cost=cost, cost_adj=cost + (self.scn.V0 - V_end) * tv, energy_kWh=energy,
                    pump_starts=int(np.maximum(np.diff(np.r_[0, ks]), 0).sum()),
                    min_pressure_m=pmin, neg_pressure_steps=bad,
                    min_level_frac=float(np.min(Vs) / self.scn.reservoir.V_usable))
