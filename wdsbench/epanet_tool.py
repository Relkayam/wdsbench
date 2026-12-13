"""
Shared machinery of the stand-alone EPANET tools prl_epanet.py and tri_epanet.py.

The tools run a control rule (PRL or TRI) inside any EPANET network with EPyT: every 15 min
of a one-week extended-period simulation the rule reads the simulated tank level and sets how
many of the selected pumps run. Everything is reported in m, m3, m3/h and kWh, whatever the
units of the .inp file.

Steps common to both tools (functions below):
  prepare()   parse the tariff, remove the pumps' own controls, run the baseline week
              (the network's own controls, or a simple level control), measure the flow of
              1, 2, ... K pumps, derive the zone outflow from the baseline run
  run_rule()  run the same week with a controller(step, volume) -> pumps
  report()    comparison table, time series CSV and figure

Assumptions: one tank supplied by the selected pumps (a pressure zone fed by one station);
pumps are switched in the order given (first pump = lead); the tank is cylindrical; no other
control acts on these pumps.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
from types import SimpleNamespace

import numpy as np
import pandas as pd

from .system import make_tariff, DT_H, STEPS_PER_WEEK
from .epanet_cosim import _epanet

STEP_S = 900
FLOW_TO_M3H = {"CFS": 101.9406, "GPM": 0.2271247, "MGD": 157.7255, "IMGD": 189.4204, "AFD": 51.39783,
               "LPS": 3.6, "LPM": 0.06, "MLD": 41.66667, "CMH": 1.0, "CMD": 1 / 24.0, "CMS": 3600.0}
US_UNITS = {"CFS", "GPM", "MGD", "IMGD", "AFD"}
EXAMPLE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "examples", "example_network.inp")


# ----------------------------------------------------------------------------- network access
class Net:
    """Thin EPyT wrapper that reports everything in m, m3 and m3/h."""

    def __init__(self, path, tank, pumps):
        self.d = _epanet(path)
        u = str(self.d.getFlowUnits()).upper()
        self.qf = FLOW_TO_M3H[u]
        self.lf = 0.3048 if u in US_UNITS else 1.0          # length factor to m
        self.pf = 0.70307 if u in US_UNITS else 1.0         # pressure factor to m
        self.t = self.d.getNodeIndex(tank)
        if self.d.getNodeTankVolumeCurveIndex(self.t):
            print("warning: the tank has a volume curve; a cylinder of the same diameter is assumed")
        self.p = [self.d.getLinkIndex(x) for x in pumps]
        D = self.d.getNodeTankDiameter(self.t) * self.lf
        self.A = np.pi * D ** 2 / 4                           # m2
        self.hmin = self.d.getNodeTankMinimumWaterLevel(self.t) * self.lf
        self.hmax = self.d.getNodeTankMaximumWaterLevel(self.t) * self.lf
        self.elev = self.d.getNodeElevations(self.t) * self.lf
        self.Vu = self.A * (self.hmax - self.hmin)
        self.junc = [i for i in range(1, self.d.getNodeCount() + 1) if self.d.getNodeType(i) == "JUNCTION"]

    def level(self):
        return self.d.getNodeHydraulicHead(self.t) * self.lf - self.elev

    def volume(self):
        return (self.level() - self.hmin) * self.A

    def pump_flow(self):
        return sum(max(self.d.getLinkFlows(i), 0.0) for i in self.p) * self.qf

    def pump_kw(self):
        return sum(self.d.getLinkEnergy(i) for i in self.p)

    def set_pumps(self, k):
        for j, i in enumerate(self.p):
            self.d.setLinkStatus(i, 1 if j < k else 0)

    def min_pressure(self):
        return float(np.min(np.atleast_1d(self.d.getNodePressure(self.junc)))) * self.pf

    def close(self):
        self.d.unload()


def remove_pump_controls(src, dst, pumps):
    """Copy the .inp file without simple controls and rule clauses that mention the pumps."""
    txt = open(src).read()
    pat = r"\b(" + "|".join(re.escape(p) for p in pumps) + r")\b"

    def controls(m):
        keep = [ln for ln in m.group(1).split("\n") if not re.search(r"LINK\s+" + pat, ln, re.I)]
        return "[CONTROLS]" + "\n".join(keep) + "\n["
    txt = re.sub(r"\[CONTROLS\]([\s\S]*?)\n\[", controls, txt, count=1, flags=re.I)

    def rules(m):
        blocks = re.split(r"(?=^\s*RULE\s)", m.group(1), flags=re.I | re.M)
        keep = [b for b in blocks if not re.search(r"(PUMP|LINK)\s+" + pat, b, re.I)]
        return "[RULES]" + "".join(keep) + "\n["
    txt = re.sub(r"\[RULES\]([\s\S]*?)\n\[", rules, txt, count=1, flags=re.I)
    open(dst, "w").write(txt)


def characterise(path, tank, pumps):
    """Flow of the first k pumps (k = 1..K) with the tank at mid level, m3/h."""
    Q = [0.0]
    for k in range(1, len(pumps) + 1):
        net = Net(path, tank, pumps)
        net.d.setNodeTankInitialLevel(net.t, ((net.hmin + net.hmax) / 2) / net.lf)
        net.d.setTimeSimulationDuration(0)
        net.d.openHydraulicAnalysis(); net.d.initializeHydraulicAnalysis(0)
        net.set_pumps(k)
        net.d.runHydraulicAnalysis()
        Q.append(net.pump_flow())
        net.d.closeHydraulicAnalysis(); net.close()
    return np.array(Q)


def simulate(path, tank, pumps, tariff, s0, controller=None):
    """One-week extended-period run. controller(step, V) -> number of pumps, or None to keep
    the network's own controls. Returns per-step records and hydraulic totals."""
    net = Net(path, tank, pumps)
    net.d.setTimeSimulationDuration(STEPS_PER_WEEK * STEP_S)
    if net.d.getTimeHydraulicStep() > STEP_S:
        net.d.setTimeHydraulicStep(STEP_S)
    n = STEPS_PER_WEEK
    net.d.openHydraulicAnalysis(); net.d.initializeHydraulicAnalysis(0)
    rec = dict(V=np.zeros(n + 1), k=np.zeros(n, int), pumped=np.zeros(n), kWh=np.zeros(n), cost=np.zeros(n))
    pmin, s, t_next = np.inf, 0, 0
    while True:
        t = net.d.runHydraulicAnalysis()
        if t >= t_next and s < n:
            rec["V"][s] = net.volume()
            if controller is not None:
                net.set_pumps(int(controller(s, rec["V"][s])))
                t = net.d.runHydraulicAnalysis()
            t_next += STEP_S; s += 1
        if t < n * STEP_S:
            pmin = min(pmin, net.min_pressure())
        si = min(int(t // STEP_S), n - 1)
        q, kw = net.pump_flow(), net.pump_kw()
        on = sum(1 for i in net.p if net.d.getLinkFlows(i) > 1e-6)
        rec["k"][si] = max(rec["k"][si], on)
        tstep = net.d.nextHydraulicAnalysisStep()
        if t < n * STEP_S and tstep > 0:
            dt = min(tstep, n * STEP_S - t) / 3600.0
            rec["pumped"][si] += q * dt
            rec["kWh"][si] += kw * dt
            rec["cost"][si] += kw * dt * tariff.price[(s0 + si) % len(tariff.price)]
        if tstep <= 0:
            break
    rec["V"][n] = net.volume()
    h = dict(hmin=net.hmin, A=net.A, Vu=net.Vu, pmin=pmin)
    net.d.closeHydraulicAnalysis(); net.close()
    return rec, h


# ----------------------------------------------------------------------------- command line
def add_common_args(ap, out_default):
    ap.add_argument("--inp", help="EPANET input file (default: the bundled example network)")
    ap.add_argument("--tank", help="ID of the tank supplied by the pumps (example: T1)")
    ap.add_argument("--pumps", nargs="+", help="pump IDs, in switching order (example: P1 P2 P3)")
    ap.add_argument("--season", default="summer", choices=["summer", "winter", "transition"],
                    help="IEC 2023 time-of-use season (ignored with --tariff-csv)")
    ap.add_argument("--tariff-csv", help="your own tariff: 168 or 672 rows, columns price, peak")
    ap.add_argument("--start-day", type=int, default=0, help="weekday of simulation start, 0 = Sunday")
    ap.add_argument("--min-run", type=float, default=2.0, help="minimum run time of the lead pump once started off-peak (h)")
    ap.add_argument("--baseline-level", type=float, nargs=2, metavar=("START", "STOP"),
                    help="if the network has no controls of its own: baseline lead pump starts/stops at these "
                         "fractions of usable storage (lag pumps start 0.15 and 0.30 lower)")
    ap.add_argument("--out", default=out_default, help="output folder")


def load_tariff(a):
    if a.tariff_csv:
        df = pd.read_csv(a.tariff_csv)
        price, peak = df["price"].to_numpy(float), df["peak"].to_numpy(bool)
        if len(price) == 168:
            price, peak = np.repeat(price, 4), np.repeat(peak, 4)
        if len(price) != STEPS_PER_WEEK:
            raise SystemExit("tariff CSV must have 168 or 672 rows")
        return SimpleNamespace(price=price, is_peak=peak, p_off=price.min(), p_peak=price.max())
    return make_tariff(a.season)


def prepare(a):
    """Baseline run, pump flows and derived outflow. Returns a context namespace."""
    if a.inp is None:
        a.inp = EXAMPLE
        a.tank = a.tank or "T1"
        a.pumps = a.pumps or ["P1", "P2", "P3"]
        print(f"no --inp given: using the bundled example network {os.path.relpath(EXAMPLE)}")
    if not a.tank or not a.pumps:
        raise SystemExit("give --tank and --pumps for your network")
    os.makedirs(a.out, exist_ok=True)
    tariff = load_tariff(a)
    s0 = (a.start_day % 7) * 96
    tmp = tempfile.mkdtemp()
    free = os.path.join(tmp, "no_pump_controls.inp")
    remove_pump_controls(a.inp, free, a.pumps)
    if a.baseline_level:
        lo, hi = a.baseline_level
        net = Net(free, a.tank, a.pumps); Vu = net.Vu; net.close()
        state = {"k": 0}

        def base_ctrl(s, V):
            f = V / Vu
            need = sum(1 for x in (lo, lo - 0.15, lo - 0.30) if f <= x)
            state["k"] = 0 if f >= hi else max(state["k"], need)
            return min(state["k"], len(a.pumps))
        base, h = simulate(free, a.tank, a.pumps, tariff, s0, base_ctrl)
        base_name = f"level control {lo:.2f}/{hi:.2f}"
    else:
        base, h = simulate(a.inp, a.tank, a.pumps, tariff, s0, None)
        base_name = "network's own controls"
    Vu = h["Vu"]
    D = np.clip(base["pumped"] / DT_H - np.diff(base["V"]) / DT_H, 0, None)   # zone outflow, m3/h per step
    Q = characterise(free, a.tank, a.pumps)
    print(f"tank: usable volume {Vu:,.0f} m3 (area {h['A']:.1f} m2)")
    print("pump flows (m3/h), 1..K pumps:", np.round(Q[1:], 1), "  mean outflow:", round(float(D.mean()), 1))
    if Q[1] <= 0:
        raise SystemExit("the first pump delivers no flow into the tank zone; check --pumps")
    pk = np.roll(np.asarray(tariff.is_peak, bool), -s0)
    pr = np.roll(np.asarray(tariff.price, float), -s0)
    return SimpleNamespace(a=a, tariff=tariff, s0=s0, tmp=tmp, free=free, base=base, h=h, base_name=base_name,
                           Vu=Vu, D=D, Q=Q, pk=pk, pr=pr)


def scenario(ctx, D):
    """Minimal scenario object for the controllers (volumes measured from the minimum level)."""
    return SimpleNamespace(reservoir=SimpleNamespace(Vmin=0.0, Vmax=ctx.Vu, V_usable=ctx.Vu),
                           station=SimpleNamespace(Q=ctx.Q), tariff=SimpleNamespace(is_peak=ctx.pk, price=ctx.pr),
                           demand=D, meta={})


def time_labels(a):
    return [f"d{(a.start_day + i // 96) % 7} {(i % 96) // 4:02d}:{(i % 4) * 15:02d}" for i in range(STEPS_PER_WEEK)]


def run_rule(ctx, policy):
    """Run the week with the policy deciding every 15 min from the simulated volume."""
    return simulate(ctx.free, ctx.a.tank, ctx.a.pumps, ctx.tariff, ctx.s0, lambda s, V: policy.act(s, V, 0))


def summary(ctx, r, hh, name):
    pe = float(ctx.tariff.price.min())
    dV = r["V"][0] - r["V"][-1]                       # stored water used up (m3)
    kwh = r["kWh"].sum()
    e_spec = kwh / max(r["pumped"].sum(), 1e-9)
    return dict(run=name, energy_kWh=round(kwh), cost=round(r["cost"].sum(), 1),
                cost_adj=round(r["cost"].sum() + dV * e_spec * pe, 1),
                peak_energy_share=round(r["kWh"][ctx.pk].sum() / max(kwh, 1e-9), 3),
                pump_starts=int(np.maximum(np.diff(np.r_[0, r["k"]]), 0).sum()),
                min_level_frac=round(float(r["V"].min() / ctx.Vu), 3), min_pressure_m=round(hh["pmin"], 1))


def report(ctx, runs, lines, fig_name):
    """runs: list of (name, record, hydraulics); lines: {run name: [(label, values, style)]}."""
    S = pd.DataFrame([summary(ctx, r, hh, nm) for nm, r, hh in runs])
    S.to_csv(os.path.join(ctx.a.out, "comparison.csv"), index=False)
    print(S.to_string(index=False))
    print("cost_adj charges (or credits) the change in stored water at the off-peak price.")
    ts = {"step": np.arange(STEPS_PER_WEEK)}
    for nm, r, _ in runs:
        key = re.sub(r"\W+", "_", nm).strip("_").lower()
        ts[f"{key}_volume_m3"] = r["V"][:-1]; ts[f"{key}_pumps"] = r["k"]
    pd.DataFrame(ts).to_csv(os.path.join(ctx.a.out, "timeseries.csv"), index=False)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        t = np.arange(STEPS_PER_WEEK) * DT_H
        pk = ctx.pk
        fig, axs = plt.subplots(len(runs), 1, figsize=(10, 2.5 * len(runs)), sharex=True)
        cols = ["#2a78d6", "#6250d6", "#eb6834", "#1baf7a"]
        for i, (ax, (nm, r, _)) in enumerate(zip(np.atleast_1d(axs), runs)):
            for s in np.where(np.diff(np.r_[0, pk.astype(int)]) == 1)[0]:
                e = s + np.argmax(~pk[s:]) if (~pk[s:]).any() else STEPS_PER_WEEK
                ax.axvspan(t[s], t[min(e, STEPS_PER_WEEK - 1)], color="#e34948", alpha=0.1, lw=0)
            ax.fill_between(t, 0, r["k"] / len(ctx.a.pumps) * 0.25, step="post", color="#52514e", alpha=0.35, lw=0,
                            label="pumps on (scaled)")
            for lab, y, ls in lines.get(nm, []):
                ax.plot(t, y, color="#0b0b0b", ls=ls, lw=0.9, label=lab)
            ax.plot(t, r["V"][:-1] / ctx.Vu, color=cols[i % 4], lw=1.3, label="tank")
            sm = summary(ctx, r, _, nm)
            ax.set_ylim(0, 1.05); ax.set_ylabel("fraction of usable")
            ax.set_title(f"{nm}: cost {sm['cost_adj']:,.0f}, {sm['pump_starts']} pump starts", loc="left")
            ax.legend(loc="lower right", fontsize=8, frameon=False, ncol=4, bbox_to_anchor=(1.0, 1.0))
        np.atleast_1d(axs)[-1].set_xlabel("hour of the week"); np.atleast_1d(axs)[-1].set_xticks(range(0, 169, 24))
        fig.tight_layout(); fig.savefig(os.path.join(ctx.a.out, fig_name), dpi=200); plt.close(fig)
    except Exception as e:                                         # plotting is optional
        print("figure not written:", e)
    return S


def cleanup(ctx):
    shutil.rmtree(ctx.tmp, ignore_errors=True)
    print(f"results written to {ctx.a.out}/")
