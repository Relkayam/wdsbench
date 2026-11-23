"""Stage G - hydraulic validation in EPANET (via WNTR) on the EPANET Net1 benchmark.

Documented modifications of Net1:
  * the single pump (link 9) is replaced by a station of three identical
    parallel pumps with the original head curve; constant wire-to-water
    efficiency 75 % (Net1 global efficiency);
  * the original simple controls are removed; pumps are switched by the
    controller under test every 15 min (co-simulation with the EPANET toolkit);
  * all junction demands follow one weekly 15-min SGD pattern (base residential
    realisation); the demand multiplier is chosen so that PCR = 2.8;
  * the tank diameter is changed so that usable storage equals RV x mean daily
    demand (levels and elevation unchanged).

For every method the same controller logic as in the aggregated benchmark is
used, fed with EPANET tank volumes. The aggregated model is parameterised
by steady-state characterisation of the three pump combinations.
"""
import sys, os, json, tempfile
import numpy as np
import pandas as pd
import wntr
from wntr.epanet import toolkit as tk

sys.path.insert(0, ".")
from wdsbench.system import PumpStation, Scenario, Reservoir, make_tariff, DT_H, STEPS_PER_WEEK
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL
from wdsbench.scenarios import realisation, reference_costs
from wdsbench.simulator import simulate
from wdsbench.controllers import TriangleFixed, TriangleVariable, TriangleLinear, OptimalDP, RollingDP

NET1 = os.path.join(os.path.dirname(wntr.__file__), "library", "networks", "Net1.inp")
PUMPS = ["P1", "P2", "P3"]
TANK = "2"
EFF = 0.75
PCR_TARGET = 2.8
RESERVE = 0.03          # share of physical usable volume kept as reserve below the aggregated minimum
WORK = "results/epanet"
os.makedirs(WORK, exist_ok=True)


def base_network(diameter=None, mult=1.0, pattern=None):
    wn = wntr.network.WaterNetworkModel(NET1)
    for name in list(wn.control_name_list):
        wn.remove_control(name)
    p9 = wn.get_link("9")
    curve = p9.pump_curve_name
    s, e = p9.start_node_name, p9.end_node_name
    wn.remove_link("9")
    for p in PUMPS:
        wn.add_pump(p, s, e, "HEAD", curve, speed=1.0, initial_status="CLOSED")
    wn.options.energy.global_efficiency = EFF * 100
    wn.options.hydraulic.demand_multiplier = mult
    t = wn.get_node(TANK)
    if diameter is not None:
        t.diameter = diameter
    if pattern is not None:
        wn.add_pattern("SGD", list(pattern))
        for jn, j in wn.junctions():
            if j.demand_timeseries_list[0].base_value > 0:
                j.demand_timeseries_list[0].pattern_name = "SGD"
        wn.options.time.pattern_timestep = 900
    wn.options.time.hydraulic_timestep = 900
    wn.options.time.report_timestep = 900
    wn.options.time.duration = 7 * 24 * 3600
    wn.options.time.quality_timestep = 900
    return wn


def characterise():
    """Steady-state flow/power of 1, 2, 3 pumps at low, mid and high tank level."""
    rows = []
    wn0 = base_network()
    tank = wn0.get_node(TANK)
    lv = tank.min_level + np.array([0.05, 0.275, 0.5, 0.725, 0.95]) * (tank.max_level - tank.min_level)
    # base demand at multiplier 1 with pattern disabled
    for k in [1, 2, 3]:
        for L in lv:
            wn = base_network()
            for i, p in enumerate(PUMPS):
                wn.get_link(p).initial_status = "OPEN" if i < k else "CLOSED"
            wn.get_node(TANK).init_level = L
            for jn, j in wn.junctions():
                j.demand_timeseries_list[0].pattern_name = None
            wn.options.time.duration = 0
            res = wntr.sim.EpanetSimulator(wn).run_sim(file_prefix=os.path.join(WORK, "char"))
            q = sum(res.link["flowrate"][p].iloc[0] for p in PUMPS)            # m3/s
            h = -res.link["headloss"][PUMPS[0]].iloc[0]                        # m
            P = 1000 * 9.81 * q * h / EFF / 1000                               # kW
            rows.append(dict(k=k, level=L, Q_m3h=q * 3600, head_m=h, P_kW=P))
    df = pd.DataFrame(rows)
    agg = df.groupby("k")[["Q_m3h", "P_kW", "head_m"]].mean()
    return df, agg


class EpanetCosim:
    """Steps EPANET hydraulics every 15 min with pump statuses chosen by a policy."""

    def __init__(self, wn, scn_agg: Scenario, reserve=0.0):
        self.wn = wn
        self.scn = scn_agg
        self.reserve = reserve      # m3 between the physical minimum and the aggregated Vmin

    def _protect(self, k, V, s):
        """Same protection layer as the aggregated simulator (predicted with the
        aggregated station characteristics and the current demand)."""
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
        fd, inp = tempfile.mkstemp(suffix=".inp", dir=WORK); os.close(fd)
        rpt, out = inp.replace(".inp", ".rpt"), inp.replace(".inp", ".bin")
        wntr.network.io.write_inpfile(self.wn, inp, units="CMH")
        en = tk.ENepanet()
        en.ENopen(inp, rpt, out)
        pidx = [en.ENgetlinkindex(p) for p in PUMPS]
        tidx = en.ENgetnodeindex(TANK)
        jidx = [en.ENgetnodeindex(j) for j, jj in self.wn.junctions()
                if jj.demand_timeseries_list[0].base_value > 0]
        en.ENopenH(); en.ENinitH(0)
        tank = self.wn.get_node(TANK)
        A = np.pi * tank.diameter ** 2 / 4
        Vmin_t = tank.min_level * A
        policy.reset(self.scn)
        n = STEPS_PER_WEEK
        k_prev = 0
        energy_cost = energy = 0.0
        pmin = np.inf
        lowp_steps = 0
        V_hist, k_hist = [], []
        t_next_ctrl = 0
        s = 0
        cur_k = 0
        elev = tank.elevation
        while True:
            t = en.ENrunH()
            if t >= t_next_ctrl and s < n:
                lvl = en.ENgetnodevalue(tidx, 10) - elev          # EN_HEAD - elevation = water level (m)
                V = (lvl - tank.min_level) * A - self.reserve
                V_hist.append(V)
                cur_k = int(policy.act(s, V, k_prev))
                cur_k = self._protect(cur_k, V, s)
                for i, li in enumerate(pidx):
                    en.ENsetlinkvalue(li, 11, 1.0 if i < cur_k else 0.0)   # EN_STATUS
                t = en.ENrunH()                                           # re-solve with new statuses
                policy.observe(s, cur_k)
                k_hist.append(cur_k)
                k_prev = cur_k
                t_next_ctrl += 900
                s += 1
            ps = [en.ENgetnodevalue(j, 11) for j in jidx]                 # EN_PRESSURE (m)
            if t < n * 900:
                if min(ps) < 0.0:
                    lowp_steps += 1          # supply failure (tank empty / insufficient head)
                else:
                    pmin = min(pmin, min(ps))
            kW = 0.0
            for li in pidx:
                q = en.ENgetlinkvalue(li, 8) / 3600.0                     # EN_FLOW (m3/h) -> m3/s
                hg = -en.ENgetlinkvalue(li, 10)                           # pump head gain (m)
                if q > 1e-9:
                    kW += 9.81 * q * hg / EFF
            price = self.scn.tariff.price[min(int(t // 900), n - 1)]
            tstep = en.ENnextH()
            if t < n * 900:
                dt = min(tstep, n * 900 - t)
                energy += kW * dt / 3600.0
                energy_cost += kW * dt / 3600.0 * price
            if tstep <= 0:
                break
        lvl = en.ENgetnodevalue(tidx, 10) - elev
        V_end = (lvl - tank.min_level) * A - self.reserve
        en.ENcloseH(); en.ENclose()
        for f in (inp, rpt, out):
            try:
                os.remove(f)
            except OSError:
                pass
        k_hist = np.array(k_hist)
        starts = int(np.maximum(np.diff(np.r_[0, k_hist]), 0).sum())
        tv = self.scn.station.e_min * float(self.scn.tariff.price.min())
        V0 = self.scn.V0
        cost_adj = energy_cost + (V0 - V_end) * tv
        Vh = np.array(V_hist)
        return dict(cost=energy_cost, cost_adj=cost_adj, energy_kWh=energy, pump_starts=starts,
                    min_pressure_m=pmin, V_end=V_end, min_level_frac=float(Vh.min() / self.scn.reservoir.V_usable),
                    time_at_min=float((Vh < 0.01 * self.scn.reservoir.V_usable).mean()),
                    neg_pressure_steps=lowp_steps)


def main():
    char, agg = characterise()
    char.to_csv("results/G_station_characterisation.csv", index=False)
    print(agg)
    station = PumpStation(Q=tuple([0.0] + agg.Q_m3h.tolist()), P=tuple([0.0] + agg.P_kW.tolist()),
                          head_m=tuple([0.0] + agg.head_m.tolist()))
    wn0 = base_network()
    base_dem = sum(j.demand_timeseries_list[0].base_value for _, j in wn0.junctions()) * 3600  # m3/h
    Qbar = station.Qmax / PCR_TARGET
    mult = Qbar / base_dem
    tank = wn0.get_node(TANK)
    rows = []
    for RV in [0.1, 0.2, 0.3, 0.5]:
        for seed in range(3):
            D = realisation(weekly_profile(BASE_RESIDENTIAL, Qbar), 0.05, seed)
            pattern = D / Qbar                                   # multipliers (mean 1)
            Vu = RV * 24 * Qbar                       # usable volume seen by the controllers
            Vphys = Vu / (1 - RESERVE)                # physical usable volume of the tank
            diam = float(np.sqrt(4 * Vphys / (np.pi * (tank.max_level - tank.min_level))))
            wn = base_network(diameter=diam, mult=mult, pattern=pattern)
            V0_phys = (tank.init_level - tank.min_level) / (tank.max_level - tank.min_level) * Vphys
            reserve = RESERVE * Vphys
            tar = make_tariff("summer")
            scn = Scenario(D, tar, station, Reservoir(Vu), V0=V0_phys - reserve)
            co = EpanetCosim(wn, scn, reserve=reserve)
            for name, mk in [("TF", lambda: TriangleFixed()), ("TV", lambda: TriangleVariable()),
                             ("TL", lambda: TriangleLinear()), ("OPT", lambda: OptimalDP(ctrl_steps=1)),
                             ("MPC", lambda: RollingDP(sigma=0.10, seed=seed))]:
                ra = simulate(scn, mk(), method=name)
                re_ = co.run(mk())
                rows.append(dict(RV=RV, seed=seed, method=name, agg_cost_adj=ra.cost_adj,
                                 epanet_cost_adj=re_["cost_adj"], agg_energy=ra.energy_kWh,
                                 epanet_energy=re_["energy_kWh"], agg_starts=ra.pump_starts,
                                 epanet_starts=re_["pump_starts"], min_pressure_m=re_["min_pressure_m"],
                                 epanet_min_level_frac=re_["min_level_frac"],
                                 epanet_time_at_min=re_["time_at_min"], neg_p_steps=re_["neg_pressure_steps"],
                                 **reference_costs(scn)))
                print(rows[-1], flush=True)
    df = pd.DataFrame(rows)
    df["rel_err"] = (df.agg_cost_adj - df.epanet_cost_adj) / df.epanet_cost_adj
    df.to_csv("results/G_epanet_validation.csv", index=False)
    json.dump({"station": {"Q": station.Q, "P": station.P, "head": station.head_m},
               "Qbar": Qbar, "demand_multiplier": mult}, open("results/G_station.json", "w"), indent=2)
    print(df.groupby(["RV", "method"])[["agg_cost_adj", "epanet_cost_adj", "rel_err", "min_pressure_m"]].mean())


if __name__ == "__main__":
    main()
