"""Stage H - EPANET co-simulation (EPyT) on Net1 with three parallel pumps."""
import json
from common import *
import pandas as pd
from wdsbench import epanet_cosim as ec
from wdsbench.system import Scenario, Reservoir, make_tariff
from wdsbench.demand import weekly_profile
from wdsbench.scenarios import realisation, reference_costs
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy


def main():
    ch = pd.DataFrame(ec.characterise())
    ch.to_csv("results/H_station_characterisation.csv", index=False)
    print(ch.groupby("k")[["Q_m3h", "P_kW", "head_m"]].mean())
    rows = []
    for prof in ["Conventional residential", "Commercial / offices"]:
        pat = weekly_profile(ARCHETYPES[prof], QBAR_BASE)
        for RV in [0.1, 0.2, 0.3, 0.5]:
            for seed in range(3):
                D = realisation(pat, 0.05, seed)
                tmp = Scenario(D, make_tariff("summer"), REFERENCE_STATION, Reservoir(RV * 24 * D.mean()))
                co = ec.Cosim(tmp)
                scn = Scenario(D, make_tariff("summer"), REFERENCE_STATION, Reservoir(RV * 24 * D.mean()), V0=co.V0())
                co.scn = scn
                for m in ["LC", "SLC", "TLC", "PRL", "OPT", "MPC15"]:
                    a = simulate(scn, make_policy(m, seed=seed, pattern=pat), method=m)
                    e = co.run(make_policy(m, seed=seed, pattern=pat))
                    rows.append(dict(profile=prof, RV=RV, seed=seed, method=m, agg_cost_adj=a.cost_adj,
                                     epanet_cost_adj=e["cost_adj"], agg_starts=a.pump_starts,
                                     epanet_starts=e["pump_starts"], min_pressure_m=e["min_pressure_m"],
                                     neg_p_steps=e["neg_pressure_steps"], epanet_min_level=e["min_level_frac"],
                                     **reference_costs(scn)))
                print(prof, RV, seed, flush=True)
    df = pd.DataFrame(rows)
    df["rel_err"] = (df.agg_cost_adj - df.epanet_cost_adj) / df.epanet_cost_adj
    df.to_csv("results/H_epanet.csv", index=False)
    print(df.groupby(["method"])[["rel_err"]].describe())


if __name__ == "__main__":
    main()
