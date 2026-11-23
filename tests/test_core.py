"""Basic regression tests: python -m pytest tests"""
import sys
sys.path.insert(0, ".")
import numpy as np
from wdsbench.system import make_tariff, DT_H
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, modify
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.controllers import TriangleFixed, TriangleVariable, TriangleLinear, OptimalDP
from wdsbench.storage_theory import sequent_peak


def test_equal_volume():
    v = [weekly_profile(modify(BASE_RESIDENTIAL, **kw), 500).sum() for kw in
         [{}, dict(amp_factor=0.05), dict(evening_shift_h=-6), dict(alpha_value=3)]]
    assert np.allclose(v, v[0])


def test_mass_balance_and_bounds():
    scn = make_scenario(realisation(weekly_profile(BASE_RESIDENTIAL, 500), 0.05, 0), 0.2)
    for pol in [TriangleFixed(), TriangleVariable(), TriangleLinear(), OptimalDP(ctrl_steps=1)]:
        r, tr = simulate(scn, pol, record=True)
        Q = np.asarray(scn.station.Q)
        assert abs((Q[tr["k"]] - scn.demand).sum() * DT_H + r.unmet_m3 - (tr["V"][-1] - tr["V"][0])) < 1e-6
        assert tr["V"].min() >= -1e-6 and tr["V"].max() <= scn.reservoir.Vmax + 1e-6


def test_opt_is_lower_bound():
    scn = make_scenario(realisation(weekly_profile(BASE_RESIDENTIAL, 500), 0.05, 1), 0.15)
    c_opt = simulate(scn, OptimalDP(ctrl_steps=1)).cost_adj
    for pol in [TriangleFixed(), TriangleVariable(), TriangleLinear()]:
        assert simulate(scn, pol).cost_adj >= c_opt - 1e-6


def test_sequent_peak_flat_demand():
    tar = make_tariff("summer")
    D = np.full(672, 500.0)
    # flat demand, ample capacity: storage = demand in the longest peak window (6 h)
    assert abs(sequent_peak(D, tar.is_peak, 1400.0) - 6 * 500.0) < 1e-6
