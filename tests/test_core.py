"""Basic regression tests: python -m pytest tests"""
import sys
sys.path.insert(0, ".")
import numpy as np
from wdsbench.system import make_tariff, DT_H, IEC_2023_PEAK_HOURS, day_type
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, modify, descriptors
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.controllers import LevelControl, PeakReadyLevel, OptimalDP
from wdsbench.storage_theory import sequent_peak, analytic_peak_volumes

Q = 275.0


def test_equal_volume():
    v = [weekly_profile(modify(BASE_RESIDENTIAL, **kw), Q).sum() for kw in
         [{}, dict(amp_factor=0.05), dict(evening_shift_h=-6), dict(alpha_value=3)]]
    assert np.allclose(v, v[0])


def test_mass_balance_and_bounds():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
    for pol in [LevelControl(), PeakReadyLevel(pattern=pat), OptimalDP(ctrl_steps=1)]:
        r, tr = simulate(scn, pol, record=True)
        Qk = np.asarray(scn.station.Q)
        assert abs((Qk[tr["k"]] - scn.demand).sum() * DT_H + r.unmet_m3 - (tr["V"][-1] - tr["V"][0])) < 1e-6
        assert tr["V"].min() >= -1e-6 and tr["V"].max() <= scn.reservoir.Vmax + 1e-6


def test_opt_is_lower_bound():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(realisation(pat, 0.05, 1), 0.15)
    c_opt = simulate(scn, OptimalDP(ctrl_steps=1)).cost_adj
    for pol in [LevelControl(), PeakReadyLevel(pattern=pat)]:
        assert simulate(scn, pol).cost_adj >= c_opt - 1e-6


def test_sequent_peak_flat_demand():
    D = np.full(672, 500.0)
    assert abs(sequent_peak(D, make_tariff("summer").is_peak, 1400.0) - 6 * 500.0) < 1e-6


def test_closed_form_matches_numeric():
    an = max(analytic_peak_volumes(BASE_RESIDENTIAL, IEC_2023_PEAK_HOURS["summer"], day_type).values())
    nu = descriptors(weekly_profile(BASE_RESIDENTIAL, Q), make_tariff("summer"))["Dpk_max_days"]
    assert abs(an - nu) < 0.015
