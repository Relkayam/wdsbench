"""Basic regression tests: python -m pytest tests"""
import sys
sys.path.insert(0, ".")
import numpy as np
from wdsbench.system import make_tariff, DT_H, IEC_2023_PEAK_HOURS, day_type
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, modify, descriptors
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.controllers import (LevelControl, TriangleControl, PeakReadyLevel,
                                  OptimalDP, peak_ready_curve)
from wdsbench.storage_theory import sequent_peak, analytic_peak_volumes

Q = 275.0


def test_equal_volume():
    v = [weekly_profile(modify(BASE_RESIDENTIAL, **kw), Q).sum() for kw in
         [{}, dict(amp_factor=0.05), dict(evening_shift_h=-6), dict(alpha_value=3)]]
    assert np.allclose(v, v[0])


def test_mass_balance_and_bounds():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
    for pol in [LevelControl(), TriangleControl(),
                PeakReadyLevel(pattern=pat), OptimalDP(ctrl_steps=1)]:
        r, tr = simulate(scn, pol, record=True)
        Qk = np.asarray(scn.station.Q)
        assert abs((Qk[tr["k"]] - scn.demand).sum() * DT_H + r.unmet_m3 - (tr["V"][-1] - tr["V"][0])) < 1e-6
        assert tr["V"].min() >= -1e-6 and tr["V"].max() <= scn.reservoir.Vmax + 1e-6


def test_opt_is_lower_bound():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(realisation(pat, 0.05, 1), 0.15)
    c_opt = simulate(scn, OptimalDP(ctrl_steps=1)).cost_adj
    for pol in [LevelControl(), TriangleControl(),
                PeakReadyLevel(pattern=pat)]:
        assert simulate(scn, pol).cost_adj >= c_opt - 1e-6


def test_sequent_peak_flat_demand():
    D = np.full(672, 500.0)
    assert abs(sequent_peak(D, make_tariff("summer").is_peak, 1400.0) - 6 * 500.0) < 1e-6


def test_closed_form_matches_numeric():
    an = max(analytic_peak_volumes(BASE_RESIDENTIAL, IEC_2023_PEAK_HOURS["summer"], day_type).values())
    nu = descriptors(weekly_profile(BASE_RESIDENTIAL, Q), make_tariff("summer"))["Dpk_max_days"]
    assert abs(an - nu) < 0.015


def test_prl_curve_is_cyclic():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    Vu = 0.2 * 24 * Q
    L, info = peak_ready_curve(pat, make_tariff("summer").is_peak, 416.8, 0.0, Vu, 0.05 * Vu, 0.10, return_info=True)
    assert info["residual_m3"] < 1e-6 and abs(L[0] - L[-1]) < 1e-6


def test_prl_no_peak_pumping_with_ample_storage():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(pat, 1.0)
    r = simulate(scn, PeakReadyLevel(pattern=pat))
    assert r.peak_energy_share < 1e-9 and r.unmet_m3 == 0


def test_tri_thresholds_converge():
    pat = weekly_profile(BASE_RESIDENTIAL, Q)
    scn = make_scenario(pat, 0.3)
    pol = TriangleControl(); pol.reset(scn)
    pk = scn.tariff.is_peak
    s0 = [i for i in range(len(pk)) if pk[i] and not pk[i - 1]][0]      # first peak step
    assert abs(pol.lo[s0 - 1] - pol.stop_off) < 0.02                    # start meets stop before a peak
    assert abs(pol.hi[s0] - pol.stop_peak) < 1e-9 and pol.hi[s0 + 23] < pol.stop_peak   # stop level falls in the peak
