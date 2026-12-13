"""Settings shared by the experiment scripts (run them from the repository root).

The experiment scripts import everything from here with `from common import *`; the demand
and station objects below are re-exported for that purpose.
"""
import sys
sys.path.insert(0, ".")
import numpy as np
from wdsbench.demand import BASE_RESIDENTIAL, ARCHETYPES, modify, random_params  # noqa: F401 (re-exported)
from wdsbench.system import REFERENCE_STATION

RV_GRID = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0]
PCR_BASE = 2.8
QBAR_BASE = REFERENCE_STATION.Qmax / PCR_BASE      # m3/h (about 275 m3/h)
N_REAL = 5
CORE = ["LC", "TRI", "PRL", "OPT"]                  # cheap methods, run everywhere
WITH_MPC = CORE + ["MPC15"]                         # rolling optimisation where the budget allows

SHAPE_VARIANTS = (
    [("amplitude", f, dict(amp_factor=f)) for f in [0.05, 0.1, 0.2, 0.4, 1.0, 3.0]] +
    [("timing", s, dict(evening_shift_h=s)) for s in [-6, -4, -2, 0, 2, 4]] +
    [("spread", f, dict(sigma_factor=f)) for f in [0.5, 0.75, 1.0, 1.5, 2.0]] +
    [("skewness", a, dict(alpha_value=a)) for a in [-3.0, -1.5, 0.0, 1.5, 3.0]]
)


def random_set(n=150, seed=7):
    """The 150 random SGD weekly profiles (fixed seed, so every script gets the same set)."""
    rng = np.random.default_rng(seed)
    return [random_params(rng) for _ in range(n)]


def procs():
    """Number of worker processes: first command-line argument, default 2."""
    return int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 2
