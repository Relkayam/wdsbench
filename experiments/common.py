import sys
sys.path.insert(0, ".")
import numpy as np
from wdsbench.demand import BASE_RESIDENTIAL, ARCHETYPES, modify, random_params
from wdsbench.system import MEKOROT_STATION

RV_GRID = [0.05, 0.075, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0]
QBAR_BASE = 500.0                      # m3/h -> PCR = 1400/500 = 2.8
N_REAL = 5
ALL_METHODS = ["TF", "TF50", "TV", "TL", "OPT", "MPC", "DDQN"]

SHAPE_VARIANTS = (
    [("amplitude", f, dict(amp_factor=f)) for f in [0.05, 0.1, 0.2, 0.4, 1.0, 3.0]] +
    [("timing", s, dict(evening_shift_h=s)) for s in [-6, -4, -2, 0, 2, 4]] +
    [("spread", f, dict(sigma_factor=f)) for f in [0.5, 0.75, 1.0, 1.5, 2.0]] +
    [("skewness", a, dict(alpha_value=a)) for a in [-3.0, -1.5, 0.0, 1.5, 3.0]]
)
