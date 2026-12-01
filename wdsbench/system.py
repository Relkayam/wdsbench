"""
System definition: pumping station, electricity tariff and time grid.

The reference pumping station is three identical parallel pumps with the
head curve of the pump in the EPANET Net1 example network (Rossman et al. 2020)
and a constant wire-to-water efficiency of 75 %. Flow and power of the three
combinations were obtained from steady-state EPANET runs at five tank levels
(experiments/07_epanet_validation.py, file results/G_station_characterisation.csv).
The same station is used in the aggregated benchmark and in the EPANET check.

Tariff data are the Israel Electric Corporation (IEC) Time-of-Use tariff
applicable from 1 April 2023 (high-voltage column, excluding VAT), and the
time-of-use period definitions published with it.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np

DT_H = 0.25                      # simulation time step [h] (15 min)
STEPS_PER_HOUR = int(round(1 / DT_H))
HOURS_PER_WEEK = 168
STEPS_PER_WEEK = HOURS_PER_WEEK * STEPS_PER_HOUR   # 672
DAY_NAMES = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"]


# ---------------------------------------------------------------------------
# Pumping station
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PumpStation:
    """Aggregate pumping station described by discrete operating combinations.

    combination k = 0 .. K, with flow Q[k] (m3/h) and electrical power P[k] (kW).
    Default values: reference station (three Net1 pumps in parallel, see module docstring).
    """
    Q: tuple = (0.0, 416.8, 655.1, 770.2)      # m3/h
    P: tuple = (0.0, 95.85, 185.50, 243.63)    # kW
    head_m: tuple = (0.0, 63.5, 78.1, 87.1)    # m (documentation only)

    @property
    def K(self) -> int:
        return len(self.Q) - 1

    @property
    def Qmax(self) -> float:
        return float(self.Q[-1])

    @property
    def e(self) -> np.ndarray:
        """Specific energy per combination [kWh/m3] (0 for k=0)."""
        q = np.asarray(self.Q, float)
        p = np.asarray(self.P, float)
        out = np.zeros_like(q)
        out[1:] = p[1:] / q[1:]
        return out

    @property
    def e_min(self) -> float:
        return float(self.e[1:].min())


REFERENCE_STATION = PumpStation()


# ---------------------------------------------------------------------------
# Tariff
# ---------------------------------------------------------------------------
# IEC TOU tariff, applicable as of 1 April 2023 (agorot/kWh, excluding VAT)
IEC_2023 = {
    "high_voltage": {
        "summer": {"peak": 129.96, "offpeak": 32.58},
        "winter": {"peak": 86.04, "offpeak": 28.02},
        "transition": {"peak": 31.23, "offpeak": 27.26},
    },
    "low_voltage": {
        "summer": {"peak": 141.31, "offpeak": 41.15},
        "winter": {"peak": 98.10, "offpeak": 35.76},
        "transition": {"peak": 39.17, "offpeak": 34.91},
    },
    "extra_high_voltage": {
        "summer": {"peak": 126.48, "offpeak": 30.10},
        "winter": {"peak": 82.14, "offpeak": 25.89},
        "transition": {"peak": 29.06, "offpeak": 25.18},
    },
}

# Peak windows [start_h, end_h) by season and day type (Israel time).
# Day types: 'weekday' = Sunday-Thursday, 'friday' = Friday & holiday eve,
# 'saturday' = Saturday & holiday.
IEC_2023_PEAK_HOURS = {
    "summer": {"weekday": (17, 23), "friday": None, "saturday": None},
    "winter": {"weekday": (17, 22), "friday": (17, 22), "saturday": (17, 22)},
    "transition": {"weekday": (17, 22), "friday": None, "saturday": None},
}


def day_type(day_index: int) -> str:
    """day_index 0 = Sunday ... 6 = Saturday."""
    if day_index <= 4:
        return "weekday"
    return "friday" if day_index == 5 else "saturday"


@dataclass
class Tariff:
    """Time-of-use tariff on the 15-min simulation grid (NIS/kWh)."""
    price: np.ndarray            # NIS/kWh per step
    is_peak: np.ndarray          # bool per step
    name: str = ""
    p_peak: float = 0.0
    p_off: float = 0.0

    @property
    def n(self) -> int:
        return len(self.price)


def make_tariff(season: str = "summer", voltage: str = "high_voltage",
                n_weeks: int = 1, flat: bool = False,
                peak_price: float | None = None, off_price: float | None = None) -> Tariff:
    """Build a tariff vector for n_weeks starting on Sunday 00:00.

    flat=True returns a flat tariff equal to the time-weighted mean of the
    TOU tariff (so that the weekly price level is comparable).
    peak_price / off_price (agorot/kWh) override the published values for
    sensitivity analysis while keeping the published period definitions.
    """
    rates = IEC_2023[voltage][season]
    pk = (peak_price if peak_price is not None else rates["peak"]) / 100.0
    op = (off_price if off_price is not None else rates["offpeak"]) / 100.0
    windows = IEC_2023_PEAK_HOURS[season]
    n = STEPS_PER_WEEK * n_weeks
    is_peak = np.zeros(n, bool)
    for s in range(n):
        h_abs = s * DT_H
        d = int(h_abs // 24) % 7
        h = h_abs % 24
        w = windows[day_type(d)]
        if w is not None and w[0] <= h < w[1]:
            is_peak[s] = True
    price = np.where(is_peak, pk, op)
    name = f"IEC2023-{voltage}-{season}"
    if flat:
        price = np.full(n, price.mean())
        is_peak = np.zeros(n, bool)
        name += "-flat"
        pk = op = float(price[0])
    return Tariff(price=price, is_peak=is_peak, name=name, p_peak=pk, p_off=op)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
@dataclass
class Reservoir:
    """Usable storage between Vmin (absolute minimum) and Vmax (absolute maximum)."""
    V_usable: float
    V_dead: float = 0.0       # volume below the absolute minimum operating level

    @property
    def Vmin(self) -> float:
        return self.V_dead

    @property
    def Vmax(self) -> float:
        return self.V_dead + self.V_usable


@dataclass
class Scenario:
    demand: np.ndarray        # m3/h per 15-min step
    tariff: Tariff
    station: PumpStation
    reservoir: Reservoir
    V0: float | None = None   # initial volume (default: full)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.V0 is None:
            self.V0 = self.reservoir.Vmax
        assert len(self.demand) == self.tariff.n, "demand / tariff length mismatch"

    @property
    def n(self) -> int:
        return len(self.demand)

    @property
    def Qbar(self) -> float:
        return float(self.demand.mean())

    @property
    def RV(self) -> float:
        """Usable storage normalised by mean daily demand [days]."""
        return self.reservoir.V_usable / (24.0 * self.Qbar)

    @property
    def PCR(self) -> float:
        """Pumping-capacity ratio Qmax / mean demand [-]."""
        return self.station.Qmax / self.Qbar
