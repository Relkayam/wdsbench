"""
Operating strategies (control policies). All of them act through the same simulator and
protection layer (simulator.py), so they differ only in how they choose the number of pumps.

Every policy has two methods:
    reset(scn)          called once before a run; may pre-compute anything (curves, plans)
    act(s, V, k_prev)   called every 15-min step s with the stored volume V (m3) and the number
                        of pumps that ran in the previous step; returns the number of pumps k

  LC     simple level control: all pumps start at a low level and stop at the top
         (the on/off switching of the EPANET Net1 example network).
  TRI    triangle control with converging thresholds (this study, after I. Gendalman): start
         and stop levels that change within each tariff period and converge on the level wanted
         at its end; pumps added and removed one at a time with delays, a trend check
         ("consumption sense") and a critical-rate trigger. Needs no demand forecast.
  PRL    Peak-Ready Level rule (this study): level control whose start level is the
         peak-ready curve, computed off-line from the expected demand pattern, the tariff
         calendar and the flow of the most efficient pump combination.
  TRI and PRL share one minimum run time (2 h by default, MinRunMixin): the lead
  pump, once started off-peak, keeps running at least that long unless the tank would overfill. LC always runs
  until the tank is full, so it needs none.
  OPT    perfect-information optimum of the weekly problem (mixed-integer formulation in
         solve_schedule, solved exactly by dynamic programming in dp.py).
  MPC    rolling-horizon optimisation with imperfect demand forecasts.

Levels given as fractions refer to usable storage (0 = minimum, 1 = maximum operating level).
"""
from __future__ import annotations

import time
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import csr_matrix, lil_matrix

from .system import DT_H, STEPS_PER_HOUR, Scenario
from .dp import dp_schedule


class Policy:
    name = "policy"

    def reset(self, scn: Scenario):
        self.scn = scn

    def act(self, s: int, V: float, k_prev: int) -> int:
        raise NotImplementedError

    def observe(self, s: int, k: int):
        pass


# ---------------------------------------------------------------------------
# Simple level control (LC)
# ---------------------------------------------------------------------------
class LevelControl(Policy):
    """Simple on/off level control: all pumps start when the level falls to `beta_min` and
    stop when the tank is full (in the last step only as many pumps run as fit)."""
    name = "LC"

    def __init__(self, beta_min: float = 0.10):
        self.beta_min = beta_min

    def reset(self, scn):
        super().reset(scn)
        r = scn.reservoir
        self.Lon = r.Vmin + self.beta_min * r.V_usable
        self.Loff = r.Vmax
        self.on = False
        self.Q = np.asarray(scn.station.Q, float)

    def act(self, s, V, k_prev):
        D = self.scn.demand[s]
        if not self.on and V <= self.Lon + 1e-9:
            self.on = True
        if self.on:
            k = len(self.Q) - 1
            if V + (self.Q[k] - D) * DT_H >= self.Loff:
                self.on = False
                # last (partial) step: largest combination that does not overfill
                while k > 0 and V + (self.Q[k] - D) * DT_H > self.Loff:
                    k -= 1
            return k
        return 0


# ---------------------------------------------------------------------------
# Minimum run time (shared by the triangle rules and PRL)
# ---------------------------------------------------------------------------
class MinRunMixin:
    """Minimum run time: the lead pump (the first pump of the station), once started, keeps
    running for at least `min_run` steps, unless the tank would overfill. Lag pumps follow
    their own rule (optionally a minimum run `min_run_lag`; default none): holding a second or
    third pump on costs energy, since specific energy rises with each pump, and saved few starts
    in the tests (Supplementary Information, Table S7). The rule applies in off-peak hours; in peak hours
    the peak lock-out (and each rule's own rescue logic) has priority, because holding a pump on
    at the peak price costs far more than a start."""

    def _init_min_run(self, min_run_h, n_comb, lag_min_run_h=0.0):
        self.min_run = int(round(min_run_h / DT_H))
        self.min_run_lag = int(round(lag_min_run_h / DT_H))
        self.t_on = np.full(n_comb, 10 ** 6)     # steps since pump j started
        self.k_cur = 0                           # pumps running in the previous step

    def _apply_min_run(self, k, V, D, s):
        if (self.min_run > 0 or self.min_run_lag > 0) and k < self.k_cur and not self.scn.tariff.is_peak[s]:
            hold = max([j for j in range(1, self.k_cur + 1)
                        if self.t_on[j] < (self.min_run if j == 1 else self.min_run_lag)], default=0)
            if hold > k:
                k = hold
                while k > 0 and V + (self.Q[k] - D) * DT_H > self.Vmax:
                    k -= 1               # never overfill to honour a minimum run
        for j in range(1, len(self.t_on)):
            self.t_on[j] = 0 if self.k_cur < j <= k else self.t_on[j] + 1
        self.k_cur = k
        return k


# ---------------------------------------------------------------------------
# Triangle control with converging thresholds (TRI)
# ---------------------------------------------------------------------------
def period_geometry(is_peak):
    """For every step: index of the first step of its tariff period, index of the first step of
    the next period (cyclic week) and whether the period is a peak window."""
    pk = np.asarray(is_peak, bool)
    n = len(pk)
    a = np.zeros(n, int)
    b = np.zeros(n, int)
    if pk.all() or not pk.any():                 # one period: the whole (cyclic) week
        a[:] = 0
        b[:] = n
        return a, b
    chg = [i for i in range(n) if pk[i] != pk[i - 1]]        # first steps of periods
    for s in range(n):
        a[s] = max([i for i in chg if i <= s], default=max(chg) - n)
        b[s] = min([i for i in chg if i > s], default=min(chg) + n)
    return a, b


class TriangleControl(MinRunMixin, Policy):
    """Triangle control with converging thresholds (TRI): our formalisation of the rule set that
    I. Gendalman designed for reservoirs that command their supply stations ("automatic
    diagonals regime").

    TRI needs no demand forecast: only the measured level, its recent rate of change, a clock
    with the tariff calendar, and two commissioning numbers (the flow of the lead pump and the
    mean outflow from records).

    Thresholds (fractions of usable storage) change within each tariff period and converge, at
    the end of the period, on the target level for the start of the next one:
      off-peak : stop level constant (`stop_off`, the target before a peak); start level
                 horizontal (`start_off`) and then rising linearly ("diagonal") to the stop level
                 at the start of the next peak window. The diagonal is `ramp_factor` times the
                 hours the lead pump needs to lift the level from start_off to stop_off at mean
                 outflow (or `ramp_h` hours if given), so the tank is full when the peak begins.
      peak     : start level constant and low (`start_peak`); stop level falling linearly from
                 `stop_peak` at the start of the window to `start_peak` at its end, so a pump that
                 must run in a peak stores only about what the rest of the window needs.
      With no peak window within the diagonal (e.g. summer weekends) the start level is
      horizontal.

    Pump demand N (number of units) changes one unit at a time (the delays are parameters set
    from the control centre; the values here are the benchmark's settings):
      +1 when the level is below the start level and at least `delay_up_h` hours have passed
         since the last change; on the rising (diagonal) part of the start line, above
         start_off, at most `ramp_units` units are requested;
      -1 when the level is above the stop level and at least `delay_down_h` hours have passed.
    Consumption sense: the level is extrapolated to the end of the period with the rate measured
      since the last change of N (over at most `sense_h` and at least `sense_min_h` hours); a unit
      is not added if the trend already reaches the period's target, and not removed while the
      trend stays below it (unless the tank is full).
    Critical rate: meant for unexpected high demand. When the level falls faster than
      `crit_rate` (fraction of usable storage per hour, measured over 30 min), a unit is added
      after `crit_delay_h`, in any period and against the other rules (thresholds, consumption
      sense, period maximum), up to all units. At the floor (start_peak) a unit is added every step.
    Transitions: each period has a maximum number of units (`max_units_peak`, `max_units_off`;
      None = all). When a period begins, its own thresholds and maximum apply at once: units
      above the new maximum stop without the delay, the others follow the new thresholds. In the
      last `pre_peak_h` hours before a period change, no unit is started that the next period
      would stop (above its maximum, or with the level above its stop level).
    Safety: units are shed at once if the tank would overfill (measured outflow); the lead pump,
      once started off-peak, runs at least `min_run_h` hours (MinRunMixin, as in PRL).

    Feature switches for the ablation in Supplementary Information: diagonals=False (constant thresholds),
    sense=False, delay_up_h = delay_down_h = 0 (no staging delays), crit_rate=None (or
    crit_override=False: critical rate only off-peak, within the other limits),
    transitions=False, ramp_units=K (no limit on the diagonal).

    In the field the reservoir controller broadcasts N to all stations that supply it. Each
    station controller compares N with its own fixed rank in the switching order: a running
    station whose rank is above N stops, a stopped station whose rank is N or less starts. SCADA
    supervises and sets parameters but is not in the decision loop (Supplementary Information, S3.6).
    """
    name = "TRI"

    def __init__(self, stop_off=0.97, start_off=0.30, ramp_factor=3.0, ramp_h=None, ramp_max_h=72.0,
                 start_peak=0.05, stop_peak=0.20, delay_up_h=0.5, delay_down_h=0.25,
                 sense=True, sense_h=1.0, sense_min_h=0.5, crit_rate=0.5, crit_delay_h=0.25,
                 pre_peak_h=0.5, transitions=True, diagonals=True, ramp_units=1, min_run_h=2.0,
                 max_units_peak=1, max_units_off=None, crit_override=True, delay_level=None, delay_hybrid=False):
        self.stop_off, self.start_off = stop_off, start_off
        self.ramp_factor, self.ramp_h, self.ramp_max_h = ramp_factor, ramp_h, ramp_max_h
        self.start_peak, self.stop_peak = start_peak, stop_peak
        self.delay_up = int(round(delay_up_h / DT_H))
        self.delay_down = int(round(delay_down_h / DT_H))
        self.sense, self.sense_n = sense, max(1, int(round(sense_h / DT_H)))
        self.sense_min = max(1, int(round(sense_min_h / DT_H)))
        self.crit_rate = crit_rate
        self.crit_delay = max(1, int(round(crit_delay_h / DT_H)))
        self.crit_n = 2                                   # critical rate measured over 30 min
        self.pre_peak_h, self.transitions, self.diagonals = pre_peak_h, transitions, diagonals
        self.ramp_units, self.min_run_h = ramp_units, min_run_h
        self.max_units_peak, self.max_units_off = max_units_peak, max_units_off
        self.crit_override = crit_override
        self.delay_level = delay_level          # optional: delays as a level change (fraction of V_u)
        self.delay_hybrid = delay_hybrid        # with delay_level: level change or time, whichever first

    def reset(self, scn):
        super().reset(scn)
        r = scn.reservoir
        self.Vmin, self.Vu, self.Vmax = r.Vmin, r.V_usable, r.Vmax
        self.Q = np.asarray(scn.station.Q, float)
        self.K = len(self.Q) - 1
        self._init_min_run(self.min_run_h, len(self.Q))
        pk = np.asarray(scn.tariff.is_peak, bool)
        self.pk = pk
        self.lv_chg = None
        n = len(pk)
        a, b = period_geometry(pk)
        self.t_end = (b - np.arange(n)) * DT_H                 # hours to the end of the period
        if self.ramp_h is not None:
            self.ramp = self.ramp_h
        else:                                                   # commissioning value
            net = self.Q[1] - float(np.mean(scn.demand))
            self.ramp = self.ramp_factor * (self.stop_off - self.start_off) * self.Vu / max(net, 1e-6)
            self.ramp = min(self.ramp, self.ramp_max_h)
        self.lo, self.hi, self.target = np.empty(n), np.empty(n), np.empty(n)
        for s in range(n):
            if pk[s]:
                f = (s - a[s]) / (b[s] - a[s])
                self.lo[s] = self.start_peak
                self.hi[s] = self.stop_peak + f * (self.start_peak - self.stop_peak) if self.diagonals \
                    else self.stop_peak
                self.target[s] = self.start_peak
            else:
                rem = self.t_end[s] if pk.any() else np.inf
                up = 0.0 if (not self.diagonals or rem >= self.ramp) else 1 - rem / self.ramp
                self.lo[s] = self.start_off + up * (self.stop_off - self.start_off)
                self.hi[s] = self.stop_off
                self.target[s] = self.stop_off
        mo = self.K if self.max_units_off is None else min(self.K, self.max_units_off)
        mp = self.K if self.max_units_peak is None else min(self.K, self.max_units_peak)
        self.nmax = np.where(pk, mp, mo)                         # maximum units of each period
        self.N = 0
        self.t_chg = 10 ** 6                                    # steps since N last changed
        self.hist = []

    def _rate(self, n_max, n_min):
        """Measured level change (fraction of usable storage per hour) since the last change of
        N, over at most n_max steps; None if fewer than n_min steps are available."""
        w = min(self.t_chg, n_max, len(self.hist) - 1)
        if w < n_min:
            return None
        return (self.hist[-1] - self.hist[-1 - w]) / (w * DT_H) / self.Vu

    def act(self, s, V, k_prev):
        s_ = s % len(self.pk)
        lv = (V - self.Vmin) / self.Vu
        self.hist.append(V)
        self.t_chg += 1
        peak = bool(self.pk[s_])
        lo, hi, tgt = self.lo[s_], self.hi[s_], self.target[s_]
        N0 = self.N
        # transition: the new period's parameters apply at once; units above its maximum stop
        # without the delay (they may stop at once)
        if self.transitions and s > 0 and self.pk[s_] != self.pk[s_ - 1]:
            self.N = min(self.N, self.nmax[s_])
        v = self._rate(self.sense_n, self.sense_min)            # for the consumption sense
        vc = self._rate(self.crit_n, 1)                         # for the critical rate
        pred = lv + v * self.t_end[s_] if (self.sense and v is not None and np.isfinite(self.t_end[s_])) \
            else None
        crit = (self.crit_rate is not None and vc is not None and vc < -self.crit_rate
                and self.N < self.K and self.t_chg >= self.crit_delay)
        if self.crit_override and crit and self.N == N0:
            self.N += 1                               # critical rate: overrides the other rules
        elif self.N == N0:
            cap = self.nmax[s_] if (peak or lv < self.start_off) else min(self.nmax[s_], self.ramp_units)
            nxt = (s_ + int(round(self.t_end[s_] / DT_H))) % len(self.pk)     # first step of the next period
            near = self.transitions and np.isfinite(self.t_end[s_]) and self.t_end[s_] <= self.pre_peak_h
            up_ok, down_ok = self._delays_passed(lv)
            if lv < lo and self.N < cap and up_ok:
                skip = pred is not None and pred >= tgt and lv > self.start_peak
                if near and (self.N + 1 > self.nmax[nxt] or lv > self.hi[nxt]):
                    skip = True                       # the next period would stop it at once
                if not skip:
                    self.N += 1
            elif lv > hi and self.N > 0 and down_ok:
                if not (pred is not None and pred < tgt and lv < self.stop_off):
                    self.N -= 1
            elif (self.crit_rate is not None and not peak and vc is not None and vc < -self.crit_rate
                  and self.N < self.nmax[s_] and self.t_chg >= self.crit_delay and lv < hi):
                self.N += 1                           # critical rate of fall
            if self.N == N0 and lv <= self.start_peak and self.N < self.nmax[s_] and self.t_chg >= 1:
                self.N += 1                           # at the floor: one more unit every step
        D = self.scn.demand[s]                        # measured outflow, for the high-level cut-off
        while self.N > 0 and V + (self.Q[self.N] - D) * DT_H > self.Vmax:
            self.N -= 1
        k = self._apply_min_run(self.N, V, D, s)
        if k != N0:
            self.t_chg = 0
            self.lv_chg = lv
        self.N = k
        return k

    def _delays_passed(self, lv):
        """Delay between unit changes, as time (default) or, if ``delay_level`` is set, as the
        level change since the last change of N: a further start waits until the level has
        fallen ``delay_level`` * V_u, a further stop until it has risen as much."""
        if self.delay_level is None:
            return self.t_chg >= self.delay_up, self.t_chg >= self.delay_down
        if self.lv_chg is None or self.t_chg < 1:
            return self.t_chg >= 1, self.t_chg >= 1
        up, down = self.lv_chg - lv >= self.delay_level, lv - self.lv_chg >= self.delay_level
        if self.delay_hybrid:                   # whichever comes first: level change or time
            up, down = up or self.t_chg >= self.delay_up, down or self.t_chg >= self.delay_down
        return up, down


# ---------------------------------------------------------------------------
# Peak-Ready Level rule (PRL)
# ---------------------------------------------------------------------------
def peak_ready_curve(Dhat, is_peak, Q1, Vmin, Vmax, floor, margin=0.10, tol=1e-6, max_pass=50,
                     return_info=False):
    """Backward recursion for the lowest level from which the station, running its most
    efficient combination (flow Q1) only in off-peak periods, can still supply the expected
    demand Dhat without pumping during peak periods and without falling below `floor`.

    In peak steps    : L[s] = min(Vmax, L[s+1] + Dhat[s](1+margin) dt)
    In off-peak steps: L[s] = min(Vmax, max(floor, L[s+1] - (Q1 - Dhat[s]) dt))
    The week is cyclic: the pass is repeated, starting each time from the level found at the
    start of the previous pass, until start and end differ by less than tol (m3).
    Where the cap Vmax binds, the storage is too small to avoid peak pumping."""
    n = len(Dhat)
    L = np.empty(n + 1)
    end = floor
    passes, resid = 0, np.inf
    for passes in range(1, max_pass + 1):
        L[n] = end
        for s in range(n - 1, -1, -1):
            if is_peak[s]:
                L[s] = min(Vmax, L[s + 1] + Dhat[s] * (1 + margin) * DT_H)
            else:
                L[s] = min(Vmax, max(floor, L[s + 1] - (Q1 - Dhat[s]) * DT_H))
        resid = abs(L[0] - end)
        end = L[0]
        if resid <= tol:
            break
    if return_info:
        return L, {"passes": passes, "residual_m3": float(resid)}
    return L


class PeakReadyLevel(MinRunMixin, Policy):
    """Peak-Ready Level (PRL) rule (Algorithm 1 of the paper).

    Off-line (reset): compute the peak-ready curve L(t), 672 minimum stored volumes per week
    (peak_ready_curve), from the expected demand pattern (e.g. the SGD profile), the tariff
    calendar and the flow Q1 of the most efficient pump combination; and the same curve for the
    whole station (flow Q_K, margin on all expected demand), the lowest safe level L_all(t).

    On-line (act, every 15 min) the rule needs the measured volume, a clock, the curve and the
    expected demand of the current step (read from the same pattern; use_flow=True uses the
    measured outflow instead). It is closed-loop: the curve is a moving start level, not a
    schedule of pump commands.

      off-peak: start the lead pump when the level is predicted to come within `hyst` of the
                curve; fill until the level is `band` above the curve (band = 1: fill the tank)
                and stop when the tank is full. A stopped station restarts only when the level
                is back near the curve. Lag pumps are added only when one pump cannot hold the
                level above the curve minus `lag_sag` (more than `lag_sag_h` hours before the
                next peak; at the curve itself closer to the peak), and never below L_all. The
                lead pump, once started, runs at least `min_run_h` hours unless the tank would
                overfill (lag pumps: `lag_min_run_h`, default none).
      peak    : no pumping, unless the level is about to reach the floor ("rescue"): the
                fewest pumps that meet expected demand then run, in one go, until the tank holds
                what the rest of the peak window needs (the curve), but at most `rescue_cap` of
                usable storage above the floor (a cap against pumping too much at the peak price
                when demand is lower than expected).
      no-peak : in off-peak stretches whose next peak is more than `ready_h` hours away (summer
                weekends), a band between `ready_frac` and `ready_top` of usable storage (and never
                below L_all), with the same minimum run time. The tank stays well filled and the
                lead pump runs long.

    The switching features can be turned off one by one (min_run_h=0, band=0.25, lag_sag=0,
    ready_frac=None, rescue_to_curve=False, full_stop=False); with all of them off the rule is
    the basic PRL of the first draft ("PRLbasic"), kept for the ablation in Supplementary Information.
    All levels are fractions of usable storage; `margin` inflates expected peak-window demand.
    """
    name = "PRL"

    def __init__(self, pattern=None, margin=0.10, floor_frac=0.05, hyst=0.02, band=1.0,
                 use_flow=False, min_run_h=2.0, lag_sag=0.5, lag_sag_h=6.0,
                 ready_frac=0.4, ready_top=0.97, ready_h=24.0,
                 rescue_to_curve=True, full_stop=True, restart_gap=0.02, rescue_top=0.05, lag_min_run_h=0.0,
                 rescue_cap=0.25):
        self.pattern, self.margin, self.floor_frac = pattern, margin, floor_frac
        self.hyst, self.band, self.use_flow = hyst, band, use_flow
        self.min_run_h, self.lag_sag, self.lag_sag_h = min_run_h, lag_sag, lag_sag_h
        self.ready_frac, self.ready_top, self.ready_h = ready_frac, ready_top, ready_h
        self.rescue_to_curve, self.full_stop = rescue_to_curve, full_stop
        self.restart_gap, self.rescue_top = restart_gap, rescue_top
        self.lag_min_run_h, self.rescue_cap = lag_min_run_h, rescue_cap

    def reset(self, scn):
        super().reset(scn)
        r, st = scn.reservoir, scn.station
        self.Q = np.asarray(st.Q, float)
        Dhat = self.pattern if self.pattern is not None else scn.meta.get("pattern", scn.demand)
        self.Dhat = np.asarray(Dhat, float)
        self.Vmax, self.Vu = r.Vmax, r.V_usable
        self.floor = r.Vmin + self.floor_frac * r.V_usable
        self.h_on = self.hyst * r.V_usable
        self.h_off = self.band * r.V_usable
        self.V_restart = r.Vmax - self.restart_gap * r.V_usable if self.full_stop else r.Vmax
        self.L, self.curve_info = peak_ready_curve(self.Dhat, scn.tariff.is_peak, self.Q[1], r.Vmin, r.Vmax,
                                                   self.floor, self.margin, return_info=True)
        # lowest safe level: the same curve for the whole station (all pumps) off-peak; the lag sag
        # and the no-peak band never let the level fall below it
        self.L_all = peak_ready_curve(self.Dhat * (1 + self.margin), scn.tariff.is_peak, self.Q[-1], r.Vmin,
                                      r.Vmax, self.floor, 0.0)
        self.on = False
        self.rescue = False
        self._init_min_run(self.min_run_h, len(self.Q), self.lag_min_run_h)
        # hours to the next peak window, and the no-peak stretches (next peak more than ready_h away)
        pk = np.asarray(scn.tariff.is_peak, bool); n = len(pk)
        starts = [i for i in range(n) if pk[i] and not pk[i - 1]]
        self.to_peak = np.full(n, np.inf)
        for s_ in range(n):
            if starts:
                self.to_peak[s_] = min((i - s_) % n for i in starts) * DT_H
        self.ready = (~pk) & (self.to_peak > self.ready_h) if self.ready_frac is not None else np.zeros(n, bool)
        if self.ready_frac is not None:
            self.V_ready = r.Vmin + self.ready_frac * r.V_usable
            self.V_top = r.Vmin + self.ready_top * r.V_usable

    def act(self, s, V, k_prev):
        D = self.scn.demand[s] if self.use_flow else self.Dhat[s % len(self.Dhat)]
        peak = bool(self.scn.tariff.is_peak[s])
        k = self._apply_min_run(self._rule(s, V, D, peak), V, D, s)
        self.on = k > 0 if not peak else self.on
        return k

    def _fit(self, k, V, D):
        """Fewer pumps if k would overfill the tank; with full_stop a full tank stops the station."""
        while k > 1 and V + (self.Q[k] - D) * DT_H > self.Vmax:
            k -= 1
        if self.full_stop and V + (self.Q[k] - D) * DT_H > self.Vmax:
            self.on = False
            return 0
        return k

    def _rule(self, s, V, D, peak):
        if peak:
            self.on = False
            if V - D * DT_H <= self.floor:
                self.rescue = True
            if self.rescue_to_curve:
                # enough stored for the rest of this peak window, the cap reached, or the tank nearly full
                if V >= min(self.L[s + 1], self.Vmax - self.restart_gap * self.Vu,
                            self.floor + self.rescue_cap * self.Vu):
                    self.rescue = False
            elif V >= self.floor + self.rescue_top * self.Vu:
                self.rescue = False
            if not self.rescue:
                return 0
            k = 1                        # fewest pumps that meet expected demand
            while k < len(self.Q) - 1 and self.Q[k] < D:
                k += 1
            return k
        self.rescue = False
        if self.ready[s % len(self.ready)]:
            # no peak within ready_h hours: simple band between V_ready and V_top
            if not self.on and V - D * DT_H < max(self.V_ready, self.L_all[s + 1] + self.h_on):
                self.on = True
            if self.on and V >= self.V_top:
                self.on = False
            if not self.on:
                return 0
            k = 1                        # the lead pump; more only to stay above the safe level
            while k < len(self.Q) - 1 and V + (self.Q[k] - D) * DT_H < self.L_all[s + 1]:
                k += 1
            return self._fit(k, V, D)
        Lnext = self.L[s + 1]
        if not self.on and V - D * DT_H < min(Lnext + self.h_on, self.V_restart):
            self.on = True
        if self.on and V >= min(Lnext + self.h_off, self.Vmax):
            self.on = False
        if not self.on:
            return 0
        target = Lnext                   # lag pumps: allow a sag below the curve far from the peak
        if self.lag_sag > 0 and self.to_peak[s % len(self.to_peak)] > self.lag_sag_h:
            target = max(Lnext - self.lag_sag * self.Vu, self.L_all[s + 1])
        k = 1
        while k < len(self.Q) - 1 and V + (self.Q[k] - D) * DT_H < target:
            k += 1
        return self._fit(k, V, D)


# ---------------------------------------------------------------------------
# Optimisation: MILP formulation (verification), DP optimum, rolling-horizon MPC
# ---------------------------------------------------------------------------
def solve_schedule(D, price, Q, P, Vmin, Vmax, V0, ctrl_steps=STEPS_PER_HOUR,
                   terminal="hard", V_end_min=None, terminal_value=0.0,
                   k_init=0, start_cost=1.0, time_limit=120.0, gap=1e-4):
    """Mixed-integer linear programme for the pump-combination schedule.

    Decision interval = ctrl_steps simulation steps (default 1 h).
    Storage bounds are imposed at every 15-min simulation step.
    Returns (k_schedule per simulation step, info dict).
    """
    Q = np.asarray(Q, float); P = np.asarray(P, float)
    K = len(Q) - 1
    n = len(D)
    H = int(np.ceil(n / ctrl_steps))
    nx = H * K
    nvar = nx + H                         # x_{h,k} binaries, u_h starts
    hour_of = np.arange(n) // ctrl_steps
    # objective
    c = np.zeros(nvar)
    for h in range(H):
        sl = hour_of == h
        psum = price[sl].sum() * DT_H
        for k in range(1, K + 1):
            c[h * K + (k - 1)] = P[k] * psum
    c[nx:] = start_cost
    # volume constraints at each step: V0 + sum_{s'<=s}(Q - D)dt in [Vmin, Vmax]
    cumD = np.cumsum(D) * DT_H
    # c[s,h] = number of steps of decision interval h that are <= s
    s_idx = np.arange(n)[:, None]
    h_idx = np.arange(H)[None, :]
    cnt = np.clip(s_idx + 1 - h_idx * ctrl_steps, 0, ctrl_steps).astype(float)
    last = n - (H - 1) * ctrl_steps                      # length of last interval
    cnt[:, -1] = np.minimum(cnt[:, -1], last)
    counts = cnt[-1]                                     # steps per interval
    Adense = np.zeros((n, nvar))
    for k in range(1, K + 1):
        Adense[:, (k - 1):nx:K] = Q[k] * DT_H * cnt
    lo_v = np.full(n, Vmin) - V0 + cumD
    hi_v = np.full(n, Vmax) - V0 + cumD
    if terminal == "hard":
        vend = V0 if V_end_min is None else V_end_min
        lo_v[-1] = max(lo_v[-1], vend - V0 + cumD[-1])
    elif terminal == "value":
        # credit for water left at the end of the horizon
        # V_end = V0 + sum_h,k Q_k dt cnt_h x - cumD  -> -tv * V_end in objective
        for h in range(H):
            for k in range(1, K + 1):
                c[h * K + (k - 1)] -= terminal_value * Q[k] * DT_H * counts[h]
    A = csr_matrix(Adense)
    cons = [LinearConstraint(A, lo_v, hi_v)]
    # at most one combination per hour
    B = lil_matrix((H, nvar))
    for h in range(H):
        for k in range(K):
            B[h, h * K + k] = 1
    cons.append(LinearConstraint(csr_matrix(B), -np.inf, 1))
    # starts: u_h - sum_k k x_{h,k} + sum_k k x_{h-1,k} >= 0  (u_0 >= n_0 - k_init)
    Cm = lil_matrix((H, nvar))
    lo_s = np.zeros(H)
    for h in range(H):
        Cm[h, nx + h] = 1
        for k in range(1, K + 1):
            Cm[h, h * K + (k - 1)] = -k
            if h > 0:
                Cm[h, (h - 1) * K + (k - 1)] = k
        if h == 0:
            lo_s[0] = -k_init
    cons.append(LinearConstraint(csr_matrix(Cm), lo_s, np.inf))
    integrality = np.r_[np.ones(nx), np.zeros(H)]
    bounds = Bounds(np.zeros(nvar), np.r_[np.ones(nx), np.full(H, np.inf)])
    t0 = time.time()
    res = milp(c, constraints=cons, integrality=integrality, bounds=bounds,
               options={"time_limit": time_limit, "mip_rel_gap": gap, "disp": False})
    dt = time.time() - t0
    info = {"status": res.status, "message": res.message, "time": dt,
            "gap": getattr(res, "mip_gap", np.nan), "obj": res.fun if res.x is not None else np.nan}
    if res.x is None:
        return None, info
    x = np.round(res.x[:nx]).reshape(H, K)
    k_h = np.zeros(H, int)
    for h in range(H):
        on = np.where(x[h] > 0.5)[0]
        k_h[h] = on[0] + 1 if len(on) else 0
    return k_h[hour_of], info


class OptimalDP(Policy):
    """Perfect-information optimum of the weekly scheduling problem
    (same formulation as the MILP; solved by dynamic programming)."""
    name = "OPT"

    def __init__(self, ctrl_steps=STEPS_PER_HOUR, start_cost=1.0, n_grid=1201):
        self.ctrl_steps, self.start_cost, self.n_grid = ctrl_steps, start_cost, n_grid

    def reset(self, scn):
        super().reset(scn)
        st, r = scn.station, scn.reservoir
        tv = st.e_min * float(scn.tariff.price.min())
        self.k, info = dp_schedule(scn.demand, scn.tariff.price, st.Q, st.P, r.Vmin, r.Vmax,
                                   scn.V0, V_target=scn.V0, terminal_value=tv,
                                   ctrl_steps=self.ctrl_steps, start_cost=self.start_cost,
                                   n_grid=self.n_grid)
        self.solve_time = info["time"]

    def act(self, s, V, k_prev):
        return int(self.k[s])


class RollingDP(Policy):
    """Rolling-horizon optimisation with demand forecasts (MPC).

    Every `decision_steps` simulation steps (1 = every 15 min, 4 = hourly) the DP of dp.py is
    solved over the next `horizon_h` hours with a forecast of demand, and only the first
    decision is applied. Water left at the end of the look-ahead is valued at the cheapest
    replacement cost; at the end of the week the same terminal rule as OPT applies.

    Forecast error: multiplicative AR(1) error on hourly demand,
        e_{h+1} = rho * e_h + sqrt(1 - rho^2) * sigma * N(0, 1),
    drawn anew for every forecast, so errors persist from hour to hour within a forecast.
    sigma = 0 gives perfect forecasts."""
    name = "MPC"

    def __init__(self, horizon_h=48, sigma=0.10, rho=0.8, seed=0, start_cost=1.0, n_grid=401,
                 decision_steps=STEPS_PER_HOUR):
        self.H, self.sigma, self.rho, self.seed = horizon_h, sigma, rho, seed
        self.start_cost, self.n_grid, self.dsteps = start_cost, n_grid, decision_steps

    def reset(self, scn):
        super().reset(scn)
        self.rng = np.random.default_rng(self.seed)
        self.k_now = 0
        self.solve_time = 0.0
        self.tv = scn.station.e_min * float(scn.tariff.price.min())   # NIS per m3 left over

    def _forecast(self, s0, n):
        D = self.scn.demand[s0:s0 + n]
        if self.sigma <= 0:
            return D.copy()
        nh = int(np.ceil(n / STEPS_PER_HOUR))
        e = np.zeros(nh)
        x = 0.0
        for i in range(nh):
            x = self.rho * x + np.sqrt(1 - self.rho ** 2) * self.sigma * self.rng.standard_normal()
            e[i] = x
        mult = np.repeat(1.0 + e, STEPS_PER_HOUR)[:n]
        return np.maximum(D * mult, 0.0)

    def act(self, s, V, k_prev):
        if s % self.dsteps == 0:
            scn = self.scn
            n_rem = scn.n - s
            n = min(self.H * STEPS_PER_HOUR, n_rem)
            Df = self._forecast(s, n)
            st, r = scn.station, scn.reservoir
            reaches_end = (n == n_rem)
            Vc = float(np.clip(V, r.Vmin, r.Vmax))
            kk, info = dp_schedule(Df, scn.tariff.price[s:s + n], st.Q, st.P, r.Vmin, r.Vmax, Vc,
                                   V_target=scn.V0 if reaches_end else r.Vmax,
                                   terminal_value=self.tv, k_init=k_prev, ctrl_steps=self.dsteps,
                                   start_cost=self.start_cost, n_grid=self.n_grid)
            self.solve_time += info["time"]
            self.k_now = int(kk[0])
        return self.k_now
