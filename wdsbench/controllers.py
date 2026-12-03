"""
Operating strategies. All of them act through the same simulator and protection layer.

  LC   - conventional level control: pumps start at a low level and stop at the maximum
         level (the on/off level switching used in most local pumping-station controllers,
         e.g. the controls of the EPANET Net1 example network).
  PRL  - Peak-Ready Level rule (this study): level control with a time-varying minimum
         level computed off-line from the expected (SGD) demand pattern, the tariff
         calendar and the flow of the most efficient pump combination.
  OPT  - perfect-information optimum of the weekly scheduling problem (MILP formulation,
         solved exactly by dynamic programming; see dp.py and solve_schedule below).
  MPC  - rolling-horizon optimisation with imperfect demand forecasts.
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


def _staged_k(Q, required):
    """Smallest combination whose flow meets the required flow (else the largest)."""
    for k in range(1, len(Q)):
        if Q[k] >= required:
            return k
    return len(Q) - 1


# ---------------------------------------------------------------------------
# Conventional level control (LC)
# ---------------------------------------------------------------------------
class LevelControl(Policy):
    """Conventional on/off level control (fixed start and stop levels)."""
    name = "LC"

    def __init__(self, beta_min: float = 0.10, k_mode: str = "full"):
        self.beta_min = beta_min      # start level as a fraction of usable storage
        self.k_mode = k_mode

    def reset(self, scn):
        super().reset(scn)
        r = scn.reservoir
        self.Lon = r.Vmin + self.beta_min * r.V_usable
        self.Loff = r.Vmax
        self.on = False
        self.Q = np.asarray(scn.station.Q, float)

    def _k_on(self, s):
        if self.k_mode == "full":
            return len(self.Q) - 1
        return _staged_k(self.Q, 1.25 * self.scn.demand[s])

    def act(self, s, V, k_prev):
        D = self.scn.demand[s]
        if not self.on and V <= self.Lon + 1e-9:
            self.on = True
        if self.on:
            k = self._k_on(s)
            if V + (self.Q[k] - D) * DT_H >= self.Loff:
                self.on = False
                # last (partial) step: largest combination that does not overfill
                while k > 0 and V + (self.Q[k] - D) * DT_H > self.Loff:
                    k -= 1
            return k
        return 0


class StagedLevelControl(Policy):
    """Staged (cascade) level control, the usual arrangement at multi-pump stations:
    the lead pump starts when the level falls to start[0], the first lag pump at start[1],
    the second lag pump at start[2]; all pumps stop at the maximum level.
    Needs only a level sensor. Start levels are fractions of usable storage."""
    name = "SLC"

    def __init__(self, start=(0.35, 0.20, 0.10), stop=0.97):
        self.start, self.stop = start, stop

    def reset(self, scn):
        super().reset(scn)
        r = scn.reservoir
        self.Vmin, self.Vu, self.Vmax = r.Vmin, r.V_usable, r.Vmax
        self.Q = np.asarray(scn.station.Q, float)
        self.k = 0

    def _levels(self, s):
        return self.start

    def act(self, s, V, k_prev):
        lv = (V - self.Vmin) / self.Vu
        starts = self._levels(s)
        if starts is None:                       # pumping locked out
            self.k = 0
            return 0
        need = sum(1 for x in starts if lv <= x + 1e-9)
        self.k = max(self.k, need)
        if lv >= self.stop:
            self.k = 0
        return min(self.k, len(self.Q) - 1)


class TimeOfUseLevelControl(StagedLevelControl):
    """Staged level control with a peak-hour lock-out: off-peak the start levels are high
    (keep the tank nearly full before the peak), during peak-tariff hours pumping is locked out
    unless the level reaches the floor, in which case the lead pump runs until the level is
    5 % of usable storage above the floor. Level sensor + clock only."""
    name = "TLC"

    def __init__(self, start_off=(0.60, 0.40, 0.20), stop=0.97, floor=0.05):
        super().__init__(start_off, stop)
        self.floor = floor
        self.rescue = False

    def act(self, s, V, k_prev):
        if self.scn.tariff.is_peak[s]:
            self.k = 0
            lv = (V - self.Vmin) / self.Vu
            if lv <= self.floor:
                self.rescue = True
            if lv >= self.floor + 0.05:
                self.rescue = False
            return 1 if self.rescue else 0
        self.rescue = False
        return super().act(s, V, k_prev)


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


class PeakReadyLevel(Policy):
    """Peak-Ready Level (PRL) rule.

    Off-line: compute the peak-ready curve L(t) (peak_ready_curve) from the expected demand
    pattern (e.g. an SGD decomposition), the tariff calendar and the flow of the most efficient
    pump combination. On-line the rule needs a level sensor and a clock; the expected demand
    of the current step is read from the same pattern (use_flow=True uses a measured outflow
    instead).

      off-peak: start when the level comes within `hyst` of the curve; run the fewest pumps that
                keep the level on or above the curve over the next step; stop when the level is
                `band` above the curve or the tank is full; optional minimum run / stop times;
      peak    : do not pump unless the level would fall below the floor.
    Parameters are fractions of usable storage; `margin` inflates expected peak-window demand.
    """
    name = "PRL"

    def __init__(self, pattern=None, margin=0.10, floor_frac=0.05, hyst=0.02, band=0.25,
                 use_flow=False, min_on_h=0.0, min_off_h=0.0):
        self.pattern, self.margin, self.floor_frac = pattern, margin, floor_frac
        self.hyst, self.band, self.use_flow = hyst, band, use_flow
        self.min_on = int(round(min_on_h / DT_H)); self.min_off = int(round(min_off_h / DT_H))

    def reset(self, scn):
        super().reset(scn)
        r, st = scn.reservoir, scn.station
        self.Q = np.asarray(st.Q, float)
        Dhat = self.pattern if self.pattern is not None else scn.meta.get("pattern", scn.demand)
        self.Dhat = np.asarray(Dhat, float)
        self.Vmax = r.Vmax
        self.floor = r.Vmin + self.floor_frac * r.V_usable
        self.h_on = self.hyst * r.V_usable
        self.h_off = self.band * r.V_usable
        self.L, self.curve_info = peak_ready_curve(self.Dhat, scn.tariff.is_peak, self.Q[1], r.Vmin, r.Vmax,
                                                   self.floor, self.margin, return_info=True)
        self.on = False
        self.rescue = False
        self.t_state = 10 ** 6            # steps since the last start / stop

    def act(self, s, V, k_prev):
        D = self.scn.demand[s] if self.use_flow else self.Dhat[s % len(self.Dhat)]
        self.t_state += 1
        if self.scn.tariff.is_peak[s]:
            if self.on:
                self.on, self.t_state = False, 0
            # rescue: if the level reaches the floor, run the fewest pumps that meet expected demand
            # until the level is 5 % of usable storage above the floor
            if V - D * DT_H <= self.floor:
                self.rescue = True
            if V >= self.floor + 0.05 * (self.Vmax - self.floor) / (1 - self.floor_frac):
                self.rescue = False
            if not self.rescue:
                return 0
            k = 1
            while k < len(self.Q) - 1 and self.Q[k] < D:
                k += 1
            return k
        self.rescue = False
        Lnext = self.L[s + 1]
        if not self.on and V - D * DT_H < Lnext + self.h_on and self.t_state >= self.min_off:
            self.on, self.t_state = True, 0
        if self.on and V >= min(Lnext + self.h_off, self.Vmax - 1e-6) and self.t_state >= self.min_on:
            self.on, self.t_state = False, 0
        if not self.on:
            return 0
        k = 1                            # fewest pumps that keep the level on or above the curve
        while k < len(self.Q) - 1 and V + (self.Q[k] - D) * DT_H < Lnext:
            k += 1
        while k > 1 and V + (self.Q[k] - D) * DT_H > self.Vmax:
            k -= 1                       # never ask for more pumps than the tank can take
        return k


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
    rows_A, lo, hi = [], [], []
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


class RollingMPC(Policy):
    """Rolling-horizon MILP using demand forecasts (re-optimised every hour).

    Forecast error model: multiplicative AR(1) error on the hourly demand,
    e_{t+1} = rho e_t + sqrt(1-rho^2) * sigma * N(0,1), applied to the whole
    forecast horizon issued at time t (errors grow with lead time through
    the random-walk-like accumulation). sigma = 0 gives perfect forecasts.
    """
    name = "MPC"

    def __init__(self, horizon_h=48, sigma=0.10, rho=0.8, seed=0, start_cost=1.0):
        self.H, self.sigma, self.rho, self.seed = horizon_h, sigma, rho, seed
        self.start_cost = start_cost

    def reset(self, scn):
        super().reset(scn)
        self.rng = np.random.default_rng(self.seed)
        self.k_now = 0
        self.solve_time = 0.0
        st = scn.station
        self.tv = st.e_min * float(scn.tariff.price.min())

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
        if s % STEPS_PER_HOUR == 0:
            scn = self.scn
            n_rem = scn.n - s
            n = min(self.H * STEPS_PER_HOUR, n_rem)
            Df = self._forecast(s, n)
            st, r = scn.station, scn.reservoir
            reaches_end = (n == n_rem)
            kk, info = solve_schedule(Df, scn.tariff.price[s:s + n], st.Q, st.P, r.Vmin, r.Vmax,
                                      float(np.clip(V, r.Vmin, r.Vmax)),
                                      terminal="hard" if reaches_end else "value",
                                      V_end_min=scn.V0 if reaches_end else None,
                                      terminal_value=self.tv, k_init=k_prev,
                                      start_cost=self.start_cost, time_limit=20.0, gap=1e-3)
            self.solve_time += info["time"]
            if kk is None:
                # forecast-infeasible (e.g. terminal target): relax terminal condition
                kk, info = solve_schedule(Df, scn.tariff.price[s:s + n], st.Q, st.P, r.Vmin, r.Vmax,
                                          float(np.clip(V, r.Vmin, r.Vmax)), terminal="value",
                                          terminal_value=self.tv, k_init=k_prev,
                                          start_cost=self.start_cost, time_limit=20.0, gap=1e-3)
            self.k_now = int(kk[0]) if kk is not None else st.K
        return self.k_now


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


class RollingDP(RollingMPC):
    """Rolling-horizon optimisation with demand forecasts (MPC). The plan is re-optimised every
    `decision_steps` simulation steps (4 = hourly, 1 = every 15 min) and only the first decision
    is applied. Water left at the end of the look-ahead horizon is valued at the cheapest
    replacement cost; at the end of the week the same terminal rule as OPT applies."""
    name = "MPC"

    def __init__(self, horizon_h=48, sigma=0.10, rho=0.8, seed=0, start_cost=1.0, n_grid=401,
                 decision_steps=STEPS_PER_HOUR):
        super().__init__(horizon_h, sigma, rho, seed, start_cost)
        self.n_grid, self.dsteps = n_grid, decision_steps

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
