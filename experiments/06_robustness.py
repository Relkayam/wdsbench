"""Stage G - robustness and settings:
(a) PRL tuning (margin, refill band, minimum run time)               -> G_prl_tuning.csv
(b) PRL with a wrong expected pattern (timing shifted, peaks too weak/strong, another
    archetype)                                                          -> G_pattern_error.csv
(c) MPC forecast error, horizon and decision interval                 -> G_mpc.csv
(d) 28-day runs (does the one-week horizon matter?)                     -> G_month.csv
(e) larger demand noise                                                 -> G_noise.csv
(f) pump switching: PRL with each switching feature removed (or a 2 h minimum run on lag pumps
    added)                                                              -> G_switching.csv
(g) triangle control (TRI): each feature removed, and other settings    -> G_tri.csv

Usage: python experiments/06_robustness.py [processes] [part], part in
{all, tuning, pattern, mpc, month, noise, switching, triangle}."""
from common import *
from wdsbench.demand import weekly_profile
from wdsbench.runner import run_grid

RVS = [0.1, 0.15, 0.2, 0.25, 0.3, 0.5, 1.0]
PROFILES = ["Conventional residential", "Commercial / offices", "Tourism / hospitality", "Mixed urban"]


def main():
    part = sys.argv[2] if len(sys.argv) > 2 else "all"
    if part in ("all", "tuning"):
        ms = [f"PRL_m{m}_b{b}" for m in [0.0, 0.05, 0.1, 0.2] for b in [0.25, 0.5, 1.0]]
        ms += [f"PRL_run{h}" for h in [0, 1, 3, 4]]
        cases = [dict(profile=p, params=ARCHETYPES[p], Qbar=QBAR_BASE, RV=RV, seed=r, methods=["OPT"] + ms)
                 for p in PROFILES for RV in RVS for r in range(3)]
        run_grid(cases, "results/G_prl_tuning.csv", processes=procs(), chunks=4)
    if part in ("all", "pattern"):
        cases = []
        for p in PROFILES:
            true = weekly_profile(ARCHETYPES[p], QBAR_BASE)
            errs = {"exact": true, "late 1 h": np.roll(true, 4), "late 2 h": np.roll(true, 8),
                    "early 1 h": np.roll(true, -4), "early 2 h": np.roll(true, -8),
                    "peaks -20%": 0.8 * true + 0.2 * QBAR_BASE,
                    "peaks +20%": np.maximum(1.2 * true - 0.2 * QBAR_BASE, 0)}
            other = "Mixed urban" if p != "Mixed urban" else "Conventional residential"
            errs["other archetype"] = weekly_profile(ARCHETYPES[other], QBAR_BASE)
            for lab, exp in errs.items():
                for RV in RVS:
                    for r in range(3):
                        cases.append(dict(profile=p, pattern_error=lab, params=ARCHETYPES[p], expected=exp,
                                          Qbar=QBAR_BASE, RV=RV, seed=r,
                                          methods=["OPT", "PRL"] + (["TRI"] if lab == "exact" else [])))
        run_grid(cases, "results/G_pattern_error.csv", processes=procs(), chunks=4)
    if part in ("all", "mpc"):
        mpcs = [f"MPC_s{s}_h24_d1" for s in [0.0, 0.1, 0.2]] + ["MPC_s0.1_h48_d4"]
        cases = [dict(profile="Conventional residential", params=BASE_RESIDENTIAL, Qbar=QBAR_BASE, RV=RV,
                      seed=r, methods=["OPT", "PRL", "TRI"] + mpcs) for RV in [0.1, 0.15, 0.2, 0.3, 0.5] for r in range(2)]
        run_grid(cases, "results/G_mpc.csv", processes=procs(), chunks=1)
    if part in ("all", "month"):
        cases = [dict(profile=p, params=ARCHETYPES[p], Qbar=QBAR_BASE, RV=RV, seed=r, n_weeks=4,
                      methods=WITH_MPC)
                 for p in ["Conventional residential", "Commercial / offices", "Tourism / hospitality"]
                 for RV in [0.1, 0.2, 0.3, 0.5, 1.0] for r in range(3)]
        run_grid(cases, "results/G_month.csv", processes=procs(), chunks=1)
    if part in ("all", "noise"):
        cases = [dict(profile=p, params=ARCHETYPES[p], Qbar=QBAR_BASE, RV=RV, seed=r, real_sigma=sig,
                      noise=sig, methods=WITH_MPC)
                 for p in PROFILES for sig in [0.05, 0.10, 0.20] for RV in RVS for r in range(3)]
        run_grid(cases, "results/G_noise.csv", processes=procs(), chunks=2)
    if part in ("all", "switching"):
        ms = ["OPT", "PRL", "PRLbasic", "PRL_run0", "PRL_runlag2", "PRL_ls0", "PRL_rd0", "PRL_rc0", "PRL_rcap1", "PRL_lh3", "PRL_b0.25", "PRL_rd0.6"]
        cases = [dict(profile=p, params=ARCHETYPES[p], Qbar=QBAR_BASE, RV=RV, seed=r, methods=ms)
                 for p in PROFILES for RV in RVS for r in range(3)]
        run_grid(cases, "results/G_switching.csv", processes=procs(), chunks=4)
    if part in ("all", "triangle"):
        ms = ["OPT", "TRI", "TRI_nodiag", "TRI_nosense", "TRI_nodelay", "TRI_nocrit", "TRI_critold", "TRI_notrans", "TRI_mpK", "TRI_nocap",
              "TRI_run0", "TRI_basic"]
        ms += [f"TRI_so{x}" for x in [0.2, 0.4]] + [f"TRI_rf{x}" for x in [2, 4]] + [f"TRI_sp{x}" for x in [0.1, 0.4]]
        ms += [f"TRI_du{x}" for x in [0.25, 1]] + [f"TRI_cr{x}" for x in [0.3, 1]]
        ms += ["TRI_dl0.02", "TRI_dlh0.02"]                    # delays as a level change
        cases = [dict(profile=p, params=ARCHETYPES[p], Qbar=QBAR_BASE, RV=RV, seed=r, methods=ms)
                 for p in PROFILES for RV in RVS for r in range(3)]
        run_grid(cases, "results/G_tri.csv", processes=procs(), chunks=4)

if __name__ == "__main__":
    main()
