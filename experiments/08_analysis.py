"""Analysis, figures and key numbers for the manuscript."""
import sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

sys.path.insert(0, ".")
from wdsbench.system import make_tariff, DT_H
from wdsbench.scenarios import SEASON_WEEKS
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, ARCHETYPES, modify, descriptors
from experiments.common import SHAPE_VARIANTS, RV_GRID

R = "results/"; F = "figures/"
KEY = {}

# palette (validated reference categorical palette, fixed slot per method)
COL = {"OPT": "#2a78d6", "MPC": "#eb6834", "DDQN": "#1baf7a", "TL": "#eda100",
       "TV": "#e87ba4", "TF": "#008300", "TF50": "#6250d6"}
MK = {"OPT": "o", "MPC": "s", "DDQN": "^", "TL": "D", "TV": "v", "TF": "x", "TF50": "+"}
LS = {"OPT": "-", "MPC": "--", "DDQN": "-.", "TL": "-", "TV": "--", "TF": ":", "TF50": ":"}
LABEL = {"OPT": "OPT (perfect-information optimum)", "MPC": "MPC (rolling optimisation, forecasts)",
         "DDQN": "Double DQN", "TL": "Triangles, linear levels (TL)",
         "TV": "Triangles, variable levels (TV)", "TF": "Triangles, fixed levels (TF)",
         "TF50": "TF with high start level (TF50)"}
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 7.5, "axes.titlesize": 9,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "lines.linewidth": 1.6,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})


def eta(df):
    return (df.C_RT - df.cost_adj) / (df.C_RT - df.C_LB)


def rv_req(sub, q=0.9, col="eta"):
    """Smallest RV at which the mean normalised saving reaches q x its plateau (RV = 2)."""
    sub = feasible_rv(sub)
    g = sub.groupby("RV")[col].mean().sort_index()
    top = g.iloc[-1]
    if top <= 0:
        return np.nan
    rel = g / top
    xs, ys = g.index.values, rel.values
    for i in range(len(xs)):
        if ys[i] >= q:
            if i == 0:
                return xs[0]
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            return float(x0 + (q - y0) * (x1 - x0) / (y1 - y0))
    return np.nan


def feasible_rv(sub):
    """keep only RV values at which every realisation is feasible (no unmet demand)"""
    ok = sub.groupby("RV").unmet_m3.max()
    return sub[sub.RV.isin(ok[ok <= 1e-6].index)]


def rv_pk(sub, thr=0.005):
    """Smallest RV at which the (mean) share of energy drawn in peak periods falls to <= thr
    (linear interpolation on the RV grid): the storage needed to remove peak-tariff pumping."""
    sub = feasible_rv(sub)
    g = sub.groupby("RV").peak_energy_share.mean().sort_index()
    xs, ys = g.index.values, g.values
    for i in range(len(xs)):
        if ys[i] <= thr:
            if i == 0:
                return float(xs[0])
            x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
            return float(x0 + (y0 - thr) * (x1 - x0) / (y0 - y1))
    return np.nan


from wdsbench.storage_theory import sequent_peak
from wdsbench.scenarios import realisation as _real
_TS = make_tariff("summer")


def s_star(params, Qbar, seeds, Qmax=1400.0, sigma=0.05):
    vals = []
    for sd in seeds:
        Dd = _real(weekly_profile(params, Qbar), sigma, sd)
        vals.append(sequent_peak(Dd, _TS.is_peak, Qmax) / (24 * Dd.mean()))
    return float(np.mean(vals))


def save(fig, name):
    fig.savefig(F + name + ".png", bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
B = pd.read_csv(R + "B_storage_sweep.csv"); B["eta"] = eta(B)
BP = pd.read_csv(R + "B_rule_phase.csv"); BP["eta"] = eta(BP)
CC = pd.read_csv(R + "C_shape_controlled.csv"); CC["eta"] = eta(CC)
CA = pd.read_csv(R + "C_shape_archetypes.csv"); CA["eta"] = eta(CA)
CR = pd.read_csv(R + "C_shape_random.csv"); CR["eta"] = eta(CR)
D = pd.read_csv(R + "D_pcr.csv"); D["eta"] = eta(D)
E = pd.read_csv(R + "E_tariff.csv")
FM = pd.read_csv(R + "F_mpc.csv"); FMo = pd.read_csv(R + "F_month.csv"); F15 = pd.read_csv(R + "F_ctrl15.csv")
G = pd.read_csv(R + "G_epanet_validation.csv")
V = json.load(open(R + "verify_summary.json"))
KEY["verify"] = V

# ---------------------------------------------------------------------------
# Fig 1 - demand variants
# ---------------------------------------------------------------------------
tar = make_tariff("summer")
t = np.arange(672) * DT_H
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.2), sharex=False)
panels = [("amplitude", "Peak amplitude factor"), ("timing", "Evening-peak shift (h)"),
          ("spread", "Spread factor σ"), ("skewness", "Skewness α")]
blues = ["#cde2fb", "#9ec5f4", "#6ea8ec", "#2a78d6", "#1b5aa6", "#0d3b70"]
for ax, (fac, title) in zip(axs.flat[:4], panels):
    vs = [(lv, kw) for f, lv, kw in SHAPE_VARIANTS if f == fac]
    for i, (lv, kw) in enumerate(vs):
        Dw = weekly_profile(modify(BASE_RESIDENTIAL, **kw), 500.0)
        c = blues[int(round(i * (len(blues) - 1) / max(len(vs) - 1, 1)))]
        ax.plot(t[:96] , Dw[:96], color=c, lw=1.3, label=str(lv))
    pk = tar.is_peak[:96]
    ax.axvspan(17, 23, color="#e34948", alpha=0.08, lw=0)
    ax.set_title(title); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
    ax.legend(ncol=2, frameon=False, fontsize=6.5, handlelength=1.2)
ax = axs.flat[4]
for name, P in ARCHETYPES.items():
    Dw = weekly_profile(P, 500.0)
    ax.plot(t[:96], Dw[:96], lw=1.0, label=name)
ax.axvspan(17, 23, color="#e34948", alpha=0.08, lw=0)
ax.set_title("Archetypes (Sunday)"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=1)
ax = axs.flat[5]
Dw = weekly_profile(BASE_RESIDENTIAL, 500.0)
ax.plot(t / 24, Dw, color="#2a78d6", lw=0.9)
for d in range(7):
    if tar.is_peak[d * 96: (d + 1) * 96].any():
        ax.axvspan(d + 17 / 24, d + 23 / 24, color="#e34948", alpha=0.12, lw=0)
ax.set_title("Base week (Sun–Sat), summer peaks shaded"); ax.set_xlabel("day")
for a in axs.flat[:5]:
    a.set_xlabel("hour of day")
for a in axs.flat:
    a.set_ylabel("demand (m³/h)")
fig.tight_layout()
save(fig, "fig01_demand_variants")

# ---------------------------------------------------------------------------
# Fig 2 - example week trajectories
# ---------------------------------------------------------------------------
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy
scn = make_scenario(realisation(weekly_profile(BASE_RESIDENTIAL, 500.0), 0.05, 0), 0.2)
fig, axs = plt.subplots(4, 1, figsize=(7.2, 6.2), sharex=True)
for ax, m in zip(axs, ["TF", "TV", "TL", "OPT"]):
    r, tr = simulate(scn, make_policy(m), method=m, record=True)
    lvl = (tr["V"][:-1] - scn.reservoir.Vmin) / scn.reservoir.V_usable
    for d in range(7):
        if tar.is_peak[d * 96: (d + 1) * 96].any():
            ax.axvspan(d * 24 + 17, d * 24 + 23, color="#e34948", alpha=0.10, lw=0)
    ax.plot(t, lvl, color=COL[m], lw=1.2)
    ax2 = ax.twinx() if False else None
    ax.fill_between(t, 0, tr["k"] / 3 * 0.25, step="post", color="#52514e", alpha=0.35, lw=0)
    ax.set_ylim(0, 1.02); ax.set_ylabel("level (–)")
    ax.set_title(f"{LABEL[m]}: cost {r.cost_adj:,.0f} NIS/week, {r.pump_starts} pump starts", loc="left")
axs[-1].set_xlabel("hour of week (Sunday 00:00 = 0)"); axs[-1].set_xticks(range(0, 169, 24))
fig.text(0.01, 0.005, "Grey band: number of pumps running (0–3, scaled); red shading: peak tariff.", fontsize=7)
fig.tight_layout()
save(fig, "fig02_example_week")

# ---------------------------------------------------------------------------
# Fig 3 - storage sweep (cost and normalised saving)
# ---------------------------------------------------------------------------
methods = ["OPT", "MPC", "DDQN", "TL", "TV", "TF"]
agg = B.groupby(["method", "RV"]).agg(cost=("cost_adj", "mean"), eta=("eta", "mean"),
                                      starts=("pump_starts", "mean")).reset_index()
# rule-based: use the 35-realisation set (5 + 30) for mean and spread
rules = pd.concat([B[B.method.isin(["TF", "TF50", "TV", "TL"])], BP[BP.method.isin(["TF", "TF50", "TV", "TL"])]])
rq = rules.groupby(["method", "RV"]).agg(cost=("cost_adj", "mean"), q10=("cost_adj", lambda x: x.quantile(.1)),
                                         q90=("cost_adj", lambda x: x.quantile(.9)), eta=("eta", "mean"),
                                         n=("cost_adj", "size")).reset_index()
lb = B[B.method == "OPT"].groupby("RV")[["C_LB_RV", "C_RT", "C_LB"]].mean()
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.9))
ax = axs[0]
for m in methods:
    if m in ["TF", "TV", "TL"]:
        s_ = rq[rq.method == m]
        ax.fill_between(s_.RV, s_.q10 / 1000, s_.q90 / 1000, color=COL[m], alpha=0.12, lw=0)
    else:
        s_ = agg[agg.method == m]
    ax.plot(s_.RV, s_.cost / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
ax.plot(lb.index, lb.C_LB_RV / 1000, color="#0b0b0b", lw=1.0, ls=(0, (1, 1)), label="bound")
ax.axhline(lb.C_RT.mean() / 1000, color="#898781", lw=0.8, ls="--")
ax.set_xscale("log"); ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("weekly energy cost (10³ NIS)")
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.legend(frameon=False, ncol=2, fontsize=6, loc="upper right")
ax.set_title("(a) cost vs storage", loc="left")
# (b) decomposition of OPT cost above the lower bound
ob = B[B.method == "OPT"].copy()
p_off = make_tariff("summer").price.min(); p_pk = make_tariff("summer").price.max()
e_min = 183.4 / 500.0
ob["peak_premium"] = (p_pk - p_off) * ob.energy_kWh * ob.peak_energy_share
ob["eff_premium"] = p_off * (ob.energy_kWh - e_min * ob.pumped_m3)
ob["other"] = (ob.cost_adj - ob.C_LB) - ob.peak_premium - ob.eff_premium
dec = ob.groupby("RV")[["peak_premium", "eff_premium", "other"]].mean()
ax = axs[1]
ax.stackplot(dec.index, dec.peak_premium / 1000, dec.eff_premium / 1000,
             colors=["#e34948", "#eda100"], labels=["peak-tariff premium", "pump-efficiency premium"], alpha=0.85)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("OPT cost above $C_{LB}$ (10³ NIS)")
ax.axvline(B.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=6); ax.set_title("(b) what storage buys (OPT)", loc="left")
KEY["B_decomposition"] = dec.round(1).to_dict()
ax = axs[2]
o = agg[agg.method == "OPT"].set_index("RV")
dV = np.diff(o.index.values) * 24 * 500.0
mv = -np.diff(o.cost.values) / dV          # NIS per m3 usable storage per week
mid = np.sqrt(o.index.values[1:] * o.index.values[:-1])
ax.plot(mid, mv, "o-", color=COL["OPT"], ms=3, lw=1.4)
ax.set_xscale("log"); ax.set_xlabel("$R_V$ (days)")
ax.set_ylabel("marginal saving (NIS/m³/week)")
ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.axvline(B.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
ax.text(B.Dpk_max_days.mean() * 1.07, mv.max() * 0.92, "$D_{pk}$", fontsize=8)
ax.set_title("(c) marginal value (OPT)", loc="left")
fig.tight_layout()
save(fig, "fig03_storage_sweep")

KEY["B"] = {
    "Dpk_max_days": float(B.Dpk_max_days.mean()), "phi_peak": float(B.phi_peak.mean()), "PAR": float(B.PAR.mean()),
    "C_RT": float(lb.C_RT.mean()), "C_LB": float(lb.C_LB.mean()),
    "OPT_cost": o.cost.round(1).to_dict(), "OPT_eta": o.eta.round(4).to_dict(),
    "RV90_OPT": rv_req(B[B.method == "OPT"]), "RV95_OPT": rv_req(B[B.method == "OPT"], 0.95),
    "RVpk_OPT": rv_pk(B[B.method == "OPT"]), "S_star": s_star(BASE_RESIDENTIAL, 500.0, range(5)),
    "marginal_NIS_per_m3_week": dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(o.index[:-1], o.index[1:])], mv.round(3))),
    "eta_bound": ((lb.C_RT - lb.C_LB_RV) / (lb.C_RT - lb.C_LB)).round(4).to_dict(),
}
tab = agg.pivot(index="RV", columns="method", values="cost")
rtab = rq.pivot(index="RV", columns="method", values="cost")
for m in ["TF", "TF50", "TV", "TL"]:
    tab[m] = rtab[m]
gap = (tab.div(tab["OPT"], axis=0) - 1) * 100
KEY["B"]["gap_to_OPT_pct"] = gap.round(1).to_dict()
KEY["B"]["starts"] = agg.pivot(index="RV", columns="method", values="starts").round(1).to_dict()
KEY["B"]["rule_cost_q10_q90"] = {m: {str(r.RV): [round(r.q10), round(r.q90)] for r in rq[rq.method == m].itertuples()}
                                 for m in ["TF", "TV", "TL"]}
KEY["B"]["protection_low_per_week"] = (B.groupby("method").overrides_low.sum() / B.groupby("method").size()).round(1).to_dict()
tab.round(0).to_csv(R + "T_storage_sweep_costs.csv")
gap.round(2).to_csv(R + "T_storage_sweep_gap.csv")

# ---------------------------------------------------------------------------
# Fig 4 - shape effects: normalised OPT saving vs RV per factor + RV90
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(2, 2, figsize=(7.2, 5.0))
shape_rows = []
for ax, (fac, title) in zip(axs.flat, panels):
    sub = CC[(CC.factor == fac) & (CC.method == "OPT")]
    levels = sorted(sub.level.unique())
    for i, lv in enumerate(levels):
        s = sub[sub.level == lv]
        g = s.groupby("RV").eta.mean()
        c = blues[int(round(i * (len(blues) - 1) / max(len(levels) - 1, 1)))]
        ax.plot(g.index, g.values, color=c, marker="o", ms=2.5, lw=1.2, label=f"{lv:g}")
        rv90 = rv_req(s)
        kw_ = [k_ for f_, l_, k_ in SHAPE_VARIANTS if f_ == fac and l_ == lv][0]
        shape_rows.append(dict(factor=fac, level=lv, RV90=rv90, RV95=rv_req(s, .95), RVpk=rv_pk(s),
                               S_star=s_star(modify(BASE_RESIDENTIAL, **kw_), 500.0, range(5)),
                               Dpk_max=s.Dpk_max_days.mean(), phi=s.phi_peak.mean(), PAR=s.PAR.mean(),
                               eta_015=s[s.RV == 0.15].eta.mean(), eta_03=s[s.RV == 0.3].eta.mean(),
                               C_RT=s.C_RT.mean(), C_LB=s.C_LB.mean(),
                               maxsave=(s.C_RT.mean() - s.C_LB.mean()),
                               opt_cost_015=s[s.RV == 0.15].cost_adj.mean(),
                               opt_cost_2=s[s.RV == 2.0].cost_adj.mean()))
    ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
    ax.set_ylim(-0.05, 1.05); ax.set_title(title, loc="left")
    ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("normalised saving η (OPT)")
    ax.legend(title=None, ncol=2, frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout()
save(fig, "fig04_shape_effects")
SH = pd.DataFrame(shape_rows)
SH.to_csv(R + "T_shape_controlled.csv", index=False)
KEY["C_controlled"] = SH.round(4).to_dict(orient="records")

# ---------------------------------------------------------------------------
# Fig 5 - storage requirement vs peak-window demand descriptor (all profiles)
# ---------------------------------------------------------------------------
from wdsbench.demand import random_params
_rng = np.random.default_rng(7)
RAND_P = [random_params(_rng) for _ in range(150)]
req = []
for prof, s in CR[CR.method == "OPT"].groupby("profile"):
    i = int(prof.split("_")[1])
    req.append(dict(set="random", profile=prof, RVpk=rv_pk(s), RV90=rv_req(s), RV95=rv_req(s, .95),
                    S_star=s_star(RAND_P[i], 500.0, [i]), Dpk_max=s.Dpk_max_days.mean(),
                    phi=s.phi_peak.mean(), PAR=s.PAR.mean(), CV=s.CV.mean(),
                    night=s.night_fraction.mean(), intensity=s.peak_window_intensity.mean()))
for prof, s in CA[CA.method == "OPT"].groupby("profile"):
    req.append(dict(set="archetype", profile=prof, RVpk=rv_pk(s), RV90=rv_req(s), RV95=rv_req(s, .95),
                    S_star=s_star(ARCHETYPES[prof], 500.0, range(5)), Dpk_max=s.Dpk_max_days.mean(),
                    phi=s.phi_peak.mean(), PAR=s.PAR.mean(), CV=s.CV.mean(),
                    night=s.night_fraction.mean(), intensity=s.peak_window_intensity.mean()))
for r_ in shape_rows:
    req.append(dict(set="controlled", profile=f"{r_['factor']}={r_['level']}", RVpk=r_["RVpk"], RV90=r_["RV90"],
                    RV95=r_["RV95"], S_star=r_["S_star"], Dpk_max=r_["Dpk_max"], phi=r_["phi"], PAR=r_["PAR"]))
RQ = pd.DataFrame(req)
RQ.to_csv(R + "T_storage_requirement.csv", index=False)
rr = RQ[RQ.set == "random"].dropna(subset=["RVpk"])
fits = {}
for col in ["S_star", "Dpk_max", "phi", "PAR", "CV", "night"]:
    for tgt in ["RVpk", "RV90"]:
        ok = rr[[col, tgt]].replace([np.inf, -np.inf], np.nan).dropna()
        lr_ = stats.linregress(ok[col], ok[tgt])
        fits[f"{tgt}~{col}"] = dict(spearman=float(stats.spearmanr(ok[col], ok[tgt]).correlation),
                                    r2=float(lr_.rvalue ** 2), slope=float(lr_.slope), intercept=float(lr_.intercept),
                                    n=int(len(ok)))
KEY["C_random_fits"] = fits
allok = RQ.replace([np.inf, -np.inf], np.nan).dropna(subset=["RVpk", "S_star"])
lr = stats.linregress(allok.S_star, allok.RVpk)
KEY["C_requirement_fit"] = dict(slope=float(lr.slope), intercept=float(lr.intercept), r2=float(lr.rvalue ** 2),
                                n=int(len(allok)), mae_days=float(np.abs(allok.RVpk - allok.S_star).mean()),
                                ratio_median=float((allok.RVpk / allok.S_star).median()),
                                ratio_iqr=[float((allok.RVpk / allok.S_star).quantile(.25)),
                                           float((allok.RVpk / allok.S_star).quantile(.75))],
                                RV90_over_RVpk_median=float((allok.RV90 / allok.RVpk).median()))
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
ax = axs[0]
cols_set = {"random": "#9ec5f4", "controlled": "#2a78d6", "archetype": "#eb6834"}
for sname in ["random", "controlled", "archetype"]:
    s_ = allok[allok.set == sname]
    ax.scatter(s_.S_star, s_.RVpk, s=14 if sname != "random" else 9, color=cols_set[sname],
               edgecolor="white", lw=0.4, label=f"{sname} (n={len(s_)})", zorder=3 if sname != "random" else 2)
xx = np.linspace(0, allok.S_star.max() * 1.05, 10)
ax.plot(xx, xx, color="#0b0b0b", lw=0.8, ls=":", label="1:1")
ax.set_xlabel("a-priori storage $S^*$ (days of mean demand)")
ax.set_ylabel("simulated requirement $R_{V,pk}$ (days)")
ax.text(0.04, 0.93, f"R² = {lr.rvalue**2:.2f}, slope = {lr.slope:.2f}", transform=ax.transAxes, fontsize=7)
ax.legend(frameon=False, fontsize=6.5, loc="lower right"); ax.set_title("(a) storage to remove peak pumping", loc="left")
ax = axs[1]
names = ["S_star", "Dpk_max", "phi", "PAR", "CV", "night"]
lab = {"S_star": "$S^*$ (sequent peak)", "Dpk_max": "$D_{pk}$", "phi": "peak share φ", "PAR": "PAR", "CV": "CV",
       "night": "night share"}
y = np.arange(len(names))[::-1]
v1 = [fits[f"RVpk~{n}"]["spearman"] for n in names]
v2 = [fits[f"RV90~{n}"]["spearman"] for n in names]
ax.barh(y + 0.18, v1, height=0.34, color="#2a78d6", label="$R_{V,pk}$ (peak pumping removed)")
ax.barh(y - 0.18, v2, height=0.34, color="#eb6834", label="$R_{V,90}$ (90 % of total saving)")
ax.set_yticks(y); ax.set_yticklabels([lab[n] for n in names])
ax.axvline(0, color="#52514e", lw=0.8); ax.set_xlim(-1, 1)
ax.set_xlabel("Spearman ρ (150 random profiles)"); ax.legend(frameon=False, fontsize=6.2, loc="lower left")
ax.set_title("(b) explanatory power of descriptors", loc="left"); ax.grid(axis="y", visible=False)
fig.tight_layout()
save(fig, "fig05_storage_requirement")

# ---------------------------------------------------------------------------
# Fig 6 - pumping capacity interaction
# ---------------------------------------------------------------------------
Dok = D.copy()
Dok["infeasible"] = Dok.unmet_m3 > 1e-6
inf_tab = Dok[Dok.method == "OPT"].groupby(["profile", "PCR_nom", "RV"]).infeasible.mean().reset_index()
KEY["D_infeasible"] = inf_tab[inf_tab.infeasible > 0].groupby(["profile", "PCR_nom"]).RV.max().to_dict()
KEY["D_infeasible"] = {f"{k[0]}|{k[1]}": float(v) for k, v in KEY["D_infeasible"].items()}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axs[0]
pcols = {1.5: "#cde2fb", 2.0: "#9ec5f4", 2.8: "#6ea8ec", 3.5: "#2a78d6", 4.5: "#0d3b70"}
s0 = Dok[(Dok.method == "OPT") & (Dok.profile == "Conventional residential")]
pcr_rows = []
for pcr, s in s0.groupby("PCR_nom"):
    g = s.groupby("RV").agg(eta=("eta", "mean"), inf=("infeasible", "mean"))
    gg = g[g.inf == 0]
    ax.plot(gg.index, gg.eta, color=pcols[pcr], marker="o", ms=2.5, label=f"PCR = {pcr:g}")
for prof, s in Dok[Dok.method == "OPT"].groupby("profile"):
    for pcr, ss in s.groupby("PCR_nom"):
        ok = ss.groupby("RV").infeasible.mean()
        ss2 = ss[ss.RV.isin(ok[ok == 0].index)]
        pcr_rows.append(dict(profile=prof, PCR=pcr, RV90=rv_req(ss2) if len(ss2) else np.nan,
                             RVpk=rv_pk(ss2) if len(ss2) else np.nan,
                             S_star=s_star(ARCHETYPES[prof], 1400.0 / pcr, range(3)),
                             eta_plateau=ss2[ss2.RV == 2.0].eta.mean(),
                             min_feasible_RV=float(ok[ok == 0].index.min()) if (ok == 0).any() else np.nan,
                             Dpk_max=ss.Dpk_max_days.mean()))
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("normalised saving η (OPT)"); ax.legend(frameon=False, fontsize=6.5)
ax.set_title("(a) base profile; infeasible points omitted", loc="left")
PC = pd.DataFrame(pcr_rows); PC.to_csv(R + "T_pcr.csv", index=False)
KEY["D_pcr"] = PC.round(4).to_dict(orient="records")
ax = axs[1]
for i, (prof, s_) in enumerate(PC.groupby("profile")):
    cc = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"][i]
    ok = s_.replace([np.inf], np.nan).dropna(subset=["S_star", "RVpk"])
    ax.plot(ok.S_star, ok.RVpk, color=cc, marker="o", ms=3.5, lw=0.8, label=prof)
    for r_ in ok[ok.PCR <= 2.0].itertuples():
        ax.annotate(f"{r_.PCR:g}", (r_.S_star, r_.RVpk), fontsize=5.5, xytext=(2, -6), textcoords="offset points", color="#52514e")
mx = PC.replace([np.inf], np.nan).S_star.max() * 1.05
ax.plot([0, mx], [0, mx], color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlabel("a-priori storage $S^*(Q_{max})$ (days)"); ax.set_ylabel("$R_{V,pk}$ (days)")
ax.legend(frameon=False, fontsize=6); ax.set_title("(b) capacity enters through $S^*$ (labels: PCR ≤ 2)", loc="left")
okp = PC.replace([np.inf], np.nan).dropna(subset=["S_star", "RVpk"])
lr6 = stats.linregress(okp.S_star, okp.RVpk)
KEY["D_fit"] = dict(r2=float(lr6.rvalue ** 2), slope=float(lr6.slope), intercept=float(lr6.intercept), n=int(len(okp)))
fig.tight_layout()
save(fig, "fig06_pcr")

# ---------------------------------------------------------------------------
# Fig 7 - tariff dependence and annual value
# ---------------------------------------------------------------------------
E["eta"] = np.where(E.C_RT - E.C_LB > 1e-6, (E.C_RT - E.cost_adj) / (E.C_RT - E.C_LB), np.nan)
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axs[0]
rat = E[E.tariff_case.str.startswith("ratio")].copy()
rcol = {1.0: "#cde2fb", 1.5: "#9ec5f4", 2.0: "#6ea8ec", 3.0: "#2a78d6", 4.0: "#1b5aa6", 6.0: "#0d3b70"}
tariff_rows = []
for ratio, s in rat.groupby("ratio"):
    o_ = s[s.method == "OPT"].groupby("RV").cost_adj.mean()
    tf_ = s[s.method == "TL"].groupby("RV").cost_adj.mean()
    save_pct = (1 - o_ / o_.iloc[0]) * 100        # saving relative to OPT at the smallest storage
    ax.plot(o_.index, (o_.iloc[0] - o_) / 1000, color=rcol[ratio], marker="o", ms=2.5, label=f"{ratio:g}")
    tariff_rows.append(dict(ratio=ratio, opt_cost_min=float(o_.iloc[0]), opt_cost_RV03=float(o_.loc[0.3]),
                            opt_cost_RV2=float(o_.iloc[-1]), TL_cost_RV03=float(tf_.loc[0.3]),
                            TL_gap_RV03=float(tf_.loc[0.3] / o_.loc[0.3] - 1),
                            RV90=rv_req(s[s.method == "OPT"].assign(eta=lambda d: (d.cost_adj.max() - d.cost_adj)))))
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("OPT weekly saving vs $R_V$=0.05 (10³ NIS)")
ax.legend(title="peak/off-peak price ratio", frameon=False, fontsize=6.5, title_fontsize=6.5, ncol=2)
ax.set_title("(a) value of storage vs tariff spread", loc="left")
KEY["E_ratio"] = tariff_rows
# seasonal annualisation
ax = axs[1]
seas = E[E.tariff_case.isin(["summer", "winter", "transition", "flat (summer mean)"])]
ann = {}
for m in ["OPT", "TL", "TV", "TF"]:
    tot = 0
    for sname, w in SEASON_WEEKS.items():
        c_ = seas[(seas.tariff_case == sname) & (seas.method == m)].groupby("RV").cost_adj.mean()
        tot = tot + c_ * w
    ann[m] = tot
ANN = pd.DataFrame(ann)
for m in ["OPT", "TL", "TV", "TF"]:
    ax.plot(ANN.index, ANN[m] / 1e6, color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("annual energy cost (10⁶ NIS)")
ax.legend(frameon=False, fontsize=6.5); ax.set_title("(b) annual cost, IEC 2023 seasons", loc="left")
fig.tight_layout()
save(fig, "fig07_tariff")
ANN.round(0).to_csv(R + "T_annual_cost.csv")
o_ann = ANN["OPT"]
dVa = np.diff(o_ann.index.values) * 24 * 500.0
KEY["E_annual"] = {"cost": ANN.round(0).to_dict(),
                   "marginal_NIS_per_m3_year": dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(o_ann.index[:-1], o_ann.index[1:])],
                                                        (-np.diff(o_ann.values) / dVa).round(2)))}
season_tab = seas.groupby(["tariff_case", "method", "RV"]).cost_adj.mean().unstack(1)
season_tab.round(0).to_csv(R + "T_season_costs.csv")
KEY["E_season_RV03"] = seas[seas.RV == 0.3].groupby(["tariff_case", "method"]).cost_adj.mean().round(0).unstack().to_dict()
KEY["E_season_RV005"] = seas[seas.RV == 0.05].groupby(["tariff_case", "method"]).cost_adj.mean().round(0).unstack().to_dict()

# ---------------------------------------------------------------------------
# Fig 8 - value of control sophistication across shapes, archetypes, random
# ---------------------------------------------------------------------------
allc = pd.concat([CC.assign(set="controlled"), CA.assign(set="archetype"), CR.assign(set="random")])
optc = allc[allc.method == "OPT"][["profile", "RV", "seed", "set", "cost_adj", "unmet_m3"]].rename(
    columns={"cost_adj": "opt", "unmet_m3": "opt_unmet"})
mg0 = allc.merge(optc, on=["profile", "RV", "seed", "set"])
feas = mg0[mg0.opt_unmet <= 1e-6]
KEY["n_scenarios_total"] = int(len(optc)); KEY["n_scenarios_infeasible"] = int((optc.opt_unmet > 1e-6).sum())
KEY["failure_rate_pct"] = (feas.groupby("method").unmet_m3.apply(lambda x: (x > 1e-6).mean()) * 100).round(2).to_dict()
KEY["failure_rate_pct_by_RV"] = {m: v for m, v in (feas.groupby(["method", "RV"]).unmet_m3.apply(
    lambda x: (x > 1e-6).mean()) * 100).round(2).unstack(1).to_dict(orient="index").items()}
mg = feas[feas.unmet_m3 <= 1e-6].copy()
mg["gap"] = (mg.cost_adj / mg.opt - 1) * 100
gt = mg[mg.method != "OPT"].groupby(["method", "RV"]).gap.median().unstack(0)
gq = mg[mg.method != "OPT"].groupby(["method", "RV"]).gap.quantile(0.9).unstack(0)
gt.round(2).to_csv(R + "T_gap_median.csv")
KEY["gap_median_all_profiles"] = gt.round(2).to_dict()
KEY["gap_p90_all_profiles"] = gq.round(2).to_dict()
# DDQN generalisation: random held-out vs controlled/archetype
dd = mg[mg.method == "DDQN"].groupby(["set"]).gap.describe(percentiles=[.5, .9])
KEY["DDQN_gap_by_set"] = dd.round(2).to_dict()
KEY["DDQN_gap_by_set_RVle15"] = mg[(mg.method == "DDQN") & (mg.RV <= 1.5)].groupby("set").gap.median().round(2).to_dict()
KEY["starts_median"] = mg.groupby(["method"]).pump_starts.median().to_dict()
KEY["protection_low_mean"] = mg.groupby(["method"]).overrides_low.mean().round(1).to_dict()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axs[0]
for m in ["MPC", "DDQN", "TL", "TV", "TF"]:
    if m in gt:
        ax.plot(gt.index, gt[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_yscale("symlog", linthresh=1, linscale=0.5); ax.set_yticks([0, 1, 3, 10, 30, 100]); ax.set_yticklabels(["0", "1", "3", "10", "30", "100"])
ax.set_ylim(0, 250); ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("median cost above OPT (%)")
ax.legend(frameon=False, fontsize=6.5, ncol=2); ax.set_title("(a) gap to the optimum, 180 profiles", loc="left")
ax = axs[1]
st = mg.groupby(["method", "RV"]).pump_starts.median().unstack(0)
for m in ["OPT", "MPC", "DDQN", "TL", "TV", "TF"]:
    ax.plot(st.index, st[m] / 7, color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_yscale("log"); ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("pump starts per day (median)")
ax.legend(frameon=False, fontsize=6.5, ncol=2); ax.set_title("(b) switching burden", loc="left")
fig.tight_layout()
save(fig, "fig08_control_value")

# archetype table at RV = 0.15 and 0.3
arch = CA.groupby(["profile", "method", "RV"]).agg(cost=("cost_adj", "mean"), eta=("eta", "mean")).reset_index()
atab = []
for prof, s in CA[CA.method == "OPT"].groupby("profile"):
    row = dict(profile=prof, Dpk_max=s.Dpk_max_days.mean(), phi=s.phi_peak.mean(), PAR=s.PAR.mean(),
               RV90=rv_req(s), C_RT=s.C_RT.mean(), C_LB=s.C_LB.mean())
    for m in ["OPT", "MPC", "DDQN", "TL", "TV", "TF"]:
        for RVx in [0.15, 0.3]:
            row[f"{m}_{RVx}"] = arch[(arch.profile == prof) & (arch.method == m) & (arch.RV == RVx)].cost.values[0]
    atab.append(row)
AT = pd.DataFrame(atab); AT.to_csv(R + "T_archetypes.csv", index=False)
KEY["archetypes"] = AT.round(3).to_dict(orient="records")

# ---------------------------------------------------------------------------
# Fig 9 - EPANET validation
# ---------------------------------------------------------------------------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.1))
ax = axs[0]
for m in ["OPT", "MPC", "TL", "TV", "TF"]:
    s = G[G.method == m]
    ax.scatter(s.agg_cost_adj / 1000, s.epanet_cost_adj / 1000, s=16, color=COL[m], marker=MK[m], label=m,
               edgecolor="white" if MK[m] not in "x+" else None, lw=0.4)
lim = [G[["agg_cost_adj", "epanet_cost_adj"]].min().min() / 1000 * 0.95, G[["agg_cost_adj", "epanet_cost_adj"]].max().max() / 1000 * 1.03]
ax.plot(lim, lim, color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("aggregated model (10³ NIS/week)"); ax.set_ylabel("EPANET co-simulation (10³ NIS/week)")
ax.legend(frameon=False, fontsize=6.5); ax.set_title("(a) weekly cost, modified Net1", loc="left")
ax = axs[1]
gg = G.groupby(["RV", "method"]).epanet_cost_adj.mean().unstack()
for m in ["OPT", "MPC", "TL", "TV", "TF"]:
    ax.plot(gg.index, gg[m] / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, label=m)
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("EPANET weekly cost (10³ NIS)")
ax.legend(frameon=False, fontsize=6.5); ax.set_title("(b) EPANET cost vs storage", loc="left")
fig.tight_layout()
save(fig, "fig09_epanet")
# rank preservation per case
taus = []
for (RV, seed), s in G.groupby(["RV", "seed"]):
    taus.append(stats.kendalltau(s.agg_cost_adj, s.epanet_cost_adj).correlation)
ch = pd.read_csv(R + "G_station_characterisation.csv")
KEY["G"] = dict(mean_abs_rel_err=float(G.rel_err.abs().mean()), max_abs_rel_err=float(G.rel_err.abs().max()),
                by_method=G.groupby("method").rel_err.agg(["mean", lambda x: x.abs().max()]).round(4).to_dict(),
                kendall_tau_mean=float(np.mean(taus)), kendall_tau_min=float(np.min(taus)),
                n_cases=int(len(G)), neg_pressure_steps=int(G.neg_p_steps.sum()),
                min_pressure=float(G.min_pressure_m.min()),
                station=json.load(open(R + "G_station.json")),
                flow_range_by_k=ch.groupby("k").Q_m3h.agg(["min", "max"]).round(1).to_dict(),
                epanet_cost=gg.round(0).to_dict(),
                opt_saving_vs_TF=float(((gg["TF"] - gg["OPT"]) / gg["TF"]).mean()),
                opt_saving_vs_TL=float(((gg["TL"] - gg["OPT"]) / gg["TL"]).mean()))

# ---------------------------------------------------------------------------
# Fig 10 - information, horizon and time resolution
# ---------------------------------------------------------------------------
FM_ = FM.copy()
opt_ = FM_[FM_.method == "OPT"][["RV", "seed", "cost_adj"]].rename(columns={"cost_adj": "opt"})
FM_ = FM_.merge(opt_, on=["RV", "seed"])
FM_["gap"] = (FM_.cost_adj / FM_.opt - 1) * 100
mp = FM_[FM_.method != "OPT"].copy()
mp["sigma"] = mp.method.str.extract(r"_s([0-9.]+)_").astype(float)
mp["H"] = mp.method.str.extract(r"_h(\d+)").astype(int)
mtab = mp.groupby(["H", "sigma", "RV"]).gap.mean().unstack(2)
mtab.round(2).to_csv(R + "T_mpc.csv")
KEY["F_mpc_gap"] = {f"H{h}_s{s}": v for (h, s), v in mp.groupby(["H", "sigma"]).gap.mean().round(2).items()}
KEY["F_mpc_gap_by_RV"] = {str(k): v for k, v in mtab.round(2).to_dict(orient="index").items()}
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
for H, ls in [(24, "--"), (48, "-")]:
    s = mp[mp.H == H].groupby("sigma").gap.mean()
    ax.plot(s.index * 100, s.values, ls=ls, color=COL["MPC"], marker="s", ms=3.5, label=f"horizon {H} h")
ax.set_xlabel("forecast error σ (%)"); ax.set_ylabel("mean cost above OPT (%)")
ax.legend(frameon=False, fontsize=6.5, handlelength=3.5); ax.set_title("(a) MPC: forecast error and horizon", loc="left")
ax = axs[1]
f15 = F15.groupby(["method", "RV"]).cost_adj.mean().unstack(0)
ax.plot(f15.index, (f15["OPT1h"] / f15["OPT"] - 1) * 100, color=COL["OPT"], marker="o", ms=3)
ax.set_xscale("log"); ax.set_xticks([0.05, 0.1, 0.2, 0.5, 1, 2]); ax.set_xticklabels(["0.05", "0.1", "0.2", "0.5", "1", "2"])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("hourly vs 15-min decisions (%)")
ax.set_title("(b) cost of hourly decision interval (OPT)", loc="left")
fig.tight_layout()
save(fig, "fig10_robustness")
KEY["F_ctrl15_pct"] = ((f15["OPT1h"] / f15["OPT"] - 1) * 100).round(2).to_dict()
mo = FMo.groupby(["profile", "RV", "method"]).cost_adj.mean().unstack(2) / 4
KEY["F_month_weekly_equiv"] = {f"{p}|{r}": v for (p, r), v in mo.round(0).to_dict(orient="index").items()}
# compare 28-day OPT per week vs one-week OPT for the same profile (archetype set, summer)
cmp_ = []
for prof in mo.index.get_level_values(0).unique():
    for RVx in mo.loc[prof].index:
        w = CA[(CA.profile == prof) & (CA.method == "OPT") & (CA.RV == RVx)].cost_adj.mean()
        cmp_.append(dict(profile=prof, RV=RVx, month_per_week=mo.loc[(prof, RVx), "OPT"], week=w,
                         diff_pct=(mo.loc[(prof, RVx), "OPT"] / w - 1) * 100,
                         TL_gap_month=(mo.loc[(prof, RVx), "TL"] / mo.loc[(prof, RVx), "OPT"] - 1) * 100,
                         MPC_gap_month=(mo.loc[(prof, RVx), "MPC"] / mo.loc[(prof, RVx), "OPT"] - 1) * 100))
KEY["F_month_vs_week"] = pd.DataFrame(cmp_).round(2).to_dict(orient="records")

# DDQN training curve
h = np.load(R + "ddqn_training_returns.npy")
fig, ax = plt.subplots(figsize=(3.5, 2.4))
ax.plot(np.arange(len(h)), h, color="#9ec5f4", lw=0.4)
ax.plot(np.arange(len(h)), pd.Series(h).rolling(100, min_periods=1).mean(), color=COL["DDQN"], lw=1.4)
ax.set_xlabel("training episode (one week each)"); ax.set_ylabel("episode return (–)")
fig.tight_layout(); save(fig, "figS1_ddqn_training")

json.dump(KEY, open(R + "key_numbers.json", "w"), indent=1, default=float)
print("done")
