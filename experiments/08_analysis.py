"""Analysis, figures and key numbers (results/key_numbers.json) for the manuscript."""
import sys, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from wdsbench.system import make_tariff, DT_H, IEC_2023_PEAK_HOURS, day_type, REFERENCE_STATION
from wdsbench.scenarios import SEASON_WEEKS, make_scenario, realisation
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, ARCHETYPES, modify
from wdsbench.storage_theory import analytic_peak_volumes, sequent_peak
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy
from wdsbench.controllers import peak_ready_curve
from wdsbench.sgd_fit import fit_sgd
from experiments.common import SHAPE_VARIANTS, RV_GRID, QBAR_BASE, random_set

R, F = "results/", "figures/"
KEY = {}
COL = {"OPT": "#2a78d6", "PRL": "#eb6834", "MPC": "#1baf7a", "LC": "#008300", "PRLobs": "#e87ba4"}
MK = {"OPT": "o", "PRL": "s", "MPC": "^", "LC": "x", "PRLobs": "D"}
LS = {"OPT": "-", "PRL": "-", "MPC": "--", "LC": ":", "PRLobs": "-."}
BLUES = ["#cde2fb", "#9ec5f4", "#6ea8ec", "#2a78d6", "#1b5aa6", "#0d3b70"]
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7, "axes.titlesize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "lines.linewidth": 1.5,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
LOGX = dict(ticks=[0.05, 0.1, 0.2, 0.5, 1, 2], labels=["0.05", "0.1", "0.2", "0.5", "1", "2"])
TS = make_tariff("summer")


def logx(ax):
    ax.set_xscale("log"); ax.set_xticks(LOGX["ticks"]); ax.set_xticklabels(LOGX["labels"])
    ax.set_xlabel("usable storage $R_V$ (days of mean demand)")


def save(fig, name):
    fig.savefig(F + name + ".png", bbox_inches="tight"); plt.close(fig)


def eta(df):
    return (df.C_RT - df.cost_adj) / (df.C_RT - df.C_LB)


def feasible(sub):
    ok = sub.groupby("RV").unmet_m3.max()
    return sub[sub.RV.isin(ok[ok <= 1e-6].index)]


def rv_pk(sub, thr=0.005):
    sub = feasible(sub)
    g = sub.groupby("RV").peak_energy_share.mean().sort_index()
    xs, ys = g.index.values, g.values
    for i in range(len(xs)):
        if ys[i] <= thr:
            if i == 0:
                return float(xs[0])
            return float(xs[i - 1] + (ys[i - 1] - thr) * (xs[i] - xs[i - 1]) / (ys[i - 1] - ys[i]))
    return np.nan


def dpk_closed(params):
    return max(analytic_peak_volumes(params, IEC_2023_PEAK_HOURS["summer"], day_type).values())


def s_star(params, Qbar, Qmax=REFERENCE_STATION.Qmax):
    D = weekly_profile(params, Qbar)
    return sequent_peak(D, TS.is_peak, Qmax) / (24 * D.mean())


def gaps(df, ref="OPT"):
    """Excess cost over OPT per scenario; scenarios infeasible for OPT dropped;
    runs with unmet demand counted as failures and excluded from the cost gap."""
    keys = [c for c in ["profile", "RV", "seed", "tariff_case", "PCR_nom", "pattern_error", "noise"] if c in df.columns]
    o = df[df.method == ref][keys + ["cost_adj", "unmet_m3"]].rename(columns={"cost_adj": "opt", "unmet_m3": "opt_unmet"})
    m = df.merge(o, on=keys)
    m = m[m.opt_unmet <= 1e-6].copy()
    m["fail"] = m.unmet_m3 > 1e-6
    m["gap"] = np.where(m.fail, np.nan, (m.cost_adj / m.opt - 1) * 100)
    return m


# ===========================================================================================
B = pd.read_csv(R + "B_storage_sweep.csv"); B["eta"] = eta(B)
CC = pd.read_csv(R + "C_controlled.csv"); CA = pd.read_csv(R + "C_archetypes.csv"); CR = pd.read_csv(R + "C_random.csv")
DR = pd.read_csv(R + "D_real_patterns.csv"); DF = pd.read_csv(R + "D_sgd_fits.csv")
E = pd.read_csv(R + "E_pcr.csv"); E["eta"] = eta(E)
FT = pd.read_csv(R + "F_tariff.csv")
GT = pd.read_csv(R + "G_prl_tuning.csv"); GP = pd.read_csv(R + "G_pattern_error.csv")
GM = pd.read_csv(R + "G_mpc.csv"); GMo = pd.read_csv(R + "G_month.csv"); GN = pd.read_csv(R + "G_noise.csv")
H = pd.read_csv(R + "H_epanet.csv"); HC = pd.read_csv(R + "H_station_characterisation.csv")
KEY["verify"] = json.load(open(R + "A_verify.json"))
st = REFERENCE_STATION
KEY["station"] = {"Q": st.Q, "P": st.P, "e": [round(x, 4) for x in st.e], "Qbar_base": QBAR_BASE,
                  "flow_range_by_k": HC.groupby("k").Q_m3h.agg(["min", "max"]).round(1).to_dict()}

# ---------------------------------------------------------------- Fig 1 synthetic demand
t = np.arange(672) * DT_H
fig, axs = plt.subplots(2, 3, figsize=(7.2, 4.1))
panels = [("amplitude", "(a) peak amplitude factor"), ("timing", "(b) evening-peak shift (h)"),
          ("spread", "(c) spread factor"), ("skewness", "(d) skewness α")]
for ax, (fac, title) in zip(axs.flat[:4], panels):
    vs = [(lv, kw) for f, lv, kw in SHAPE_VARIANTS if f == fac]
    for i, (lv, kw) in enumerate(vs):
        Dw = weekly_profile(modify(BASE_RESIDENTIAL, **kw), QBAR_BASE)
        ax.plot(t[:96], Dw[:96], color=BLUES[int(round(i * 5 / max(len(vs) - 1, 1)))], lw=1.2, label=f"{lv:g}")
    ax.axvspan(17, 23, color="#e34948", alpha=0.08, lw=0)
    ax.set_title(title, loc="left"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
    ax.legend(ncol=2, frameon=False, fontsize=6, handlelength=1.2)
ax = axs.flat[4]
for name, P in ARCHETYPES.items():
    ax.plot(t[:96], weekly_profile(P, QBAR_BASE)[:96], lw=0.9, label=name)
ax.axvspan(17, 23, color="#e34948", alpha=0.08, lw=0)
ax.set_title("(e) archetypes, Sunday", loc="left"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
ax.legend(fontsize=5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
for a in axs.flat[:5]:
    a.set_xlabel("hour"); a.set_ylabel("demand (m³/h)")
axs.flat[5].axis("off")
fig.tight_layout(); save(fig, "fig01_synthetic_demand")

# ---------------------------------------------------------------- Fig 2 real patterns + fits
raw = pd.read_excel("data/published_patterns.xlsx")
fig, axs = plt.subplots(2, 3, figsize=(7.2, 3.9))
for ax, col, (_, fr) in zip(axs.flat, raw.columns[1:], DF.iterrows()):
    y = raw[col].values.astype(float)
    f = fit_sgd(y)
    ax.plot(np.arange(24), y, "o", ms=2.8, color="#52514e", label="observed")
    ax.plot(np.arange(24), f["fit"], color=COL["OPT"], lw=1.4, label="SGD fit")
    ax.axvspan(17, 23, color="#e34948", alpha=0.08, lw=0)
    unit = col.split("(")[1].rstrip(")")
    ax.set_title(f"{col.split()[0]}: {f['n_peaks']} components, R² = {f['r2']:.3f}", loc="left")
    ax.set_xticks([0, 6, 12, 18, 23]); ax.set_ylabel(unit); ax.set_xlabel("hour")
axs.flat[0].legend(frameon=False)
fig.tight_layout(); save(fig, "fig02_real_patterns")
KEY["sgd_fits"] = DF[["pattern", "n_components", "r2", "rmse_pct", "Dpk_closed_form"]].round(4).to_dict(orient="records")

# ---------------------------------------------------------------- Fig 3 example week with PRL curve
pat = weekly_profile(BASE_RESIDENTIAL, QBAR_BASE)
scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
fig, axs = plt.subplots(3, 1, figsize=(7.2, 5.0), sharex=True)
for ax, m in zip(axs, ["LC", "PRL", "OPT"]):
    pol = make_policy(m, pattern=pat)
    r, tr = simulate(scn, pol, method=m, record=True)
    lvl = (tr["V"][:-1] - scn.reservoir.Vmin) / scn.reservoir.V_usable
    for d in range(7):
        if TS.is_peak[d * 96:(d + 1) * 96].any():
            ax.axvspan(d * 24 + 17, d * 24 + 23, color="#e34948", alpha=0.10, lw=0)
    ax.fill_between(t, 0, tr["k"] / 3 * 0.25, step="post", color="#52514e", alpha=0.35, lw=0)
    if m == "PRL":
        ax.plot(t, pol.L[:-1] / scn.reservoir.V_usable, color="#0b0b0b", lw=0.9, ls="--", label="peak-ready curve")
        ax.legend(frameon=False, loc="upper right")
    ax.plot(t, lvl, color=COL[m], lw=1.2)
    ax.set_ylim(0, 1.02); ax.set_ylabel("level (–)")
    lab = {"LC": "Level control (LC)", "PRL": "Peak-Ready Level rule (PRL)", "OPT": "Optimum (OPT)"}[m]
    ax.set_title(f"{lab}: {r.cost_adj:,.0f} NIS/week, {r.pump_starts} pump starts", loc="left")
    KEY.setdefault("example_week", {})[m] = dict(cost=round(r.cost_adj), starts=r.pump_starts)
axs[-1].set_xlabel("hour of week (Sunday 00:00 = 0)"); axs[-1].set_xticks(range(0, 169, 24))
fig.tight_layout(); save(fig, "fig03_example_week")

# ---------------------------------------------------------------- Fig 4 storage sweep
agg = B.groupby(["method", "RV"]).agg(cost=("cost_adj", "mean"), q10=("cost_adj", lambda x: x.quantile(.1)),
                                      q90=("cost_adj", lambda x: x.quantile(.9)), eta=("eta", "mean"),
                                      starts=("pump_starts", "mean"), peak=("peak_energy_share", "mean")).reset_index()
lb = B[B.method == "OPT"].groupby("RV")[["C_LB_RV", "C_RT", "C_LB", "Dpk_max_days"]].mean()
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.8))
ax = axs[0]
for m in ["LC", "PRL", "MPC", "OPT"]:
    s_ = agg[agg.method == m]
    if m == "LC":
        ax.fill_between(s_.RV, s_.q10 / 1000, s_.q90 / 1000, color=COL[m], alpha=0.12, lw=0)
    ax.plot(s_.RV, s_.cost / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=2.8, label=m)
ax.plot(lb.index, lb.C_LB_RV / 1000, color="#0b0b0b", lw=0.9, ls=(0, (1, 1)), label="bound, Eq. 5")
ax.axhline(lb.C_RT.mean() / 1000, color="#898781", lw=0.8, ls="--")
logx(ax); ax.set_ylabel("weekly energy cost (10³ NIS)"); ax.legend(frameon=False, fontsize=6, ncol=1)
ax.set_title("(a) cost", loc="left")
ob = B[B.method == "OPT"].copy()
p_off, p_pk = TS.price.min(), TS.price.max()
ob["peak_premium"] = (p_pk - p_off) * ob.energy_kWh * ob.peak_energy_share
ob["eff_premium"] = p_off * (ob.energy_kWh - st.e_min * ob.pumped_m3)
ob["other"] = (ob.cost_adj - ob.C_LB) - ob.peak_premium - ob.eff_premium
dec = ob.groupby("RV")[["peak_premium", "eff_premium", "other"]].mean()
ax = axs[1]
ax.stackplot(dec.index, dec.peak_premium / 1000, dec.eff_premium / 1000, colors=["#e34948", "#eda100"],
             labels=["peak-tariff premium", "pump-efficiency premium"], alpha=0.85)
logx(ax); ax.set_ylabel("OPT cost above $C_{LB}$ (10³ NIS)")
ax.axvline(lb.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
ax.legend(frameon=False, fontsize=6); ax.set_title("(b) what storage buys", loc="left")
ax = axs[2]
o = agg[agg.method == "OPT"].set_index("RV")
mv = -np.diff(o.cost.values) / (np.diff(o.index.values) * 24 * QBAR_BASE)
mid = np.sqrt(o.index.values[1:] * o.index.values[:-1])
ax.plot(mid, mv, "o-", color=COL["OPT"], ms=3)
logx(ax); ax.set_ylabel("marginal saving (NIS per m³ per week)")
ax.axvline(lb.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
ax.set_title("(c) marginal value of storage", loc="left")
fig.tight_layout(); save(fig, "fig04_storage_sweep")
tab = agg.pivot(index="RV", columns="method", values="cost")
gapB = (tab.div(tab.OPT, axis=0) - 1) * 100
KEY["B"] = dict(C_RT=float(lb.C_RT.mean()), C_LB=float(lb.C_LB.mean()), Dpk=float(lb.Dpk_max_days.mean()),
                Dpk_closed=dpk_closed(BASE_RESIDENTIAL), S_star=s_star(BASE_RESIDENTIAL, QBAR_BASE),
                RVpk=rv_pk(B[B.method == "OPT"]), cost=tab.round(0).to_dict(), gap=gapB.round(2).to_dict(),
                starts=agg.pivot(index="RV", columns="method", values="starts").round(1).to_dict(),
                eta=agg.pivot(index="RV", columns="method", values="eta").round(4).to_dict(),
                eta_bound=((lb.C_RT - lb.C_LB_RV) / (lb.C_RT - lb.C_LB)).round(4).to_dict(),
                decomposition=dec.round(1).to_dict(),
                marginal=dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(o.index[:-1], o.index[1:])], mv.round(3))),
                LC_q10_q90={str(r.RV): [round(r.q10), round(r.q90)] for r in agg[agg.method == "LC"].itertuples()},
                opt1h_pct=((tab.OPT1h / tab.OPT - 1) * 100).round(2).to_dict())
tab.round(0).to_csv(R + "T_storage_sweep.csv")

# ---------------------------------------------------------------- storage requirement: all profiles
RP = random_set()
req = []
for prof, s_ in CR[CR.method == "OPT"].groupby("profile"):
    i = int(prof.split("_")[1])
    req.append(dict(set="random", profile=prof, RVpk=rv_pk(s_), Dpk_cf=dpk_closed(RP[i]),
                    S_star=s_star(RP[i], QBAR_BASE), PAR=s_.PAR.mean(), CV=s_.CV.mean(), phi=s_.phi_peak.mean(),
                    night=s_.night_fraction.mean()))
for prof, s_ in CA[CA.method == "OPT"].groupby("profile"):
    req.append(dict(set="archetype", profile=prof, RVpk=rv_pk(s_), Dpk_cf=dpk_closed(ARCHETYPES[prof]),
                    S_star=s_star(ARCHETYPES[prof], QBAR_BASE), PAR=s_.PAR.mean(), CV=s_.CV.mean(), phi=s_.phi_peak.mean()))
shape_rows = []
for f, lv, kw in SHAPE_VARIANTS:
    s_ = CC[(CC.factor == f) & (CC.level == lv) & (CC.method == "OPT")]
    P = modify(BASE_RESIDENTIAL, **kw)
    r_ = dict(set="controlled", profile=f"{f}={lv:g}", factor=f, level=lv, RVpk=rv_pk(s_), Dpk_cf=dpk_closed(P),
              S_star=s_star(P, QBAR_BASE), PAR=s_.PAR.mean(), CV=s_.CV.mean(), phi=s_.phi_peak.mean())
    req.append(r_); shape_rows.append(r_)
for prof, s_ in DR[DR.method == "OPT"].groupby("profile"):
    fr = DF[DF.pattern == prof].iloc[0]
    D_obs = s_  # observed-demand runs
    req.append(dict(set="real", profile=prof, RVpk=rv_pk(s_), Dpk_cf=fr.Dpk_closed_form, S_star=np.nan,
                    PAR=s_.PAR.mean(), CV=s_.CV.mean(), phi=s_.phi_peak.mean(), Dpk_obs=s_.Dpk_max_days.mean()))
RQ = pd.DataFrame(req); RQ.to_csv(R + "T_storage_requirement.csv", index=False)
syn = RQ[RQ.set != "real"].dropna(subset=["RVpk"])
lr = stats.linregress(syn.Dpk_cf, syn.RVpk)
real = RQ[RQ.set == "real"]
KEY["requirement"] = dict(
    n_synthetic=int(len(syn)), r2=float(lr.rvalue ** 2), slope=float(lr.slope), intercept=float(lr.intercept),
    mae_days=float(np.abs(syn.RVpk - syn.Dpk_cf).mean()),
    ratio_median=float((syn.RVpk / syn.Dpk_cf).median()),
    ratio_iqr=[float((syn.RVpk / syn.Dpk_cf).quantile(.25)), float((syn.RVpk / syn.Dpk_cf).quantile(.75))],
    real=real[["profile", "RVpk", "Dpk_cf", "Dpk_obs"]].round(4).to_dict(orient="records"),
    real_mae_days=float(np.abs(real.RVpk - real.Dpk_cf).mean()),
    real_mae_days_obs=float(np.abs(real.RVpk - real.Dpk_obs).mean()))
rr = RQ[RQ.set == "random"].dropna(subset=["RVpk"])
KEY["descriptor_spearman"] = {c: float(stats.spearmanr(rr[c], rr.RVpk).correlation) for c in ["Dpk_cf", "S_star", "phi", "PAR", "CV", "night"]}
KEY["RVpk_range_controlled"] = [float(pd.DataFrame(shape_rows).RVpk.min()), float(pd.DataFrame(shape_rows).RVpk.max())]
KEY["controlled"] = pd.DataFrame(shape_rows)[["factor", "level", "RVpk", "Dpk_cf", "PAR"]].round(4).to_dict(orient="records")

# PCR: requirement vs S*
pcr_rows = []
for (prof, pcr), s_ in E[E.method == "OPT"].groupby(["profile", "PCR_nom"]):
    okr = s_.groupby("RV").unmet_m3.max()
    pcr_rows.append(dict(profile=prof, PCR=pcr, RVpk=rv_pk(s_), S_star=s_star(ARCHETYPES[prof], REFERENCE_STATION.Qmax / pcr),
                         Dpk_cf=dpk_closed(ARCHETYPES[prof]),
                         min_feasible_RV=float(okr[okr <= 1e-6].index.min()) if (okr <= 1e-6).any() else np.nan,
                         eta_plateau=float(s_[s_.RV == 2.0].eta.mean())))
PC = pd.DataFrame(pcr_rows); PC.to_csv(R + "T_pcr.csv", index=False)
okp = PC.replace([np.inf], np.nan).dropna(subset=["S_star", "RVpk"])
lp = stats.linregress(okp.S_star, okp.RVpk)
KEY["pcr"] = dict(rows=PC.round(4).to_dict(orient="records"), r2=float(lp.rvalue ** 2), slope=float(lp.slope))

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
ax = axs[0]
cols_set = {"random": "#9ec5f4", "controlled": "#2a78d6", "archetype": "#eb6834", "real": "#0b0b0b"}
for sname in ["random", "controlled", "archetype", "real"]:
    s_ = RQ[RQ.set == sname].dropna(subset=["RVpk"])
    ax.scatter(s_.Dpk_cf, s_.RVpk, s=10 if sname == "random" else 18, color=cols_set[sname],
               marker="D" if sname == "real" else "o", edgecolor="white", lw=0.4,
               label=f"{sname} (n={len(s_)})", zorder=2 if sname == "random" else 3)
mx = RQ[["Dpk_cf", "RVpk"]].max().max() * 1.05
ax.plot([0, mx], [0, mx], color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlabel("closed-form $D_{pk}$ from SGD parameters (days)")
ax.set_ylabel("simulated requirement $R_{V,pk}$ (days)")
ax.text(0.04, 0.93, f"synthetic: R² = {lr.rvalue**2:.3f}, slope = {lr.slope:.2f}", transform=ax.transAxes, fontsize=7)
ax.legend(frameon=False, fontsize=6.3, loc="lower right"); ax.set_title("(a) ample pumping capacity", loc="left")
ax = axs[1]
for i, (prof, s_) in enumerate(PC.groupby("profile")):
    ok_ = s_.replace([np.inf], np.nan).dropna(subset=["S_star", "RVpk"])
    ax.plot(ok_.S_star, ok_.RVpk, color=["#2a78d6", "#eb6834", "#1baf7a", "#eda100"][i], marker="o", ms=3.5, lw=0.8, label=prof)
    for r_ in ok_[(ok_.PCR <= 2.0) & (ok_.S_star > ok_.Dpk_cf + 0.03)].itertuples():
        ax.annotate(f"PCR {r_.PCR:g}", (r_.S_star, r_.RVpk), fontsize=5.5, xytext=(3, -7), textcoords="offset points", color="#52514e")
mx = okp[["S_star", "RVpk"]].max().max() * 1.05
ax.plot([0, mx], [0, mx], color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlabel("sequent-peak storage $S^*(Q_{max})$ (days)"); ax.set_ylabel("$R_{V,pk}$ (days)")
ax.text(0.04, 0.93, f"R² = {lp.rvalue**2:.3f}, slope = {lp.slope:.2f}", transform=ax.transAxes, fontsize=7)
ax.legend(frameon=False, fontsize=6, loc="lower right"); ax.set_title("(b) limited pumping capacity", loc="left")
fig.tight_layout(); save(fig, "fig05_storage_requirement")

# ---------------------------------------------------------------- Fig 6 shape factors
SH = pd.DataFrame(shape_rows)
fig, axs = plt.subplots(1, 4, figsize=(7.4, 2.3), sharey=True)
xl = {"amplitude": "amplitude factor", "timing": "evening-peak shift (h)", "spread": "spread factor", "skewness": "skewness α"}
for ax, (fac, s_) in zip(axs, SH.groupby("factor", sort=False)):
    ax.plot(s_.level, s_.Dpk_cf, color="#0b0b0b", lw=1.0, label="closed form")
    ax.plot(s_.level, s_.RVpk, "o", color=COL["OPT"], ms=4, label="simulated")
    if fac == "amplitude":
        ax.set_xscale("log")
    ax.set_xlabel(xl[fac])
axs[0].set_ylabel("storage to avoid peak pumping (days)"); axs[0].legend(frameon=False)
for ax, l in zip(axs, "abcd"):
    ax.set_title(f"({l})", loc="left")
fig.tight_layout(); save(fig, "fig06_shape_factors")

# ---------------------------------------------------------------- Fig 7 control comparison, 180 profiles
allc = pd.concat([CC.assign(set="controlled"), CA.assign(set="archetype"), CR.assign(set="random")])
G = gaps(allc)
KEY["n_scenarios"] = int(allc[allc.method == "OPT"].shape[0])
KEY["n_infeasible"] = int((allc[allc.method == "OPT"].unmet_m3 > 1e-6).sum())
KEY["failure_pct"] = (G.groupby("method").fail.mean() * 100).round(2).to_dict()
KEY["failure_pct_by_RV"] = {m: v for m, v in (G.groupby(["method", "RV"]).fail.mean() * 100).round(2).unstack(1).to_dict(orient="index").items()}
med = G.groupby(["method", "RV"]).gap.median().unstack(0)
q25 = G.groupby(["method", "RV"]).gap.quantile(.25).unstack(0); q75 = G.groupby(["method", "RV"]).gap.quantile(.75).unstack(0)
q90 = G.groupby(["method", "RV"]).gap.quantile(.9).unstack(0)
KEY["gap_median"] = med.round(2).to_dict(); KEY["gap_p90"] = q90.round(2).to_dict()
KEY["gap_overall"] = G.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict()
KEY["starts_median"] = G.groupby("method").pump_starts.median().to_dict()
KEY["starts_median_by_RV"] = G.groupby(["method", "RV"]).pump_starts.median().unstack(0).to_dict()
KEY["mean_level"] = G.groupby("method").mean_level_frac.mean().round(3).to_dict()
KEY["protection_low_mean"] = G.groupby("method").overrides_low.mean().round(2).to_dict()
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
for m in ["LC", "MPC", "PRL"]:
    ax.fill_between(med.index, q25[m], q75[m], color=COL[m], alpha=0.15, lw=0)
    ax.plot(med.index, med[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
logx(ax); ax.set_yscale("symlog", linthresh=1, linscale=0.5)
ax.set_yticks([0, 1, 3, 10, 30, 100]); ax.set_yticklabels(["0", "1", "3", "10", "30", "100"])
ax.set_ylim(0, 300); ax.set_ylabel("cost above OPT (%), median and IQR"); ax.legend(frameon=False)
ax.set_title("(a) 180 synthetic profiles", loc="left")
ax = axs[1]
stv = G.groupby(["method", "RV"]).pump_starts.median().unstack(0)
for m in ["OPT", "MPC", "PRL", "LC"]:
    ax.plot(stv.index, stv[m] / 7, color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
logx(ax); ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5, 10]); ax.set_yticklabels(["0.5", "1", "2", "5", "10"]); ax.minorticks_off()
ax.set_ylabel("pump starts per day (median)"); ax.legend(frameon=False)
ax.set_title("(b) switching", loc="left")
fig.tight_layout(); save(fig, "fig07_control")
AT = []
for prof in ARCHETYPES:
    row = dict(profile=prof)
    r_ = RQ[(RQ.set == "archetype") & (RQ.profile == prof)].iloc[0]
    row.update(PAR=r_.PAR, Dpk_cf=r_.Dpk_cf, RVpk=r_.RVpk)
    for m in ["OPT", "PRL", "MPC", "LC"]:
        for RVx in [0.15, 0.3]:
            row[f"{m}_{RVx}"] = CA[(CA.profile == prof) & (CA.method == m) & (CA.RV == RVx)].cost_adj.mean()
    AT.append(row)
AT = pd.DataFrame(AT); AT.to_csv(R + "T_archetypes.csv", index=False)
KEY["archetypes"] = AT.round(3).to_dict(orient="records")

# ---------------------------------------------------------------- Fig 8 robustness
GPg = gaps(GP)
pe = GPg[GPg.method == "PRL"].groupby("pattern_error").agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)),
                                                            fail=("fail", "mean"))
order = ["exact", "peaks -20%", "peaks +20%", "early 1 h", "late 1 h", "early 2 h", "late 2 h", "other archetype"]
pe = pe.reindex(order)
KEY["pattern_error"] = pe.round(3).to_dict()
GNg = gaps(GN)
nz = GNg.groupby(["method", "noise"]).agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)), fail=("fail", "mean")).round(3)
KEY["noise"] = {f"{m}|{n}": v for (m, n), v in nz.to_dict(orient="index").items()}
GMg = gaps(GM)
mp = GMg[GMg.method.str.startswith("MPC")].copy()
mp["sigma"] = mp.method.str.extract(r"_s([0-9.]+)_").astype(float); mp["H"] = mp.method.str.extract(r"_h(\d+)").astype(int)
KEY["mpc"] = {f"H{h}_s{s}": v for (h, s), v in mp.groupby(["H", "sigma"]).gap.mean().round(2).items()}
KEY["mpc_prl_same_runs"] = float(GMg[GMg.method == "PRL"].gap.mean())
GTg = gaps(GT)
tun = GTg[GTg.method != "OPT"].groupby("method").agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)),
                                                     starts=("pump_starts", "median"), fail=("fail", "mean"))
KEY["tuning"] = tun.round(3).to_dict(orient="index")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
y = np.arange(len(order))[::-1]
ax.barh(y, pe.gap_med, color=COL["PRL"], height=0.6, label="median")
ax.scatter(pe.gap_p90, y, color="#0b0b0b", marker="|", s=60, label="90th percentile")
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("PRL cost above OPT (%)")
ax.legend(frameon=False, loc="lower right"); ax.set_title("(a) error in the expected pattern", loc="left"); ax.grid(axis="y", visible=False)
ax = axs[1]
for m in ["PRL", "MPC", "LC"]:
    s_ = nz.loc[m]
    ax.plot(s_.index * 100, s_.gap_med, color=COL[m], marker=MK[m], ls=LS[m], ms=4, label=m)
ax.set_yscale("log"); ax.set_yticks([1, 2, 5, 10, 20, 50, 100]); ax.set_yticklabels(["1", "2", "5", "10", "20", "50", "100"])
ax.minorticks_off(); ax.set_xlabel("demand noise around the pattern, σ (%)"); ax.set_ylabel("median cost above OPT (%)")
ax.set_xticks([5, 10, 20]); ax.legend(frameon=False); ax.set_title("(b) demand variability", loc="left")
fig.tight_layout(); save(fig, "fig08_robustness")

# ---------------------------------------------------------------- Fig 9 real patterns
DRg = gaps(DR)
rmed = DRg.groupby(["method", "RV"]).gap.median().unstack(0)
KEY["real_gap_median_by_RV"] = rmed.round(2).to_dict()
KEY["real_gap_overall"] = DRg.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict()
KEY["real_fail"] = (DRg.groupby("method").fail.mean() * 100).round(2).to_dict()
KEY["real_by_pattern"] = DRg.groupby(["profile", "method"]).gap.median().unstack(1).round(2).to_dict(orient="index")
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
for m in ["LC", "MPC", "PRL", "PRLobs"]:
    ax.plot(rmed.index, rmed[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3,
            label={"PRL": "PRL from SGD fit", "PRLobs": "PRL from observed pattern"}.get(m, m))
logx(ax); ax.set_yscale("symlog", linthresh=1, linscale=0.5)
ax.set_yticks([0, 1, 3, 10, 30, 100]); ax.set_yticklabels(["0", "1", "3", "10", "30", "100"])
ax.set_ylim(0, 300); ax.set_ylabel("median cost above OPT (%)"); ax.legend(frameon=False, fontsize=6.3, loc="center right")
ax.set_title("(a) six published patterns", loc="left")
ax = axs[1]
pp = DRg[DRg.method.isin(["PRL", "PRLobs", "MPC"])].groupby(["profile", "method"]).gap.median().unstack(1)
xx = np.arange(len(pp))
for j, m in enumerate(["PRL", "PRLobs", "MPC"]):
    ax.bar(xx + (j - 1) * 0.27, pp[m], width=0.27, color=COL[m], label=m)
ax.set_xticks(xx); ax.set_xticklabels(pp.index); ax.set_ylabel("median cost above OPT (%)")
ax.legend(frameon=False, fontsize=6.3); ax.set_title("(b) by pattern (all storage sizes)", loc="left"); ax.grid(axis="x", visible=False)
fig.tight_layout(); save(fig, "fig09_real_patterns")

# ---------------------------------------------------------------- Fig 10 tariff + annual
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
rat = FT[FT.tariff_case.str.startswith("ratio")]
rcol = dict(zip([1.0, 1.5, 2.0, 3.0, 4.0, 6.0], BLUES))
trows = []
for ratio, s_ in rat.groupby("ratio"):
    o_ = s_[s_.method == "OPT"].groupby("RV").cost_adj.mean()
    pr = s_[s_.method == "PRL"].groupby("RV").cost_adj.mean()
    ax.plot(o_.index, (o_.iloc[0] - o_) / 1000, color=rcol[ratio], marker="o", ms=2.5, label=f"{ratio:g}")
    trows.append(dict(ratio=ratio, opt_saving_005_to_2=float(o_.iloc[0] - o_.iloc[-1]),
                      RVpk=rv_pk(s_[s_.method == "OPT"]),
                      PRL_gap_RV03=float(pr.loc[0.3] / o_.loc[0.3] - 1) * 100,
                      PRL_gap_RV015=float(pr.loc[0.15] / o_.loc[0.15] - 1) * 100))
logx(ax); ax.set_ylabel("OPT weekly saving vs $R_V$ = 0.05 (10³ NIS)")
ax.legend(title="peak/off-peak ratio", frameon=False, ncol=2, title_fontsize=6.5)
ax.set_title("(a) tariff spread", loc="left")
KEY["tariff_ratio"] = trows
seas = FT[FT.tariff_case.isin(["summer", "winter", "transition"])]
ann = {}
for m in ["OPT", "PRL", "LC"]:
    tot = 0
    for sname, w in SEASON_WEEKS.items():
        tot = tot + seas[(seas.tariff_case == sname) & (seas.method == m)].groupby("RV").cost_adj.mean() * w
    ann[m] = tot
ANN = pd.DataFrame(ann)
ax = axs[1]
for m in ["LC", "PRL", "OPT"]:
    ax.plot(ANN.index, ANN[m] / 1e3, color=COL[m], ls=LS[m], marker=MK[m], ms=3, label=m)
logx(ax); ax.set_ylabel("annual energy cost (10³ NIS)"); ax.legend(frameon=False)
ax.set_title("(b) annual cost, three seasons", loc="left")
fig.tight_layout(); save(fig, "fig10_tariff")
mva = -np.diff(ANN.OPT.values) / (np.diff(ANN.index.values) * 24 * QBAR_BASE)
KEY["annual"] = dict(cost=ANN.round(0).to_dict(),
                     marginal=dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(ANN.index[:-1], ANN.index[1:])], mva.round(2))))
KEY["season_RV03"] = seas[seas.RV == 0.3].groupby(["tariff_case", "method"]).cost_adj.mean().round(0).unstack().to_dict()
KEY["flat"] = FT[FT.tariff_case.str.startswith("flat")].groupby(["method", "RV"]).cost_adj.mean().unstack(0).loc[[0.05, 0.3, 2.0]].round(0).to_dict()

# ---------------------------------------------------------------- Fig 11 EPANET
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axs[0]
for m in ["LC", "PRL", "MPC", "OPT"]:
    s_ = H[H.method == m]
    ax.scatter(s_.agg_cost_adj / 1000, s_.epanet_cost_adj / 1000, s=14, color=COL[m], marker=MK[m], label=m,
               edgecolor="white" if MK[m] != "x" else None, lw=0.4)
lim = [H[["agg_cost_adj", "epanet_cost_adj"]].min().min() / 1000 * 0.95, H[["agg_cost_adj", "epanet_cost_adj"]].max().max() / 1000 * 1.03]
ax.plot(lim, lim, color="#0b0b0b", lw=0.8, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("aggregated model (10³ NIS/week)"); ax.set_ylabel("EPANET (10³ NIS/week)")
ax.legend(frameon=False); ax.set_title("(a) weekly cost, Net1 with three pumps", loc="left")
ax = axs[1]
hg = H.groupby(["RV", "method"]).epanet_cost_adj.mean().unstack()
for m in ["LC", "PRL", "MPC", "OPT"]:
    ax.plot(hg.index, hg[m] / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, label=m)
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("EPANET weekly cost (10³ NIS)"); ax.legend(frameon=False)
ax.set_title("(b) EPANET cost vs storage", loc="left")
fig.tight_layout(); save(fig, "fig11_epanet")
taus = [stats.kendalltau(s_.agg_cost_adj, s_.epanet_cost_adj).correlation for _, s_ in H.groupby(["profile", "RV", "seed"])]
hm = H.groupby("method")
KEY["epanet"] = dict(n=int(len(H)), mae=float(H.rel_err.abs().mean()), max=float(H.rel_err.abs().max()),
                     by_method={m: dict(mean=float(s_.rel_err.mean()), maxabs=float(s_.rel_err.abs().max()),
                                        starts_agg=float(s_.agg_starts.mean()), starts_epa=float(s_.epanet_starts.mean()))
                                for m, s_ in hm},
                     tau_mean=float(np.mean(taus)), tau_min=float(np.min(taus)), neg_p=int(H.neg_p_steps.sum()),
                     pmin=float(H.min_pressure_m.min()),
                     cost=H.groupby(["profile", "RV", "method"]).epanet_cost_adj.mean().unstack().round(0).to_dict(orient="index"),
                     prl_gap_epanet=float(((hg.PRL / hg.OPT) - 1).mean() * 100),
                     lc_gap_epanet=float(((hg.LC / hg.OPT) - 1).mean() * 100))
KEY["epanet"]["cost"] = {str(k): v for k, v in KEY["epanet"]["cost"].items()}

# month and decision interval
mo = GMo.groupby(["profile", "RV", "method"]).cost_adj.mean().unstack() / 4
cmp_ = []
for (p, RVx), r_ in mo.iterrows():
    w = CA[(CA.profile == p) & (CA.method == "OPT") & (CA.RV == RVx)].cost_adj.mean()
    cmp_.append(dict(profile=p, RV=RVx, diff_pct=(r_.OPT / w - 1) * 100, PRL_gap=(r_.PRL / r_.OPT - 1) * 100,
                     MPC_gap=(r_.MPC / r_.OPT - 1) * 100, LC_gap=(r_.LC / r_.OPT - 1) * 100))
KEY["month"] = pd.DataFrame(cmp_).round(2).to_dict(orient="records")

json.dump(KEY, open(R + "key_numbers.json", "w"), indent=1, default=float)
print("done")
