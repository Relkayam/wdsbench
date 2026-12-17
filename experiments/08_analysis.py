"""Analysis, figures and key numbers (results/key_numbers.json) for the manuscript."""
import io
import sys, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

from wdsbench.system import make_tariff, DT_H, IEC_2023_PEAK_HOURS, day_type, REFERENCE_STATION
from wdsbench.scenarios import SEASON_WEEKS, make_scenario, realisation
from wdsbench.demand import weekly_profile, BASE_RESIDENTIAL, ARCHETYPES, modify, skewed_gaussian
from wdsbench.storage_theory import analytic_peak_volumes, sequent_peak
from wdsbench.simulator import simulate
from wdsbench.runner import make_policy
from wdsbench.sgd_fit import fit_sgd
from experiments.common import SHAPE_VARIANTS, QBAR_BASE, random_set

R, F = "results/", "figures/"
KEY = {}
COL = {"OPT": "#2a78d6", "PRL": "#eb6834", "MPC15": "#1baf7a", "MPC": "#1baf7a", "LC": "#898781", "TRI": "#6250d6", "PRLobs": "#e87ba4"}
MK = {"OPT": "o", "PRL": "s", "MPC15": "^", "MPC": "^", "LC": "x", "TRI": "v", "PRLobs": "D"}
LS = {"OPT": "-", "PRL": "-", "MPC15": "--", "MPC": "--", "LC": ":", "TRI": "-.", "PRLobs": "-."}
LAB = {"MPC15": "MPC", "MPC": "MPC (hourly)", "TRI": "TRI", "LC": "simple level", "PRL": "PRL", "OPT": "OPT", "PRLobs": "PRL, observed pattern"}
BLUES = ["#cde2fb", "#9ec5f4", "#6ea8ec", "#2a78d6", "#1b5aa6", "#0d3b70"]
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "axes.titlesize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "lines.linewidth": 1.5,
                     "savefig.dpi": 300, "font.family": "DejaVu Sans"})
LOGX = dict(ticks=[0.05, 0.1, 0.2, 0.5, 1, 2], labels=[".05", "0.1", "0.2", "0.5", "1", "2"])
TS = make_tariff("summer")


def logx(ax):
    ax.set_xscale("log"); ax.set_xticks(LOGX["ticks"]); ax.set_xticklabels(LOGX["labels"])
    ax.set_xlabel("usable storage $R_V$ (days)")


W = 7.0      # inches: 174 mm double-column width; figures are drawn at final size


def save_tiff(fig, path, dpi=600, tight=True):
    """RGB TIFF, LZW-compressed, for journal submission (Springer: no transparency)."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight" if tight else None, facecolor="white")
    buf.seek(0)
    Image.open(buf).convert("RGB").save(path, compression="tiff_lzw", dpi=(dpi, dpi))


def save(fig, name):
    fig.savefig(F + name + ".png", bbox_inches="tight")
    fig.savefig(F + name + ".pdf", bbox_inches="tight")
    save_tiff(fig, F + name + ".tif")
    plt.close(fig)


def shade_peaks(ax, hours, off=0, ymax=1.0):
    for d0 in range(0, int(hours), 24):
        ax.axvspan(d0 + 17 - off, d0 + 23 - off, color="#e34948", alpha=0.09, lw=0)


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

WEEK_M3 = QBAR_BASE * 168


def leg(ax, **kw):
    kw.setdefault("frameon", False)
    ax.legend(**kw)


def figleg(fig, axes, ncol=4, top=0.86):
    """One legend for the whole figure, above the panels (unique labels, in order of appearance)."""
    seen, H, L = set(), [], []
    for a in axes:
        for h, l in zip(*a.get_legend_handles_labels()):
            if l not in seen:
                seen.add(l); H.append(h); L.append(l)
    fig.legend(H, L, loc="upper center", ncol=ncol, frameon=False, fontsize=7.8, bbox_to_anchor=(0.5, 1.0),
               columnspacing=1.2, handlelength=2.0)
    fig.tight_layout(rect=(0, 0, 1, top), w_pad=0.8)


def gap_axis(ax, top=300):
    ax.set_yscale("symlog", linthresh=1, linscale=0.5)
    ax.set_yticks([t for t in [0, 1, 3, 10, 30, 100] if t < top]); ax.set_yticklabels([str(t) for t in [0, 1, 3, 10, 30, 100] if t < top])
    ax.set_ylim(0, top); ax.minorticks_off()


def severity(df, name):
    """Failure frequency and severity (unmet volume as % of weekly demand, hours with unmet demand)."""
    g = gaps(df); out = {}
    for m, s_ in g.groupby("method"):
        f = s_[s_.fail]
        out[m] = dict(n=int(len(s_)), fail_pct=round(100 * len(f) / max(len(s_), 1), 2),
                      unmet_pct_week_median=round(float((f.unmet_m3 / (WEEK_M3 * f.get("n_weeks", 1))).median() * 100), 3) if len(f) else 0.0,
                      unmet_pct_week_max=round(float((f.unmet_m3 / WEEK_M3).max() * 100), 3) if len(f) else 0.0,
                      unmet_h_median=round(float(f.unmet_h.median()), 2) if len(f) else 0.0,
                      unmet_h_max=round(float(f.unmet_h.max()), 2) if len(f) else 0.0)
    KEY.setdefault("severity", {})[name] = out
    return g


t = np.arange(672) * DT_H
# ================================================================ Fig 1 concept: SGD -> peak volume -> PRL curve
pat = weekly_profile(BASE_RESIDENTIAL, QBAR_BASE)
dp_ = BASE_RESIDENTIAL["weekday"]; th = np.arange(96) * DT_H
comps = []
for A, mu, sg, al in zip(dp_.A, dp_.mu, dp_.sigma, dp_.alpha):
    comps.append(sum(skewed_gaussian(th + sh, A, mu, sg, al) for sh in (-24, 0, 24)))
raw = dp_.C_base + sum(comps); fac = pat[:96].mean() / raw.mean()
fig, axs = plt.subplots(2, 2, figsize=(W, 4.9))
axs = axs.flat
ax = axs[0]
ax.fill_between(th, 0, dp_.C_base * fac, color="#d9d8d3", lw=0, label="base flow")
for i, c in enumerate(comps):
    ax.plot(th, (dp_.C_base + c) * fac, color=BLUES[2 + i], lw=1.1, label=f"component {i + 1}")
ax.plot(th, pat[:96], color="#0b0b0b", lw=1.6, label="sum = demand")
shade_peaks(ax, 24); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
ax.set_xlabel("hour"); ax.set_ylabel("demand (m³/h)"); ax.set_ylim(0, pat[:96].max() * 1.65)
leg(ax, fontsize=7, loc="upper left", ncol=2, handlelength=1.2, columnspacing=0.8)
ax.set_title("(a) SGD components, weekday", loc="left")
ax = axs[1]
pk = TS.is_peak[:96]
ax.plot(th, pat[:96], color="#0b0b0b", lw=1.4)
ax.fill_between(th, 0, pat[:96], where=pk, step=None, color=COL["PRL"], alpha=0.35, lw=0, label="peak-window volume")
ax.axhline(REFERENCE_STATION.Q[1], color=COL["OPT"], lw=1.0, ls="--", label="$Q_1$, most efficient pump")
vpk = pat[:96][pk].sum() * DT_H
ax.annotate(f"{vpk:,.0f} m³ = {vpk / (24 * QBAR_BASE):.2f} d", (19.5, 150), xytext=(13.5, 560), fontsize=8, ha="center", arrowprops=dict(arrowstyle="-", lw=0.7, color="#52514e"))
ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24]); ax.set_xlabel("hour"); ax.set_ylabel("demand (m³/h)")
ax.set_ylim(0, pat[:96].max() * 1.65); leg(ax, fontsize=7, loc="upper left")
ax.set_title("(b) volume needed for the peak", loc="left")
ax = axs[2]
scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
pol = make_policy("PRL", pattern=pat)
r, tr = simulate(scn, pol, method="PRL", record=True)
Vu = scn.reservoir.V_usable; n2 = 192
shade_peaks(ax, 48)
ax.fill_between(t[:n2], 0, tr["k"][:n2] / 3 * 0.2, step="post", color="#52514e", alpha=0.35, lw=0, label="pumps on (0–3)")
ax.plot(t[:n2], pol.L[:n2] / Vu, color="#0b0b0b", lw=1.0, ls="--", label="peak-ready curve")
ax.plot(t[:n2], (tr["V"][:n2] - scn.reservoir.Vmin) / Vu, color=COL["PRL"], lw=1.4, label="tank level")
ax.set_xlim(0, 48); ax.set_xticks([0, 12, 24, 36, 48]); ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("hour (Sunday–Monday)"); ax.set_ylabel("level (fraction of usable)")
leg(ax, fontsize=7, loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8)
ax.set_title("(c) PRL: curve from expected demand, $R_V$ = 0.2 d", loc="left")
ax = axs[3]
polt = make_policy("TRI", pattern=pat)
r2, tr2 = simulate(scn, polt, method="TRI", record=True)
shade_peaks(ax, 48)
ax.fill_between(t[:n2], 0, tr2["k"][:n2] / 3 * 0.2, step="post", color="#52514e", alpha=0.35, lw=0, label="pumps on (0–3)")
ax.plot(t[:n2], polt.lo[:n2], color="#0b0b0b", lw=1.0, ls="--", label="start level")
ax.plot(t[:n2], polt.hi[:n2], color="#0b0b0b", lw=1.0, ls=":", label="stop level")
ax.plot(t[:n2], (tr2["V"][:n2] - scn.reservoir.Vmin) / Vu, color=COL["TRI"], lw=1.4, label="tank level")
ax.set_xlim(0, 48); ax.set_xticks([0, 12, 24, 36, 48]); ax.set_ylim(0, 1.45); ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
ax.set_xlabel("hour (Sunday–Monday)"); ax.set_ylabel("level (fraction of usable)")
leg(ax, fontsize=7, loc="upper left", ncol=2, handlelength=1.4, columnspacing=0.8)
ax.set_title("(d) TRI: converging thresholds, no forecast", loc="left")
fig.tight_layout(w_pad=0.8, h_pad=1.0); save(fig, "fig01_concept")
KEY["concept"] = dict(peak_volume_weekday_m3=float(vpk), peak_volume_days=float(vpk / (24 * QBAR_BASE)),
                      curve=pol.curve_info if isinstance(pol.curve_info, dict) else str(pol.curve_info))

# ================================================================ Fig 2 storage sweep
agg = B.groupby(["method", "RV"]).agg(cost=("cost_adj", "mean"), eta=("eta", "mean"),
                                      starts=("pump_starts", "mean"), peak=("peak_energy_share", "mean")).reset_index()
lb = B[B.method == "OPT"].groupby("RV")[["C_LB_RV", "C_RT", "C_LB", "Dpk_max_days"]].mean()
fig, axs = plt.subplots(1, 3, figsize=(W, 2.6))
ax = axs[0]
for m in ["TRI", "PRL", "MPC15", "OPT"]:            # LC is far above the axis (Table S4)
    s_ = agg[agg.method == m]
    ax.plot(s_.RV, s_.cost / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=3.2, label=LAB[m])
ax.plot(lb.index, lb.C_LB_RV / 1000, color="#0b0b0b", lw=0.9, ls=(0, (1, 1)), label="lower bound")
logx(ax); ax.set_ylabel("weekly energy cost (10³ NIS)"); ax.set_ylim(3.3, 6.0)
ax.set_title("(a) cost", loc="left")
ob = B[B.method == "OPT"].copy()
p_off, p_pk = TS.price.min(), TS.price.max()
ob["peak_premium"] = (p_pk - p_off) * ob.energy_kWh * ob.peak_energy_share
ob["eff_premium"] = p_off * (ob.energy_kWh - st.e_min * ob.pumped_m3)
dec = ob.groupby("RV")[["peak_premium", "eff_premium"]].mean()
ax = axs[1]
ax.stackplot(dec.index, dec.peak_premium / 1000, dec.eff_premium / 1000, colors=["#e34948", "#eda100"],
             labels=["peak-tariff premium", "pump-efficiency premium"], alpha=0.85)
logx(ax); ax.set_ylabel("OPT cost above $C_{LB}$ (10³ NIS)")
ax.axvline(lb.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
leg(ax, fontsize=7, loc="upper right"); ax.set_title("(b) what storage buys", loc="left")
ax = axs[2]
o = agg[agg.method == "OPT"].set_index("RV")
mv = -np.diff(o.cost.values) / (np.diff(o.index.values) * 24 * QBAR_BASE)
mid = np.sqrt(o.index.values[1:] * o.index.values[:-1])
ax.plot(mid, mv, "o-", color=COL["OPT"], ms=3.2)
logx(ax); ax.set_ylabel("NIS per m³ per week")
ax.axvline(lb.Dpk_max_days.mean(), color="#0b0b0b", lw=0.8, ls=":")
ax.set_title("(c) marginal value of storage", loc="left")
figleg(fig, [axs[0]], ncol=4, top=0.85); save(fig, "fig02_storage_sweep")
tab = agg.pivot(index="RV", columns="method", values="cost")
gapB = (tab.div(tab.OPT, axis=0) - 1) * 100
KEY["B"] = dict(C_RT=float(lb.C_RT.mean()), C_LB=float(lb.C_LB.mean()), Dpk=float(lb.Dpk_max_days.mean()),
                Dpk_closed=dpk_closed(BASE_RESIDENTIAL), S_star=s_star(BASE_RESIDENTIAL, QBAR_BASE),
                RVpk=rv_pk(B[B.method == "OPT"]), cost=tab.round(0).to_dict(), gap=gapB.round(2).to_dict(),
                starts=agg.pivot(index="RV", columns="method", values="starts").round(1).to_dict(),
                eta=agg.pivot(index="RV", columns="method", values="eta").round(4).to_dict(),
                decomposition=dec.round(1).to_dict(),
                marginal=dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(o.index[:-1], o.index[1:])], mv.round(3))))
tab.round(0).to_csv(R + "T_storage_sweep.csv")
severity(B, "storage_sweep")

# ================================================================ storage requirement (Fig 3)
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
Eg = severity(E, "pcr")
KEY["pcr_gap_median"] = Eg.groupby(["method", "PCR_nom"]).gap.median().unstack(0).round(2).to_dict()

fig, axs = plt.subplots(1, 2, figsize=(W, 3.0))
ax = axs[0]
cols_set = {"random": "#9ec5f4", "controlled": "#2a78d6", "archetype": "#eb6834", "real": "#0b0b0b"}
names = {"random": "random SGD", "controlled": "one-factor variants", "archetype": "archetypes", "real": "published patterns"}
for sname in ["random", "controlled", "archetype", "real"]:
    s_ = RQ[RQ.set == sname].dropna(subset=["RVpk"])
    ax.scatter(s_.Dpk_cf, s_.RVpk, s=12 if sname == "random" else 22, color=cols_set[sname],
               marker="D" if sname == "real" else "o", edgecolor="white", lw=0.4,
               label=f"{names[sname]} ({len(s_)})", zorder=2 if sname == "random" else 3)
mx = RQ[["Dpk_cf", "RVpk"]].max().max() * 1.05
ax.plot([0, mx], [0, mx], color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlabel("$D_{pk}$ from SGD parameters, Eq. 3 (days)")
ax.set_ylabel("simulated requirement $R_{V,pk}$ (days)")
ax.text(0.04, 0.93, f"synthetic: R² = {lr.rvalue**2:.2f}, slope = {lr.slope:.2f}", transform=ax.transAxes, fontsize=8)
leg(ax, fontsize=7.5, loc="lower right"); ax.set_title("(a) ample pumping capacity", loc="left")
ax = axs[1]
for i, (prof, s_) in enumerate(PC.groupby("profile")):
    ok_ = s_.replace([np.inf], np.nan).dropna(subset=["S_star", "RVpk"])
    ax.plot(ok_.S_star, ok_.RVpk, color=["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"][i], marker="os^v"[i], ms=4, lw=0.8, label=prof)
mx = okp[["S_star", "RVpk"]].max().max() * 1.05
ax.plot([0, mx], [0, mx], color="#0b0b0b", lw=0.8, ls=":")
ax.set_xlabel("sequent-peak storage $S^*$, Eq. 4 (days)"); ax.set_ylabel("$R_{V,pk}$ (days)")
ax.text(0.04, 0.93, f"R² = {lp.rvalue**2:.3f}, slope = {lp.slope:.2f}", transform=ax.transAxes, fontsize=8)
leg(ax, fontsize=7.5, loc="lower right"); ax.set_title("(b) PCR from 1.5 to 4.5", loc="left")
fig.tight_layout(); save(fig, "fig03_storage_requirement")

# ================================================================ Fig 4 control comparison
allc = pd.concat([CC.assign(set="controlled"), CA.assign(set="archetype"), CR.assign(set="random")])
G = severity(allc, "synthetic")
KEY["n_scenarios"] = int(allc[allc.method == "OPT"].shape[0])
KEY["n_infeasible"] = int((allc[allc.method == "OPT"].unmet_m3 > 1e-6).sum())
KEY["n_profiles"] = int(allc.profile.nunique() if "factor" not in allc else len(SHAPE_VARIANTS) + len(ARCHETYPES) + allc[allc.set == "random"].profile.nunique())
med = G.groupby(["method", "RV"]).gap.median().unstack(0)
q25 = G.groupby(["method", "RV"]).gap.quantile(.25).unstack(0); q75 = G.groupby(["method", "RV"]).gap.quantile(.75).unstack(0)
q90 = G.groupby(["method", "RV"]).gap.quantile(.9).unstack(0)
KEY["gap_median"] = med.round(2).to_dict(); KEY["gap_p90"] = q90.round(2).to_dict()
KEY["gap_overall"] = G.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict()
KEY["starts_median"] = G.groupby("method").pump_starts.median().to_dict()
KEY["mean_level"] = G.groupby("method").mean_level_frac.mean().round(3).to_dict()
H2H = G[G.set == "archetype"]
H2H = H2H[H2H.seed < 2]
hm_ = H2H.groupby(["method", "RV"]).gap.median().unstack(0)
KEY["h2h_archetypes"] = dict(gap_median_by_RV=hm_.round(2).to_dict(),
                             overall=H2H.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict(),
                             starts=H2H.groupby("method").pump_starts.median().to_dict(),
                             prl_minus_mpc_median=float((H2H[H2H.method == "PRL"].set_index(["profile", "RV", "seed"]).gap -
                                                        H2H[H2H.method == "MPC15"].set_index(["profile", "RV", "seed"]).gap).median()),
                             prl_better_share=float(((H2H[H2H.method == "PRL"].set_index(["profile", "RV", "seed"]).gap <=
                                                      H2H[H2H.method == "MPC15"].set_index(["profile", "RV", "seed"]).gap + 1e-9)).mean()))
for lo_, hi_ in [(0, 0.2), (0.2, 0.5), (0.5, 9)]:
    s_ = H2H[(H2H.RV >= lo_) & (H2H.RV < hi_)]
    KEY["h2h_archetypes"][f"median_RV_{lo_}_{hi_}"] = s_.groupby("method").gap.median().round(2).to_dict()
fig, axs = plt.subplots(1, 3, figsize=(W, 2.7))
ax = axs[0]
for m in ["LC", "TRI", "PRL"]:
    ax.fill_between(med.index, q25[m], q75[m], color=COL[m], alpha=0.15, lw=0)
    ax.plot(med.index, med[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3.2, label=LAB[m])
logx(ax); gap_axis(ax, 150); ax.set_ylabel("cost above OPT (%)")
ax.set_title("(a) all synthetic profiles", loc="left")
ax = axs[1]
for m in ["LC", "TRI", "PRL", "MPC15"]:
    ax.plot(hm_.index, hm_[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3.2, label=LAB[m])
logx(ax); gap_axis(ax, 150); ax.set_ylabel("cost above OPT (%)")
ax.set_title("(b) archetypes, with MPC", loc="left")
ax = axs[2]
stv = G.groupby(["method", "RV"]).pump_starts.median().unstack(0)
for m in ["LC", "TRI", "PRL", "OPT"]:
    ax.plot(stv.index, stv[m] / 7, color=COL[m], ls=LS[m], marker=MK[m], ms=3.2, label=LAB[m])
sm = H2H.groupby(["method", "RV"]).pump_starts.median().unstack(0)
ax.plot(sm.index, sm["MPC15"] / 7, color=COL["MPC15"], ls=LS["MPC15"], marker=MK["MPC15"], ms=3.2, label="MPC")
logx(ax); ax.set_yscale("log"); ax.set_yticks([0.5, 1, 2, 5, 10, 20]); ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20"]); ax.minorticks_off()
ax.set_ylabel("pump starts per day (median)")
ax.set_title("(c) switching", loc="left")
figleg(fig, [axs[0], axs[1], axs[2]], ncol=6, top=0.88); save(fig, "fig04_control")
AT = []
for prof in ARCHETYPES:
    row = dict(profile=prof)
    r_ = RQ[(RQ.set == "archetype") & (RQ.profile == prof)].iloc[0]
    row.update(PAR=r_.PAR, Dpk_cf=r_.Dpk_cf, RVpk=r_.RVpk)
    for m in ["OPT", "PRL", "MPC15", "TRI", "LC"]:
        for RVx in [0.15, 0.3]:
            row[f"{m}_{RVx}"] = H2H[(H2H.profile == prof) & (H2H.method == m) & (H2H.RV == RVx)].gap.median()
    AT.append(row)
AT = pd.DataFrame(AT); AT.to_csv(R + "T_archetypes.csv", index=False)
KEY["archetypes"] = AT.round(3).to_dict(orient="records")

# ================================================================ Fig 5 real patterns
DRg = severity(DR, "real")
rmed = DRg.groupby(["method", "RV"]).gap.median().unstack(0)
KEY["real_gap_median_by_RV"] = rmed.round(2).to_dict()
KEY["real_gap_overall"] = DRg.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict()
KEY["real_by_pattern"] = DRg.groupby(["profile", "method"]).gap.median().unstack(1).round(2).to_dict(orient="index")
KEY["real_starts"] = DRg.groupby("method").pump_starts.median().to_dict()
fig, axs = plt.subplots(1, 2, figsize=(W, 2.8))
ax = axs[0]
for m in ["LC", "TRI", "MPC15", "PRL", "PRLobs"]:
    ax.plot(rmed.index, rmed[m], color=COL[m], ls=LS[m], marker=MK[m], ms=3.2,
            label={"PRL": "PRL, SGD fit", "PRLobs": "PRL, observed pattern"}.get(m, LAB[m]))
logx(ax); gap_axis(ax, 150); ax.set_ylabel("median cost above OPT (%)")
ax.set_title("(a) six published patterns", loc="left")
ax = axs[1]
pp = DRg[DRg.method.isin(["PRL", "PRLobs", "MPC15"])].groupby(["profile", "method"]).gap.median().unstack(1)
xx = np.arange(len(pp))
for j, m in enumerate(["PRL", "PRLobs", "MPC15"]):
    ax.bar(xx + (j - 1) * 0.27, pp[m], width=0.25, color=COL[m],
           label={"PRL": "PRL, SGD fit", "PRLobs": "PRL, observed", "MPC15": "MPC"}[m])
ax.set_xticks(xx); ax.set_xticklabels(pp.index); ax.set_ylabel("median cost above OPT (%)")
ax.set_title("(b) by pattern, all storage sizes", loc="left"); ax.grid(axis="x", visible=False)
figleg(fig, [axs[0]], ncol=4, top=0.84); save(fig, "fig05_real_patterns")

# ================================================================ Fig 6 robustness + EPANET
GPg = severity(GP, "pattern_error")
pe = GPg[GPg.method == "PRL"].groupby("pattern_error").agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)),
                                                            fail=("fail", "mean"))
order = ["exact", "peaks -20%", "peaks +20%", "early 1 h", "late 1 h", "early 2 h", "late 2 h", "other archetype"]
pe = pe.reindex(order)
KEY["pattern_error"] = pe.round(3).to_dict()
GNg = severity(GN, "noise")
nz = GNg.groupby(["method", "noise"]).agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)), fail=("fail", "mean")).round(3)
KEY["noise"] = {f"{m}|{n}": v for (m, n), v in nz.to_dict(orient="index").items()}
GMg = gaps(GM)
KEY["mpc_variants"] = GMg.groupby("method").gap.describe(percentiles=[.5, .9]).round(2).to_dict(orient="index")
GTg = gaps(GT)
tun = GTg[GTg.method != "OPT"].groupby("method").agg(gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)),
                                                     starts=("pump_starts", "median"), starts_mean=("pump_starts", "mean"),
                                                     level=("mean_level_frac", "mean"), fail=("fail", "mean"))
KEY["tuning"] = tun.round(3).to_dict(orient="index")
fig, axs = plt.subplots(1, 3, figsize=(W, 3.2))
ax = axs[0]
y = np.arange(len(order))[::-1]
ax.barh(y, pe.gap_med, color=COL["PRL"], height=0.6, label="median")
ax.scatter(pe.gap_p90, y, color="#0b0b0b", marker="|", s=60, label="90th pct.")
ax.set_yticks(y); ax.set_yticklabels(order); ax.set_xlabel("PRL cost above OPT (%)")
tri_ref = GPg[GPg.method == "TRI"].gap.median()
KEY["pattern_error_tri_median"] = float(tri_ref)
ax.axvline(tri_ref, color=COL["TRI"], lw=1.2, ls="-.", label="TRI (uses no pattern)")
ax.set_xlim(0, 24); leg(ax, fontsize=7, loc="upper center", bbox_to_anchor=(0.35, -0.36), ncol=3, columnspacing=0.8, handlelength=1.3); ax.set_title("(a) wrong pattern", loc="left"); ax.grid(axis="y", visible=False)
ax = axs[1]
for m in ["LC", "TRI", "PRL", "MPC15"]:
    s_ = nz.loc[m]
    ax.plot(s_.index * 100, s_.gap_med, color=COL[m], marker=MK[m], ls=LS[m], ms=4, label=LAB[m])
gap_axis(ax, 60); ax.set_xlabel("demand noise σ (%)"); ax.set_ylabel("median cost above OPT (%)")
ax.set_xticks([5, 10, 20]); ax.set_title("(b) demand variability", loc="left")
ax = axs[2]
for m in ["LC", "TRI", "PRL", "MPC15", "OPT"]:
    s_ = H[H.method == m]
    ax.scatter(s_.agg_cost_adj / 1000, s_.epanet_cost_adj / 1000, s=16, color=COL[m], marker=MK[m], label=LAB[m],
               edgecolor="white" if MK[m] not in "x" else None, lw=0.4)
lim = [H[["agg_cost_adj", "epanet_cost_adj"]].min().min() / 1000 * 0.95, H[["agg_cost_adj", "epanet_cost_adj"]].max().max() / 1000 * 1.03]
ax.plot(lim, lim, color="#0b0b0b", lw=0.8, ls=":"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.set_xlabel("mass-balance model (10³ NIS/wk)"); ax.set_ylabel("EPANET (10³ NIS/wk)")
ax.set_title("(c) EPANET check", loc="left")
figleg(fig, [axs[1], axs[2]], ncol=7, top=0.86); save(fig, "fig06_robustness_epanet")
hg = H.groupby(["RV", "method"]).epanet_cost_adj.mean().unstack()
taus = [stats.kendalltau(s_.agg_cost_adj, s_.epanet_cost_adj).correlation for _, s_ in H.groupby(["profile", "RV", "seed"])]
KEY["epanet"] = dict(n=int(len(H)), mae=float(H.rel_err.abs().mean()), max=float(H.rel_err.abs().max()),
                     by_method={m: dict(mean=float(s_.rel_err.mean()), maxabs=float(s_.rel_err.abs().max()),
                                        starts_agg=float(s_.agg_starts.mean()), starts_epa=float(s_.epanet_starts.mean()))
                                for m, s_ in H.groupby("method")},
                     tau_mean=float(np.mean(taus)), tau_min=float(np.min(taus)), neg_p=int(H.neg_p_steps.sum()),
                     pmin=float(H.min_pressure_m.min()),
                     gap_epanet={m: float(((hg[m] / hg.OPT) - 1).mean() * 100) for m in hg.columns})

# ================================================================ Supplementary Information figures
fig, axs = plt.subplots(2, 3, figsize=(W, 4.3))
panels = [("amplitude", "(a) peak amplitude factor"), ("timing", "(b) evening-peak shift (h)"),
          ("spread", "(c) spread factor"), ("skewness", "(d) skewness α")]
for ax, (fac, title) in zip(axs.flat[:4], panels):
    vs = [(lv, kw) for f, lv, kw in SHAPE_VARIANTS if f == fac]
    for i, (lv, kw) in enumerate(vs):
        Dw = weekly_profile(modify(BASE_RESIDENTIAL, **kw), QBAR_BASE)
        ax.plot(t[:96], Dw[:96], color=BLUES[int(round(i * 5 / max(len(vs) - 1, 1)))], lw=1.2, label=f"{lv:g}")
    shade_peaks(ax, 24); ax.set_title(title, loc="left"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
    leg(ax, ncol=2, fontsize=7, handlelength=1.2)
ax = axs.flat[4]
for name, P in ARCHETYPES.items():
    ax.plot(t[:96], weekly_profile(P, QBAR_BASE)[:96], lw=0.9, label=name)
shade_peaks(ax, 24); ax.set_title("(e) archetypes, Sunday", loc="left"); ax.set_xlim(0, 24); ax.set_xticks([0, 6, 12, 18, 24])
ax.legend(fontsize=6.5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
for a in axs.flat[:5]:
    a.set_xlabel("hour"); a.set_ylabel("demand (m³/h)")
axs.flat[5].axis("off")
fig.tight_layout(); save(fig, "figS1_synthetic_demand")

rawp = pd.read_excel("data/published_patterns.xlsx")
fig, axs = plt.subplots(2, 3, figsize=(W, 4.0))
for ax, col in zip(axs.flat, rawp.columns[1:]):
    yv = rawp[col].values.astype(float); f = fit_sgd(yv)
    ax.plot(np.arange(24), yv, "o", ms=3, color="#52514e", label="observed")
    ax.plot(np.arange(24), f["fit"], color=COL["OPT"], lw=1.4, label="SGD fit")
    shade_peaks(ax, 24)
    ax.set_title(f"{col.split()[0]}: {f['n_peaks']} comp., R² = {f['r2']:.3f}", loc="left")
    ax.set_xticks([0, 6, 12, 18, 23]); ax.set_ylabel(col.split("(")[1].rstrip(")")); ax.set_xlabel("hour")
leg(axs.flat[0])
fig.tight_layout(); save(fig, "figS2_real_pattern_fits")
KEY["sgd_fits"] = DF[["pattern", "n_components", "r2", "rmse_pct", "Dpk_closed_form"]].round(4).to_dict(orient="records")

scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
fig, axs = plt.subplots(5, 1, figsize=(W, 7.0), sharex=True)
for ax, m in zip(axs, ["LC", "TRI", "PRL", "MPC15", "OPT"]):
    pol = make_policy(m, pattern=pat)
    r, tr = simulate(scn, pol, method=m, record=True)
    lvl = (tr["V"][:-1] - scn.reservoir.Vmin) / scn.reservoir.V_usable
    for d in range(7):
        if TS.is_peak[d * 96:(d + 1) * 96].any():
            ax.axvspan(d * 24 + 17, d * 24 + 23, color="#e34948", alpha=0.10, lw=0)
    ax.fill_between(t, 0, tr["k"] / 3 * 0.25, step="post", color="#52514e", alpha=0.35, lw=0)
    if m == "PRL":
        ax.plot(t, pol.L[:-1] / scn.reservoir.V_usable, color="#0b0b0b", lw=0.9, ls="--", label="peak-ready curve")
        leg(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False)
    if m == "TRI":
        ax.plot(t, pol.lo, color="#0b0b0b", lw=0.8, ls="--", label="start level")
        ax.plot(t, pol.hi, color="#0b0b0b", lw=0.8, ls=":", label="stop level")
        leg(ax, loc="lower right", bbox_to_anchor=(1.0, 1.0), frameon=False, ncol=2)
    ax.plot(t, lvl, color=COL[m], lw=1.2)
    ax.set_ylim(0, 1.05); ax.set_ylabel("level (–)")
    ax.set_title(f"{LAB[m]}: {r.cost_adj:,.0f} NIS/week, {r.pump_starts} pump starts", loc="left")
    KEY.setdefault("example_week", {})[m] = dict(cost=round(r.cost_adj), starts=r.pump_starts)
axs[-1].set_xlabel("hour of week (Sunday 00:00 = 0)"); axs[-1].set_xticks(range(0, 169, 24))
fig.tight_layout(); save(fig, "figS7_example_week")

# TRI rule schematic (Supplementary Information)
fig, axs = plt.subplots(1, 2, figsize=(W, 2.8), gridspec_kw=dict(width_ratios=[1.5, 1]))
ax = axs[0]
scx = make_scenario(pat, 0.3)
pt = make_policy("TRI_rh10"); pt.reset(scx)      # 10-h diagonal for illustration
i0, i1 = 96 + 92, 2 * 96 + 96                     # Monday 23:00 to Tuesday 24:00
tt_ = t[i0:i1] - t[i0]
pkx = TS.is_peak[i0:i1]
ax.fill_between(tt_, 0, 1.05, where=pkx, color="#e34948", alpha=0.10, lw=0, step="post")
ax.plot(tt_, pt.hi[i0:i1], color="#0b0b0b", ls=":", lw=1.3, label="stop level")
ax.plot(tt_, pt.lo[i0:i1], color="#0b0b0b", ls="--", lw=1.3, label="start level")
x_pk = tt_[np.argmax(pkx)]
ax.plot([x_pk], [pt.stop_off], "o", color=COL["TRI"], ms=5)
ax.plot([x_pk + 6], [pt.start_peak], "o", color=COL["TRI"], ms=5)
ax.text(0.5, pt.stop_off + 0.03, "off-peak stop level = target before the peak", fontsize=7.3)
ax.text(0.5, pt.start_off + 0.03, "off-peak start level", fontsize=7.3)
ax.annotate("diagonal: start level\nconverges on the target", (x_pk - 3, 0.77), xytext=(1.0, 0.70), fontsize=7.3,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#52514e"))
ax.annotate("peak: stop level falls\nto the start level", (x_pk + 2.5, 0.13), xytext=(x_pk - 8.0, 0.12), fontsize=7.3,
            arrowprops=dict(arrowstyle="-", lw=0.6, color="#52514e"))
ax.set_xlim(0, tt_[-1]); ax.set_ylim(0, 1.12); ax.set_xticks(range(0, 25, 6))
ax.set_xticklabels([f"{(23 + h) % 24:02d}:00" for h in range(0, 25, 6)])
ax.set_xlabel("Monday 23:00 to Tuesday 23:00"); ax.set_ylabel("level (fraction of usable)")
leg(ax, fontsize=7.3, loc="lower left", bbox_to_anchor=(0.0, 0.02)); ax.set_title("(a) thresholds (10-h diagonal)", loc="left")
ax = axs[1]
th_ = np.linspace(0, 3, 13); lvl_ = 0.38 - 0.05 * np.sin(th_ * 1.2) + 0.036 * th_
T_end = 9.0
x0, y0 = th_[-1], lvl_[-1]; rate = (lvl_[-1] - lvl_[-5]) / (th_[-1] - th_[-5])
ax.plot([0, T_end], [0.30, 0.97], color="#0b0b0b", ls="--", lw=1.0, label="start level")
ax.axhline(0.97, color="#0b0b0b", ls=":", lw=1.0)
ax.plot(th_, lvl_, color=COL["TRI"], lw=1.6, label="measured level")
ax.plot([x0, T_end], [y0, y0 + rate * (T_end - x0)], color=COL["TRI"], ls="--", lw=1.0, label="trend to period end")
ax.plot([x0], [y0], "o", color=COL["TRI"], ms=4)
ax.plot([T_end], [0.97], "o", color="#0b0b0b", ms=4); ax.text(T_end + 0.2, 0.90, "target", fontsize=7.3)
ax.axvline(T_end, color="#52514e", lw=0.6)
ax.text(3.4, 0.27, "level below the start level,\nbut the trend reaches the\ntarget: no unit is added", fontsize=7.0)
ax.set_xlim(0, 10.8); ax.set_ylim(0.2, 1.3); ax.set_xlabel("hours into the period"); ax.set_ylabel("level (fraction)")
ax.set_title("(b) consumption sense", loc="left"); leg(ax, fontsize=7, loc="upper left")
fig.tight_layout(); save(fig, "figS3_tri_rules")

SH = pd.DataFrame(shape_rows)
fig, axs = plt.subplots(1, 4, figsize=(W, 2.4), sharey=True)
xl = {"amplitude": "amplitude factor", "timing": "evening shift (h)", "spread": "spread factor", "skewness": "skewness α"}
for ax, (fac, s_), l in zip(axs, SH.groupby("factor", sort=False), "abcd"):
    ax.plot(s_.level, s_.Dpk_cf, color="#0b0b0b", lw=1.0, label="closed form")
    ax.plot(s_.level, s_.RVpk, "o", color=COL["OPT"], ms=4, label="simulated")
    if fac == "amplitude":
        ax.set_xscale("log")
    ax.set_xlabel(xl[fac]); ax.set_title(f"({l})", loc="left")
axs[0].set_ylabel("storage to avoid\npeak pumping (days)"); leg(axs[0], fontsize=7.5)
fig.tight_layout(); save(fig, "figS5_shape_factors")

fig, axs = plt.subplots(1, 2, figsize=(W, 2.9))
ax = axs[0]
rat = FT[FT.tariff_case.str.startswith("ratio")]
rcol = dict(zip([1.0, 1.5, 2.0, 3.0, 4.0, 6.0], BLUES))
trows = []
for ratio, s_ in rat.groupby("ratio"):
    o_ = s_[s_.method == "OPT"].groupby("RV").cost_adj.mean()
    pr = s_[s_.method == "PRL"].groupby("RV").cost_adj.mean()
    tl = s_[s_.method == "TRI"].groupby("RV").cost_adj.mean()
    ax.plot(o_.index, (o_.iloc[0] - o_) / 1000, color=rcol[ratio], marker="o", ms=2.8, label=f"{ratio:g}")
    trows.append(dict(ratio=ratio, opt_saving_005_to_2=float(o_.iloc[0] - o_.iloc[-1]), RVpk=rv_pk(s_[s_.method == "OPT"]),
                      PRL_gap_RV03=float(pr.loc[0.3] / o_.loc[0.3] - 1) * 100, PRL_gap_RV015=float(pr.loc[0.15] / o_.loc[0.15] - 1) * 100,
                      TRI_gap_RV03=float(tl.loc[0.3] / o_.loc[0.3] - 1) * 100))
logx(ax); ax.set_ylabel("OPT weekly saving vs $R_V$ = 0.05 (10³ NIS)")
ax.set_ylim(-0.1, 3.5); leg(ax, title="peak/off-peak price ratio", ncol=3, fontsize=7.5, title_fontsize=7.5, loc="upper left"); ax.set_title("(a) tariff spread", loc="left")
KEY["tariff_ratio"] = trows
seas = FT[FT.tariff_case.isin(["summer", "winter", "transition"])]
ann = {}
for m in ["OPT", "PRL", "TRI", "LC"]:
    tot = 0
    for sname, w in SEASON_WEEKS.items():
        tot = tot + seas[(seas.tariff_case == sname) & (seas.method == m)].groupby("RV").cost_adj.mean() * w
    ann[m] = tot
ANN = pd.DataFrame(ann)
ax = axs[1]
for m in ["LC", "TRI", "PRL", "OPT"]:
    ax.plot(ANN.index, ANN[m] / 1e3, color=COL[m], ls=LS[m], marker=MK[m], ms=3.2, label=LAB[m])
logx(ax); ax.set_ylabel("annual energy cost (10³ NIS)"); ax.set_yscale("log"); ax.set_yticks([150, 200, 300, 400]); ax.set_yticklabels(["150", "200", "300", "400"]); ax.minorticks_off(); leg(ax, ncol=2, loc="center right", fontsize=7.5)
ax.set_title("(b) annual cost, three seasons", loc="left")
fig.tight_layout(); save(fig, "figS4_tariff")
mva = -np.diff(ANN.OPT.values) / (np.diff(ANN.index.values) * 24 * QBAR_BASE)
KEY["annual"] = dict(cost=ANN.round(0).to_dict(),
                     marginal=dict(zip([f"{a:.3f}-{b:.3f}" for a, b in zip(ANN.index[:-1], ANN.index[1:])], mva.round(2))))
KEY["season_RV03"] = seas[seas.RV == 0.3].groupby(["tariff_case", "method"]).cost_adj.mean().round(0).unstack().to_dict()
KEY["flat"] = FT[FT.tariff_case.str.startswith("flat")].groupby(["method", "RV"]).cost_adj.mean().unstack(0).loc[[0.05, 0.3, 2.0]].round(0).to_dict()
severity(FT, "tariff")

fig, axs = plt.subplots(1, 2, figsize=(W, 2.8))
ax = axs[0]
for m in ["LC", "TRI", "PRL", "MPC15", "OPT"]:
    ax.plot(hg.index, hg[m] / 1000, color=COL[m], ls=LS[m], marker=MK[m], ms=3.5, label=LAB[m])
ax.set_xlabel("$R_V$ (days)"); ax.set_ylabel("EPANET weekly cost (10³ NIS)"); ax.set_ylim(3.3, 9.0); leg(ax, fontsize=7.5, ncol=2, loc="upper left")
ax.set_title("(a) EPANET cost vs storage", loc="left")
ax = axs[1]
s_ = agg[agg.method.isin(["LC", "MPC", "MPC15", "OPT1h", "PRL", "PRLbasic", "PRLflow"])]
gl = gapB
for m, c, ls_ in [("LC", "#898781", ":"), ("MPC", "#1baf7a", ":"), ("MPC15", "#1baf7a", "--"), ("OPT1h", "#2a78d6", "--"),
                  ("PRLflow", "#eb6834", ":"), ("PRLbasic", "#eb6834", "-.")]:
    if m in gl:
        ax.plot(gl.index, gl[m], color=c, ls=ls_, marker="o", ms=2.5,
                label={"LC": "simple level", "MPC": "MPC, hourly", "MPC15": "MPC, 15 min", "OPT1h": "OPT, hourly decisions",
                       "PRLflow": "PRL with flow meter", "PRLbasic": "PRL, basic switching"}[m])
logx(ax); gap_axis(ax, 3000); ax.set_ylabel("cost above OPT (%)"); leg(ax, fontsize=7, ncol=2, loc="upper left", columnspacing=0.6, handlelength=1.8)
ax.set_title("(b) variants, base residential", loc="left")
fig.tight_layout(); save(fig, "figS6_variants_epanet")

# month runs
mo = GMo.groupby(["profile", "RV", "method"]).cost_adj.mean().unstack() / 4
cmp_ = []
for (p, RVx), r_ in mo.iterrows():
    w = CA[(CA.profile == p) & (CA.method == "OPT") & (CA.RV == RVx)].cost_adj.mean()
    cmp_.append(dict(profile=p, RV=RVx, diff_pct=(r_.OPT / w - 1) * 100, PRL_gap=(r_.PRL / r_.OPT - 1) * 100,
                     MPC_gap=(r_.MPC15 / r_.OPT - 1) * 100, TRI_gap=(r_["TRI"] / r_.OPT - 1) * 100))
KEY["month"] = pd.DataFrame(cmp_).round(2).to_dict(orient="records")
severity(GMo, "month")


# starts: lead-pump cycles vs added pumps, and starts in peak hours (one realisation)
sb = {}
for pname, P in [("base", BASE_RESIDENTIAL), ("commercial", ARCHETYPES["Commercial / offices"])]:
    patx = weekly_profile(P, QBAR_BASE)
    for RVx in [0.05, 0.1, 0.2, 0.3]:
        scx = make_scenario(realisation(patx, 0.05, 0), RVx)
        for m in ["PRL", "TRI", "OPT"]:
            r, tr = simulate(scx, make_policy(m, pattern=patx), method=m, record=True)
            k = np.asarray(tr["k"]); kp = np.r_[0, k[:-1]]
            inc = np.maximum(k - kp, 0); lead = int(((kp == 0) & (k > 0)).sum())
            sb[f"{pname}|{RVx}|{m}"] = dict(starts=int(inc.sum()), lead=lead, added=int(inc.sum()) - lead,
                                             peak_hour=int(inc[TS.is_peak[:len(k)]].sum()))
KEY["starts_breakdown"] = sb

# PRL switching rules and TRI features/settings (stage G, parts f and g)
for fname, key in [("G_switching.csv", "switching"), ("G_tri.csv", "tri")]:
    gg = gaps(pd.read_csv(R + fname))
    KEY[key] = gg[gg.method != "OPT"].groupby("method").agg(
        gap_med=("gap", "median"), gap_p90=("gap", lambda x: x.quantile(.9)), starts=("pump_starts", "median"),
        starts_mean=("pump_starts", "mean"), level=("mean_level_frac", "mean"), fail=("fail", "mean")).round(3).to_dict(orient="index")

json.dump(KEY, open(R + "key_numbers.json", "w"), indent=1, default=float)
print("done")
