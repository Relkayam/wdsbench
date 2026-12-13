"""Graphical abstract: demand pattern -> SGD -> storage requirement -> Peak-Ready Level rule -> result."""
import io
from PIL import Image
import sys, json
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from wdsbench.sgd_fit import fit_sgd, _model
from wdsbench.demand import skewed_gaussian, weekly_profile, BASE_RESIDENTIAL
from wdsbench.scenarios import make_scenario, realisation
from wdsbench.simulator import simulate
from wdsbench.controllers import PeakReadyLevel
from wdsbench.system import DT_H

BLUE, ORANGE, GREEN, RED, INK, MUTED = "#2a78d6", "#eb6834", "#008300", "#e34948", "#0b0b0b", "#52514e"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.spines.top": False,
                     "axes.spines.right": False})
K = json.load(open("results/key_numbers.json"))

fig = plt.figure(figsize=(13.28, 5.31))
W, H = 13.28, 5.31

def box(x, y, w, h, title, color):
    ax = fig.add_axes([x / W, y / H, w / W, h / H])
    ax.set_axis_off()
    ax.add_patch(FancyBboxPatch((0, 0), 1, 1, boxstyle="round,pad=0,rounding_size=0.04",
                                transform=ax.transAxes, fc="white", ec=color, lw=1.6))
    ax.text(0.04, 0.93, title, transform=ax.transAxes, fontsize=11.5, fontweight="bold", color=color, va="top")
    return ax

def arrow(x0, x1, y):
    a = FancyArrowPatch((x0 / W, y / H), (x1 / W, y / H), transform=fig.transFigure,
                        arrowstyle="-|>", mutation_scale=22, lw=2.2, color=MUTED)
    fig.patches.append(a)

fig.text(0.5, 0.945, "From demand pattern to pump control: storage sizing and two level rules",
         ha="center", fontsize=15, fontweight="bold", color=INK)

# ---------------------------------------------------------------- panel 1: SGD decomposition
bx = 0.15; bw = 3.0; by = 0.25; bh = 4.45
box(bx, by, bw, bh, "1  Describe demand (SGD)", BLUE)
ax = fig.add_axes([(bx + 0.35) / W, (by + 1.25) / H, (bw - 0.55) / W, (bh - 2.05) / H])
raw = pd.read_excel("data/published_patterns.xlsx")
y = raw["P3a (m³/h)"].values.astype(float)
f = fit_sgd(y)
p = f["params"]
x = np.linspace(0, 23.75, 400)
ax.axvspan(17, 23, color=RED, alpha=0.10, lw=0)
for i in range(len(p.mu)):
    comp = sum(skewed_gaussian(x, p.A[i], p.mu[i] + s, p.sigma[i], p.alpha[i]) for s in (-24, 0, 24)) + p.C_base
    ax.plot(x, comp, color=BLUE, lw=0.8, alpha=0.45)
ax.plot(x, _model(x, p.C_base, p.mu, p.A, p.sigma, p.alpha), color=BLUE, lw=2.2)
ax.plot(np.arange(24), y, "o", ms=3.5, color=INK)
ax.set_xticks([0, 6, 12, 18, 24]); ax.set_yticks([]); ax.set_xlabel("hour of day", fontsize=9)
ax.set_ylabel("demand", fontsize=9); ax.tick_params(labelsize=8)
ax.text(20, ax.get_ylim()[1] * 0.97, "peak\ntariff", color=RED, fontsize=8, ha="center", va="top")
fig.text((bx + 0.15) / W, (by + 0.2) / H, "baseline + skewed Gaussian peaks:\namplitude A, timing μ, spread σ, skewness α",
         fontsize=8.8, color=MUTED)

# ---------------------------------------------------------------- panel 2: closed-form storage
bx2 = bx + bw + 0.45
box(bx2, by, bw, bh, "2  Size storage (closed form)", ORANGE)
ax = fig.add_axes([(bx2 + 0.35) / W, (by + 1.95) / H, (bw - 0.55) / W, (bh - 2.75) / H])
D = weekly_profile(BASE_RESIDENTIAL, 275)[:96]
t = np.arange(96) * DT_H
ax.plot(t, D, color=INK, lw=1.6)
m = (t >= 17) & (t < 23)
ax.fill_between(t[m], 0, D[m], color=ORANGE, alpha=0.55, lw=0)
ax.axvspan(17, 23, color=RED, alpha=0.07, lw=0)
ax.set_xticks([0, 6, 12, 18, 24]); ax.set_yticks([]); ax.set_xlabel("hour of day", fontsize=9)
ax.tick_params(labelsize=8); ax.set_ylim(0, D.max() * 1.15)
ax.text(20, D.max() * 1.08, "peak-window\nvolume", ha="center", va="top", fontsize=8, color=ORANGE)
fig.text((bx2 + bw / 2) / W, (by + 1.0) / H,
         r"$V_{need}=\max_{w}\;\sum_i A_i\sqrt{2\pi}\,\sigma_i\,[F_{SN}(b_w)-F_{SN}(a_w)]$",
         ha="center", fontsize=9.2, color=INK)
r2 = K["requirement"]["r2"]
fig.text((bx2 + bw / 2) / W, (by + 0.2) / H,
         f"predicts the optimum's need: R² = {r2:.2f}, 180 profiles\ntiming & skewness matter, peakedness does not",
         ha="center", fontsize=8.2, color=MUTED)

# ---------------------------------------------------------------- panel 3: PRL curve and operation
bx3 = bx2 + bw + 0.45
box(bx3, by, bw, bh, "3  Operate with level rules", GREEN)
ax = fig.add_axes([(bx3 + 0.45) / W, (by + 1.25) / H, (bw - 0.65) / W, (bh - 2.2) / H])
pat = weekly_profile(BASE_RESIDENTIAL, 275.07)
scn = make_scenario(realisation(pat, 0.05, 0), 0.2)
pol = PeakReadyLevel(pattern=pat)
r, tr = simulate(scn, pol, record=True)
n = 48 * 4
tt = np.arange(n) * DT_H
Vu = scn.reservoir.V_usable
for d in range(2):
    ax.axvspan(24 * d + 17, 24 * d + 23, color=RED, alpha=0.10, lw=0)
ax.fill_between(tt, 0, tr["k"][:n] / 3 * 0.22, step="post", color=MUTED, alpha=0.35, lw=0)
ax.plot(tt, pol.L[:n] / Vu, color=INK, lw=1.4, ls="--", label="peak-ready curve")
ax.plot(tt, (tr["V"][:n] - scn.reservoir.Vmin) / Vu, color=GREEN, lw=2.0, label="tank level")
ax.set_ylim(0, 1.05); ax.set_xticks([0, 12, 24, 36, 48]); ax.set_xlabel("hour", fontsize=9)
ax.set_ylabel("level", fontsize=9, labelpad=1); ax.tick_params(labelsize=8)
ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.text((bx3 + 0.15) / W, (by + 0.2) / H, "PRL (shown): start level from expected demand;\nTRI: thresholds converge before each peak",
         fontsize=8.8, color=MUTED)

# ---------------------------------------------------------------- panel 4: result
bx4 = bx3 + bw + 0.45
bw4 = W - bx4 - 0.15
box(bx4, by, bw4, bh, "4  Result", INK)
ax = fig.add_axes([(bx4 + 1.45) / W, (by + 1.6) / H, (bw4 - 1.75) / W, (bh - 2.45) / H])
g = K["gap_overall"]["50%"]
h = K["h2h_archetypes"]["overall"]["50%"]
vals = [g["PRL"], g["TRI"], h["MPC15"], g["LC"]]
cols = [ORANGE, "#6250d6", "#1baf7a", "#898781"]
yy_ = [3, 2, 1, 0]
ax.barh(yy_, vals, color=cols, height=0.6)
ax.set_xscale("log"); ax.set_xlim(0.1, 1000)
ax.set_yticks(yy_); ax.set_yticklabels(["PRL (expected demand)", "TRI (no forecast)", "15-min optimisation*", "simple level control"], fontsize=7.5)
for v, yy in zip(vals, yy_):
    ax.text(v * 1.25, yy, f"{v:.2g}%", va="center", fontsize=9, fontweight="bold")
ax.set_xticks([0.1, 1, 10, 100]); ax.set_xticklabels(["0.1", "1", "10", "100"], fontsize=8); ax.minorticks_off()
ax.set_title("median, synthetic", fontsize=8.5, color=MUTED, loc="left")
ax.set_xlabel("cost above optimum (%)", fontsize=8.5)
ax.spines["left"].set_visible(False); ax.tick_params(axis="y", length=0)
fig.text((bx4 + bw4 / 2) / W, (by + 0.2) / H,
         "*needs an on-line solver and forecasts\nPRL and TRI run in the station PLC",
         ha="center", fontsize=8.8, color=MUTED)

for xa in [bx + bw, bx2 + bw, bx3 + bw]:
    arrow(xa + 0.04, xa + 0.41, by + bh / 2)

fig.savefig("figures/graphical_abstract.png", dpi=300)
fig.savefig("figures/graphical_abstract.pdf")
buf = io.BytesIO(); fig.savefig(buf, format="png", dpi=600, facecolor="white"); buf.seek(0)
Image.open(buf).convert("RGB").save("figures/graphical_abstract.tif", compression="tiff_lzw", dpi=(600, 600))
print("saved")
