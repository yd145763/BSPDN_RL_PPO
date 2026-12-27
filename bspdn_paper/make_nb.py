import nbformat as nbf
C = []
def md(s): C.append(nbf.v4.new_markdown_cell(s.strip()))
def code(s): C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Paper figures: data figures marked "(codes)" in figures.pptx

Every computation is in `paper_lib.py` (same folder). Each function saves its result in `out/` and reads it back on the
next run, so re-running this notebook only redraws the figures. Pass `redo=True` to recompute one result.
Figures go to `figs/` as PNG (600 dpi), PDF and SVG.

**Every graph is its own figure**, drawn at print size (`W_HALF` = 1.75 in, two side by side fill one IEEE column;
cross-sections `W_FULL` = 3.5 in), so `FONT` is the real pt size in the paper. No panel letters: arrange and letter them
in PowerPoint. Shared legends and colour bars are separate files. Change the look in the first code cell:
`W_HALF`, `W_FULL`, `H`, `FONT`, `LW`, `MS`. Re-run the cell of a figure after changing them. Insert at 100 %.

| figure | what | cost the first time |
|---|---|---|
| Fig. 4 | one high-power tile: static / dynamic IR vs nTSV pitch, slit length, BSM strap width | ~1 min |
| Fig. 5 | IR maps of the project power map, all tiles cheapest vs most expensive option | ~10 s |
| Fig. 6 | package FEM, lidless: tile map, cross-sections, vertical profile | ~1 min |
| Electro-thermal | feedback iterations 0..3 (package FEM): T, IR, leakage and maps per iteration | ~1.5 min |
| Fig. 8 | PPO training: reward and die IR vs step, checkpoints inside one episode | ~6 min (training) |
| Fig. 9 | 100 unseen dies: static / dynamic IR, cost, ΔT, nTSV, PPO vs start design | ~4 min |
| Fig. 10 | PPO retrained N times (own seed, own 100 unseen dies each): histograms | ~10 min per run on 1 core |
| App. Fig. 1 | full netlist vs extracted (reduced) model, 50 random domains | ~15 min |
| App. Fig. 2 | compact RC vs package FEM, 50 power maps | ~20 min |

Settings fixed for the whole paper (top of `paper_lib.py`): lidless package, board h = 10 W/m²K, TIM k = 3.5 W/mK.
""")

code(r'''
# ---------------- look of every figure: change here ----------------
# Every graph is its own figure, drawn at PRINT size (inches), so FONT is the real pt size on paper.
# Arrange and letter them yourself in PowerPoint. IEEE: one column = 3.5 in, two columns = 7.16 in.
COL_W = 3.5        # one column (inches)
W_FULL = COL_W     # width of graphs that need the whole column (cross-sections)
W_HALF = COL_W / 2 # width of the other graphs (two side by side fill one column)
H = 1.6            # default height of a graph (inches)
FONT = 9           # base font size in pt at print size (IEEE asks >= 8). Ticks/legends = FONT - 1
LW = 1.5           # line width of data lines (pt)
MS = 4             # marker size (pt)
DPI = 600
# --------------------------------------------------------------------
import os, sys, json
import numpy as np
import matplotlib
import logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)   # silence 'Arial not found' on Linux
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.colors import ListedColormap, BoundaryNorm, Normalize
sys.path.insert(0, os.path.abspath("."))
import paper_lib as pl

FIGS = os.path.join(os.path.abspath("."), "figs"); os.makedirs(FIGS, exist_ok=True)
BLUE, ORANGE, AQUA, GREY, INK, RED = "#257de0", "#f47230", "#00b894", "#8c8c8c", "#191919", "#C62828"
CMAP_IR, CMAP_T = "Reds", "inferno"

def style():
    f = FONT
    plt.rcParams.update({
        "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "font.size": f,
        "axes.labelsize": f, "axes.titlesize": f, "xtick.labelsize": f - 1, "ytick.labelsize": f - 1,
        "legend.fontsize": f - 1, "legend.title_fontsize": f - 1, "legend.frameon": False, "legend.handlelength": 1.4,
        "legend.borderaxespad": 0.3, "legend.labelspacing": 0.3, "legend.handletextpad": 0.4,
        "lines.linewidth": LW, "lines.markersize": MS,
        "axes.linewidth": 0.8, "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3,
        "ytick.major.size": 3, "xtick.major.pad": 2, "ytick.major.pad": 2, "axes.labelpad": 2, "axes.titlepad": 3,
        "xtick.direction": "in", "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
        "figure.constrained_layout.use": True, "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
        "pdf.fonttype": 42, "svg.fonttype": "none", "savefig.bbox": None})   # no tight crop: the file has the size asked for
style()

def new(w=None, h=None):
    """One graph: a figure with one axes, w x h inches (default W_HALF x H)."""
    fig, ax = plt.subplots(figsize=(W_HALF if w is None else w, H if h is None else h))
    return fig, ax

def boxed(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True)

def mm_axes(ax, xlabel=True, ylabel=True):
    ax.set_xticks([0, 0.5, 1], ["0", "0.5", "1"]); ax.set_yticks([0, 0.5, 1], ["0", "0.5", "1"])
    for sp in ax.spines.values(): sp.set_visible(True)
    if xlabel: ax.set_xlabel("x (mm)")
    if ylabel: ax.set_ylabel("y (mm)")

def legend_only(handles, name, ncol=1, title=None, w=None):
    """A legend on its own (to place next to graphs that share it)."""
    fig = plt.figure(figsize=(W_HALF if w is None else w, 0.5), layout="none")
    fig.legend(handles=handles, loc="center", ncol=ncol, title=title, columnspacing=0.8)
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=DPI if ext == "png" else None, bbox_inches="tight", pad_inches=0.02)
    print(f"{name}: legend"); plt.show()

def save(fig, name):
    for ext in ("png", "pdf", "svg"):
        fig.savefig(os.path.join(FIGS, f"{name}.{ext}"), dpi=DPI if ext == "png" else None)
    w, h = fig.get_size_inches(); print(f"{name}: {w:.2f} x {h:.2f} in")
    plt.show()
''')

# ---------------- Fig 4
md("""
## Fig. 4: sensitivity of one high-power tile

One tile (1 × 1 domain with its bumps and the package), at the peak tile density of the project power map, 25 °C.
One knob changes at a time; the others stay at the baseline (pitch 12.6 µm, slit 40 × 420 nm, BSM 0.224 µm, keep-out
around the slits). Pitches must divide the 100.8 µm tile on the 0.126 µm slot grid. `util` in the table = cells needed / cells
left after keep-out; above 0.88 the RL would not allow the option.
""")
code(r'''
P_TILE = float(pl.get_lib().P.max() / pl.get_lib().tile_cm2)      # W/cm2, hottest tile of the project map
sens = pl.tile_sensitivity(p_W_cm2=round(P_TILE, 1))
import pandas as pd
print(f"tile power {round(P_TILE, 1)} W/cm2")
pd.DataFrame(sens)[["knob", "value", "name", "static_mV", "dynamic_mV", "r_tsv_ohm", "ntsv", "cell_loss_pct", "util"]].round(3)
''')
code(r'''
KNOBS = [("pitch_um", "nTSV pitch (µm)", "pitch"), ("slit_nm", "Slit length (nm)", "slit"), ("bsm_um", "BSM width (µm)", "bsm")]
BASE = {"pitch_um": 12.6, "slit_nm": 420.0, "bsm_um": 0.224}
# one graph per (static / dynamic) x knob; filled marker = baseline. Same y range within static and within dynamic.
for kind, col in (("static", BLUE), ("dynamic", ORANGE)):
    ymax = 1.05 * max(s[f"{kind}_mV"] for s in sens)
    for k, lab, short in KNOBS:
        fig, ax = new()
        r = [s for s in sens if s["knob"] == k]
        ax.plot([s["value"] for s in r], [s[f"{kind}_mV"] for s in r], "-o", color=col, mfc="white", mew=1)
        b = [s for s in r if abs(s["value"] - BASE[k]) < 1e-9]
        if b: ax.plot(b[0]["value"], b[0][f"{kind}_mV"], "o", color=col, ms=MS * 1.3, zorder=5)
        ax.set_xlabel(lab); ax.set_ylabel(f"{kind.capitalize()} IR (mV)"); ax.set_ylim(0, ymax)
        ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4)); ax.grid(alpha=0.25, lw=0.5)
        save(fig, f"fig4_{kind}_{short}")
''')

# ---------------- Fig 5
md("""
## Fig. 5: IR-drop maps, cheapest vs most expensive option on every tile

Project power map, lidless package, operating temperature (leakage(T) and R(T) feedback converged, as the RL reward).
Static and dynamic maps share one colour scale each so (a)/(b) and (c)/(d) compare directly.
""")
code(r'''
ex = pl.extreme_designs()
print("lowest cost :", ex["low_name"], ex["low_cost"], "fits cells:", ex["low_fit"])
print("highest cost:", ex["high_name"], ex["high_cost"], "fits cells:", ex["high_fit"])
# one map per (static / dynamic) x (lowest / highest cost option on every tile); same colour scale within static / dynamic
for kind in ("static", "dynamic"):
    vmax = max(ex[f"low_{kind}"].max(), ex[f"high_{kind}"].max())
    for c in ("low", "high"):
        Z = ex[f"{c}_{kind}"]
        fig, ax = new(h=1.55)
        im = ax.imshow(Z, origin="lower", cmap=CMAP_IR, vmin=0, vmax=vmax, extent=[0, 1.008, 0, 1.008]); mm_axes(ax)
        ax.set_title(f"{'Lowest' if c == 'low' else 'Highest'} cost, max {Z.max():.1f} mV", fontsize=FONT - 1)
        cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03, aspect=15)
        cb.set_label(f"{kind.capitalize()} IR (mV)"); cb.locator = MaxNLocator(4); cb.update_ticks()
        save(fig, f"fig5_{kind}_{c}cost")
''')

# ---------------- Fig 6
md("""
## Fig. 6: thermal, lidless package

Package FEM of the project power map with the project design (heat from the full electrical solve), lidless, TIM k = 3.5,
board h = 10 W/m²K, 25 °C power (as the reported lidless run). (a) tile-mean FEOL temperature, (b) package cross-section
through the hottest tile row, (c) die stack zoom, (d) temperature through the stack above the hottest tile.
One file per graph: tile map, vertical profile, package cross-section, die cross-section.
""")
code(r'''
import stack as st
th = pl.thermal_snapshot(); snap = th["snap"]
print(f"FEOL max {th['T_feol_max']:.2f} C, FEOL mean {th['T_feol_mean']:.2f} C, RC mean {th['rc_T_mean']:.2f} C, "
      f"heat up {100 * th['up_fraction']:.1f} %, P {th['P_W']:.3f} W")
L = snap.L; names = [l["name"] for l in L]; zb = np.array([0.0] + [l["z1"] for l in L])
hi, hj = (int(a) for a in np.unravel_index(np.argmax(snap.T_tile), snap.T_tile.shape))
x = snap.x; z = snap.z
iy = int(np.argmin(np.abs(x - ((hi + 0.5) * 100.8 - st.DIE_HALF))))
ix = int(np.argmin(np.abs(x - ((hj + 0.5) * 100.8 - st.DIE_HALF))))
def stretch(zz):
    k = np.clip(np.searchsorted(zb, zz, side="right") - 1, 0, len(zb) - 2)
    return k + (zz - zb[k]) / (zb[k + 1] - zb[k])
GROUPS = [("Heat sink", "Heat-sink base (Al)", None), ("TIM", "TIM", None), ("Memory", "Memory BEOL", "Memory Si"),
          ("BEOL", "Logic BEOL", "Cu hybrid bond"), ("FEOL", "Logic FEOL + BPR", None),
          ("nTSV+BSM", "Backside metal BM1-BRDL", "Thinned Si + nTSV"), ("µbump", "Micro-bumps + underfill", None),
          ("Interposer", "Si interposer (IVR)", "Interposer BEOL"), ("C4", "C4 bumps + underfill", None),
          ("Substrate", "Organic substrate", None)]
def layer_ticks(ax, groups, lo=0, hi_=None):
    t, lab = [], []
    for g, a, b in groups:
        if a not in names: continue
        ka = names.index(a); kb = names.index(b) if b else ka
        a0, a1 = min(ka, kb), max(ka, kb) + 1
        if a1 <= lo or (hi_ is not None and a0 >= hi_): continue
        t.append(0.5 * (a0 + a1)); lab.append(g); ax.axhline(a1, color="white", lw=0.4, alpha=0.7)
    ax.set_yticks(t); ax.set_yticklabels(lab, fontsize=FONT - 2); ax.tick_params(axis="y", length=0)
    for tl in ax.get_yticklabels():
        if tl.get_text() == "FEOL": tl.set_color(RED); tl.set_fontweight("bold")

# tile map of the FEOL temperature
fig, ax = new(h=1.45)
im = ax.imshow(snap.T_tile, origin="lower", cmap=CMAP_T, extent=[0, 1.008, 0, 1.008]); mm_axes(ax)
cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.set_label("FEOL T (°C)"); cb.locator = MaxNLocator(3); cb.update_ticks()
save(fig, "fig6_tilemap")

# vertical profile above the hottest tile
ROWS = [("Substrate", ["Organic substrate"]), ("C4", ["C4 bumps + underfill"]), ("Interposer", ["Si interposer (IVR)", "Interposer BEOL"]),
        ("µbump", ["Micro-bumps + underfill"]), ("BSM", ["Backside metal BM1-BRDL"]), ("nTSV", ["Thinned Si + nTSV"]),
        ("FEOL", ["Logic FEOL + BPR"]), ("BEOL", ["Logic BEOL", "Cu hybrid bond"]), ("Memory", ["Memory BEOL", "Memory FEOL", "Memory Si"]),
        ("TIM", ["TIM"]), ("Heat sink", ["Heat-sink base (Al)"])]
prof = snap.G[ix, iy, :]; ys, ts = [], []
for r, (lab, mem) in enumerate(ROWS):
    ls = [L[names.index(q)] for q in mem if q in names]
    ys += [r, r + 1]; ts += [np.interp(min(l["z0"] for l in ls), z, prof), np.interp(max(l["z1"] for l in ls), z, prof)]
fig, ax = new(h=2.3)
ax.plot(ts, ys, "-", color=ORANGE)
fe = [lab for lab, _ in ROWS].index("FEOL"); ax.axhspan(fe, fe + 1, color=RED, alpha=0.10, lw=0)
tim = L[names.index("TIM")]
dT_tim = np.interp(tim["z0"], z, prof) - np.interp(tim["z1"], z, prof)
ax.set_yticks(np.arange(len(ROWS)) + 0.5)      # the TIM label carries the temperature drop across the TIM
ax.set_yticklabels([f"TIM ({dT_tim:.1f} K)" if r[0] == "TIM" else r[0] for r in ROWS], fontsize=FONT - 2)
for tl in ax.get_yticklabels():
    if tl.get_text() == "FEOL": tl.set_color(RED); tl.set_fontweight("bold")
ax.tick_params(axis="y", length=0); ax.set_ylim(0, len(ROWS)); ax.set_xlabel("T (°C)"); ax.grid(axis="x", alpha=0.3, lw=0.5)
ax.xaxis.set_major_locator(MaxNLocator(3))
save(fig, "fig6_vertical_profile")

# package cross-section through the hottest tile row
fig, ax = new(W_FULL, 2.0)
S = snap.G[:, iy, :]; X, Z = np.meshgrid(x / 1000, stretch(z), indexing="ij")
pc = ax.pcolormesh(X, Z, S, shading="gouraud", cmap=CMAP_T, norm=Normalize(st.T_AMB, S.max()), rasterized=True)
layer_ticks(ax, GROUPS); ax.set_ylim(0, len(L)); ax.set_xlim(-3, 3); ax.set_xlabel("x (mm)")
cb = fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("T (°C)"); cb.locator = MaxNLocator(4); cb.update_ticks()
save(fig, "fig6_package_xsec")

# die stack zoom (µbump .. TIM), die edges dashed
k0 = names.index("Micro-bumps + underfill"); k1 = names.index("TIM")
m = (z >= zb[k0] - 1e-9) & (z <= zb[k1 + 1] + 1e-9); mx = np.abs(x) <= 600
fig, ax = new(W_FULL, 1.7)
X, Z = np.meshgrid(x[mx] / 1000, stretch(z[m]), indexing="ij")
pc = ax.pcolormesh(X, Z, snap.G[:, iy, :][np.ix_(mx, m)], shading="gouraud", cmap=CMAP_T, rasterized=True)
DIE = [("µbump", "Micro-bumps + underfill", None), ("BSM", "Backside metal BM1-BRDL", None), ("nTSV", "Thinned Si + nTSV", None),
       ("FEOL", "Logic FEOL + BPR", None), ("BEOL", "Logic BEOL", "Cu hybrid bond"), ("Memory", "Memory BEOL", "Memory Si"), ("TIM", "TIM", None)]
layer_ticks(ax, DIE, k0, k1 + 1)
for s_ in (-1, 1): ax.axvline(s_ * st.DIE_HALF / 1000, color="cyan", lw=1.0, ls="--")
ax.set_ylim(k0, k1 + 1); ax.set_xlabel("x (mm)")
cb = fig.colorbar(pc, ax=ax, fraction=0.05, pad=0.02); cb.set_label("T (°C)"); cb.locator = MaxNLocator(4); cb.update_ticks()
save(fig, "fig6_die_xsec")
''')

# ---------------- electro-thermal iterations
md("""
## Electro-thermal feedback iterations (package FEM, lidless)

Same power map, design and package as Fig. 6 (`bspdn_coupled.electrothermal`). Iteration 0: electrical solve at 25 °C,
then the package FEM. Each further iteration: leakage(T) raises the tile power (Lim 2013), R(T) = R0 (1 + 0.0039 (T − 25 °C))
scales every drop and every metal loss, the IR drop is solved again at the hot power map, then the FEM again.
Loop gain = R_th × dP/dT (runaway if ≥ 1). Maps: tile FEOL temperature and worst static IR drop that each iteration
produced, one colour scale for all iterations (colour bars are separate files), plus the change from iteration 0 to the last.
The RL environment uses the same feedback with the fast Green's-matrix model, lagged by one RL step.
""")
code(r'''
ET = pl.electrothermal_iterations(n_iter=3)
EH = ET["history"]; it = [h["iteration"] for h in EH]
import pandas as pd
print(f"loop gain {ET['loop_gain']:.4f} (runaway if >= 1); change of FEOL max in the last iteration {ET['converged_dT_last_K']:.1e} K")
pd.DataFrame([{k: h[k] for k in ("iteration", "P_total_W", "leakage_W", "pdn_on_die_mW", "worst_IR_mV", "mean_IR_mV",
                                  "T_feol_max_C", "T_feol_mean_C")} for h in EH]).round(4)
''')
code(r'''
# scalars vs iteration (iteration 0 = electrical solve at 25 C)
fig, ax = new()
ax.plot(it, [h["T_feol_max_C"] for h in EH], "-o", color=RED, label="FEOL max")
ax.plot(it, [h["T_feol_mean_C"] for h in EH], "-s", color=ORANGE, label="FEOL mean")
ax.set_xticks(it); ax.set_xlabel("Iteration"); ax.set_ylabel("Temperature (°C)"); ax.legend(loc="center right")
save(fig, "fig_et_temperature_vs_iteration")

fig, ax = new()
ax.plot(it, [h["worst_IR_mV"] for h in EH], "-o", color=BLUE, label="worst tile")
ax.plot(it, [h["mean_IR_mV"] for h in EH], "-s", color=AQUA, label="die mean")
ax.set_xticks(it); ax.set_xlabel("Iteration"); ax.set_ylabel("Static IR drop (mV)"); ax.set_ylim(bottom=0); ax.legend(loc="center right")
save(fig, "fig_et_ir_vs_iteration")

fig, ax = new()
ax.plot(it, [1e3 * h["leakage_W"] for h in EH], "-o", color=GREY, label="leakage")
ax.plot(it, [h["pdn_on_die_mW"] for h in EH], "-s", color=INK, label="PDN loss on die")
ax.set_xticks(it); ax.set_xlabel("Iteration"); ax.set_ylabel("Power (mW)"); ax.set_ylim(bottom=0); ax.legend(loc="lower right")
save(fig, "fig_et_power_vs_iteration")

# maps of every iteration: FEOL temperature and worst static IR drop per tile (one colour scale each, separate colour bars)
MAP = 1.3
Tmin = min(h["Tl_feol"].min() for h in EH); Tmax = max(h["Tl_feol"].max() for h in EH); Dmax = max(h["drop"].max() for h in EH)
for h in EH:
    k = h["iteration"]
    for key, Z, cmap, lo, hi, ttl in (("T", h["Tl_feol"], CMAP_T, Tmin, Tmax, f"max {h['T_feol_max_C']:.2f} °C"),
                                      ("IR", h["drop"], CMAP_IR, 0, Dmax, f"max {h['worst_IR_mV']:.1f} mV")):
        fig, ax = new(MAP, MAP)
        ax.imshow(Z, origin="lower", cmap=cmap, vmin=lo, vmax=hi, extent=[0, 1.008, 0, 1.008]); boxed(ax)
        ax.set_title(f"Iteration {k}: {ttl}", fontsize=FONT - 1)
        save(fig, f"fig_et_iter{k}_{key}")
# change from iteration 0 to the last iteration
for key, Z, unit in (("T", EH[-1]["Tl_feol"] - EH[0]["Tl_feol"], "K"), ("IR", EH[-1]["drop"] - EH[0]["drop"], "mV")):
    fig, ax = new(MAP + 0.5, MAP)
    im = ax.imshow(Z, origin="lower", cmap="Purples", extent=[0, 1.008, 0, 1.008]); boxed(ax)
    ax.set_title(f"Iteration {it[-1]} − iteration 0", fontsize=FONT - 1)
    cb = fig.colorbar(im, ax=ax, fraction=0.06, pad=0.03); cb.set_label(f"Δ{key} ({unit})"); cb.locator = MaxNLocator(3); cb.update_ticks()
    save(fig, f"fig_et_change_{key}")
for key, cmap, lo, hi, lab in (("T", CMAP_T, Tmin, Tmax, "FEOL T (°C)"), ("IR", CMAP_IR, 0, Dmax, "Static IR drop (mV)")):
    fig = plt.figure(figsize=(MAP * 1.4, 0.45))
    cax = fig.add_axes([0.05, 0.62, 0.9, 0.3])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(lo, hi), cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label(lab); cb.locator = MaxNLocator(4); cb.update_ticks()
    save(fig, f"fig_et_colorbar_{key}")
''')

# ---------------- Fig 8
md("""
## Fig. 8: PPO training (lidless)

Same PPO, network and settings as `bspdn_rl/train.py` (`rl_config.toml [train]`: 200 updates × 16 episodes × 3 steps =
3,200 training power maps, 9,600 environment steps), plus a log of every step. The reward is the die reward of the step
(sum of the 100 tile rewards = minus the die cost). (c): the policy saved after 0, 16, 48, 112, 400, 1,600 and 3,200
episodes, run greedily on one unseen die; worst IR after every step of the episode (step 0 = cheapest-fit start).
""")
code(r'''
agent, log = pl.train(name="main", workers=3, ckpt_at=(0, 16, 48, 112, 400, 1600))
S = log["steps"]; step = np.arange(1, len(S) + 1)
rew = np.array([s["reward"] for s in S]); ir = np.array([s["worst_mV"] for s in S])
B = pl.get_env().rl["budgets"]; BUDGET = B["ir_budget_mV"]
def rolling(y, w=240):
    k = np.ones(w) / w; return np.convolve(y, k, mode="valid"), np.arange(w, len(y) + 1)
ck = pl.checkpoint_episodes("main", seeds=(900101,))
print(len(S), "training steps;", len(ck), "checkpoints")
''')
code(r'''
SHOW = (0, 48, 400, 3200)                 # checkpoints drawn in the episode graphs (saved: 0, 16, 48, 112, 400, 1600, 3200)
eps = [e for e in sorted({c["episodes"] for c in ck}) if e in SHOW]
cols = list(plt.cm.Blues(np.linspace(0.35, 0.85, len(eps) - 1))) + [ORANGE]
marks = ["o", "s", "^", "D", "v", "P", "X"]

# every training step (dots) and the moving mean
for y, lab, col, name in ((rew, "Reward per die", BLUE, "fig8_reward_vs_step"), (ir, "Peak IR drop (mV)", ORANGE, "fig8_ir_vs_step")):
    fig, ax = new()
    ax.plot(step / 1000, y, ".", color=col, alpha=0.15, ms=MS * 0.6, rasterized=True)
    m_, x_ = rolling(y); ax.plot(x_ / 1000, m_, "-", color=INK, lw=LW * 0.8)
    if name == "fig8_ir_vs_step": ax.axhline(BUDGET, color=RED, ls="--", lw=1)
    else:
        lo, hi = np.percentile(y, 1), y.max(); ax.set_ylim(lo - 0.05 * (hi - lo), hi + 0.08 * (hi - lo))
    ax.set_xlabel("Training step (×10³)"); ax.set_ylabel(lab); ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(4)); save(fig, name)
legend_only([Line2D([], [], ls="", marker=".", color=GREY, ms=6, label="each step"),
             Line2D([], [], color=INK, lw=LW * 0.8, label="moving mean (240)"),
             Line2D([], [], color=RED, ls="--", lw=1, label=f"IR budget {BUDGET:.0f} mV")], "fig8_legend_training", ncol=3, w=COL_W)

# greedy policy at saved checkpoints on one unseen die
for key, lab, name in (("worst_mV", "Peak IR drop (mV)", "fig8_ir_within_episode"), ("cost", "Die cost (= −reward)", "fig8_cost_within_episode")):
    fig, ax = new()
    for k, (c, e) in enumerate(zip(cols, eps)):
        h = next(q for q in ck if q["episodes"] == e)["hist"]
        s_ = np.array([q["step"] for q in h]) + (k - (len(eps) - 1) / 2) * 0.04
        ax.plot(s_, [q[key] for q in h], "-", marker=marks[k], color=c, lw=LW * (1.2 if e == eps[-1] else 0.9), ms=MS, mec="white", mew=0.5)
    if key == "worst_mV": ax.axhline(BUDGET, color=RED, ls="--", lw=1)
    ax.set_xticks(range(0, int(max(q["step"] for c in ck for q in c["hist"])) + 1))
    ax.set_xlabel("Step in one episode"); ax.set_ylabel(lab); ax.yaxis.set_major_locator(MaxNLocator(4)); save(fig, name)
legend_only([Line2D([], [], color=c, marker=marks[k], ms=MS, mec="white", mew=0.5, lw=LW * 0.9,
                    label=f"{e:,} ep." + (" (final)" if e == eps[-1] else "")) for k, (c, e) in enumerate(zip(cols, eps))],
            "fig8_legend_checkpoints", ncol=4, title="policy after", w=COL_W)
''')

# ---------------- Fig 9
md("""
## Fig. 9: 100 unseen dies

Random power maps from the training distribution with seeds 900000–900099 (training used seeds below 200000).
PPO = the trained policy (3 steps). Start = the cheapest design that fits the cells (where every episode begins).
Static: the RL model at the operating temperature. Dynamic: load step + clock ripple at the same power and R(T),
no decap cells or package C (conservative). Dashed: internal budget (25 mV static, 60 mV dynamic).
""")
code(r'''
U = pl.unseen_benchmark("main", n=100, workers=3)
DYN_BUDGET = 60.0
for kind, bud in (("static", BUDGET), ("dynamic", DYN_BUDGET)):
    data = [[d[k][f"{kind}_max"] for d in U] for k in ("cheapest", "PPO")]
    fig, ax = new(h=2.3)
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=LW),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for p_, c in zip(bp["boxes"], (GREY, ORANGE)): p_.set_facecolor(c); p_.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, (y, c) in enumerate(zip(data, (GREY, ORANGE))):
        ax.plot(i + 1 + rng.uniform(-0.12, 0.12, len(y)), y, "o", color=c, ms=MS * 0.5, alpha=0.8, mec="white", mew=0.3)
    ax.axhline(bud, color=RED, ls="--", lw=1)
    ax.text(0.97, 0.98, f"-- budget {bud:.0f} mV", color=RED, va="top", ha="right", fontsize=FONT - 2, transform=ax.transAxes)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Start", "PPO"]); ax.set_ylabel(f"{kind.capitalize()} IR drop (mV)")
    ax.yaxis.set_major_locator(MaxNLocator(5)); save(fig, f"fig9_unseen_{kind}")
    print(kind, "PPO median %.1f, max %.1f; over budget %d/100" % (np.median(data[1]), np.max(data[1]), sum(v > bud for v in data[1])))

# design cost, delta T and nTSV count of the same 100 dies (same box + dots style)
for key, lab, bud, fname in (("design_cost", "Design cost (a.u.)", None, "cost"), ("dT_max", "Max \u0394T (K)", 15.0, "dT"),
                             ("ntsv", "nTSV count (\u00d710$^3$)", None, "ntsv")):
    sc = 1e-3 if key == "ntsv" else 1.0
    data = [[d[k][key] * sc for d in U] for k in ("cheapest", "PPO")]
    fig, ax = new(h=2.3)
    bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops=dict(color=INK, lw=LW),
                    whiskerprops=dict(lw=0.8), capprops=dict(lw=0.8), boxprops=dict(lw=0.8))
    for p_, c in zip(bp["boxes"], (GREY, ORANGE)): p_.set_facecolor(c); p_.set_alpha(0.55)
    rng = np.random.default_rng(0)
    for i, (y, c) in enumerate(zip(data, (GREY, ORANGE))):
        ax.plot(i + 1 + rng.uniform(-0.12, 0.12, len(y)), y, "o", color=c, ms=MS * 0.5, alpha=0.8, mec="white", mew=0.3)
    if bud is not None and bud < 1.3 * max(max(v) for v in data):
        ax.axhline(bud, color=RED, ls="--", lw=1)
        ax.text(0.97, 0.98, f"-- limit {bud:.0f} K", color=RED, va="top", ha="right", fontsize=FONT - 2, transform=ax.transAxes)
    ax.set_xticks([1, 2]); ax.set_xticklabels(["Start", "PPO"]); ax.set_ylabel(lab)
    ax.yaxis.set_major_locator(MaxNLocator(5)); save(fig, f"fig9_unseen_{fname}")
    print(key, "start median %.2f, PPO median %.2f (%.0f %% change)" % (np.median(data[0]), np.median(data[1]),
          100 * (np.median(data[1]) / np.median(data[0]) - 1)))
''')

# ---------------- episode walk-through
md("""
## New figure (between Fig. 9 and Fig. 10): one episode, step by step

The trained policy on one unseen die (`EP_SEED`). Step 0 is the start design every episode begins with (the cheapest
option that still fits the cells of each tile). After every step the whole die is solved again and the policy sees the
new IR map. Top: power map and legend. Each row below is one step: static IR map (left, one colour scale for all rows,
budget contour dashed) and the design of each tile (right; colour = nTSV pitch, a black frame marks the tiles changed
since the row above). On die 900010 the policy still refines in step 2; on most dies it gets everything in step 1 and
then holds (set `EP_SEED = 900101` to see that case).
""")
code(r'''
EP_SEED = 900010
ep = pl.episode_steps("main", seed=EP_SEED)
st_ = ep["steps"]; T_ = len(st_) - 1; bud = ep["budget"]
pitch = np.array([o["pitch"] for o in ep["options"]])
PITCHES = sorted(set(pitch)); PCOL = [ORANGE, AQUA, BLUE]               # dense -> sparse
vmax = max(s["drop"].max() for s in st_)
YELLOW = "#f2a600"
for s in st_:
    print(f"step {s['step']}: peak {s['drop'].max():.2f} mV, die reward {s['reward']:.1f}, design cost {s['design']:.1f}, nTSV {s['ntsv']:.0f}")
''')

code(r'''
SHOW_STEPS = (0, 1, 2)                    # steps to draw (step 3 has no change on die 900010)
MAP = 1.3                                 # size of one map (inches)
ext = [0, 1.008, 0, 1.008]
# power map
fig, ax = new(MAP + 0.45, MAP)
imP = ax.imshow(ep["P_W_cm2"], origin="lower", cmap="Greys", extent=ext); boxed(ax); ax.set_title("Power map")
cb = fig.colorbar(imP, ax=ax, fraction=0.06, pad=0.03); cb.set_label("W/cm²"); cb.locator = MaxNLocator(3); cb.update_ticks()
save(fig, "fig_episode_power_map")
prev = None
for k in SHOW_STEPS:
    s = st_[k]
    # static IR map after this step (one colour scale for all steps; budget contour dashed)
    fig, ax = new(MAP, MAP)
    ax.imshow(s["drop"], origin="lower", cmap=CMAP_IR, vmin=0, vmax=vmax, extent=ext); boxed(ax)
    Xc, Yc = np.meshgrid((np.arange(10) + 0.5) * 0.1008, (np.arange(10) + 0.5) * 0.1008)
    if s["drop"].max() > bud: ax.contour(Xc, Yc, s["drop"], levels=[bud], colors=INK, linewidths=0.8, linestyles="--")
    ax.set_title(f"peak {s['drop'].max():.1f} mV")
    save(fig, f"fig_episode_step{k}_ir")
    # design of each tile after this step; black frame = changed since the previous step drawn
    fig, ax = new(MAP, MAP)
    pi = np.searchsorted(PITCHES, pitch[s["A"]])
    ax.imshow(pi, origin="lower", cmap=ListedColormap(PCOL), norm=BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3), extent=ext); boxed(ax)
    for (i, j) in np.ndindex(10, 10):
        o_ = ep["options"][s["A"][i, j]]
        if o_["bsm"] > min(q["bsm"] for q in ep["options"]):
            ax.add_patch(Rectangle((j * 0.1008, i * 0.1008), 0.1008, 0.1008, fill=False, ec="white", lw=0, hatch="////"))
        if o_["slit"] > min(q["slit"] for q in ep["options"]):
            ax.plot((j + 0.5) * 0.1008, (i + 0.5) * 0.1008, "s", color=YELLOW, ms=2.2, mec=INK, mew=0.4)
    nch = 0
    if prev is not None:
        ch = np.argwhere(s["A"] != prev["A"]); nch = len(ch)
        for (i, j) in ch: ax.add_patch(Rectangle((j * 0.1008, i * 0.1008), 0.1008, 0.1008, fill=False, ec=INK, lw=1.2))
    ax.set_title(f"cost {s['design']:.0f}" + ("" if prev is None else f", {nch} changed"))
    save(fig, f"fig_episode_step{k}_design")
    prev = s
# shared colour bar of the IR maps
fig = plt.figure(figsize=(MAP * 1.4, 0.45))
cax = fig.add_axes([0.05, 0.62, 0.9, 0.3])
cb = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, vmax), cmap=CMAP_IR), cax=cax, orientation="horizontal")
cb.set_label("Static IR drop (mV)"); cb.locator = MaxNLocator(4); cb.update_ticks()
save(fig, "fig_episode_colorbar")
legend_only([Patch(color=c, label=f"{p:g} µm pitch") for p, c in zip(PITCHES, PCOL)] + [
             Patch(facecolor=GREY, hatch="////", edgecolor="white", label="wide BSM"),
             Line2D([], [], marker="s", ls="", color=YELLOW, mec=INK, ms=3.5, label="840 nm slit"),
             Patch(facecolor="none", edgecolor=INK, lw=1.2, label="changed")], "fig_episode_legend", ncol=1)
''')

# ---------------- Fig 10
md("""
## Fig. 10: repeatability, PPO retrained N times

Each run trains a new policy (seed = run number, same settings) and evaluates it on its own 100 unseen dies
(seeds 10⁷ + 1000·run + i). The value per run is the mean over its 100 dies of the die's peak IR drop.
Long job: ~10–15 min per run on one core. Runs already in `out/repeat_K/` are kept, so the cell can be stopped and run
again. `N_RUNS = 50` is the full test; `PARALLEL` = runs at once (each ~2 GB RAM).
""")
code(r'''
N_RUNS, PARALLEL = 50, 3
RUN_LONG = os.environ.get("PAPER_RUN_LONG", "1") == "1"   # False: only plot the runs already in out/repeat/
if RUN_LONG:
    pl.repeatability(n_runs=N_RUNS, parallel=PARALLEL)
R = pl.load_repeatability()
print(len(R), "runs")
for kind, col in ((("static", BLUE), ("dynamic", ORANGE)) if len(R) >= 2 else ()):
    v = np.array([r[f"{kind}_max_mean"] for r in R])
    fig, ax = new(h=2.0)
    ax.hist(v, bins=min(12, max(4, len(v) // 4)), color=col, alpha=0.85, edgecolor="white", linewidth=0.8)
    ax.axvline(v.mean(), color=INK, ls="--", lw=1)
    ax.text(0.97, 0.97, f"n = {len(v)}\nmean {v.mean():.2f}\nSD {v.std(ddof=1) if len(v) > 1 else 0:.2f} mV",
            transform=ax.transAxes, ha="right", va="top", fontsize=FONT - 2)
    ax.set_xlabel(f"Mean {kind} IR (mV)"); ax.set_ylabel("Training runs"); ax.xaxis.set_major_locator(MaxNLocator(4))
    ax.yaxis.set_major_locator(MaxNLocator(integer=True)); ax.set_ylim(top=ax.get_ylim()[1] * 1.35)
    save(fig, f"fig10_repeat_{kind}")
''')

# ---------------- App 1
md("""
## Appendix Fig. 1: full netlist vs extracted model

50 random 2 × 2 domains at the validation scale (tile 10.08 µm, `bspdn_tiles.validate.validate_domain`): random
tile configuration, random templates, random tile power 20–200 W/cm². "Full netlist" = every rail segment,
via, nTSV, strap and cell, solved as one flat circuit (the Python MNA that `bspdn_tiles` checks against ngspice).
In the figure the full netlist has its rails cut at the tile edges, as in the model, so it checks the reduction itself.
Static: DC solve. Dynamic: transient of the full netlist vs the quasi-static reduced model. One point per tile;
error = model − full netlist, in µV. All numbers quoted in the text come from `pl.netlist_errors` and
`pl.die_solve_time` and are printed below, including the limitation: the same model against a full netlist with the
rails continuous across the tile edges (static only).
""")
code(r'''
V = pl.netlist_validation(n=50, workers=2)          # cached in out/netlist_validation.json
E = pl.netlist_errors(V)
S = E["summary"]
print(f"{S['n_domains']} domains, {S['n_tiles']} tiles; mean full-netlist drop: static {S['full_static_mean_mV']:.3f} mV, "
      f"dynamic {S['full_dynamic_mean_mV']:.2f} mV")
for k in ("static", "dynamic", "static_continuous"):
    print(f"{k:18s}: mean {S[k]['mean_uV']:+.3g} µV, max |err| {S[k]['max_abs_uV']:.3g} µV")
print(f"full netlist: {S['elements_per_domain']:.3g} elements per domain; transient full / model: "
      f"{S['t_full_transient_s']:.1f} s / {S['t_model_dynamic_s']:.2f} s")
T = pl.die_solve_time()
print(f"one die evaluation of the RL environment: {1e3 * T['t_die_eval_s']:.0f} ms; "
      f"full netlist of the die (estimate, by area): {T['elements_die_estimate']:.2g} elements")
for kind in ("static", "dynamic"):
    f, r, e = E[f"full_{kind}"], E[f"model_{kind}"], E["err_uV"][kind]
    # parity plot, one point per tile
    fig, ax = new(h=1.75)
    lim = [0, max(f.max(), r.max()) * 1.05]
    ax.plot(lim, lim, "--", color=GREY, lw=0.8)
    ax.plot(f, r, "o", color=BLUE, ms=MS * 0.7, alpha=0.8, mec="white", mew=0.3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("Full netlist (mV)"); ax.set_ylabel(f"Model, {kind} (mV)")
    ax.xaxis.set_major_locator(MaxNLocator(3)); ax.yaxis.set_major_locator(MaxNLocator(3))
    save(fig, f"appfig1_{kind}_parity")
    # absolute error histogram
    fig, ax = new(h=1.75)
    span = max(np.abs(e).max() * 1.1, 1.0)
    ax.hist(e, bins=np.linspace(-span, span, 21), color=BLUE, alpha=0.85, edgecolor="white", linewidth=0.5)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlabel("Error (µV)"); ax.set_ylabel("Tiles")
    fmt = lambda x: f"{x:.0f}" if abs(x) >= 1 else f"{x:.3f}"
    left = kind == "static"   # static bars sit at 0, so put the text on the left
    ax.text(0.03 if left else 0.97, 0.97, f"{len(e)} tiles\n" + ("" if left else f"mean {fmt(e.mean())} µV\n")
            + f"max {fmt(np.abs(e).max())} µV", transform=ax.transAxes, ha="left" if left else "right", va="top",
            fontsize=FONT - 2)
    ax.xaxis.set_major_locator(MaxNLocator(4))
    save(fig, f"appfig1_{kind}_error")
''')

# ---------------- App 2
md("""
## Appendix Fig. 2: compact RC model vs package FEM (ΔT)

50 power maps from the training distribution (seeds 800000–800049), lidless, heat in the FEOL. ΔT = rise above the
25 °C ambient. The RC model has one die node, so it predicts the die-mean FEOL temperature; it is compared with the FEM
die mean (what it models) and with the FEM maximum (what a designer needs).
""")
code(r'''
RF = pl.rc_vs_fem(50)
T0 = RF[0]["T_amb"]
fem_mean = np.array([r["fem_T_mean"] for r in RF]) - T0; fem_max = np.array([r["fem_T_max"] for r in RF]) - T0
rc = np.array([r["rc_T_mean"] for r in RF]) - T0
fig, ax = new(h=2.0); lim = [0, max(fem_max.max(), rc.max()) * 1.08]
ax.plot(lim, lim, "--", color=GREY, lw=0.8)
ax.plot(fem_mean, rc, "o", color=BLUE, ms=MS * 0.8, mec="white", mew=0.3, label="FEM mean")
ax.plot(fem_max, rc, "s", color=ORANGE, ms=MS * 0.8, mec="white", mew=0.3, label="FEM max")
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_xlabel("FEM ΔT (K)"); ax.set_ylabel("RC ΔT (K)")
ax.legend(loc="upper left", title="RC vs", fontsize=FONT - 2, title_fontsize=FONT - 2)
ax.xaxis.set_major_locator(MaxNLocator(4)); ax.yaxis.set_major_locator(MaxNLocator(4))
save(fig, "appfig2_parity")
e_mean = 100 * (rc - fem_mean) / fem_mean; e_max = 100 * (rc - fem_max) / fem_max
fig, ax = new(h=2.0)
bins = np.linspace(min(e_mean.min(), e_max.min()) - 1, max(e_mean.max(), e_max.max()) + 1, 26)
ax.hist(e_mean, bins=bins, color=BLUE, alpha=0.8, edgecolor="white", linewidth=0.5, label="FEM mean")
ax.hist(e_max, bins=bins, color=ORANGE, alpha=0.8, edgecolor="white", linewidth=0.5, label="FEM max")
ax.axvline(0, color=INK, lw=0.8); ax.set_xlabel("ΔT error (%)"); ax.set_ylabel("Power maps")
ax.legend(loc="upper left", title="RC vs", fontsize=FONT - 2, title_fontsize=FONT - 2)
ax.xaxis.set_major_locator(MaxNLocator(4))
save(fig, "appfig2_error")
print("RC vs FEM mean: mean %+.1f %%, range %+.1f..%+.1f %%" % (e_mean.mean(), e_mean.min(), e_mean.max()))
print("RC vs FEM max : mean %+.1f %%, range %+.1f..%+.1f %%" % (e_max.mean(), e_max.min(), e_max.max()))
''')

nb = nbf.v4.new_notebook(); nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "/tmp/code/bspdn_paper/paper_figures.ipynb")
print(len(C), "cells")
