"""plots.py -- figures of the RL run: very large text, few words."""
from __future__ import annotations
import os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 24, "axes.titlesize": 30, "axes.labelsize": 26, "xtick.labelsize": 22,
                     "ytick.labelsize": 22, "legend.fontsize": 22, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 110, "savefig.bbox": "tight"})
INK, INK2 = "#191919", "#666666"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
BLUES = ["#cce3fd", "#6aabf1", "#1757ac"]          # sparse -> dense pitch


def _save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p); plt.close(fig)
    return p


def learning(package):
    log = json.load(open(os.path.join(HERE, "out", f"train_{package}.json")))
    u = np.array([r["update"] for r in log])
    k = 9
    sm = lambda y: np.convolve(np.pad(y, (k // 2, k // 2), mode="edge"), np.ones(k) / k, mode="valid")
    fig, ax = plt.subplots(1, 2, figsize=(18, 7))
    d = np.array([r["design"] for r in log])
    ax[0].plot(u, d, color=BLUE, alpha=0.25, lw=2); ax[0].plot(u, sm(d), color=BLUE, lw=4)
    ax[0].set_title("Design cost"); ax[0].set_xlabel("Training update")
    w = np.array([r["worst_mV"] for r in log])
    ax[1].plot(u, w, color=AQUA, alpha=0.25, lw=2); ax[1].plot(u, sm(w), color=AQUA, lw=4)
    ax[1].axhline(25, color=ORANGE, lw=3, ls="--"); ax[1].text(u[-1], 25.3, "budget", color=ORANGE, ha="right", va="bottom")
    ax[1].set_title("Worst IR drop (mV)"); ax[1].set_xlabel("Training update")
    fig.suptitle(f"RL learning, {package}", fontsize=32, y=1.04)
    return _save(fig, f"learning_{package}.png")


def design_map(lib, A, package, tag):
    pitches = sorted({o.pitch for o in lib.opts}, reverse=True)       # sparse -> dense
    Pm = np.vectorize(lambda a: pitches.index(lib.opts[a].pitch))(A)
    fig, ax = plt.subplots(figsize=(11, 10.5))
    ax.imshow(Pm, cmap=ListedColormap(BLUES), norm=BoundaryNorm([-.5, .5, 1.5, 2.5], 3), origin="lower")
    for i in range(A.shape[0]):
        for j in range(A.shape[1]):
            o = lib.opts[A[i, j]]
            s = ("S" if o.keepout == "none" else "") + ("W" if o.bsm_w > 0.3 else "") + ("L" if o.slit_nm > 500 else "")
            if s:
                ax.text(j, i, s, ha="center", va="center", fontsize=20, fontweight="bold",
                        color="white" if Pm[i, j] == 2 else INK)
    ax.set_xticks([]); ax.set_yticks([])
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=c, label=f"{p:.1f} µm") for c, p in zip(BLUES, pitches)], loc="upper center",
              bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, title="nTSV pitch")
    ax.set_title(f"RL design, {package}\nS slit-first   W wide BSM   L long slit", fontsize=26)
    return _save(fig, f"design_{package}_{tag}.png")


def heat(Z, title, unit, name, cmap, vmax=None, budget=None):
    fig, ax = plt.subplots(figsize=(11, 10))
    im = ax.imshow(Z, cmap=cmap, origin="lower", vmin=0, vmax=vmax or Z.max())
    i, j = np.unravel_index(Z.argmax(), Z.shape)
    ax.text(j, i, f"{Z.max():.0f}", ha="center", va="center", fontsize=26, fontweight="bold", color="white")
    ax.set_xticks([]); ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label(unit)
    ax.set_title(title)
    return _save(fig, name)


def compare(out, package):
    tags = list(out["maps"])
    fig, axs = plt.subplots(1, len(tags), figsize=(9 * len(tags), 8), squeeze=False)
    for ax, tag in zip(axs[0], tags):
        D = out["maps"][tag]["designs"]
        names = list(D)
        c = [D[n]["cost"] - D[n].get("dT_penalty", 0) for n in names]
        cols = [INK2 if n == "cheapest" else (BLUE if n == "RL" else AQUA) for n in names]
        b = ax.bar(range(len(names)), c, color=cols, width=0.6)
        for k, n in enumerate(names):
            ax.text(k, c[k], f"{c[k]:.0f}", ha="center", va="bottom", fontsize=24)
        ax.set_xticks(range(len(names))); ax.set_xticklabels([n.replace(" + ", "+\n") for n in names])
        ax.set_title(f"{out['maps'][tag]['peak_W_cm2']:.0f} W/cm²"); ax.set_ylabel("Cost (design + IR)")
    fig.suptitle(f"Lower is better, {package}", fontsize=32, y=1.04)
    return _save(fig, f"compare_{package}.png")


def push_pull(lib, env, package):
    """Every option on a uniform die (project map): design cost (pull) vs worst IR drop (push)."""
    env.reset(P=lib.P)
    pts = []
    for a in range(lib.k):
        A = np.full((10, 10), a)
        m = env._evaluate(A); m = env._evaluate(A)
        pts.append((lib.option_cost(a), m["worst_mV"], lib.opts[a]))
    fig, ax = plt.subplots(figsize=(14, 9))
    pitches = sorted({o.pitch for o in lib.opts}, reverse=True)
    for c, w, o in pts:
        col = BLUES[pitches.index(o.pitch)]
        mk = "s" if o.keepout == "none" else "o"
        ax.scatter(c, w, s=420 if o.bsm_w > 0.3 else 220, marker=mk, color=col, edgecolor=INK, lw=1.5, zorder=3)
    ax.axhline(lib.rl["budgets"]["ir_budget_mV"], color=ORANGE, lw=3, ls="--")
    ax.text(ax.get_xlim()[1], lib.rl["budgets"]["ir_budget_mV"], " budget", va="center", color=ORANGE)
    ax.set_xlabel("Design cost per tile (pull)"); ax.set_ylabel("Worst IR drop, mV (push)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", ms=16, color=c, mec=INK, label=f"{p:.1f} µm") for c, p in zip(BLUES, pitches)]
    h += [Line2D([], [], marker="s", ls="", ms=16, color="white", mec=INK, label="slit-first"),
          Line2D([], [], marker="o", ls="", ms=24, color="white", mec=INK, label="wide BSM")]
    ax.legend(handles=h, frameon=False, loc="upper right")
    ax.set_title("Push vs pull: each option on the whole die")
    return _save(fig, f"push_pull_{package}.png")


def all_figs(lib, env, package, designs, out):
    ps = [learning(package)]
    P, res = designs["project"]
    A, m = res["RL"]
    ps.append(design_map(lib, A, package, "project"))
    if "200Wcm2" in designs:
        ps.append(design_map(lib, designs["200Wcm2"][1]["RL"][0], package, "200Wcm2"))
    if "fem_check" in out:
        ir = np.array(out["fem_check"]["ir_map_mV"]); T = np.array(out["fem_check"]["T_tile_C"]) - 25
    else:
        ir, T = m["drop"], m["dT"]
    B = lib.rl["budgets"]
    ps.append(heat(ir, f"IR drop, {package}", "mV", f"ir_map_{package}.png", "Blues", budget=B["ir_budget_mV"]))
    ps.append(heat(T, f"ΔT, {package}", "K above 25 °C", f"dT_map_{package}.png", "Oranges", budget=B["dT_limit_K"]))
    ps.append(compare(out, package))
    ps.append(push_pull(lib, env, package))
    return ps
