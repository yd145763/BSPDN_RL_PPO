"""schematic.py -- three schematic diagrams of the PPO design loop (large text) -> figs/schematic/*.png|pdf

  rl_loop      one episode: power map -> per-tile state -> shared network (masked softmax) -> 24 options -> die solve
               (leakage(T), IR, R(T), dT = G P) -> per-tile reward, 3 refinement steps
  ppo_update   after 16 episodes: returns, critic V(s), advantage, clipped policy update, entropy, Adam
  one_tile     one tile's 45 state numbers -> 45-64-64-24 network -> mask -> probabilities -> pitch x slit x keep-out x BSM
"""
from __future__ import annotations
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(HERE, "figs", "schematic")
os.makedirs(OUTD, exist_ok=True)
NAVY, INK, INK2, ORANGE, GREEN, RED = "#0f3d7e", "#191919", "#666666", "#f47230", "#008a17", "#dc3c3d"
F_AG, F_SIM, F_RW, F_GR = "#fde3d3", "#dbe7f7", "#d9f2e3", "#f0f0f0"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUTD, f"{name}.{ext}"), dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def box(ax, x, y, w, h, fc, ec, title=None, body=None, ts=26, bs=19, tdy=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.25", fc=fc, ec=ec, lw=3))
    if title:
        ax.text(x + w / 2, y + h - (tdy or 0.45), title, ha="center", va="top", fontsize=ts, fontweight="bold", color=INK)
    if body:
        ax.text(x + w / 2, y + h / 2 - (0.25 if title else 0), body, ha="center", va="center", fontsize=bs, color=INK,
                linespacing=1.35)


def arrow(ax, a, b, col=INK, lw=4, txt=None, tx=0, ty=0.25, ts=18, cs="arc3", ha="center"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=32, color=col, lw=lw, connectionstyle=cs))
    if txt:
        ax.text((a[0] + b[0]) / 2 + tx, (a[1] + b[1]) / 2 + ty, txt, ha=ha, va="bottom", fontsize=ts, color=col,
                fontweight="bold")


def mini_map(ax, x, y, s, seed=3, cmap="YlOrRd"):
    rng = np.random.default_rng(seed)
    c = (np.arange(10) + .5) / 10; X, Y = np.meshgrid(c, c)
    Z = 0.2 + np.exp(-((X - .3) ** 2 + (Y - .65) ** 2) / .02) + .7 * np.exp(-((X - .7) ** 2 + (Y - .3) ** 2) / .015)
    ax.imshow(Z, cmap=cmap, extent=(x, x + s, y, y + s), origin="lower", zorder=3)
    ax.add_patch(Rectangle((x, y), s, s, fc="none", ec=INK, lw=2, zorder=4))
    return Z


# ---------------------------------------------------------------------------------------------------------------------
def rl_loop():
    fig, ax = plt.subplots(figsize=(22, 12.5))
    ax.set_xlim(0, 22); ax.set_ylim(0, 12.5); ax.axis("off")
    ax.text(11, 12.3, "One RL episode: every tile chooses, the die is solved, every tile is scored",
            ha="center", va="top", fontsize=34, fontweight="bold", color=NAVY)
    # 1 power map
    ax.text(2.2, 10.9, "① Power map", ha="center", fontsize=24, fontweight="bold", color=NAVY)
    mini_map(ax, 0.4, 7.0, 3.6)
    ax.text(2.2, 6.6, "10 × 10 tiles\nrandom, 100–200 W/cm²", ha="center", va="top", fontsize=17, color=INK2)
    # 2 per-tile state
    box(ax, 5.0, 6.3, 4.2, 4.9, F_GR, INK2, "② State per tile", "own + neighbour power\ncell demand\nposition, package\n"
        "current design\nlast IR / 25 mV\nlast ΔT / 15 K", ts=23, bs=18)
    ax.text(7.1, 5.9, "45 numbers × 100 tiles", ha="center", va="top", fontsize=17, color=INK2)
    arrow(ax, (4.1, 8.8), (4.95, 8.8))
    # 3 agent
    box(ax, 10.1, 6.3, 4.6, 4.9, F_AG, ORANGE, "③ Agent (PPO)", "one shared network\n45 → 64 → 64 → 24\n\nmask: utilisation > 0.88\nsoftmax → sample",
        ts=23, bs=18)
    ax.text(12.4, 5.9, "same weights for all 100 tiles", ha="center", va="top", fontsize=17, color=INK2)
    arrow(ax, (9.25, 8.8), (10.05, 8.8))
    # 4 options grid
    ax.text(18.2, 10.9, "④ 1 of 24 options per tile", ha="center", fontsize=24, fontweight="bold", color=NAVY)
    rows = [("nTSV pitch", "6.3 · 12.6 · 25.2 µm"), ("slit length", "420 · 840 nm"), ("keep-out", "50 nm · slit-first"),
            ("BSM strap", "0.224 · 0.448 µm")]
    for k, (a, b) in enumerate(rows):
        yy = 9.9 - k * 0.85
        ax.text(15.6, yy, a, ha="left", va="center", fontsize=19, fontweight="bold", color=INK)
        ax.text(21.7, yy, b, ha="right", va="center", fontsize=19, color=INK)
    ax.text(18.65, 6.55, "3 × 2 × 2 × 2 = 24", ha="center", fontsize=21, fontweight="bold", color=ORANGE)
    arrow(ax, (14.75, 8.8), (15.45, 8.8), col=ORANGE)
    # 5 simulator chain
    box(ax, 8.0, 1.0, 13.6, 3.7, F_SIM, NAVY)
    ax.text(14.8, 4.45, "⑤ Whole-die solve (≈ 50 ms)", ha="center", va="top", fontsize=24, fontweight="bold", color=NAVY)
    steps = [("leakage(T)", "hot tiles\nleak more"), ("IR solve", "domain\nnetwork"), ("R(T)", "hot wires\nresist more"),
             ("ΔT = G · P", "FEM Green's\nmatrix")]
    for k, (a, b) in enumerate(steps):
        x = 8.4 + k * 3.3
        box(ax, x, 1.3, 2.7, 2.4, "white", NAVY, a, b, ts=20, bs=16, tdy=0.3)
        if k:
            arrow(ax, (x - 0.58, 2.5), (x - 0.05, 2.5), col=NAVY, lw=3)
    arrow(ax, (18.6, 6.3), (17.5, 4.75), col=ORANGE, txt="100 choices", tx=0.6, ty=0.0, ha="left")
    # 6 reward
    box(ax, 0.4, 1.0, 6.0, 3.7, F_RW, GREEN, "⑥ Reward per tile",
        "− design cost (nTSVs, lost cells,\n   slit-first, wide strap)\n− penalties (IR > 25 mV,\n   > 15 % VDD, ΔT > 15 K, fit)",
        ts=23, bs=17)
    arrow(ax, (7.95, 2.85), (6.45, 2.85), col=GREEN, txt="IR, ΔT\nper tile", ty=0.12, ts=17)
    # loop back
    arrow(ax, (3.6, 4.75), (6.2, 6.25), col=GREEN, cs="arc3,rad=-0.25")
    ax.text(5.0, 5.0, "new state", ha="left", fontsize=18, color=GREEN, fontweight="bold")
    ax.text(11, 0.2, "Repeat ②–⑥ for 3 steps; the next step sees the IR drop and ΔT of this one.",
            ha="center", fontsize=21, color=INK)
    save(fig, "rl_loop")


# ---------------------------------------------------------------------------------------------------------------------
def ppo_update():
    fig = plt.figure(figsize=(22, 12.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 22); ax.set_ylim(0, 12.5); ax.axis("off")
    ax.text(11, 12.3, "How PPO learns: after every 16 dies, one update", ha="center", va="top", fontsize=34,
            fontweight="bold", color=NAVY)
    box(ax, 0.4, 7.2, 4.6, 4.0, F_GR, INK2, "① Play 16 dies", "16 × 3 steps × 100 tiles\n= 4,800 samples\n\n(state, option, prob, reward)",
        ts=24, bs=20)
    box(ax, 6.0, 7.2, 4.6, 4.0, F_RW, GREEN, "② Return G", "reward now\n+ 0.9 × reward later\n\nper tile, per step", ts=24, bs=21)
    box(ax, 11.6, 7.2, 4.6, 4.0, F_SIM, NAVY, "③ Critic V(s)", "second network\npredicts G\nfrom the state", ts=24, bs=21)
    box(ax, 17.2, 7.2, 4.4, 4.0, "#fff3c4", "#d28e05", "④ Advantage", "A = G − V(s)\n\nA > 0: better than expected\nA < 0: worse",
        ts=24, bs=19)
    arrow(ax, (5.05, 9.2), (5.95, 9.2)); arrow(ax, (10.65, 9.2), (11.55, 9.2)); arrow(ax, (16.25, 9.2), (17.15, 9.2))
    # actor update
    box(ax, 6.0, 0.8, 9.0, 5.4, F_AG, ORANGE, "⑤ Actor update (clipped)",
        "ratio r = π_new(option) / π_old(option)\n\nloss = − min( r · A ,  clip(r, 0.8, 1.2) · A )\n"
        "        − 0.01 × entropy\n\nAdam, 4 passes over the 4,800 samples", ts=23, bs=19)
    arrow(ax, (18.0, 7.15), (15.05, 5.9), col="#d28e05", txt="A", tx=0.2, ty=0.1, ts=22)
    ax.text(13.9, 6.95, "critic is trained to match G", ha="center", va="top", fontsize=17, color=NAVY, fontweight="bold")
    arrow(ax, (5.95, 3.5), (2.7, 7.15), col=ORANGE, cs="arc3,rad=-0.3", txt="new policy", tx=-1.6, ty=-0.4)
    # clip plot
    a2 = fig.add_axes([0.74, 0.08, 0.23, 0.32])
    r = np.linspace(0.4, 1.8, 300)
    a2.plot(r, np.minimum(r, np.clip(r, .8, 1.2)), color=GREEN, lw=5, label="A > 0")
    a2.plot(r, -np.maximum(r, np.clip(r, .8, 1.2)), color=RED, lw=5, label="A < 0")
    a2.axvspan(0.8, 1.2, color="#eeeeee", zorder=0)
    a2.set_xlabel("ratio r", fontsize=19); a2.set_ylabel("gain", fontsize=19)
    a2.set_xticks([0.8, 1.0, 1.2]); a2.set_yticks([]); a2.tick_params(labelsize=16)
    a2.spines[["top", "right"]].set_visible(False)
    a2.legend(fontsize=17, frameon=False, loc="center")
    a2.set_title("no gain beyond ±20 %", fontsize=19, fontweight="bold")
    ax.text(3.0, 2.2, "200 updates\n= 3,200 dies\n≈ 4–8 min", ha="center", va="center", fontsize=24, fontweight="bold", color=NAVY)
    save(fig, "ppo_update")


# ---------------------------------------------------------------------------------------------------------------------
def one_tile():
    fig = plt.figure(figsize=(22, 12.5))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 22); ax.set_ylim(0, 12.5); ax.axis("off")
    ax.text(11, 12.3, "One tile: what it sees, what it picks", ha="center", va="top", fontsize=34, fontweight="bold", color=NAVY)
    groups = [("power", "own, neighbours, 3 × 3, die mean, peak", 5, "#fbd0b9"),
              ("cells", "demand, best utilisation, nothing fits", 3, "#fde3a7"),
              ("place", "distance to edge, package", 2, "#e0e0e0"),
              ("IR", "own, neighbours, die worst (÷ 25 mV)", 3, "#c6dcf7"),
              ("ΔT", "own, die worst (÷ 15 K)", 2, "#f7c6c6"),
              ("step", "1, 2 or 3", 1, "#e0e0e0"),
              ("design", "current option (5 + 24 one-hot)", 29, "#d9f2e3")]
    ax.text(3.9, 11.0, "State: 45 numbers", ha="center", fontsize=25, fontweight="bold", color=NAVY)
    y = 10.4
    for nm, d, n, c in groups:
        h = 0.95 if n < 20 else 1.4
        ax.add_patch(FancyBboxPatch((0.4, y - h), 7.0, h - 0.1, boxstyle="round,pad=0.01,rounding_size=0.12", fc=c, ec="none"))
        ax.text(0.6, y - h / 2 - 0.05, f"{nm}", ha="left", va="center", fontsize=20, fontweight="bold", color=INK)
        ax.text(7.2, y - h / 2 - 0.05, f"{n}", ha="right", va="center", fontsize=20, fontweight="bold", color=INK)
        ax.text(1.85, y - h / 2 - 0.05, d, ha="left", va="center", fontsize=16.5, color=INK)
        y -= h
    # network
    xs = [8.6, 10.2, 11.8, 13.4]; ns = [9, 7, 7, 8]; labs = ["45", "64", "64", "24"]
    pts = []
    for x, n in zip(xs, ns):
        yy = np.linspace(3.2, 9.6, n); pts.append(yy)
    for k in range(3):
        for a in pts[k]:
            for b in pts[k + 1]:
                ax.plot([xs[k], xs[k + 1]], [a, b], color="#c9c9c9", lw=0.8, zorder=1)
    for x, yy, l in zip(xs, pts, labs):
        ax.scatter([x] * len(yy), yy, s=260, color=ORANGE if l == "24" else NAVY, zorder=3)
        ax.text(x, 2.5, l, ha="center", fontsize=21, fontweight="bold", color=INK)
    ax.text(11.0, 11.0, "Shared network", ha="center", fontsize=25, fontweight="bold", color=NAVY)
    ax.text(11.0, 10.3, "same for every tile", ha="center", fontsize=18, color=INK2)
    ax.text(11.0, 1.7, "tanh layers → 24 scores", ha="center", fontsize=18, color=INK2)
    arrow(ax, (7.55, 6.4), (8.3, 6.4))
    # probabilities
    a2 = fig.add_axes([0.66, 0.36, 0.31, 0.42])
    rng = np.random.default_rng(4)
    z = rng.normal(0, 1, 24); z[16] += 3.2; z[20] += 2.0; z[4] += 1.2
    mask = np.ones(24, bool); mask[[1, 3, 6, 7, 9]] = False
    p = np.exp(z) * mask; p /= p.sum()
    cols = [ORANGE if k == p.argmax() else ("#cfcfcf" if not mask[k] else "#6aabf1") for k in range(24)]
    a2.bar(range(24), np.where(mask, p, 0.02), color=cols, width=0.8)
    for k in np.flatnonzero(~mask):
        a2.text(k, 0.03, "×", ha="center", fontsize=20, color=RED, fontweight="bold")
    a2.set_xticks([]); a2.set_yticks([]); a2.spines[["top", "right", "left"]].set_visible(False); a2.set_ylim(0, p.max() * 1.15)
    a2.set_xlabel("24 options (example values)", fontsize=19)
    a2.set_title("Masked softmax → probabilities", fontsize=23, fontweight="bold", color=NAVY, pad=20)
    kb = int(p.argmax())
    a2.text(kb, p[kb] + 0.005, "picked", ha="center", va="bottom", fontsize=18, color=ORANGE, fontweight="bold")
    a2.text(5, max(p) * 0.85, "× = utilisation > 0.88", ha="center", fontsize=16, color=RED)
    arrow(ax, (13.75, 6.4), (14.4, 6.4), col=ORANGE)
    # decoded option
    box(ax, 14.6, 0.4, 7.0, 2.7, F_AG, ORANGE, "Picked option",
        "pitch 25.2 µm · slit 420 nm\nslit-first · normal BSM strap", ts=24, bs=22)
    arrow(ax, (18.1, 3.85), (18.1, 3.15), col=ORANGE)
    ax.text(3.9, 0.7, "Training: sample from the probabilities.\nFinal design: take the highest.", ha="center", fontsize=21, color=INK)
    save(fig, "one_tile")


if __name__ == "__main__":
    rl_loop(); ppo_update(); one_tile()
