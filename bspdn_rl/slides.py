"""slides.py -- two result slides of the RL run (16:9, very large text) + the panels as separate figures.

    python slides.py          (needs out/policy_ck_lidded_*.npz from the checkpoint run and out/benchmark_lidded.json)

Writes figs/slides/slide_episode.(png|pdf), slide_works.(png|pdf), panel_*.png|pdf and slides_rl.pptx (if python-pptx).
"""
from __future__ import annotations
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from matplotlib.colors import ListedColormap, BoundaryNorm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb, env as en, train as tr, search as se

OUTD = os.path.join(HERE, "figs", "slides")
os.makedirs(OUTD, exist_ok=True)
NAVY, INK, INK2 = "#0f3d7e", "#191919", "#666666"
ORANGE, RED, GREEN = "#f47230", "#dc3c3d", "#008a17"
BLUES = {25.2: "#cce3fd", 12.6: "#6aabf1", 6.3: "#1757ac"}
LET = {25.2: "S", 12.6: "M", 6.3: "D"}
PKG = "lidded"
EPISODE_SEED = 900101                # an unseen die (training seeds < 200000)
CKPTS = [("untrained", 0), ("u0", 16), ("u6", 112), ("u25", 416), ("u199", 3200)]


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUTD, f"{name}.{ext}"), dpi=150 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def trajectory(env, agent, P):
    o = env.reset(P=P); M = env.mask.reshape(-1, env.k)
    ms = [env.m]; done = False
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a); ms.append(m)
    return ms


def label(lib, a):
    o = lib.opts[a]
    p = round(o.pitch, 1)
    return LET[p] + ("s" if o.keepout == "none" else "") + ("w" if o.bsm_w > 0.3 else ""), BLUES[p], p


def draw_design(ax, lib, A, prev=None, fs=13):
    n = A.shape[0]
    for i in range(n):
        for j in range(n):
            t, c, p = label(lib, A[i, j])
            y = n - 1 - i                                         # row 0 at the bottom of the die -> drawn at bottom
            ax.add_patch(Rectangle((j, i), 1, 1, fc=c, ec="white", lw=1))
            ax.text(j + .5, i + .5, t, ha="center", va="center", fontsize=fs, fontweight="bold",
                    color="white" if p == 6.3 else INK)
            if prev is not None and prev[i, j] != A[i, j]:
                ax.add_patch(Rectangle((j + .06, i + .06), .88, .88, fc="none", ec=ORANGE, lw=3))
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal"); ax.axis("off")


def draw_ir(ax, Z, budget, vmax, fs=10):
    n = Z.shape[0]
    ax.imshow(Z, cmap="RdYlGn_r", vmin=10, vmax=vmax, origin="lower", extent=(0, n, 0, n))
    for i in range(n):
        for j in range(n):
            if Z[i, j] >= budget + 0.5:
                ax.text(j + .5, i + .5, f"{Z[i, j]:.0f}", ha="center", va="center", fontsize=fs, fontweight="bold", color="white")
    ax.set_xlim(0, n); ax.set_ylim(0, n); ax.set_aspect("equal"); ax.axis("off")


def loop_diagram(ax):
    ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off")
    for x, fc, ec, t1, t2 in ((0.1, "#fde3d3", ORANGE, "AGENT", "per-tile\nnetwork (PPO)"),
                              (6.5, "#dbe7f7", NAVY, "SIMULATOR", "IR solve +\nFEM heat")):
        ax.add_patch(FancyBboxPatch((x, 0.6), 3.4, 2.8, boxstyle="round,pad=0.05,rounding_size=0.4", fc=fc, ec=ec, lw=3))
        ax.text(x + 1.7, 2.65, t1, ha="center", va="center", fontsize=21, fontweight="bold", color=INK)
        ax.text(x + 1.7, 1.45, t2, ha="center", va="center", fontsize=16, color=INK)
    ax.add_patch(FancyArrowPatch((3.65, 2.6), (6.4, 2.6), arrowstyle="-|>", mutation_scale=25, color=ORANGE, lw=3))
    ax.text(5.02, 2.85, "100 actions", ha="center", va="bottom", fontsize=16, color=ORANGE, fontweight="bold")
    ax.add_patch(FancyArrowPatch((6.4, 1.4), (3.65, 1.4), arrowstyle="-|>", mutation_scale=25, color=NAVY, lw=3))
    ax.text(5.02, 1.15, "IR, ΔT, cost", ha="center", va="top", fontsize=16, color=NAVY, fontweight="bold")


# ---------------------------------------------------------------------------------------------------------------------
def slide_episode(lib, env, agent):
    P = en.random_map(lib, np.random.default_rng(EPISODE_SEED))
    ms = trajectory(env, agent, P)
    B = lib.rl["budgets"]["ir_budget_mV"]
    vmax = max(m["drop"].max() for m in ms)
    fig = plt.figure(figsize=(20, 11.25))
    fig.text(0.5, 0.965, "RL: one trained episode", ha="center", va="top", fontsize=40, fontweight="bold", color=NAVY)
    loop_diagram(fig.add_axes([0.02, 0.66, 0.30, 0.22]))
    # power map
    ax = fig.add_axes([0.035, 0.20, 0.25, 0.40])
    D = P / lib.tile_cm2
    im = ax.imshow(D, cmap="YlOrRd", origin="lower", extent=(0, 10, 0, 10))
    i, j = np.unravel_index(D.argmax(), D.shape)
    ax.add_patch(Rectangle((j, i), 1, 1, fc="none", ec=NAVY, lw=3))
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Unseen die: power map", fontsize=22, color=NAVY, fontweight="bold")
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03); cb.set_label("W/cm²", fontsize=18); cb.ax.tick_params(labelsize=15)
    ax.text(5, -0.9, f"peak {D.max():.0f} W/cm² · 10 × 10 tiles of 100.8 µm", ha="center", va="top", fontsize=15, color=INK2)
    # steps
    titles = ["start: cheapest", "step 1", "step 2", "step 3"]
    x0, w = 0.33, 0.165
    fig.text(x0 + 2 * w, 0.875, f"Design per tile (top), IR drop (bottom), budget {B:.0f} mV",
             ha="center", fontsize=22, color=NAVY, fontweight="bold")
    for k, m in enumerate(ms):
        ax = fig.add_axes([x0 + k * w, 0.54, w * 0.94, 0.28])
        draw_design(ax, lib, m["A"], ms[k - 1]["A"] if k else None)
        ax.set_title(titles[k], fontsize=22, fontweight="bold")
        ax = fig.add_axes([x0 + k * w, 0.23, w * 0.94, 0.28])
        draw_ir(ax, m["drop"], B, vmax)
        ok = m["worst_mV"] <= B + 0.5
        fig.text(x0 + k * w + w * 0.47, 0.205, f"worst {m['worst_mV']:.1f} mV\n{m['ntsv'] / 1e3:.0f}k nTSV · ΔT {m['dT_max']:.1f} K",
                 ha="center", va="top", fontsize=18, fontweight="bold", color=GREEN if ok else RED)
    fig.text(x0 + 2 * w, 0.125, "S/M/D = 25.2/12.6/6.3 µm pitch · s = slit-first · w = wide BSM · orange box = changed · numbers = over budget",
             ha="center", fontsize=14, color=INK2)
    fig.text(0.05, 0.075, "• Every tile picks its design at once; the agent sees the IR drop and ΔT, then refines.", fontsize=21, color=INK)
    fig.text(0.05, 0.03, f"• Step 1 does most of the work: {ms[0]['worst_mV']:.0f} → {ms[1]['worst_mV']:.0f} mV; "
             f"step 2 fixes the last tiles ({ms[-1]['worst_mV']:.1f} mV, +{(ms[-1]['ntsv'] - ms[0]['ntsv']) / 1e3:.0f}k nTSV).",
             fontsize=21, color=INK)
    save(fig, "slide_episode")
    return P, ms


# ---------------------------------------------------------------------------------------------------------------------
def checkpoint_curves(lib, env, P):
    rows = []
    for tag, eps in CKPTS:
        ag = tr.load_agent(f"ck_{PKG}_{tag}")
        ms = trajectory(env, ag, P)
        rows.append(dict(episodes=eps, cost=[m["cost"] - m["pen_dT"].sum() for m in ms], worst=[m["worst_mV"] for m in ms],
                         ntsv=ms[-1]["ntsv"], final_cost=ms[-1]["cost"] - ms[-1]["pen_dT"].sum(), final_worst=ms[-1]["worst_mV"]))
    return rows


def slide_works(lib, env, agent, P_ep, rows, bench):
    B = lib.rl["budgets"]["ir_budget_mV"]
    fig = plt.figure(figsize=(20, 11.25))
    fig.text(0.5, 0.965, "RL: does it work?", ha="center", va="top", fontsize=40, fontweight="bold", color=NAVY)
    # 1. final design on the project chip
    ms = trajectory(env, agent, lib.P)
    m = ms[-1]
    fig.text(0.03, 0.87, "1. Your chip (177 W/cm²)", fontsize=24, fontweight="bold", color=NAVY)
    ax = fig.add_axes([0.03, 0.43, 0.24, 0.37]); draw_design(ax, lib, m["A"], fs=12)
    ax.set_title("final design", fontsize=20)
    ax = fig.add_axes([0.03, 0.06, 0.24, 0.33]); draw_ir(ax, m["drop"], B, m["drop"].max(), fs=11)
    ax.set_title("IR drop", fontsize=20)
    fig.text(0.15, 0.035, f"worst {m['worst_mV']:.1f} mV ({m['worst_pct']:.1f} % VDD) · ΔT {m['dT_max']:.1f} K", ha="center",
             fontsize=17, fontweight="bold", color=GREEN)
    # 2. learning: cost vs step per checkpoint + table
    fig.text(0.31, 0.87, "2. How training improves it", fontsize=24, fontweight="bold", color=NAVY)
    ax = fig.add_axes([0.33, 0.47, 0.33, 0.36])
    cols = ["#9aa5b1", "#9dc8f7", "#519ced", "#1757ac", ORANGE]
    for r, c in zip(rows, cols):
        ax.plot(range(len(r["cost"])), r["cost"], "-o", color=c, lw=4, ms=10, label=f"{r['episodes']:,}")
    ax.set_xticks(range(4)); ax.set_xticklabels(["start", "1", "2", "3"], fontsize=18)
    ax.set_xlabel("step in the episode", fontsize=19); ax.set_ylabel("cost (design + IR)", fontsize=19)
    ax.tick_params(labelsize=17); ax.spines[["top", "right"]].set_visible(False)
    ax.legend(title="training episodes", fontsize=15, title_fontsize=15, frameon=False, ncol=2, loc="upper right")
    ax.set_title("same unseen die", fontsize=19)
    # table
    ax = fig.add_axes([0.33, 0.05, 0.33, 0.33]); ax.axis("off")
    cell = [[f"{r['episodes']:,}", f"{r['final_worst']:.1f}", f"{r['ntsv'] / 1e3:.0f}k", f"{r['final_cost']:.0f}"] for r in rows]
    t = ax.table(cellText=cell, colLabels=["episodes", "worst IR (mV)", "nTSV", "cost"], loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(18); t.scale(1, 2.3)
    for (rr, cc), c in t.get_celld().items():
        c.set_edgecolor("white")
        if rr == 0:
            c.set_facecolor(NAVY); c.get_text().set_color("white"); c.get_text().set_fontweight("bold")
        else:
            c.set_facecolor("#e8ecf4" if rr % 2 else "#d5dbe8")
    # 3. PPO vs references on unseen dies
    n = len(bench)
    fig.text(0.70, 0.87, f"3. {n} unseen random dies", fontsize=24, fontweight="bold", color=NAVY)
    names = ["PPO", "greedy repair", "local search"]
    lab = ["PPO", "greedy\nrepair", "local\nsearch"]
    cc = [ORANGE, "#9aa5b1", NAVY]
    cost = [np.mean([b[k]["cost"] for b in bench]) for k in names]
    tm = [np.mean([b[k]["time_s"] for b in bench]) for k in names]
    ok = [sum(b[k]["worst_mV"] <= B + 1.0 for b in bench) for k in names]
    ax = fig.add_axes([0.72, 0.42, 0.26, 0.38])
    ax.bar(range(3), cost, color=cc, width=0.65)
    for k in range(3):
        ax.text(k, cost[k], f"{cost[k]:.0f}", ha="center", va="bottom", fontsize=20, fontweight="bold")
    ax.set_xticks(range(3)); ax.set_xticklabels(lab, fontsize=17); ax.set_yticks([]); ax.set_ylim(0, max(cost) * 1.2)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.set_title("mean cost (lower = better)", fontsize=19)
    ax = fig.add_axes([0.70, 0.11, 0.29, 0.26]); ax.axis("off")
    wst = [np.mean([b[k]["worst_mV"] for b in bench]) for k in names]
    cell = [[l.replace("\n", " "), f"{t_:.1f} s" if t_ < 10 else f"{t_ / 60:.0f} min", f"{w_:.1f}", f"{o}/{n}"]
            for l, t_, w_, o in zip(lab, tm, wst, ok)]
    t = ax.table(cellText=cell, colLabels=["", "time/die", "IR mV", "≤ 26 mV"], loc="center", cellLoc="center",
                 colWidths=[0.34, 0.22, 0.2, 0.24])
    t.auto_set_font_size(False); t.set_fontsize(17); t.scale(1, 2.3)
    for (rr, c_), c in t.get_celld().items():
        c.set_edgecolor("white")
        if rr == 0:
            c.set_facecolor(NAVY); c.get_text().set_color("white"); c.get_text().set_fontweight("bold")
        else:
            c.set_facecolor("#e8ecf4" if rr % 2 else "#d5dbe8")
    gap_g = [b["greedy repair"]["cost"] - b["local search"]["cost"] for b in bench]
    gap_p = [b["PPO"]["cost"] - b["local search"]["cost"] for b in bench]
    fig.text(0.845, 0.065, f"PPO ≤ {max(gap_p):.0f} above search on every die\ngreedy repair: {sum(g > 10 for g in gap_g)} dies +{np.mean([g for g in gap_g if g > 10] or [0]):.0f}",
             ha="center", va="top", fontsize=18, fontweight="bold", color=ORANGE)
    fig.text(0.845, 0.0, "RL training ≈ 4 min", ha="center", va="top", fontsize=20, fontweight="bold", color=RED)
    save(fig, "slide_works")
    return dict(cost=dict(zip(names, cost)), time_s=dict(zip(names, tm)), ok=dict(zip(names, ok)))


def pptx():
    try:
        from pptx import Presentation
        from pptx.util import Inches
    except ImportError:
        return None
    pr = Presentation(); pr.slide_width, pr.slide_height = Inches(13.333), Inches(7.5)
    for n in ("slide_episode", "slide_works"):
        s = pr.slides.add_slide(pr.slide_layouts[6])
        s.shapes.add_picture(os.path.join(OUTD, f"{n}.png"), 0, 0, width=pr.slide_width)
    p = os.path.join(OUTD, "slides_rl.pptx"); pr.save(p)
    return p


if __name__ == "__main__":
    lib = lb.Lib(verbose=False, cache=True)
    env = en.BSPDNEnv(lib, PKG)
    agent = tr.load_agent(PKG)
    P, ms = slide_episode(lib, env, agent)
    rows = checkpoint_curves(lib, env, P)
    json.dump(rows, open(os.path.join(lb.OUT, "checkpoints_lidded.json"), "w"), indent=1)
    bp = os.path.join(lb.OUT, f"benchmark_{PKG}.json")
    if os.path.exists(bp) or "--fake" in sys.argv:
        bench = json.load(open(bp)) if os.path.exists(bp) else [dict((k, dict(cost=200.0, time_s=1.0, worst_mV=25.0)) for k in ("PPO", "greedy repair", "local search"))]
        s = slide_works(lib, env, agent, P, rows, bench)
        print(s)
    print(pptx())
