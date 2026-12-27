"""benchmark.py -- PPO against two references on unseen random dies (same fast model, same cost).

    PPO            the trained policy, 3 steps (~0.2 s per die)
    greedy repair  the earlier bspdn_tiles method (be.greedy_repair): cheapest nTSV count first, upgrade tiles over the
                   25 mV budget, then prune; no temperature, no slit-first / BSM cost in its choice
    local search   coordinate descent on the RL cost from the cheapest design (every tile tries every option; minutes)

    python benchmark.py lidded 20      -> out/benchmark_<package>.json
"""
from __future__ import annotations
import os, sys, json, time
import multiprocessing as mp
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb, env as en, search as se, train as tr
from bspdn_tiles import evaluate as be

_W = {}


def _init(package):
    lib = lb.Lib(verbose=False, cache=True)
    _W.update(lib=lib, env=en.BSPDNEnv(lib, package), agent=tr.load_agent(package))


def _row(env, m, A, t):
    return dict(cost=m["cost"] - float(m["pen_dT"].sum()), design=m["design_cost"], worst_mV=m["worst_mV"], dT_max=m["dT_max"],
                ntsv=m["ntsv"], ok25=bool(m["worst_mV"] <= 25.0), fit_ok=m["fit_ok"], time_s=t, A=A.tolist())


def _die(seed):
    lib, env, agent = _W["lib"], _W["env"], _W["agent"]
    rng = np.random.default_rng(seed)
    P = en.random_map(lib, rng)
    out = dict(seed=seed, peak_W_cm2=float(P.max() / lib.tile_cm2), P=P.tolist())
    t = time.time(); A = se.policy_design(env, agent, P); t = time.time() - t
    env.reset(P=P); out["PPO"] = _row(env, se.settle(env, A), A, t)
    t = time.time()
    ev = be.Evaluator(lib.cfg, lib.pdk, lib.der, lib.tmpls, lib.models, P)
    A, _ = be.greedy_repair(ev)
    t = time.time() - t
    env.reset(P=P); out["greedy repair"] = _row(env, se.settle(env, A), A, t)
    env.reset(P=P)
    t = time.time(); A = se.local_search(env, se.cheapest_fit(env), sweeps=3, verbose=False); t = time.time() - t
    out["local search"] = _row(env, se.settle(env, A), A, t)
    print(f"die {seed}: " + "; ".join(f"{k} {out[k]['cost']:.0f} / {out[k]['worst_mV']:.1f} mV / {out[k]['time_s']:.1f} s"
                                      for k in ("PPO", "greedy repair", "local search")), flush=True)
    return out


def main(package="lidded", n=20, workers=4):
    """Dies already in out/benchmark_<package>.json are kept; only the missing seeds are run."""
    seeds = [900000 + i for i in range(n)]                     # never used in training (training seeds < 200000)
    path = os.path.join(lb.OUT, f"benchmark_{package}.json")
    done = {d["seed"]: d for d in json.load(open(path))} if os.path.exists(path) else {}
    todo = [s for s in seeds if s not in done]
    with mp.get_context("fork").Pool(workers, initializer=_init, initargs=(package,)) as pool:
        for d in pool.imap_unordered(_die, todo):
            done[d["seed"]] = d
            json.dump([done[s] for s in sorted(done)], open(path, "w"))
    return [done[s] for s in seeds]


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "lidded", int(sys.argv[2]) if len(sys.argv) > 2 else 20)


def figure(package="lidded"):
    """Gap to local search per die (PPO, greedy repair) + summary table -> figs/benchmark_<package>.(png|pdf)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    B = json.load(open(os.path.join(lb.OUT, f"benchmark_{package}.json")))
    n = len(B)
    NAVY, ORANGE, GREY, INK = "#0f3d7e", "#f47230", "#9aa5b1", "#191919"
    names, cols = ["PPO", "greedy repair", "local search"], [ORANGE, GREY, NAVY]
    gap = {k: np.array([b[k]["cost"] - b["local search"]["cost"] for b in B]) for k in names}
    f, ax = plt.subplots(1, 2, figsize=(24, 9), gridspec_kw=dict(width_ratios=[1.25, 1]))
    rng = np.random.default_rng(0)
    for i, k in enumerate(names[:2]):
        g = gap[k]
        ax[0].scatter(i + rng.uniform(-0.18, 0.18, n), g, s=110, color=cols[i], alpha=0.8, edgecolor="white", lw=1)
        ax[0].text(i, 1.02, f"median +{np.median(g):.1f}\nmax +{g.max():.0f}", transform=ax[0].get_xaxis_transform(),
                   fontsize=22, ha="center", va="bottom", fontweight="bold", color=INK)
    ax[0].axhline(0, color=NAVY, lw=3, ls="--")
    ax[0].set_xticks([0, 1]); ax[0].set_xticklabels(["PPO", "greedy repair"], fontsize=25)
    ax[0].set_ylabel("cost above local search (dashed)", fontsize=24); ax[0].tick_params(labelsize=21)
    ax[0].spines[["top", "right"]].set_visible(False); ax[0].set_xlim(-0.5, 1.5)
    ax[0].set_title("Every die, one dot", fontsize=28, fontweight="bold", pad=80)
    ax[1].axis("off")
    rows = []
    for k in names:
        c = [b[k]["cost"] for b in B]; t = np.mean([b[k]["time_s"] for b in B])
        rows.append([k, f"{np.mean(c):.1f}", f"{np.mean([b[k]['worst_mV'] for b in B]):.1f}",
                     f"{sum(b[k]['worst_mV'] <= 26 for b in B)}/{n}",
                     f"{sum(g > 5 for g in gap[k])}/{n}" if k != "local search" else "–",
                     f"{t:.1f} s" if t < 10 else f"{t / 60:.0f} min"])
    t = ax[1].table(cellText=rows, colLabels=["", "cost", "IR mV", "≤ 26 mV", "> 5 worse", "time"],
                    cellLoc="center", colWidths=[0.27, 0.13, 0.13, 0.16, 0.17, 0.14], bbox=[0, 0.25, 1.05, 0.5])
    t.auto_set_font_size(False); t.set_fontsize(22)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor("white")
        if r == 0:
            cell.set_facecolor(NAVY); cell.get_text().set_color("white"); cell.get_text().set_fontweight("bold"); cell.get_text().set_fontsize(18)
        else:
            cell.set_facecolor("#e8ecf4" if r % 2 else "#d5dbe8")
    ax[1].set_title("Means over all dies", fontsize=28, fontweight="bold", pad=80)
    f.suptitle(f"3-step PPO on {n} unseen dies, {package}", fontsize=34, fontweight="bold", color=NAVY, y=1.17)
    for ext in ("png", "pdf"):
        f.savefig(os.path.join(HERE, "figs", f"benchmark_{package}.{ext}"), dpi=140 if ext == "png" else None, bbox_inches="tight")
    plt.close(f)
