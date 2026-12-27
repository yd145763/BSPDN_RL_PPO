"""compare_steps100.py -- 1 / 3 / 5 steps per episode, 3 training seeds each, on the same 100 unseen dies.

Dies: env.random_map with seeds 900000..900099 (the first 20 are the benchmark dies; training used seeds < 200000).
Reference per die: the lowest cost any of the 9 policies found ("best found").
    python compare_steps100.py   -> out/compare_steps100_lidded.json, figs/steps/compare_steps100_lidded.(png|pdf)
"""
from __future__ import annotations
import os, sys, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb, env as en, train as tr
from compare_steps import run

PKG = "lidded"
SEEDS = (0, 1, 2)
NAME = {(1, 0): "lidded_s1", (3, 0): "lidded", (5, 0): "lidded_s5"}
NAVY, ORANGE, INK = "#0f3d7e", "#f47230", "#191919"
COL = {1: "#9dc8f7", 3: ORANGE, 5: NAVY}
OUTD = os.path.join(HERE, "figs", "steps")


def name(S, s):
    return NAME.get((S, s), f"lidded_s{S}_seed{s}")


def times():
    t = {}
    for S, v in re.findall(r"S (\d+) time ([\d.]+)", open(os.path.join(lb.OUT, "steps.log")).read()):
        t[(int(S), 0)] = float(v)
    t[(3, 0)] = float(re.findall(r"upd 199\s+(\d+) s", open(os.path.join(lb.OUT, "ck.log")).read())[-1])
    for S, s, v in re.findall(r"S (\d+) seed (\d+) time ([\d.]+)", open(os.path.join(lb.OUT, "seeds.log")).read()):
        t[(int(S), int(s))] = float(v)
    return t


def main(n=100):
    lib = lb.Lib(verbose=False, cache=True)
    base = json.loads(json.dumps(lib.rl))
    maps = [en.random_map(lib, np.random.default_rng(900000 + i)) for i in range(n)]
    R = {}
    for S in (1, 3, 5):
        for s in SEEDS:
            ag = tr.load_agent(name(S, s))
            out = []
            for P in maps:
                lib.rl = json.loads(json.dumps(base))
                out.append(run(lib, S, ag, P))
            R[(S, s)] = out
            print(S, s, np.mean([r["cost"] for r in out]), flush=True)
    best = np.min([[r["cost"] for r in R[k]] for k in R], axis=0)
    tt = times()
    summ = {}
    for (S, s), out in R.items():
        c = np.array([r["cost"] for r in out])
        summ[f"{S}|{s}"] = dict(steps=S, seed=s, mean_cost=float(c.mean()), gap_best=float((c - best).mean()),
                                worst_gap=float((c - best).max()), mean_worst_mV=float(np.mean([r["worst_mV"] for r in out])),
                                dies_le_26=int(sum(r["worst_mV"] <= 26 for r in out)),
                                tiles_over_25=int(sum(r["tiles_over_25"] for r in out)),
                                tiles_over_limit=int(sum(r["tiles_over_limit"] for r in out)),
                                mean_ntsv=float(np.mean([r["ntsv"] for r in out])),
                                changed_per_step=[float(np.mean([r["changed_per_step"][k] for r in out])) for k in range(S)],
                                train_s=tt.get((S, s)))
    json.dump(dict(summary=summ, best_found=best.tolist()), open(os.path.join(lb.OUT, f"compare_steps100_{PKG}.json"), "w"), indent=1)
    for k, v in summ.items():
        print(k, {a: (round(b, 2) if isinstance(b, float) else b) for a, b in v.items() if a != "changed_per_step"},
              [round(x, 2) for x in v["changed_per_step"]])
    fig(summ, n)


def fig(summ, n):
    f, ax = plt.subplots(1, 3, figsize=(24, 8.5))
    for k, S in enumerate((1, 3, 5)):
        rows = [v for v in summ.values() if v["steps"] == S]
        g = [r["gap_best"] for r in rows]; t = [r["train_s"] / 60 for r in rows if r["train_s"]]
        ax[0].bar(k, np.mean(g), color=COL[S], width=0.6)
        ax[0].scatter([k] * len(g), g, s=160, color=INK, zorder=3)
        ax[0].text(k + 0.33, np.mean(g), f"{np.mean(g):.1f}", ha="left", va="center", fontsize=26, fontweight="bold")
        ax[1].bar(k, np.mean(t), color=COL[S], width=0.6)
        ax[1].text(k, np.mean(t), f"{np.mean(t):.0f} min", ha="center", va="bottom", fontsize=26, fontweight="bold")
        c = np.mean([r["changed_per_step"] for r in rows], axis=0)
        ax[2].plot(range(1, S + 1), c, "-o", color=COL[S], lw=5, ms=14, label=f"{S} step{'s' if S > 1 else ''}")
    ax[0].set_title("Cost above best found", fontsize=28, fontweight="bold")
    ax[1].set_title("Training time", fontsize=28, fontweight="bold")
    for a in ax[:2]:
        a.set_xticks(range(3)); a.set_xticklabels(["1 step", "3 steps", "5 steps"], fontsize=24)
        a.set_yticks([]); a.spines[["top", "right", "left"]].set_visible(False)
    ax[0].set_ylim(0, max(v["gap_best"] for v in summ.values()) * 1.25)
    ax[1].set_ylim(0, max(v["train_s"] for v in summ.values()) / 60 * 1.3)
    ax[0].text(0.02, 0.97, "dots = 3 training seeds", transform=ax[0].transAxes, fontsize=19, va="top")
    ax[2].set_title("Tiles changed per step", fontsize=28, fontweight="bold")
    ax[2].set_xlabel("step", fontsize=24); ax[2].set_xticks(range(1, 6)); ax[2].tick_params(labelsize=22)
    ax[2].spines[["top", "right"]].set_visible(False); ax[2].legend(fontsize=22, frameon=False)
    f.suptitle(f"Do more steps per episode help? {n} unseen dies, 3 seeds each, lidded", fontsize=32, fontweight="bold",
               color=NAVY, y=1.05)
    for ext in ("png", "pdf"):
        f.savefig(os.path.join(OUTD, f"compare_steps100_{PKG}.{ext}"), dpi=140 if ext == "png" else None, bbox_inches="tight")
    plt.close(f)


if __name__ == "__main__":
    main()
