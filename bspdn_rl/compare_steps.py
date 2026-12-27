"""compare_steps.py -- does a longer episode help?  Policies trained with 1, 3 and 5 refinement steps (all else equal),
scored on the 20 unseen benchmark dies (seeds 900000..900019) with the same fast model and cost.

    python compare_steps.py      -> out/compare_steps_lidded.json, figs/steps/compare_steps_lidded.(png|pdf)
"""
from __future__ import annotations
import os, sys, json, re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import library as lb, env as en, train as tr, search as se

PKG = "lidded"
POL = {1: "lidded_s1", 3: "lidded", 5: "lidded_s5"}
TRAIN_LOG = {1: "steps.log", 3: "ck.log", 5: "steps.log"}
OUTD = os.path.join(HERE, "figs", "steps"); os.makedirs(OUTD, exist_ok=True)
NAVY, ORANGE, INK2, GREEN = "#0f3d7e", "#f47230", "#666666", "#008a17"
COL = {1: "#9dc8f7", 3: ORANGE, 5: NAVY}


def run(lib, S, agent, P):
    rl = json.loads(json.dumps(lib.rl)); rl["train"]["steps_per_ep"] = S
    lib.rl = rl
    env = en.BSPDNEnv(lib, PKG)
    o = env.reset(P=P); M = env.mask.reshape(-1, env.k)
    ms = [env.m]; done = False
    while not done:
        a, _ = agent.act(o, M, greedy=True)
        o, r, done, m = env.step(a); ms.append(m)
    A = ms[-1]["A"]
    m = se.settle(env, A)
    B = lib.rl["budgets"]; lim = B["ir_limit_pct"] / 100 * lib.pdk.vdd * 1e3
    return dict(cost=m["cost"] - float(m["pen_dT"].sum()), worst_mV=m["worst_mV"], dT_max=m["dT_max"], ntsv=m["ntsv"],
                tiles_over_25=int((m["drop"] > B["ir_budget_mV"]).sum()), tiles_over_limit=int((m["drop"] > lim).sum()),
                tiles_over_dT=int((m["dT"] > B["dT_limit_K"]).sum()), tiles_unfit=int((m["util"] > B["max_util"]).sum()),
                changed_per_step=[int((ms[k]["A"] != ms[k - 1]["A"]).sum()) for k in range(1, len(ms))],
                cost_per_step=[float(x["cost"] - x["pen_dT"].sum()) for x in ms])


def train_time():
    out = {}
    t = open(os.path.join(lb.OUT, "steps.log")).read()
    for S, v in re.findall(r"S (\d+) time ([\d.]+)", t):
        out[int(S)] = float(v)
    ck = open(os.path.join(lb.OUT, "ck.log")).read()
    out[3] = float(re.findall(r"upd 199\s+(\d+) s", ck)[-1])
    return out


def main():
    lib = lb.Lib(verbose=False, cache=True)
    base = json.loads(json.dumps(lib.rl))
    bench = json.load(open(os.path.join(lb.OUT, f"benchmark_{PKG}.json")))
    res = {S: [] for S in POL}
    for b in bench:
        P = np.array(b["P"])
        for S, name in POL.items():
            lib.rl = json.loads(json.dumps(base))
            res[S].append(run(lib, S, tr.load_agent(name), P))
    ls = [b["local search"]["cost"] for b in bench]
    tt = train_time()
    summ = {}
    for S in POL:
        R = res[S]
        summ[S] = dict(mean_cost=float(np.mean([r["cost"] for r in R])),
                       mean_gap_to_search=float(np.mean([r["cost"] - l for r, l in zip(R, ls)])),
                       max_gap_to_search=float(np.max([r["cost"] - l for r, l in zip(R, ls)])),
                       mean_worst_mV=float(np.mean([r["worst_mV"] for r in R])),
                       dies_worst_le_26=int(sum(r["worst_mV"] <= 26 for r in R)),
                       tiles_over_25=int(sum(r["tiles_over_25"] for r in R)),
                       tiles_over_limit=int(sum(r["tiles_over_limit"] for r in R)),
                       tiles_over_dT=int(sum(r["tiles_over_dT"] for r in R)),
                       tiles_unfit=int(sum(r["tiles_unfit"] for r in R)),
                       mean_ntsv=float(np.mean([r["ntsv"] for r in R])),
                       changed_per_step=[float(np.mean([r["changed_per_step"][k] for r in R])) for k in range(S)],
                       train_s=tt.get(S))
    json.dump(dict(summary=summ, per_die=res, local_search_cost=ls), open(os.path.join(lb.OUT, f"compare_steps_{PKG}.json"), "w"), indent=1)
    for S, s in summ.items():
        print(S, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in s.items()})
    fig(summ, ls)


def fig(summ, ls):
    Ss = sorted(summ)
    f, ax = plt.subplots(1, 3, figsize=(24, 8.5))
    g = [summ[S]["mean_gap_to_search"] for S in Ss]
    ax[0].bar(range(3), g, color=[COL[S] for S in Ss], width=0.6)
    for k, v in enumerate(g):
        ax[0].text(k, v, f"+{v:.1f}", ha="center", va="bottom", fontsize=26, fontweight="bold")
    ax[0].set_title("Cost above best search", fontsize=28, fontweight="bold")
    ax[0].set_ylim(0, max(g) * 1.3 + 0.5)
    t = [summ[S]["train_s"] / 60 for S in Ss]
    ax[1].bar(range(3), t, color=[COL[S] for S in Ss], width=0.6)
    for k, v in enumerate(t):
        ax[1].text(k, v, f"{v:.0f} min", ha="center", va="bottom", fontsize=26, fontweight="bold")
    ax[1].set_title("Training time", fontsize=28, fontweight="bold"); ax[1].set_ylim(0, max(t) * 1.3)
    for a in ax[:2]:
        a.set_xticks(range(3)); a.set_xticklabels([f"{S} step{'s' if S > 1 else ''}" for S in Ss], fontsize=24)
        a.set_yticks([]); a.spines[["top", "right", "left"]].set_visible(False)
    for S in Ss:
        c = summ[S]["changed_per_step"]
        ax[2].plot(range(1, len(c) + 1), c, "-o", color=COL[S], lw=5, ms=14, label=f"{S} step{'s' if S > 1 else ''}")
    ax[2].set_title("Tiles changed per step", fontsize=28, fontweight="bold")
    ax[2].set_xlabel("step", fontsize=24); ax[2].set_xticks(range(1, 6)); ax[2].tick_params(labelsize=22)
    ax[2].spines[["top", "right"]].set_visible(False); ax[2].legend(fontsize=22, frameon=False)
    f.suptitle("Do more steps per episode help? 20 unseen dies, lidded", fontsize=32, fontweight="bold", color=NAVY, y=1.05)
    for ext in ("png", "pdf"):
        f.savefig(os.path.join(OUTD, f"compare_steps_{PKG}.{ext}"), dpi=140 if ext == "png" else None, bbox_inches="tight")
    plt.close(f)


if __name__ == "__main__":
    main()
