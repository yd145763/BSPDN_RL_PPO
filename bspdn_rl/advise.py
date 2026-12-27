"""advise.py -- the step after the PPO design: thermal advice for a too-hot die (thermal_advisor.py).

    python advise.py lidded                       # the project map and the project map scaled to 200 W/cm2
    python advise.py lidless --dT 15 --method gradual
    python advise.py lidded --seeds 900000 900072 # unseen benchmark dies (same maps as benchmark.py)
-> out/advise_<package>.json, figs/advise_<package>_<map>.png"""
from __future__ import annotations
import os, sys, json, time, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import library as lb, env as en, train as tr
import thermal_advisor as ta


def plot(lib, r, title, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
    div = LinearSegmentedColormap.from_list("div", ["#1c5fae", "#e6e6e6", "#d0561a"])
    fig, ax = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
    vmax = r["before"]["peak_W_cm2"]; tmax = r["m"]["T"].max()
    pitches = sorted({o.pitch for o in lib.opts}, reverse=True)
    for row, (P, m, lab) in enumerate(((np.asarray(r["P"]), r["m"], "your map"), (np.asarray(r["P_new"]), r["m_new"], f"{r['dT_target']:.0f} K map"))):
        im0 = ax[row, 0].imshow(P / lib.tile_cm2, origin="lower", cmap="Blues", vmin=0, vmax=vmax)
        ax[row, 0].set_title(f"{lab}: power density (W/cm²)\ndie {P.sum():.3f} W, peak {P.max() / lib.tile_cm2:.0f} W/cm²")
        im1 = ax[row, 1].imshow(100 * m["util"], origin="lower", cmap="Blues", vmin=0, vmax=100)
        ax[row, 1].set_title(f"cell utilisation (%)\nmax {100 * m['max_util']:.0f} % (limit 88 %)")
        im2 = ax[row, 2].imshow(m["T"] - 25, origin="lower", cmap="Oranges", vmin=0, vmax=tmax - 25)
        ax[row, 2].set_title(f"rise over 25 °C (K)\npeak {m['dT_max']:.1f} K")
        Pm = np.vectorize(lambda a: pitches.index(lib.opts[a].pitch))(m["A"])
        ax[row, 3].imshow(Pm, origin="lower", cmap=matplotlib.colors.ListedColormap(["#cce3fd", "#6aabf1", "#1757ac"]), vmin=-0.5, vmax=2.5)
        ax[row, 3].set_title(f"PPO design (nTSV pitch, dark = dense)\nIR {m['worst_mV']:.1f} mV, nTSV {m['ntsv']:.0f}")
        for a in ax[row]:
            a.set_xticks([]); a.set_yticks([])
    fig.colorbar(im0, ax=ax[:, 0], shrink=0.6, label="W/cm²"); fig.colorbar(im1, ax=ax[:, 1], shrink=0.6, label="%")
    fig.colorbar(im2, ax=ax[:, 2], shrink=0.6, label="K")
    fig.suptitle(title)
    fig.savefig(path, dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("package", nargs="?", default="lidded")
    ap.add_argument("--dT", type=float, default=None, help="target peak rise (K); default rl_config [advisor] dT_target_K")
    ap.add_argument("--method", default=None, choices=["rebalance", "throttle", "gradual", "uniform"])
    ap.add_argument("--seeds", type=int, nargs="*", default=None, help="benchmark dies (random_map seeds) instead of the project map")
    a = ap.parse_args()
    lib = lb.Lib(verbose=False, cache=lb.load_rl_config()["train"]["cache_library"])
    env = en.BSPDNEnv(lib, a.package); agent = tr.load_agent(a.package)
    if a.seeds:
        maps = {f"seed{s}": en.random_map(lib, np.random.default_rng(s)) for s in a.seeds}
    else:
        maps = {"project": lib.P, "200Wcm2": lib.P * 200.0 / (lib.P.max() / lib.tile_cm2)}
    os.makedirs(os.path.join(HERE, "figs"), exist_ok=True)
    res = {}
    for name, P in maps.items():
        t0 = time.time()
        r = ta.advise(env, agent, P, dT_target=a.dT, method=a.method)
        r["P"] = P
        res[name] = dict(dT_target=r["dT_target"], method=r["method"], changed=r["changed"], rounds=r["rounds"],
                         work_kept=r.get("work_kept", 1.0), before=r["before"], after=r["after"],
                         s=r["s"].tolist(), P=np.asarray(P).tolist(), P_new=np.asarray(r["P_new"]).tolist(),
                         A=r["A"].tolist(), A_new=np.asarray(r["A_new"]).tolist(), time_s=time.time() - t0)
        b, f = r["before"], r["after"]
        print(f"[{name}] {a.package}: dT {b['dT_max']:.1f} -> {f['dT_max']:.1f} K (target {r['dT_target']:.0f}), work kept "
              f"{100 * res[name]['work_kept']:.0f} %, peak {b['peak_W_cm2']:.0f} -> {f['peak_W_cm2']:.0f} W/cm2, max util "
              f"{100 * b['max_util']:.0f} -> {100 * f['max_util']:.0f} %, IR {b['worst_mV']:.1f} -> {f['worst_mV']:.1f} mV, nTSV "
              f"{b['ntsv']:.0f} -> {f['ntsv']:.0f}  ({time.time() - t0:.1f} s)", flush=True)
        plot(lib, r, f"{name}, {a.package}: PPO design, then the thermal advisor ({r['method']}, {r['dT_target']:.0f} K)",
             os.path.join(HERE, "figs", f"advise_{a.package}_{name}.png"))
    tag = "" if not a.seeds else "_seeds"
    json.dump(res, open(os.path.join(HERE, "out", f"advise_{a.package}{tag}.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
