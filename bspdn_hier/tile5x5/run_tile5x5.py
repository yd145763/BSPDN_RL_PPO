"""Run the 5x5-region tile experiment: flat vs hierarchical vs reduced vs standalone, two activity cases.
usage: python run_tile5x5.py [path/to/GAA_PDK.zip]"""
import os, sys, json, time, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tile5x5 as tx
import bspdn_hier as bh

PDK_ZIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "GAA_PDK.zip")
CACHE = os.path.join(HERE, "models_bpr.pkl")      # cells with the gate-to-BPR coupling (models.pkl: without)
FIG = os.path.join(HERE, "figs")
os.makedirs(FIG, exist_ok=True)

if os.path.exists(CACHE):
    models = pickle.load(open(CACHE, "rb"))
else:
    models = tx.load_models(PDK_ZIP, os.environ.get("PDK_EXTRACT", "_pdk")); pickle.dump(models, open(CACHE, "wb"))
regs, L, xs = tx.make_tile(models, seed=0)
print(f"region length {L:.3f} um, slot {xs[1]-xs[0]:.3f} um, tile {tx.NC*L:.2f} x {tx.NR*tx.ROW_H_UM:.3f} um")

NAMES = {"flat": "A  flat tile", "hier": "B  hier, full region subckt", "red": "C  hier, reduced region (1 node)",
         "alone": "D  each region alone"}
results, summary = {}, {}
for case in ("uniform", "hotspot"):
    cur = tx.currents(regs, case)
    out = {}
    nf, pf = tx.build_flat(regs, L, xs, cur)
    nh, ph = tx.build_hier(regs, L, xs, cur)
    nr, pr = tx.build_hier(regs, L, xs, cur, reduced=True)
    info = {}
    for key, (net, pr_) in {"flat": (nf, pf), "hier": (nh, ph), "red": (nr, pr)}.items():
        t, V, dt = tx.run_tile(net, pr_)
        out[key] = (t, V, dt)
        el, nodes = bh.count_elements(net)
        info[key] = dict(elements=el, nodes=nodes, ntsv=tx.count_tsv(net), runtime_s=dt)
    t, V, dt = tx.run_standalone(regs, cur)
    out["alone"] = (t, V, dt)
    info["alone"] = dict(elements=None, nodes=None, ntsv=4 * tx.NR * tx.NC, runtime_s=dt)
    M = {k: tx.metrics(v[0], v[1]) for k, v in out.items()}
    ref = M["flat"]
    for k in ("hier", "red", "alone"):
        for q in ("static", "swing", "peak"):
            e = M[k][q] - ref[q]
            # per region: worst cell of the region
            er = M[k][q].max(-1) - ref[q].max(-1)
            info[k][q] = dict(cell_max_abs=float(np.abs(e).max()), cell_mean_abs=float(np.abs(e).mean()),
                              cell_max_rel_pct=float((np.abs(e) / ref[q]).max() * 100),
                              cell_mean_signed=float(e.mean()),
                              reg_max_abs=float(np.abs(er).max()), reg_mean_abs=float(np.abs(er).mean()))
    info["flat"]["ref"] = {q: dict(max=float(ref[q].max()), mean=float(ref[q].mean()), min=float(ref[q].min())) for q in ref}
    summary[case] = info
    results[case] = M
    print(f"\n=== {case} ===")
    for k in out:
        s = f"{NAMES[k]:36s} run {info[k]['runtime_s']:.2f}s  nTSV {info[k]['ntsv']:3d}  elems {info[k]['elements']}"
        if k == "flat":
            s += "  static max %.2f mV mean %.2f | swing max %.2f mean %.2f" % (ref['static'].max(), ref['static'].mean(), ref['swing'].max(), ref['swing'].mean())
        else:
            s += "  static err max %.3f mean %.3f mV | swing err max %.3f mean %.3f mV" % (
                info[k]['static']['cell_max_abs'], info[k]['static']['cell_mean_abs'], info[k]['swing']['cell_max_abs'], info[k]['swing']['cell_mean_abs'])
        print(s)

json.dump(summary, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
np.savez(os.path.join(HERE, "metrics.npz"), **{f"{c}_{k}_{q}": results[c][k][q] for c in results for k in results[c] for q in results[c][k]})

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 8.5, "figure.dpi": 110})
def tilemap(a):                     # (NR, NC, NCELL) -> rows x 25 cells, row 0 at the bottom
    return a.reshape(tx.NR, tx.NC * tx.NCELL)

for case in results:
    M = results[case]
    fig, axs = plt.subplots(4, 4, figsize=(13, 6.4), constrained_layout=True)
    for qi, q in enumerate(("static", "swing")):
        vmax = max(M[k][q].max() for k in M)
        emax = max(np.abs(M[k][q] - M["flat"][q]).max() for k in ("hier", "red", "alone"))
        for ki, k in enumerate(("flat", "hier", "red", "alone")):
            ax = axs[2 * qi, ki]
            im = ax.imshow(tilemap(M[k][q]), origin="lower", cmap="Blues", vmin=0, vmax=vmax, aspect="auto")
            ax.set_title(f"{NAMES[k]}\n{q} drop" if q == "static" else f"{NAMES[k]}\nIR-drop swing (p-p)", fontsize=8)
            ax2 = axs[2 * qi + 1, ki]
            if k == "flat":
                ax2.axis("off")
                ax2.text(0.02, 0.5, f"{q}: max {M['flat'][q].max():.2f} mV\nmean {M['flat'][q].mean():.2f} mV\n\nerror maps (right):\nmodel - flat, mV",
                         transform=ax2.transAxes, va="center", fontsize=8.5)
            else:
                em = ax2.imshow(tilemap(M[k][q] - M["flat"][q]), origin="lower", cmap="RdBu_r", vmin=-emax, vmax=emax, aspect="auto")
                ax2.set_title(f"error vs flat (max |e| {np.abs(M[k][q]-M['flat'][q]).max():.3f} mV)", fontsize=8)
            for a in ((ax,) if k == "flat" else (ax, ax2)):
                a.set_xticks(np.arange(-0.5, 25, 5), []); a.set_yticks(np.arange(5)); a.set_ylabel("row") if ki == 0 else None
                a.grid(False)
                for x in np.arange(4.5, 24, 5):
                    a.axvline(x, color="#52514e", lw=0.8)
        fig.colorbar(im, ax=axs[2 * qi, :], shrink=0.9, label=f"{q} (mV)")
        fig.colorbar(em, ax=axs[2 * qi + 1, 1:], shrink=0.9, label="model - flat (mV)")
    fig.suptitle(f"5x5-region tile, 5 cells per region, {case} activity.  Each map: 5 rows x 25 cells; vertical lines = region "
                 f"boundaries (nTSV taps); bumps at the 4 corners", fontsize=9.5)
    fig.savefig(os.path.join(FIG, f"heatmap_{case}.png"), dpi=150)
    plt.close(fig)

# region-level (worst cell of each region) heatmaps, flat only, both cases side by side
fig, axs = plt.subplots(1, 4, figsize=(12, 2.9), constrained_layout=True)
for i, (case, q) in enumerate([(c, q) for c in results for q in ("static", "swing")]):
    a = results[case]["flat"][q].max(-1)
    im = axs[i].imshow(a, origin="lower", cmap="Blues", vmin=0)
    for (r, c), v in np.ndenumerate(a):
        axs[i].text(c, r, f"{v:.1f}", ha="center", va="center", fontsize=7.5, color="white" if v > 0.6 * a.max() else "black")
    axs[i].set_title(f"flat, {case}: {q} (worst cell / region, mV)", fontsize=8.5); axs[i].set_xlabel("region column"); axs[i].set_ylabel("region row")
    fig.colorbar(im, ax=axs[i], shrink=0.8)
fig.savefig(os.path.join(FIG, "region_flat.png"), dpi=150); plt.close(fig)

print("figures written to", FIG)
