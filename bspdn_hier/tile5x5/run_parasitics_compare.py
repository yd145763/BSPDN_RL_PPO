"""Before / after the paper-based parasitic capacitances, on the 5x5-region tile (flat netlist A and hierarchical B, ngspice).
  old : earlier estimates (BPR pair 0.042 fF/um + BPR-device 0.024 fF/um per rail, BSM pair 0.09 fF/um, nTSV pair 0.01 fF,
        cells without the gate-to-BPR term)
  new : parasitics.py (Hwang BPR-BPR and BSM-BSM, Liu gate-to-BPR in C_int, Bandyopadhyay nTSV MOS + Satheesh & Salman
        nTSV-to-nTSV through Si)
usage: python run_parasitics_compare.py [path/to/GAA_PDK.zip]     -> parasitics_compare.json, figs/parasitics_compare.png"""
import os, sys, json, pickle
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tile5x5 as tx
import bspdn_hier as bh

PDK_ZIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "GAA_PDK.zip")
EXTRACT = os.environ.get("PDK_EXTRACT", "_pdk")


def models_for(bpc):
    path = os.path.join(HERE, f"models_{(bpc or 'nobpc').lower()}.pkl")
    if os.path.exists(path):
        return pickle.load(open(path, "rb"))
    m = tx.load_models(PDK_ZIP, EXTRACT, bpc=bpc)
    pickle.dump(m, open(path, "wb"))
    return m


def run(variant, case):
    tx.W = tx.OLD_WIRES if variant == "old" else bh.Wires()
    models = models_for(None if variant == "old" else "BPR")
    regs, L, xs = tx.make_tile(models, seed=0)
    cur = tx.currents(regs, case)
    out = {}
    for key, builder in (("flat", lambda: tx.build_flat(regs, L, xs, cur)), ("hier", lambda: tx.build_hier(regs, L, xs, cur))):
        net, probes = builder()
        t, V, dt = tx.run_tile(net, probes)
        out[key] = tx.metrics(t, V)
        out[key + "_n"] = bh.count_elements(net)
    c_cells = sum(pc.model.c_int_F for row in regs for rg in row for pc in rg.cells)
    return out, c_cells, tx.W


res, summ = {}, {}
for case in ("uniform", "hotspot"):
    for v in ("old", "new"):
        res[(case, v)], c_cells, W = run(v, case)
    o, n = res[(case, "old")]["flat"], res[(case, "new")]["flat"]
    hn = res[(case, "new")]["hier"]
    summ[case] = {q: dict(old_max=float(o[q].max()), new_max=float(n[q].max()), old_mean=float(o[q].mean()),
                          new_mean=float(n[q].mean()), change_max_abs=float(np.abs(n[q] - o[q]).max()),
                          change_mean=float((n[q] - o[q]).mean()), hier_vs_flat_new_max=float(np.abs(hn[q] - n[q]).max()))
                  for q in ("static", "swing", "peak")}
    summ[case]["elements_old_new"] = [res[(case, "old")]["flat_n"], res[(case, "new")]["flat_n"]]

# capacitance budget of the tile, old vs new
def cap_budget(W, models):
    regs, L, xs = tx.make_tile(models, seed=0)
    n_rows, n_cols = tx.NR, tx.NC
    c_cells = sum(pc.model.c_int_F for row in regs for rg in row for pc in rg.cells)
    c_bpc = sum(getattr(pc.model, "c_parts_F", {}).get("bpc", 0.0) for row in regs for rg in row for pc in rg.cells)
    c_rail = sum(bh.row_cap_per_um(W, *tx.rail_of_row(r)[2:]) for r in range(n_rows)) * n_cols * L
    c_bsm = n_rows * (n_cols + 1) * W.c_bsm_pair_per_um * L
    if W.ntsv_env == "none":
        c_tsv = n_rows * (n_cols + 1) * W.c_ntsv_pair
    else:
        c_tsv = 0.0
        for p in range(n_rows):
            sh = lambda q: 1.0 if q in (0, n_rows) else 0.5
            a, b = (sh(p), sh(p + 1)) if p % 2 == 0 else (sh(p + 1), sh(p))
            c_tsv += (n_cols + 1) * W.ntsv_pair(tx.ROW_H_UM, a, b).c_eq_lf
    return dict(cells_fF=c_cells * 1e15, of_which_gate_to_BPR_fF=c_bpc * 1e15, rails_fF=c_rail * 1e15, bsm_fF=c_bsm * 1e15,
                ntsv_lowfreq_fF=c_tsv * 1e15)

summ["cap_budget"] = {"old": cap_budget(tx.OLD_WIRES, models_for(None)), "new": cap_budget(bh.Wires(), models_for("BPR"))}
p = bh.Wires().ntsv_pair(tx.ROW_H_UM, 0.5, 0.5)
summ["ntsv_pair_interior"] = dict(c_mos_vdd_half_fF=p.c_a * 1e15, c_mos_vss_half_fF=p.c_b * 1e15, c_si_fF=p.c_si * 1e15,
                                  r_si_kohm=p.r_si / 1e3, c_eq_lf_fF=p.c_eq_lf * 1e15, note=p.note)
summ["per_um"] = dict(bpr_pair_new=bh.Wires().c_bpr_pair_per_um * 1e15, bpr_pair_old=0.042, bpr_dev_old_per_rail=0.024,
                      bsm_pair_new=bh.Wires().c_bsm_pair_per_um * 1e15, bsm_pair_old=0.09)
json.dump(summ, open(os.path.join(HERE, "parasitics_compare.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))

fig, axs = plt.subplots(2, 3, figsize=(13, 5.6), constrained_layout=True)
for i, case in enumerate(("uniform", "hotspot")):
    for j, q in enumerate(("static", "swing")):
        o = res[(case, "old")]["flat"][q].reshape(tx.NR, -1); n = res[(case, "new")]["flat"][q].reshape(tx.NR, -1)
        im = axs[i, j].imshow(n, origin="lower", aspect="auto", cmap="Blues")
        axs[i, j].set_title(f"{case}: {q} drop, new parasitics (max {n.max():.2f} mV)", fontsize=9); fig.colorbar(im, ax=axs[i, j])
    d = res[(case, "new")]["flat"]["swing"].reshape(tx.NR, -1) - res[(case, "old")]["flat"]["swing"].reshape(tx.NR, -1)
    e = np.abs(d).max()
    im = axs[i, 2].imshow(d, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-e, vmax=e)
    axs[i, 2].set_title(f"{case}: swing new - old (mV)", fontsize=9); fig.colorbar(im, ax=axs[i, 2])
for a in axs.ravel():
    a.set_xlabel("cell (5 regions x 5)"); a.set_ylabel("row")
fig.savefig(os.path.join(HERE, "figs", "parasitics_compare.png"), dpi=140)
