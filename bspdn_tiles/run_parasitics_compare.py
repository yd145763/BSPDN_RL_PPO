"""Chip (10 x 10 tile domain) before / after the paper-based parasitic capacitances.
  old : config.toml with parasitics.enable = false (earlier wire-cap estimates, cells without the gate-to-BPR term)
  new : config.toml as is ([parasitics]: Liu gate-to-BPR, Hwang BPR/BSM/grid coupling, Bandyopadhyay nTSV MOS +
        Satheesh & Salman nTSV-to-nTSV through Si)
Evaluates the greedy-repair-dynamic assignment of out/summary.json and two uniform assignments, static and dynamic, and checks
one small tile with the new capacitances: full netlist in ngspice against the reduced model.
usage: python run_parasitics_compare.py          -> out/parasitics_compare.json, out/figs/parasitics_compare_chip.png"""
import os, sys, json, time
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm
from bspdn_tiles import evaluate as be, validate as bv

EXTRACT = os.environ.get("PDK_EXTRACT")
base = json.load(open(os.path.join(HERE, "out", "summary.json")))
A_rep = np.array(base["greedy_repair_dynamic"]["assignment"])


def setup(variant):
    ov = {"parasitics.enable": variant == "new"}
    if EXTRACT:
        ov["pdk.extract_to"] = EXTRACT
    cfg = bc.load_config(os.path.join(HERE, "config.toml"), **ov)
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tm = bt.make_templates(cfg, pdk, der)
    geoms = [bg.build_geometry(der, t, cfg) for t in tm]
    models = [tn.characterize(g, cfg, pdk) for g in geoms]
    P = pm.load_power_map(cfg, der)
    return cfg, pdk, der, tm, models, be.Evaluator(cfg, pdk, der, tm, models, P)


out, res = {}, {}
for v in ("old", "new"):
    t0 = time.time()
    cfg, pdk, der, tm, models, ev = setup(v)
    o = dict(c_int_fF=pdk.c_int * 1e15, c_int_parts_fF={k: x * 1e15 for k, x in pdk.c_int_parts.items()},
             c_tile_pF={t.name: m.c_tile * 1e12 for t, m in zip(tm, models)},
             c_budget_pF={t.name: {k: x * 1e12 for k, x in m.extract.get("c_budget_F", {}).items()} for t, m in zip(tm, models)})
    if v == "new":
        o["backside_models"] = {t.name: {k: x for k, x in m.extract.get("parasitics", {}).items()} for t, m in zip(tm, models)}
    for name, A in (("greedy repair (dynamic)", A_rep), (f"all {tm[1].name}", np.full_like(A_rep, 1)),
                    (f"all {tm[4].name}", np.full_like(A_rep, 4))):
        m = ev.evaluate(A, dynamic=True, keep_result=True)
        o[name] = {q: m[q] for q in ("worst_static_mV", "mean_static_mV", "worst_dynamic_mV", "worst_swing_mV")}
        res[(v, name)] = m["result"]
    o["runtime_s"] = time.time() - t0
    out[v] = o
    print(v, json.dumps({k: x for k, x in o.items() if k not in ("c_budget_pF", "backside_models")}, indent=1, default=float))

# small tile: full netlist with every new capacitance in ngspice vs the reduced model (new variant)
cfg_n = bc.load_config(os.path.join(HERE, "config.toml"), **({"pdk.extract_to": EXTRACT} if EXTRACT else {}))
pdk_n = bp.load_pdk(cfg_n, verbose=False)
vt = bv.validate_transient_spice(cfg_n, pdk_n, verbose=False)
out["check_small_tile_new"] = {k: vt[k] for k in ("tile_um", "template", "cells", "elements", "err_python_vs_spice_mV",
                                                    "worst_spice_mV", "worst_reduced_mV", "err_reduced_vs_spice_worst_wave_mV")}
print(json.dumps(out["check_small_tile_new"], indent=1, default=float))
json.dump(out, open(os.path.join(HERE, "out", "parasitics_compare.json"), "w"), indent=1, default=float)

name = "greedy repair (dynamic)"
ro, rn = res[("old", name)], res[("new", name)]
fig, axs = plt.subplots(1, 3, figsize=(14, 3.8), constrained_layout=True)
for ax, (a, ti) in zip(axs[:2], ((rn.dyn_worst, "worst dynamic drop / tile, new (mV)"), (rn.dyn_worst - ro.dyn_worst, "new - old (mV)"))):
    im = ax.imshow(a, origin="lower", cmap="inferno" if "new (" in ti else "RdBu_r"); ax.set_title(ti, fontsize=9); fig.colorbar(im, ax=ax)
i, j = np.unravel_index(np.argmax(rn.dyn_worst), rn.dyn_worst.shape)
for r, lab, ls in ((ro, "old", "--"), (rn, "new", "-")):
    axs[2].plot(r.t * 1e9, (pdk_n.vdd - r.v_hub[i, j]) * 1e3, ls, lw=0.9, label=f"{lab} parasitics")
axs[2].set_xlabel("t (ns)"); axs[2].set_ylabel("worst-cell drop (mV)"); axs[2].set_title(f"worst tile ({i},{j})", fontsize=9)
axs[2].legend(fontsize=8)
fig.savefig(os.path.join(HERE, "out", "figs", "parasitics_compare_chip.png"), dpi=130)
