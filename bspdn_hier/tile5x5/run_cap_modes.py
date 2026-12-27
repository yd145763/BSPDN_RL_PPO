"""Four capacitance cases on the 5x5-region tile (flat netlist, ngspice), uniform and hotspot activity:
  all      : every C (cells' C_int + rails, BSM, nTSV pair network)       -- bspdn_hier.apply_cap_mode
  external : only the non-cell C (BPR-BPR, BSM-BSM, nTSV MOS + Si)
  internal : only the cells' C_int (device C + gate-to-BPR, Liu et al.)
  none     : no capacitance
usage: python run_cap_modes.py [path/to/GAA_PDK.zip]  -> cap_modes.json, figs/cap_modes.png"""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tile5x5 as tx
import bspdn_hier as bh

PDK_ZIP = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..", "GAA_PDK.zip")
CACHE = os.path.join(HERE, "models_bpr.pkl")
if os.path.exists(CACHE):
    models = pickle.load(open(CACHE, "rb"))
else:
    models = tx.load_models(PDK_ZIP, os.environ.get("PDK_EXTRACT", "_pdk"), bpc="BPR"); pickle.dump(models, open(CACHE, "wb"))
tx.W = bh.Wires()
regs, L, xs = tx.make_tile(models, seed=0)
MODES = ("all", "external", "internal", "none")
out, waves = {}, {}
for case in ("uniform", "hotspot"):
    cur = tx.currents(regs, case)
    net, probes = tx.build_flat(regs, L, xs, cur)
    for mode in MODES:
        t, V, dt = tx.run_tile(bh.apply_cap_mode(net, mode), probes)
        m = tx.metrics(t, V)
        n_c = sum(1 for l in bh.apply_cap_mode(net, mode).splitlines() if l[:1] == "C")
        out[f"{case}/{mode}"] = dict(capacitors=n_c, static_worst_mV=float(m["static"].max()),
                                     static_mean_mV=float(m["static"].mean()), dynamic_worst_mV=float(m["peak"].max()),
                                     swing_worst_mV=float(m["swing"].max()), swing_mean_mV=float(m["swing"].mean()))
        k = np.unravel_index(np.argmax(m["peak"]), m["peak"].shape)
        waves[f"{case}/{mode}"] = (t, V[k])
        print(case, mode, {a: round(b, 3) if isinstance(b, float) else b for a, b in out[f"{case}/{mode}"].items()})
json.dump(out, open(os.path.join(HERE, "cap_modes.json"), "w"), indent=1)
pickle.dump(waves, open(os.path.join(HERE, "cap_modes_waves.pkl"), "wb"))
