"""Four capacitance cases on the 10 x 10 tile chip (config.toml parasitics.cap_mode): all, external (non-cell C only),
internal (cells' C_int only), none.  Static (DC) and dynamic (load step + clock, package R-L) worst drop and swing for the
greedy-repair-dynamic assignment of out/summary.json and for all tiles P12.60_w40L840.
usage: python run_cap_modes.py      -> out/cap_modes.json, out/cap_modes_waves.npz"""
import os, sys, json, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm, evaluate as be

EXTRACT = os.environ.get("PDK_EXTRACT")
A_rep = np.array(json.load(open(os.path.join(HERE, "out", "summary.json")))["greedy_repair_dynamic"]["assignment"])
out, waves = {}, {}
geoms = None
for mode in ("all", "external", "internal", "none"):
    t0 = time.time()
    ov = {"parasitics.cap_mode": mode}
    if EXTRACT:
        ov["pdk.extract_to"] = EXTRACT
    cfg = bc.load_config(os.path.join(HERE, "config.toml"), **ov)
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tm = bt.make_templates(cfg, pdk, der)
    geoms = [bg.build_geometry(der, t, cfg) for t in tm]
    models = [tn.characterize(g, cfg, pdk) for g in geoms]
    ev = be.Evaluator(cfg, pdk, der, tm, models, pm.load_power_map(cfg, der))
    for name, A in (("greedy repair (dynamic)", A_rep), (f"all {tm[1].name}", np.full_like(A_rep, 1))):
        m = ev.evaluate(A, dynamic=True, keep_result=True)
        r = m["result"]
        out[f"{name}/{mode}"] = dict(c_tile_pF=float(np.mean([models[a].c_tile for a in A.ravel()]) * 1e12),
                                     **{q: float(m[q]) for q in ("worst_static_mV", "mean_static_mV", "worst_dynamic_mV", "worst_swing_mV")})
        i, j = np.unravel_index(np.argmax(r.dyn_worst), r.dyn_worst.shape)
        waves[f"{name}/{mode}"] = np.vstack([r.t, (pdk.vdd - r.v_hub[i, j]) * 1e3])
        print(name, mode, {k: round(v, 3) for k, v in out[f"{name}/{mode}"].items()}, f"{time.time() - t0:.0f}s")
json.dump(out, open(os.path.join(HERE, "out", "cap_modes.json"), "w"), indent=1)
np.savez(os.path.join(HERE, "out", "cap_modes_waves.npz"), **{k.replace("/", "__"): v for k, v in waves.items()})
