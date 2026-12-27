"""In-between capacitance cases on the 10 x 10 chip: the cells' C_int scaled by f_int (0 .. 1) with every external C on,
and the external C scaled by f_ext with no cell C.  usage: python run_cap_sweep.py -> out/cap_sweep.json"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm, evaluate as be
EXTRACT = os.environ.get("PDK_EXTRACT")
ov = {"pdk.extract_to": EXTRACT} if EXTRACT else {}
cfg = bc.load_config(os.path.join(HERE, "config.toml"), **ov)
pdk = bp.load_pdk(cfg, verbose=False)
der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
tm = bt.make_templates(cfg, pdk, der)
geoms = [bg.build_geometry(der, t, cfg) for t in tm]
pmap = pm.load_power_map(cfg, der)
A = np.array(json.load(open(os.path.join(HERE, "out", "summary.json")))["greedy_repair_dynamic"]["assignment"])
out = []
cases = [("int", f, 1.0) for f in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0)] + [("ext", 0.0, f) for f in (0.0, 1.0, 3.0, 10.0, 30.0)]
for kind, fi, fe in cases:
    tn.cap_flags = lambda c, fi=fi, fe=fe: (fi, fe)
    models = [tn.characterize(g, cfg, pdk) for g in geoms]
    m = be.Evaluator(cfg, pdk, der, tm, models, pmap).evaluate(A, dynamic=True)
    r = dict(kind=kind, f_int=fi, f_ext=fe, c_tile_pF=float(np.mean([models[a].c_tile for a in A.ravel()]) * 1e12),
             **{q: float(m[q]) for q in ("worst_static_mV", "worst_dynamic_mV", "worst_swing_mV")})
    out.append(r); print(r, flush=True)
json.dump(out, open(os.path.join(HERE, "out", "cap_sweep.json"), "w"), indent=1)
