"""Write and run the SPICE decks of the four levels at validation scale (the same code paths the workflow uses), so the
netlists can be read:  out/spice/ex_cell.cir, ex_tile_flat.cir, ex_tile_hier.cir, ex_chip_2x2.cir
usage: python write_spice_examples.py"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, geometry as bg, tilenet as tn, validate as bv, powermap as pm
from bspdn_tiles.circuit import Netlist, ngspice_probe
EXTRACT = os.environ.get("PDK_EXTRACT")
cfg = bc.load_config(os.path.join(HERE, "config.toml"), **({"pdk.extract_to": EXTRACT} if EXTRACT else {}))
pdk = bp.load_pdk(cfg, verbose=False)
SP = os.path.join(HERE, "out", "spice"); os.makedirs(SP, exist_ok=True)
out = {}

# ---- level 1: one cell between ideal rails, through its two VBPRs, clocked current pulses -------------------------
T = 1e-9 / cfg.activity.clock_ghz
tt = np.arange(0, 3 * T, 1e-12)
nl = Netlist("level 1: one cell")
nl.wave("run", tt, pm.cell_shape(cfg, pdk, tt))
nl.branch("vdd", "vdd", "0", 0.0, 0.0, cfg.pdk.vdd)
nl.r("va", "vdd", "ca", pdk.r_vbpr, "top"); nl.r("vb", "0", "cb", pdk.r_vbpr, "top")
nl.r("e", "ca", "q", pdk.r_esr, "top"); nl.c("d", "q", "cb", pdk.c_int, "top")
nl.i("s", "ca", "cb", 0.0, pdk.i_avg(cfg.activity.alpha_nominal, 1 / T), "run", "top")
txt = nl.spice_flat(); open(os.path.join(SP, "ex_cell.cir"), "w").write(txt)
(t, V), dt = ngspice_probe(txt, ["ca", "cb"], analysis="tran", tran=(1e-12, 3 * T))
out["cell_min_V_mV"] = float((V[0] - V[1]).min() * 1e3)

# ---- levels 2 + 3: one tile (validation scale), flat and hierarchical ------------------------------------------------
cfg_v, der_v, tm_v = bv.setup_scaled(cfg, pdk)
g = bg.build_geometry(der_v, tm_v[2], cfg_v)
nl, info = tn.build_tile_netlist(g, cfg_v, pdk, i_cell=1e-7)
flat = nl.spice_flat(); open(os.path.join(SP, "ex_tile_flat.cir"), "w").write(flat)
hier, path, hi = nl.spice_hier(); open(os.path.join(SP, "ex_tile_hier.cir"), "w").write(hier)
cells = list(info["cell_nodes"].values())
pa, pb = [a for a, b in cells], [b for a, b in cells]
vf, dtf = ngspice_probe(flat, pa + pb)
vh, dth = ngspice_probe(hier, [path(p) for p in pa + pb])
n = len(cells)
out.update(tile=tm_v[2].name, tile_cells=n, tile_worst_flat_mV=float((cfg.pdk.vdd - (vf[:n] - vf[n:]).min()) * 1e3),
           tile_worst_hier_mV=float((cfg.pdk.vdd - (vh[:n] - vh[n:]).min()) * 1e3), **hi, **nl.counts())

# ---- level 4: 2 x 2 tiles + package -------------------------------------------------------------------------------
cfg_d, der_d, tm_d = bv.setup_scaled(cfg, pdk, n_tiles=2)
geoms = [bg.build_geometry(der_d, t, cfg_d) for t in tm_d]
A = [[2, 5], [3, 4]]
ic = np.array([[2e-7, 0.6e-7], [1.2e-7, 0.4e-7]])
nd, infos = bv.domain_netlist(cfg_d, der_d, pdk, geoms, A, ic)
txt = nd.spice_flat(); open(os.path.join(SP, "ex_chip_2x2.cir"), "w").write(txt)
probes = [a for inf in infos.values() for a, b in inf["cell_nodes"].values()][:50]
vd, dtd = ngspice_probe(txt, probes)
out.update(chip_counts=nd.counts(), chip_min_vdd_node_V=float(vd.min()))
json.dump(out, open(os.path.join(SP, "ex_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
