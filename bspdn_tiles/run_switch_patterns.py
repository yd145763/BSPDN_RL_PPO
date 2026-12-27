"""Tile-level switching patterns on the 10 x 10 chip (greedy-repair design), same mean current in the gated patterns:
  together           every tile, every cycle (the scenario of the workflow: hot tiles step 20 % -> 100 % at 5 ns)
  half_inphase       every tile draws 2x the current in even cycles and nothing in odd cycles
  tile_checker_alt   tiles in a checkerboard: colour A 2x in even cycles, colour B 2x in odd cycles
Each with every C ('all') and without the coupling caps ('internal').  usage: python run_switch_patterns.py
-> out/switch_patterns_chip.json"""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from bspdn_tiles import config as bc, pdk as bp, templates as bt, geometry as bg, tilenet as tn, powermap as pm, domain as bd
from bspdn_tiles.powermap import cell_shape, hot_mask
EXTRACT = os.environ.get("PDK_EXTRACT")
A = np.array(json.load(open(os.path.join(HERE, "out", "summary.json")))["greedy_repair_dynamic"]["assignment"])


def run(cfg, pdk, der, models, P, pattern):
    D = bd.Domain(cfg, der, models, A, P)
    res = D.static()
    ic = res.i_cell
    hot = hot_mask(cfg, P)
    m = D._mna(with_caps=True)
    dt, t_stop = cfg.sim.dt_ps * 1e-12, cfg.sim.t_stop_ns * 1e-9
    tt = np.arange(0, t_stop + dt / 2, dt)
    T = 1e-9 / cfg.activity.clock_ghz
    base = cell_shape(cfg, pdk, tt)
    step = np.where(tt < cfg.power_map.t_step_ns * 1e-9, cfg.power_map.idle_fraction, 1.0)
    even = (np.floor(tt / T) % 2 == 0).astype(float)
    n = A.shape[0]
    I, J = np.meshgrid(range(n), range(n), indexing="ij")
    colour = (I + J) % 2
    gate = {"together": lambda c: np.ones_like(tt), "half_inphase": lambda c: 2 * even,
            "tile_checker_alt": lambda c: 2 * (even if c == 0 else 1 - even)}[pattern]
    W = {}
    for c in (0, 1):
        for h in (0, 1):
            key = f"c{c}h{h}"
            W[key] = base * gate(c) * (step if h else 1.0)
            sel = (colour == c) & (hot == bool(h))
            m.waves[key] = (tt, W[key])
            m.add_i_vec(None, key, D._load_vectors(np.where(sel, ic, 0.0)))
    t, V, ib = m.transient(t_stop, dt, theta=1.0)
    worst = 0.0; swing = 0.0
    late = t >= cfg.power_map.t_step_ns * 1e-9
    for (i, j), d in D.tile_idx.items():
        tm = D.models[A[i, j]]
        icw = ic[i, j] * W[f"c{colour[i, j]}h{int(hot[i, j])}"]
        vs = tm.monitor_voltages(res.vp[(i, j)], ic[i, j])
        sel = np.argsort(vs)[:cfg.sim.dynamic_top_k]
        vm = tm.Mv["vdd"][sel] @ V[d["vdd"]] - tm.Mv["vss"][sel] @ V[d["vss"]] + np.multiply.outer(tm.mv0[sel], icw)
        worst = max(worst, (cfg.pdk.vdd - vm.min()) * 1e3)
        swing = max(swing, (vm[:, late].max(1) - vm[:, late].min(1)).max() * 1e3)
    return dict(static_worst_mV=float(res.static_worst.max()), dynamic_worst_mV=float(worst), swing_worst_mV=float(swing))


out = {}
for mode in ("all", "internal"):
    ov = {"parasitics.cap_mode": mode}
    if EXTRACT:
        ov["pdk.extract_to"] = EXTRACT
    cfg = bc.load_config(os.path.join(HERE, "config.toml"), **ov)
    pdk = bp.load_pdk(cfg, verbose=False)
    der = bc.check_grid(cfg, pdk.row_h, pdk.cpp, pdk.cell_w)
    tm = bt.make_templates(cfg, pdk, der)
    models = [tn.characterize(bg.build_geometry(der, t, cfg), cfg, pdk) for t in tm]
    P = pm.load_power_map(cfg, der)
    for pat in ("together", "half_inphase", "tile_checker_alt"):
        out[f"{pat}/{mode}"] = run(cfg, pdk, der, models, P, pat)
        print(pat, mode, {k: round(v, 2) for k, v in out[f"{pat}/{mode}"].items()}, flush=True)
json.dump(out, open(os.path.join(HERE, "out", "switch_patterns_chip.json"), "w"), indent=1)
