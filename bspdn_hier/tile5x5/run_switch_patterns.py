"""Switching patterns on the 5x5-region tile (flat netlist, ngspice), to test whether neighbours switching in opposite phase
changes what the coupling capacitances (BPR-BPR, BSM-BSM, nTSV pair) do.

  pattern                 which cells switch in clock cycle n (every switching cell toggles right after the clock edge)
  all_together            every cell, every cycle                                   (worst case, = 'uniform' before)
  half_inphase            every cell, even cycles only                              (same mean current as the three below)
  cell_checker_alt        cells in a checkerboard (along the row and between rows): colour A in even cycles, B in odd
  region_checker_alt      regions in a checkerboard: colour A in even cycles, colour B in odd cycles
  region_checker_static   colour-A regions every cycle, colour-B regions never      (one region fully on, the next fully off)
An 'on' cell pulses its output in that cycle (rise after the edge, fall half a cycle later), so every on-cycle draws the same\ncharge. Flops: their clock pins load the supply every cycle in every pattern.
Each pattern is run with every C ('all') and without the coupling caps ('internal': cells' C_int only).
usage: python run_switch_patterns.py -> switch_patterns.json, figs/switch_patterns.png"""
import os, sys, json, pickle
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tile5x5 as tx
import bspdn_hier as bh

NCYC = 4
tx.NCYC = NCYC
T = tx.T
models = pickle.load(open(os.path.join(HERE, "models_bpr.pkl"), "rb"))
tx.W = bh.Wires()
W = tx.W
regs, L, xs = tx.make_tile(models, seed=0)
NR, NC, NCELL = tx.NR, tx.NC, tx.NCELL

PATTERNS = {
    "all_together": lambda r, c, k, n: True,
    "half_inphase": lambda r, c, k, n: n % 2 == 0,
    "cell_checker_alt": lambda r, c, k, n: (r + c * NCELL + k) % 2 == n % 2,
    "region_checker_alt": lambda r, c, k, n: (r + c) % 2 == n % 2,
    "region_checker_static": lambda r, c, k, n: (r + c) % 2 == 0,
}


def currents(on, t_first=50e-12, slew_ps=15.76, load_F=2.0e-15, t_window=(0.02, 0.6)):
    cur = []
    for r in range(NR):
        row = []
        for c in range(NC):
            reg = []
            for k, pc in enumerate(regs[r][c].cells):
                ev = pc.model.events(W.vdd, slew_ps=slew_ps, load_F=load_F)
                if not ev:
                    reg.append(None); continue
                pts, state = [], 0
                for n in range(NCYC):
                    t_edge = t_first + n * T
                    if "clk" in ev:
                        q, td, tw = ev["clk"]
                        pts += bh._tri(t_edge, tw, 0.5 * q) + bh._tri(t_edge + T / 2, tw, 0.5 * q)
                    if on(r, c, k, n):            # an 'on' cell pulses its output: rise after the edge, fall half a cycle later
                        t_in = t_edge + (0.0 if "clk" in ev else t_window[0] * T)
                        for kind, dt_ in (("out_rise", 0.0), ("out_fall", T / 2)):
                            q, td, tw = ev[kind]
                            if q > 0:
                                pts += bh._tri(t_in + dt_ + td - tw / 2, tw, q)
                reg.append(bh._merge_pwl([pts]) if pts else None)
            row.append(reg)
        cur.append(row)
    return cur


def run(netlist, probes):
    """Cell Vdd-Vss voltages + every BPR tap node r{p}_{j} and BSM node t{p}_{j}."""
    keys = sorted(probes)
    taps = [f"r{p}_{j}" for p in range(NR + 1) for j in range(NC + 1)] + [f"t{p}_{j}" for p in range(NR + 1) for j in range(NC + 1)]
    expr = " ".join(f"v({probes[k][0]})-v({probes[k][1]})" for k in keys) + " " + " ".join(f"v({n})" for n in taps)
    deck = "* patterns\n" + netlist + "\n.control\n" + bh._OPTS + f"tran {tx.DT} {NCYC * T}\nwrdata pat.txt {expr}\n.endc\n.end\n"
    res, _ = bh.run_ngspice(deck, ["pat.txt"])
    d = res["pat.txt"][1]
    t = d[:, 0]
    cols = d[:, 1:]
    V = np.zeros((NR, NC, NCELL, len(t)))
    for i, k in enumerate(keys):
        V[k] = cols[:, i]
    N = {n: cols[:, len(keys) + i] for i, n in enumerate(taps)}
    return t, V, N


def tw_mean(x, t):
    return np.trapezoid(x, t, axis=-1) / (t[-1] - t[0])


def analyse(t, V, N):
    m = t >= (NCYC - 2) * T                       # last two cycles: both phases of the alternating patterns
    tm, v = t[m], V[..., m]
    out = dict(static_worst_mV=float(((W.vdd - tw_mean(v, tm)) * 1e3).max()),
               dynamic_worst_mV=float(((W.vdd - v.min(-1)) * 1e3).max()),
               swing_worst_mV=float(((v.max(-1) - v.min(-1)) * 1e3).max()))
    # voltage across the Vdd-Vss coupling caps (the caps are always there; what changes is the voltage across them)
    nt = [N[f"r{p}_{j}"][m] - N[f"r{p+1}_{j}"][m] for p in range(NR) for j in range(NC + 1)]
    bs = [N[f"t{p}_{j}"][m] - N[f"t{p+1}_{j}"][m] for p in range(NR) for j in range(NC + 1)]
    for nm, arr in (("ntsv_pair", nt), ("bsm_pair", bs)):
        a = np.abs(np.array(arr))                 # |Vdd - Vss| across each cap
        out[f"{nm}_min_V_mV"] = float(a.min() * 1e3)
        out[f"{nm}_swing_mV"] = float((a.max(-1) - a.min(-1)).max() * 1e3)
        dvdt = np.abs(np.diff(a, axis=-1) / np.diff(tm))
        out[f"{nm}_max_dVdt_V_per_ns"] = float(dvdt.max() * 1e-9)
    # same-net neighbours: voltage difference that a same-net coupling C would see
    dd = []
    for p in range(NR + 1):
        for j in range(NC):
            dd.append(np.abs(N[f"r{p}_{j}"][m] - N[f"r{p}_{j+1}"][m]).max())   # BPR taps of neighbouring regions
        for j in range(NC + 1):
            if p + 2 <= NR:
                dd.append(np.abs(N[f"t{p}_{j}"][m] - N[f"t{p+2}_{j}"][m]).max())  # same-net BSM / nTSV two rails apart
    out["same_net_neighbour_max_dV_mV"] = float(max(dd) * 1e3)
    return out


res, waves = {}, {}
for name, on in PATTERNS.items():
    cur = currents(on)
    net, probes = tx.build_flat(regs, L, xs, cur)
    q = sum(np.trapezoid(cc[1], cc[0]) for row in cur for reg in row for cc in reg if cc is not None)
    for mode in ("all", "internal"):
        t, V, N = run(bh.apply_cap_mode(net, mode), probes)
        a = analyse(t, V, N)
        a["charge_pC"] = float(q * 1e12)
        res[f"{name}/{mode}"] = a
        k = np.unravel_index(np.argmax((W.vdd - V.min(-1))), V.shape[:3])
        waves[f"{name}/{mode}"] = (t, V[k], k)
        print(name, mode, {x: round(y, 3) for x, y in a.items()}, flush=True)
json.dump(res, open(os.path.join(HERE, "switch_patterns.json"), "w"), indent=1)
pickle.dump(waves, open(os.path.join(HERE, "switch_patterns_waves.pkl"), "wb"))
