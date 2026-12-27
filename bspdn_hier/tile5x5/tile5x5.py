"""
tile5x5.py -- reference experiment: one small BSPDN tile, 5 x 5 regions, 5 cells per region (125 cells),
simulated four ways and compared on static IR drop and dynamic IR-drop swing.

  A  FLAT        one netlist of the whole tile, built here independently of bspdn_hier.region_subckt:
                 every BPR segment, VBPR, cell, wire cap, nTSV and BSM segment written out once.
  B  HIER-FULL   each region is a bspdn_hier.region_subckt (full: one node per cell); the tile level holds the nTSVs, the BSM
                 grid and the bumps.  A rail shared by two rows is carried half by each row's region (2x R) and the halves are
                 tied at the taps and at every cell node -> the same circuit as A, only partitioned.
  C  HIER-RED    each region reduced to 4 ports (taps) + 1 internal node per rail (all 5 cells lumped, bands=1); shared rail
                 halves tied only at the taps.  The compact model a hierarchical flow would hand up.
  D  STANDALONE  "one SPICE per region": each region alone, with its own nTSV at each end of each rail going to ideal Vdd/Vss.
                 No BSM, no neighbours.  25 separate runs.

Layout (all regions of a column have the same length, all rows put cells at the same x so shared rails line up):
  rails p = 0..5 alternate Vdd (even) / Vss (odd); row r sits between rails r and r+1.
  taps j = 0..5 at x = j * L_reg; one nTSV per rail at every tap (36 nTSVs, each one belongs to the tile, counted once).
  BSM: one line under every rail along x + y straps joining same-polarity rails at every tap column.
  Ideal supply only at 4 bumps per net at the tile corners (Vdd on rails 0 and 4, Vss on rails 1 and 5), through R_BUMP.
Cell models, wire/via/TSV parameters, current waveforms: gt2n_pdk + bspdn_hier (GT2N w31_svt, tt, 0.7 V).
"""
from __future__ import annotations
import os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import bspdn_hier as bh
import gt2n_pdk as gp

NR, NC, NCELL = 5, 5, 5          # rows of regions, columns of regions, cells per region
ROW_H_UM = 0.144                 # GT2N 6T cell height (LEF)
R_BUMP = 1.0                     # bump + via stack to the ideal supply (assumption)
T, NCYC, DT = 1e-9, 3, 1e-12
W = bh.Wires()                   # paper-based parasitics (parasitics.py); OLD_WIRES reproduces the earlier estimates
OLD_WIRES = bh.Wires(c_bpr_pair_per_um=0.042e-15, c_bpr_dev_per_um=0.024e-15, c_bsm_pair_per_um=0.09e-15,
                     c_ntsv_pair=0.01e-15, ntsv_env="none")

MIX = {k: v for k, v in bh.DEFAULT_MIX.items()}


# ------------------------------------------------------------------------------------------------------------
def load_models(pdk_zip, extract_to, bpc="BPR"):
    """bpc: gate-to-backside-power-connection coupling in C_int (Liu et al. 2025); None = the old cell model."""
    root = gp.find_pdk(zip_path=pdk_zip, extract_to=extract_to)
    P = gp.GT2N(root, "w31_svt", bpc=bpc)
    P.calibrate()
    return {n: P.cell(n) for n in MIX}


def make_tile(models, seed=0):
    """5 cells per region drawn from MIX; every cell centred in a slot of equal width (slot = widest cell in the tile), so the
    cell x positions are the same in every region and the rails of neighbouring rows meet at the same nodes."""
    rng = np.random.default_rng(seed)
    names, p = list(MIX), np.array(list(MIX.values()), float); p /= p.sum()
    pick = [[[names[rng.choice(len(names), p=p)] for _ in range(NCELL)] for _ in range(NC)] for _ in range(NR)]
    slot = max(models[n].width_um for row in pick for reg in row for n in reg)
    L = W.tap_width_um + NCELL * slot
    xs = [W.tap_width_um / 2 + (i + 0.5) * slot for i in range(NCELL)]
    regs = [[bh.Region([bh.Placed(n, x, models[n]) for n, x in zip(pick[r][c], xs)], L, W) for c in range(NC)] for r in range(NR)]
    return regs, L, xs


def currents(regs, case, seed=1):
    """case 'uniform': every combinational cell toggles every cycle (aligned), flops clocked -- all 25 regions.
       case 'hotspot': a 2x2 block of regions (rows 2-3, cols 2-3) aligned, the other 21 regions random with alpha = 5 %."""
    out = []
    for r in range(NR):
        row = []
        for c in range(NC):
            hot = case == "uniform" or (r in (2, 3) and c in (2, 3))
            row.append(bh.activity(regs[r][c], T=T, n_cycles=NCYC, mode="aligned" if hot else "random", alpha=0.05,
                                   alpha_ff=0.05 if not hot else 0.2, seed=seed + 10 * r + c))
        out.append(row)
    return out


def rail_of_row(r):
    pa, pb = (r, r + 1) if r % 2 == 0 else (r + 1, r)          # (Vdd rail, Vss rail) of row r
    share = lambda p: 2.0 if 0 < p < NR else 1.0
    return pa, pb, share(pa), share(pb)


# ------------------------------------------------------------------------------------------------------------
def backside(L):
    """nTSVs, BSM grid, bumps.  BSM node t{p}_{j}; BPR tap landing r{p}_{j}."""
    out = []
    for p in range(NR + 1):
        for j in range(NC + 1):
            out.append(f"Rnt{p}_{j} t{p}_{j} r{p}_{j} {W.r_ntsv:.6g}")
            if j > 0:
                out.append(f"Rbs{p}_{j} t{p}_{j-1} t{p}_{j} {W.r_bsm_per_um * L:.6g}")
            if p + 2 <= NR:
                out.append(f"Rby{p}_{j} t{p}_{j} t{p+2}_{j} {W.r_bsm_per_um * 2 * ROW_H_UM:.6g}")
            if p < NR:                    # BSM pair coupling (Hwang et al.) + nTSV pair network (Bandyopadhyay; Satheesh & Salman)
                out.append(f"Cbs{p}_{j} t{p}_{j} t{p+1}_{j} {W.c_bsm_pair_per_um * L:.6e}")
                bh.ntsv_pair_lines(out, W, f"{p}_{j}", p, f"r{p}_{j}", f"r{p+1}_{j}", NR + 1, ROW_H_UM)
    for p in (0, NR - 1):                 # Vdd bumps: rails 0, 4
        for j in (0, NC):
            out.append(f"Rbmpa{p}_{j} pa t{p}_{j} {R_BUMP}")
    for p in (1, NR):                     # Vss bumps: rails 1, 5
        for j in (0, NC):
            out.append(f"Rbmpb{p}_{j} pb t{p}_{j} {R_BUMP}")
    out += [f"Vpa pa 0 {W.vdd}", "Vpb pb 0 0"]
    return out


def node(p, c, k):
    """BPR node of rail p in column c: k = -1 left tap, 0..NCELL-1 cell, NCELL right tap."""
    if k == -1:
        return f"r{p}_{c}"
    if k == NCELL:
        return f"r{p}_{c+1}"
    return f"n{p}_{c}_{k}"


def build_flat(regs, L, xs, cur):
    out, probes = [], {}
    pos = [0.0] + list(xs) + [L]
    # BPR: every rail written once, full resistance
    for p in range(NR + 1):
        for c in range(NC):
            for k in range(-1, NCELL):
                dx = pos[k + 2] - pos[k + 1]
                out.append(f"Rbpr{p}_{c}_{k+1} {node(p, c, k)} {node(p, c, k + 1)} {W.r_bpr_per_um * dx:.6g}")
    for r in range(NR):
        pa, pb, sa, sb = rail_of_row(r)
        cpu = bh.row_cap_per_um(W, sa, sb)
        for c in range(NC):
            for k in range(-1, NCELL + 1):          # wire cap of this row, lumped half-segment to each node
                i = k + 1
                left = (pos[i] - pos[i - 1]) / 2 if i > 0 else 0.0
                right = (pos[i + 1] - pos[i]) / 2 if i < len(pos) - 1 else 0.0
                out.append(f"Cw{r}_{c}_{i} {node(pa, c, k)} {node(pb, c, k)} {cpu * (left + right):.6e}")
            for k, pc in enumerate(regs[r][c].cells):
                tag = f"{r}_{c}_{k}"
                out.append(f"Rva{tag} {node(pa, c, k)} ca{tag} {W.r_vbpr}")
                out.append(f"Rvb{tag} {node(pb, c, k)} cb{tag} {W.r_vbpr}")
                m = pc.model
                bh._cell_branch(out, tag, f"ca{tag}", f"cb{tag}", m.c_int_F, m.r_esr_ohm, m.i_leak_A, cur[r][c][k])
                probes[(r, c, k)] = (f"ca{tag}", f"cb{tag}")
    out += backside(L)
    return "\n".join(out), probes


def build_hier(regs, L, xs, cur, reduced=False):
    out, probes = [], {}
    for r in range(NR):
        pa, pb, sa, sb = rail_of_row(r)
        for c in range(NC):
            nm = f"REG{r}_{c}"
            if reduced:
                sub, groups = bh.region_subckt(regs[r][c], name=nm, currents=cur[r][c], bands=1, r_share_a=sa, r_share_b=sb)
                out.append(sub)
                out.append(f"X{r}_{c} {node(pa,c,-1)} {node(pa,c,NCELL)} {node(pb,c,-1)} {node(pb,c,NCELL)} {nm}")
                for k in range(NCELL):
                    probes[(r, c, k)] = (f"x{r}_{c}.ca0", f"x{r}_{c}.cb0")
            else:
                sub, groups = bh.region_subckt(regs[r][c], name=nm, currents=cur[r][c], bands=None, r_share_a=sa, r_share_b=sb,
                                               expose=True)
                out.append(sub)
                ga = " ".join(node(pa, c, k) for k in range(NCELL))
                gb = " ".join(node(pb, c, k) for k in range(NCELL))
                out.append(f"X{r}_{c} {node(pa,c,-1)} {node(pa,c,NCELL)} {node(pb,c,-1)} {node(pb,c,NCELL)} {ga} {gb} {nm}")
                for k in range(NCELL):
                    probes[(r, c, k)] = (f"x{r}_{c}.ca{k}", f"x{r}_{c}.cb{k}")
    out += backside(L)
    return "\n".join(out), probes


def run_tile(netlist, probes):
    keys = sorted(probes)
    expr = " ".join(f"v({probes[k][0]})-v({probes[k][1]})" for k in keys)
    deck = "* tile5x5\n" + netlist + "\n.control\n" + bh._OPTS + f"tran {DT} {NCYC * T}\nwrdata tile.txt {expr}\n.endc\n.end\n"
    res, dt = bh.run_ngspice(deck, ["tile.txt"])
    d = res["tile.txt"][1]
    V = np.zeros((NR, NC, NCELL, len(d)))
    for i, k in enumerate(keys):
        V[k] = d[:, 1 + i]
    return d[:, 0], V, dt


def run_standalone(regs, cur):
    """Each region on its own (bspdn_hier.region_transient: nTSV at both ends of each rail to ideal Vdd / Vss)."""
    Vs, tt, tot = None, None, 0.0
    for r in range(NR):
        for c in range(NC):
            t, V, groups, _, dt = bh.region_transient(regs[r][c], cur[r][c], T=T, n_cycles=NCYC, dt_step=DT)
            tot += dt
            if Vs is None:
                tt = np.arange(0, NCYC * T + DT / 2, DT); Vs = np.zeros((NR, NC, NCELL, len(tt)))
            for k in range(NCELL):
                Vs[r, c, k] = np.interp(tt, t, V[k])
    return tt, Vs, tot


def metrics(t, V):
    """Last clock cycle: static drop = Vdd - mean(V) (= DC drop of the average currents), peak drop = Vdd - min(V),
    swing = max(V) - min(V).  Arrays (NR, NC, NCELL) in mV."""
    m = t >= (NCYC - 1) * T
    v = V[..., m]
    tm = t[m]
    vmean = np.trapezoid(v, tm, axis=-1) / (tm[-1] - tm[0])     # time-weighted: ngspice steps are not uniform
    return dict(static=(W.vdd - vmean) * 1e3, peak=(W.vdd - v.min(-1)) * 1e3, swing=(v.max(-1) - v.min(-1)) * 1e3)


def count_tsv(netlist):
    return sum(1 for l in netlist.splitlines() if l.startswith("Rnt"))
